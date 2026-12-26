"""Single-GPU text embedding training for FlagMRL-3 (Flag-Manifold InfoNCE + RSD)."""

import argparse
import faulthandler
import json
import logging
import math
from pathlib import Path
import random
import sys
from time import perf_counter
from typing import List, Optional, Tuple

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

from FlagMRL3.config import MODEL_CONFIGS
from FlagMRL3.flagmrl_3 import (
    VALID_RETRACTIONS,
    VALID_U_INITS,
    FlagMRL3Basis,
    orthogonal_distance,
    resolve_dims,
)
from FlagMRL3.model import VALID_POOLINGS, FlagMRL3TextModel, load_pretrained_encoder
from utils.data_preparation import (
    DATASET_NAME,
    add_training_data_args,
    batch_inputs,
    build_train_loader,
    validate_training_data_args,
)
from utils.model_paths import resolve_local_model
from utils.mteb_eval import (
    TrainingMemoryTracker,
    add_eval_args,
    log_eval_summary,
    log_train_summary,
    validate_eval_args,
)
from utils.scheduling import add_scheduler_args, build_scheduler, validate_scheduler_args


def validate_args(args) -> None:
    if args.epochs < 1 or args.batch_size < 2 or args.max_length < 1:
        raise ValueError("epochs and max_length must be positive; batch_size must be at least two.")
    for name in ("lr", "temperature", "rsd_temp", "basis_eps", "max_grad_norm"):
        val = getattr(args, name)
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"{name} must be positive and finite.")
    for name in ("lr_u", "lambda_rsd", "weight_decay"):
        val = getattr(args, name)
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"{name} must be nonnegative and finite.")
    if args.pca_samples < 2:
        raise ValueError("pca_samples must be at least 2.")
    if args.log_every < 1:
        raise ValueError("log_every >= 1 is required.")
    if args.lr_scheduler_type == "cosine_with_min_lr" and (
        not math.isfinite(args.min_lr) or not 0.0 <= args.min_lr <= args.lr
    ):
        raise ValueError("min_lr must be finite and in [0, lr].")
    if args.num_workers < 0 or args.eval_batch_size < 1:
        raise ValueError("num_workers must be nonnegative and eval_batch_size must be positive.")
    if args.no_amp and args.precision not in {"auto", "fp32"}:
        raise ValueError("--no_amp cannot be combined with --precision fp16/bf16.")

    validate_scheduler_args(args)
    validate_training_data_args(args)
    validate_eval_args(args)
    args.output_dir = str(Path(args.output_dir).expanduser().resolve())


def resolve_device_precision(
    device_name: Optional[str] = None,
    precision: str = "auto",
    no_amp: bool = False,
) -> Tuple[torch.device, str]:
    device = torch.device(device_name or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("Supported training devices: cpu, cuda, or cuda:N.")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable.")
        index = torch.cuda.current_device() if device.index is None else device.index
        if not 0 <= index < torch.cuda.device_count():
            raise ValueError(f"Invalid CUDA index {index}.")
        device = torch.device("cuda", index)
        torch.cuda.set_device(index)
    if no_amp:
        precision = "fp32"
    if precision == "auto":
        precision = ("bf16" if torch.cuda.is_bf16_supported() else "fp16") if device.type == "cuda" else "fp32"
    if device.type == "cpu" and precision != "fp32":
        raise ValueError("CPU training uses fp32.")
    if precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise ValueError("This GPU does not support BF16.")
    return device, precision


def configure_logging(output_dir: Path) -> logging.Logger:
    logger = logging.getLogger("FlagMRL3.train")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for handler in logger.handlers[:]:
        handler.close()
        logger.removeHandler(handler)
    for handler in (logging.StreamHandler(sys.stdout), logging.FileHandler(output_dir / "train.log", mode="w")):
        handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
        logger.addHandler(handler)
    return logger


def build_encoder_optimizer(encoder: torch.nn.Module, lr: float, weight_decay: float) -> torch.optim.AdamW:
    decay, no_decay = [], []
    for name, param in encoder.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim == 1 or name.endswith(".bias") or "LayerNorm" in name or "layer_norm" in name:
            no_decay.append(param)
        else:
            decay.append(param)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=lr,
    )


@torch.no_grad()
def calibrate_pca_basis(
    model: FlagMRL3TextModel,
    loader,
    device: torch.device,
    amp_dtype: torch.dtype,
    amp_enabled: bool,
    max_pairs: int,
    logger: logging.Logger,
) -> None:
    model.eval()
    chunks = []
    collected = 0
    for batch in loader:
        q_inputs = batch_inputs(batch, 1, device)
        p_inputs = batch_inputs(batch, 2, device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            e_q = model.encode(q_inputs)
            e_p = model.encode(p_inputs)
        chunks.append(e_q.float().cpu())
        chunks.append(e_p.float().cpu())
        collected += int(e_q.size(0))
        if collected >= max_pairs:
            break
    all_emb = torch.cat(chunks, dim=0)
    model.basis.init_from_embeddings(all_emb)
    logger.info("PCA basis initialized from %d embeddings (%d pairs)", all_emb.size(0), collected)


def flush_step_metrics(
    pending: List[dict],
    log_handle,
    *,
    log_every: int,
    scaler_enabled: bool,
    skipped_steps: int,
    logger: logging.Logger,
) -> float:
    if not pending:
        return 0.0
    flat_tensors = [t for rec in pending for t in rec["tensors"]]
    host_values = torch.stack(flat_tensors).cpu().tolist()

    cursor = 0
    loss_sum = 0.0
    for rec in pending:
        keys = rec["keys"]
        t_map = dict(zip(keys, host_values[cursor : cursor + len(keys)]))
        cursor += len(keys)

        loss_val = float(t_map["loss"])
        gnorm_val = float(t_map["grad_norm"])
        if not math.isfinite(loss_val):
            raise FloatingPointError(f"Non-finite encoder loss at step={rec['step']}.")
        if not scaler_enabled and not math.isfinite(gnorm_val):
            raise FloatingPointError(f"Non-finite encoder gradients at step={rec['step']}.")

        values = {k: float(v) for k, v in t_map.items() if k not in {"loss", "grad_norm"}}
        values.update(
            loss=loss_val,
            epoch=rec["epoch"],
            step=rec["step"],
            batch_size=rec["batch_size"],
            optimizer_step=rec["optimizer_step"],
            optimizer_skipped=rec["optimizer_skipped"],
            lr=rec["lr"],
            grad_scale=rec["grad_scale"],
            grad_norm=gnorm_val if math.isfinite(gnorm_val) else None,
        )
        log_handle.write(json.dumps(values) + "\n")
        loss_sum += loss_val

        if rec["batch_in_epoch"] % log_every == 0:
            logger.info(
                "epoch=%d batch=%d loss=%.6f nce=%.6f rsd=%.5f eta_u=%.4f u_delta=%.5f "
                "u_from_init=%.4f u_from_eye=%.4f lr=%.3g optimizer_steps=%d skipped=%d",
                rec["epoch"],
                rec["batch_in_epoch"],
                loss_val,
                values.get("enc/nce_total", loss_val),
                values.get("enc/rsd_loss", 0.0),
                values.get("flag/eta_u", 0.0),
                values.get("flag/u_delta", 0.0),
                values.get("flag/u_from_init", 0.0),
                values.get("flag/u_from_eye", 0.0),
                rec["lr"],
                rec["optimizer_step"],
                skipped_steps,
            )
        if rec["step"] % 100 == 0:
            log_handle.flush()

    pending.clear()
    return loss_sum


def train(args) -> FlagMRL3TextModel:
    validate_args(args)
    device, precision = resolve_device_precision(args.device, args.precision, args.no_amp)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = configure_logging(output_dir)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        logger.info("GPU: %s | device=%s | precision=%s", torch.cuda.get_device_name(device), device, precision)
    else:
        logger.info("Device: cpu | precision=%s", precision)

    model_name = resolve_local_model(args.model_name or MODEL_CONFIGS[args.model_key]["model_name"])
    logger.info(
        "Model: %s | method: flag_mrl_3 | u_init: %s | lr_u: %s | rsd: (lam=%s, temp=%s) | data: %s | output: %s",
        model_name,
        args.u_init,
        args.lr_u,
        args.lambda_rsd,
        args.rsd_temp,
        args.data_path or DATASET_NAME,
        output_dir,
    )

    loader, tokenizer = build_train_loader(
        args.data_path,
        model_name,
        args.max_length,
        args.batch_size,
        args.num_workers,
        seed=args.seed,
        max_train_samples=args.max_train_samples,
    )
    logger.info("Training pairs: %s", loader.dataset.metadata)

    encoder = load_pretrained_encoder(model_name, fp32=True).to(device)
    if args.gradient_checkpointing:
        encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(encoder.config, "use_cache"):
        encoder.config.use_cache = False

    m_dims = resolve_dims(encoder.config.hidden_size, args.matryoshka_dims)
    basis = FlagMRL3Basis(
        dim=encoder.config.hidden_size,
        m_dims=m_dims,
        tau=args.temperature,
        lr_u=args.lr_u,
        lambda_rsd=args.lambda_rsd,
        rsd_temp=args.rsd_temp,
        eps=args.basis_eps,
        u_init=args.u_init,
        retraction=args.retraction,
        seed=args.seed,
    ).to(device)
    model = FlagMRL3TextModel(encoder, basis, pooling=args.pooling)

    amp_enabled = precision != "fp32"
    amp_dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=precision == "fp16")

    pca_init_seconds = 0.0
    if args.u_init == "pca":
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        pca_t0 = perf_counter()
        calibrate_pca_basis(model, loader, device, amp_dtype, amp_enabled, args.pca_samples, logger)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        pca_init_seconds = perf_counter() - pca_t0
        logger.info("PCA calibration time: %.2fs", pca_init_seconds)

    optimizer = build_encoder_optimizer(encoder, args.lr, args.weight_decay)
    steps_per_epoch = len(loader) - int(len(loader.dataset) % args.batch_size == 1)
    total_steps = steps_per_epoch * args.epochs
    scheduler, warmup_steps = build_scheduler(
        optimizer, total_steps, args, scheduler_type=args.lr_scheduler_type, min_lr=args.min_lr
    )

    logger.info("Examples: %d | batches/epoch: %d | optimizer steps planned: %d", len(loader.dataset), steps_per_epoch, total_steps)
    logger.info(
        "Dims: %s | prefix_dims: %s | batch_size: %d | max_length: %d | u_from_eye=%.4f",
        basis.m_dims,
        basis.prefix_dims,
        args.batch_size,
        args.max_length,
        float(orthogonal_distance(basis.U).item()),
    )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    mem_tracker = TrainingMemoryTracker(device)
    train_start = perf_counter()

    configuration = {
        **vars(args),
        "method": "flag_mrl_3",
        "training_data": loader.dataset.metadata,
        "resolved_model": model_name,
        "device": str(device),
        "precision": precision,
        "hidden_size": encoder.config.hidden_size,
        "m_dims": basis.m_dims,
        "prefix_dims": basis.prefix_dims,
        "total_steps": total_steps,
        "warmup_steps": warmup_steps,
    }
    (output_dir / "train_config.json").write_text(json.dumps(configuration, indent=2) + "\n")

    global_step = 0
    optimizer_steps = 0
    skipped_steps = 0
    total_samples = 0
    train_step_seconds = 0.0
    eta_u = float(args.lr_u)

    with (output_dir / "training_metrics.jsonl").open("w", encoding="utf-8") as log_file:
        for epoch in range(args.epochs):
            model.train()
            loss_sum = 0.0
            batches = 0
            pending_metrics: List[dict] = []
            epoch_start = perf_counter()

            for batch in loader:
                q_inputs = batch_inputs(batch, 1, device)
                p_inputs = batch_inputs(batch, 2, device)
                if q_inputs["input_ids"].size(0) < 2:
                    continue

                global_step += 1
                mem_tracker.begin_step()
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                    e_q = model.encode(q_inputs)
                    e_p = model.encode(p_inputs)
                    loss_enc, enc_logs, u_leaf = basis.compute_encoder_loss(
                        e_q, e_p, require_u_grad=(eta_u > 0.0)
                    )

                scaler.scale(loss_enc).backward()
                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(encoder.parameters(), args.max_grad_norm)

                prev_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                optimizer_skipped = scaler.is_enabled() and scaler.get_scale() < prev_scale

                if not optimizer_skipped:
                    optimizer_steps += 1
                    scheduler.step()
                    H_u: Optional[torch.Tensor] = None
                    if u_leaf is not None and u_leaf.grad is not None:
                        H_u = u_leaf.grad.detach()
                        if scaler.is_enabled() and prev_scale > 0.0:
                            H_u = H_u * (1.0 / prev_scale)
                    u_logs = basis.step_basis(H_u, eta_u=eta_u)
                else:
                    skipped_steps += 1
                    u_logs = basis.step_basis(None, eta_u=0.0)
                mem_tracker.end_step()

                batches += 1
                total_samples += int(e_q.size(0))

                gnorm_t = (
                    grad_norm.detach().float().reshape(())
                    if isinstance(grad_norm, torch.Tensor)
                    else torch.tensor(float(grad_norm), device=device, dtype=torch.float32)
                )
                merged = {"loss": loss_enc.detach().float().reshape(()), "grad_norm": gnorm_t, **u_logs, **enc_logs}
                keys = sorted(merged.keys())
                pending_metrics.append(
                    {
                        "keys": keys,
                        "tensors": [merged[k].detach().float().reshape(()) for k in keys],
                        "epoch": epoch + 1,
                        "step": global_step,
                        "batch_in_epoch": batches,
                        "batch_size": int(e_q.size(0)),
                        "optimizer_step": optimizer_steps,
                        "optimizer_skipped": optimizer_skipped,
                        "lr": float(optimizer.param_groups[0]["lr"]),
                        "grad_scale": float(scaler.get_scale()),
                    }
                )
                if batches % args.log_every == 0 or global_step % 100 == 0:
                    loss_sum += flush_step_metrics(
                        pending_metrics,
                        log_file,
                        log_every=args.log_every,
                        scaler_enabled=scaler.is_enabled(),
                        skipped_steps=skipped_steps,
                        logger=logger,
                    )

            loss_sum += flush_step_metrics(
                pending_metrics,
                log_file,
                log_every=args.log_every,
                scaler_enabled=scaler.is_enabled(),
                skipped_steps=skipped_steps,
                logger=logger,
            )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            train_step_seconds += perf_counter() - epoch_start

            faulthandler.dump_traceback_later(120, repeat=True)
            try:
                model.save_pretrained(output_dir, tokenizer, logger=logger)
            finally:
                faulthandler.cancel_dump_traceback_later()
            log_file.flush()
            logger.info(
                "Epoch %d complete | mean_loss=%.6f | skipped optimizer steps=%d | saved %s",
                epoch + 1,
                loss_sum / max(batches, 1),
                skipped_steps,
                output_dir,
            )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    train_seconds = perf_counter() - train_start
    log_train_summary(
        logger,
        device,
        train_seconds,
        total_samples,
        global_step,
        output_dir=output_dir,
        step_seconds=train_step_seconds,
        memory_stats=mem_tracker.stats_mb(),
        pca_init_seconds=pca_init_seconds,
    )

    if args.run_eval:
        from FlagMRL3.eval import evaluate_model

        optimizer.zero_grad(set_to_none=True)
        logger.info("Evaluating final epoch %d", args.epochs)
        eval_start = perf_counter()
        eval_results = evaluate_model(
            model,
            tokenizer,
            basis.m_dims,
            output_dir,
            epoch=args.epochs,
            eval_tasks=args.eval_tasks,
            eval_splits=args.eval_splits,
            eval_languages=args.eval_languages,
            batch_size=args.eval_batch_size,
            max_length=args.eval_max_length,
            seed=args.seed,
            eval_data_dir=args.eval_data_dir,
            eval_precision=args.eval_precision,
        )
        log_eval_summary(logger, eval_results, perf_counter() - eval_start)
    return model


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--model_name", help="Local encoder directory or supported offline repo ID")
    source.add_argument("--model_key", choices=list(MODEL_CONFIGS))

    add_training_data_args(parser)
    parser.add_argument("--output_dir", default="checkpoints/FlagMRL3")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    add_scheduler_args(parser)
    parser.set_defaults(warmup_ratio=0.1)
    parser.add_argument("--lr_scheduler_type", choices=["cosine", "cosine_with_min_lr"], default="cosine")
    parser.add_argument("--min_lr", type=float, default=0.0)
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--pooling", choices=list(VALID_POOLINGS), default="mean")
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--matryoshka_dims", type=int, nargs="+", default=None)
    parser.add_argument("--temperature", type=float, default=0.05)

    # Flag-Manifold Riemannian SGD + RSD
    parser.add_argument("--u_init", choices=list(VALID_U_INITS), default="random")
    parser.add_argument("--pca_samples", type=int, default=4096)
    parser.add_argument("--lr_u", type=float, default=0.05)
    parser.add_argument("--lambda_rsd", type=float, default=3.0)
    parser.add_argument("--rsd_temp", type=float, default=0.1)
    parser.add_argument("--retraction", choices=list(VALID_RETRACTIONS), default="newton_schulz")
    parser.add_argument("--basis_eps", type=float, default=1e-8)

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    parser.add_argument("--precision", choices=["auto", "fp32", "fp16", "bf16"], default="auto")
    parser.add_argument("--no_amp", action="store_true")
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--log_every", type=int, default=10)
    add_eval_args(parser, training=True)
    return parser.parse_args(argv)


if __name__ == "__main__":
    train(parse_args())
