"""Train SpecMRL on the shared positive-pair data and evaluate with offline MTEB.

Optimization defaults match scripts/command.sh (2 epochs, batch 64, LR 2e-5,
temperature .05). All methods share cosine decay with 1% warmup. Original
SpecMRL projection constants and weighted training prefixes are retained. Evaluation uses the
same dimension grid, unprompted inputs, and tasks as the other local methods.
"""

import argparse
import json
import logging
import math
from pathlib import Path
import random
import sys
from time import perf_counter

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
from transformers import AutoConfig

from SpecMRL.config import (
    MODEL_CONFIGS, POWER_ITERATIONS, PROJECTION_EXPANSION, PROJECTION_INIT_STD,
)
from SpecMRL.model import SpecTextModel
from utils.data_preparation import (
    DATASET_NAME, add_training_data_args, batch_inputs, build_train_loader, validate_training_data_args,
)
from utils.model_paths import load_fp32_encoder, resolve_local_model
from utils.scheduling import add_scheduler_args, build_scheduler, validate_scheduler_args
from utils.mteb_eval import (
    TrainingMemoryTracker, add_eval_args, evaluation_dims, log_eval_summary, log_train_summary, validate_eval_args,
)


def validate_args(args):
    if args.epochs < 1 or args.batch_size < 2 or args.max_length < 1:
        raise ValueError("epochs/max_length must be positive; batch_size must be at least two.")
    for name in ("lr", "temperature"):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            raise ValueError(f"{name} must be positive and finite.")
    for name in ("weight_decay", "max_grad_norm"):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) < 0:
            raise ValueError(f"{name} must be nonnegative and finite.")
    if args.num_workers < 0 or args.log_every < 1:
        raise ValueError("num_workers must be nonnegative and log_every positive.")
    if args.no_amp and args.precision not in {"auto", "fp32"}:
        raise ValueError("--no_amp cannot be combined with --precision fp16/bf16.")
    validate_scheduler_args(args)
    validate_training_data_args(args)
    validate_eval_args(args)
    args.output_dir = str(Path(args.output_dir).expanduser().resolve())


def resolve_device_precision(device_name=None, precision="auto", no_amp=False):
    device = torch.device(device_name or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("Supported training devices: cpu, cuda:N.")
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


def configure_logging(output_dir):
    logger = logging.getLogger("SpecMRL.train")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for handler in logger.handlers[:]:
        handler.close()
        logger.removeHandler(handler)
    for handler in (logging.StreamHandler(sys.stdout), logging.FileHandler(output_dir / "train.log", mode="w")):
        handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
        logger.addHandler(handler)
    return logger


def train(args):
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
    model_name = resolve_local_model(args.model_name or MODEL_CONFIGS[args.model_key]["model_name"])
    loader, tokenizer = build_train_loader(
        args.data_path, model_name, args.max_length, args.batch_size, args.num_workers,
        seed=args.seed, max_train_samples=args.max_train_samples)
    logger.info("Model: %s | method: spec_mrl | data: %s", model_name, args.data_path or DATASET_NAME)
    logger.info("Training pairs: %s", loader.dataset.metadata)
    cfg = AutoConfig.from_pretrained(model_name, local_files_only=True, trust_remote_code=True)
    if not hasattr(cfg, "rope_theta"):
        rp = getattr(cfg, "rope_parameters", None)
        if isinstance(rp, dict) and "rope_theta" in rp:
            cfg.rope_theta = rp["rope_theta"]
        else:
            cf = Path(model_name) / "config.json"
            if cf.is_file():
                raw = json.loads(cf.read_text(encoding="utf-8"))
                if "rope_theta" in raw:
                    cfg.rope_theta = raw["rope_theta"]
    encoder = load_fp32_encoder(model_name, config=cfg)
    if args.gradient_checkpointing:
        encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(encoder.config, "use_cache"):
        encoder.config.use_cache = False
    model = SpecTextModel(encoder, args.training_dims, args.level_weights).to(device=device, dtype=torch.float32)
    dims = evaluation_dims(encoder.config.hidden_size, args.matryoshka_dims)
    # Include the projection head in AdamW, as in the original HF Trainer.
    # HF Trainer excludes biases and normalization weights from weight decay.
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if parameter.ndim < 2 or name.endswith(".bias"):
            no_decay.append(parameter)
        else:
            decay.append(parameter)
    optimizer = torch.optim.AdamW([
        {"params": decay, "weight_decay": args.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ], lr=args.lr)
    total_steps = len(loader) * args.epochs
    scheduler, warmup_steps = build_scheduler(optimizer, total_steps, args)
    amp_dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and precision == "fp16")
    configuration = {
        **vars(args), "model_name": model_name, "training_data": loader.dataset.metadata,
        "loss_type": "spec_mrl", "pooling": model.embedding_pooling, "matryoshka_dims": dims,
        "training_dims": model.training_dims, "level_weights": model.level_weights,
        "effective_training_dims": [min(dim, encoder.config.hidden_size) for dim in model.training_dims],
        "projection_expansion": PROJECTION_EXPANSION, "projection_init_std": PROJECTION_INIT_STD,
        "power_iterations": POWER_ITERATIONS, "scheduler": "cosine", "warmup_steps": warmup_steps,
        "resolved_device": str(device), "resolved_precision": precision,
        "torch_version": str(torch.__version__), "negative_source": "in_batch_single_gpu",
        "eval_protocol": "shared_unprompted_mteb", "parameter_dtype": "float32",
    }
    (output_dir / "training_config.json").write_text(json.dumps(configuration, indent=2) + "\n")
    logger.info("Train prefixes: %s | weights: %s | eval dims: %s",
                model.training_dims, model.level_weights, dims)
    logger.info("Projection shape: %s | precision: %s | warmup: %d/%d steps",
                tuple(model.projector.proj_head.shape), precision, warmup_steps, total_steps)
    optimizer_steps = skipped_steps = 0
    total_samples = total_batches = 0
    train_step_seconds = 0.0
    mem_tracker = TrainingMemoryTracker(device)
    train_start = perf_counter()
    with (output_dir / "training_metrics.jsonl").open("w") as log:
        for epoch in range(args.epochs):
            model.train()
            loss_sum = 0.0
            epoch_start = perf_counter()
            for batch_index, batch in enumerate(loader, 1):
                mem_tracker.begin_step()
                optimizer.zero_grad(set_to_none=True)
                first, second = batch_inputs(batch, 1, device), batch_inputs(batch, 2, device)
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=precision != "fp32"):
                    q, p = model.encode(first), model.encode(second)
                loss, metrics = model.compute_loss_from_reps(q, p, args.temperature)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite SpecMRL loss.")
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), args.max_grad_norm if args.max_grad_norm else float("inf"))
                if not scaler.is_enabled() and not torch.isfinite(grad_norm):
                    raise FloatingPointError("Non-finite SpecMRL gradients.")
                previous_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                skipped = scaler.get_scale() < previous_scale
                if skipped:
                    skipped_steps += 1
                else:
                    optimizer_steps += 1
                    scheduler.step()
                mem_tracker.end_step()
                values = {key: float(value) for key, value in metrics.items()}
                values.update(loss=float(loss.detach()), epoch=epoch + 1,
                              step=epoch * len(loader) + batch_index, batch_size=q.size(0),
                              optimizer_step=optimizer_steps, optimizer_skipped=skipped,
                              lr=optimizer.param_groups[0]["lr"], grad_scale=scaler.get_scale(),
                              grad_norm=float(grad_norm) if torch.isfinite(grad_norm) else None)
                log.write(json.dumps(values) + "\n")
                loss_sum += values["loss"]
                total_batches += 1
                total_samples += q.size(0)
                if batch_index % args.log_every == 0:
                    log.flush()
                    logger.info("epoch=%d batch=%d loss=%.6f lr=%.3g updates=%d skipped=%d",
                                epoch + 1, batch_index, values["loss"], values["lr"], optimizer_steps, skipped_steps)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            train_step_seconds += perf_counter() - epoch_start
            log.flush()
            model.save_pretrained(output_dir, tokenizer)
            logger.info("Epoch %d | mean_loss=%.6f | saved %s", epoch + 1, loss_sum / len(loader), output_dir)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    train_seconds = perf_counter() - train_start
    log_train_summary(logger, device, train_seconds, total_samples, total_batches,
                      output_dir=output_dir, step_seconds=train_step_seconds,
                      memory_stats=mem_tracker.stats_mb())
    if args.run_eval:
        from SpecMRL.eval import evaluate_model

        optimizer.zero_grad(set_to_none=True)
        eval_start = perf_counter()
        eval_results = evaluate_model(model, tokenizer, dims, output_dir, epoch=args.epochs,
                                      eval_tasks=args.eval_tasks, eval_splits=args.eval_splits,
                                      eval_languages=args.eval_languages, batch_size=args.eval_batch_size,
                                      max_length=args.eval_max_length, seed=args.seed, eval_data_dir=args.eval_data_dir,
                                      eval_precision=args.eval_precision)
        log_eval_summary(logger, eval_results, perf_counter() - eval_start)
    return model


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--model_name", help="Downloaded encoder directory or supported repo ID (offline only)")
    source.add_argument("--model_key", choices=list(MODEL_CONFIGS))
    add_training_data_args(parser)
    parser.add_argument("--output_dir", default="checkpoints/SpecMRL")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    add_scheduler_args(parser)
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--max_grad_norm", type=float, default=1.0, help="0 disables clipping")
    parser.add_argument("--temperature", type=float, default=0.05)
    parser.add_argument("--pooling", choices=["mean"], default="mean")
    parser.add_argument("--training_dims", type=int, nargs="+", default=None,
                        help="SpecMRL loss prefixes; default is 16 32 64 128 256 512 <hidden_size>")
    parser.add_argument("--level_weights", type=float, nargs="+", default=None,
                        help="Weights in training_dims order; default is 1.0 for every dimension")
    parser.add_argument("--matryoshka_dims", type=int, nargs="+", default=None,
                        help="Evaluation dimensions; default is the shared 16..hidden_size grid")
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
