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

from utils.mteb_eval import add_eval_args, log_eval_summary, log_train_summary, validate_eval_args
from utils.model_paths import resolve_local_model
from utils.scheduling import add_scheduler_args, build_scheduler, validate_scheduler_args
from transformers import AutoModel

from MIPIC.config import MODEL_CONFIGS, model_name_map_short_name
from utils.data_preparation import (
    DATASET_NAME, add_training_data_args, batch_inputs, build_train_loader, validate_training_data_args,
)
from MIPIC.loss import (
    CKALoss, HorizontalAttentionAlignment, SubmatrixCKALoss,
    PipelineInfoNCELoss, TotalAlignmentLoss, Matry_infonce, pool_hidden,
)


def validate_args(args):
    if args.epochs < 1 or args.batch_size < 2 or args.max_length < 1:
        raise ValueError("epochs/max_length must be positive; batch_size must be at least two.")
    if not math.isfinite(args.lr) or args.lr <= 0:
        raise ValueError("lr must be positive and finite.")
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        raise ValueError("weight_decay must be nonnegative and finite.")
    if not math.isfinite(args.max_grad_norm) or args.max_grad_norm <= 0:
        raise ValueError("max_grad_norm must be positive and finite.")
    if not math.isfinite(args.temperature) or args.temperature <= 0:
        raise ValueError("temperature must be positive and finite.")
    if args.log_every < 1:
        raise ValueError("log_every must be positive.")
    if args.eval_batch_size < 1:
        raise ValueError("eval_batch_size must be positive.")
    if args.no_amp and args.precision not in {"auto", "fp32"}:
        raise ValueError("--no_amp cannot be combined with --precision fp16/bf16.")
    validate_scheduler_args(args)
    validate_training_data_args(args)
    validate_eval_args(args)
    args.output_dir = str(Path(args.output_dir).expanduser().resolve())


def resolve_device_precision(device_name=None, precision="auto", no_amp=False):
    device = torch.device(device_name or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("Supported training devices: cpu, cuda, or cuda:N.")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable. Check your GPU/PyTorch CUDA installation.")
        index = torch.cuda.current_device() if device.index is None else device.index
        if not 0 <= index < torch.cuda.device_count():
            raise ValueError(f"Invalid CUDA index {index}; visible GPUs: {torch.cuda.device_count()}.")
        torch.cuda.set_device(index)
        device = torch.device("cuda", index)
    if no_amp:
        precision = "fp32"
    if precision == "auto":
        precision = "fp16" if device.type == "cuda" else "fp32"
    if precision not in {"fp32", "fp16", "bf16"}:
        raise ValueError("precision must be auto, fp32, fp16, or bf16.")
    if device.type == "cpu" and precision != "fp32":
        raise ValueError("CPU training uses fp32. Select --precision fp32 or auto.")
    if device.type == "cuda" and precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise ValueError("This GPU does not support BF16. Use --precision fp16 or auto.")
    return device, precision


def configure_logging(output_dir):
    logger = logging.getLogger("MIPIC.train")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for handler in logger.handlers[:]:
        handler.close()
        logger.removeHandler(handler)
    for handler in (logging.StreamHandler(sys.stdout), logging.FileHandler(output_dir / "train.log", mode="w")):
        handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
        logger.addHandler(handler)
    return logger


def resolve_alignment(model_name, encoder_config, args):
    """Keep original schedules for known encoders; derive one for local models."""
    full_dim, depth = encoder_config.hidden_size, encoder_config.num_hidden_layers
    if depth < 2 or full_dim < 2:
        raise ValueError("MIPIC requires an encoder with at least two layers and two hidden dimensions.")
    key = args.model_key or model_name_map_short_name.get(model_name)
    known = MODEL_CONFIGS.get(key, {})
    if known and known["d_full"] != full_dim:
        raise ValueError(f"Encoder hidden_size={full_dim} does not match {key} schedule.")
    dims = args.matryoshka_dims
    if dims is None:
        dims = known.get("matryoshka_dims") or [d for d in (16, 32, 64, 128, 256, 512) if d < full_dim] + [full_dim]
        if len(dims) == 1:
            dims = [max(1, full_dim // 2), full_dim]
    if not dims or any(d < 1 or d > full_dim for d in dims):
        raise ValueError("matryoshka_dims must be in [1, hidden_size].")
    dims = sorted(set(dims + [full_dim]))
    if len(dims) < 2:
        raise ValueError("MIPIC needs at least one prefix dimension smaller than hidden_size.")
    layers = args.align_layers or known.get("align_layers")
    if layers is None:
        layers = sorted(set((max(1, depth // 3), max(1, 2 * depth // 3))))
    if any(layer < 1 or layer > depth for layer in layers):
        raise ValueError(f"Alignment layers must be in [1, {depth}] (hidden_states indices).")
    pipes = [args.pipeline_pairs] if args.pipeline_pairs is not None else known.get("pipeline_pairs")
    if pipes is None:
        # At most one stage per encoder layer, spanning narrow/shallow to full/deep.
        count = min(len(dims), depth)
        pipe_dims = [dims[round(i * (len(dims) - 1) / (count - 1))] for i in range(count)]
        pipe_layers = [1 + round(i * (depth - 1) / (count - 1)) for i in range(count)]
        pipes = [sum(([layer, dim] for layer, dim in zip(pipe_layers, pipe_dims)), [])]
    for pipe in pipes:
        if len(pipe) < 4 or len(pipe) % 2 or any(layer < 1 or layer > depth for layer in pipe[::2]):
            raise ValueError(f"Pipeline needs (layer, dim) stages with layer in [1, {depth}].")
    return dims, list(layers), [list(pipe) for pipe in pipes]


def compute_batch_loss(encoder, alignment, first, second, dims, pooling, temperature, precision):
    device = first["input_ids"].device
    amp_dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=precision != "fp32"):
        out1 = encoder(**first, output_hidden_states=True, return_dict=True)
        out2 = encoder(**second, output_hidden_states=True, return_dict=True)
    # Loss math stays FP32; CKA retains its notebook FP64 computation.
    losses1 = alignment(out1.hidden_states, first["attention_mask"])
    losses2 = alignment(out2.hidden_states, second["attention_mask"])
    losses = {key: (losses1[key] + losses2[key]) / 2 for key in losses1}
    q = pool_hidden(out1.last_hidden_state, first["attention_mask"], pooling)
    p = pool_hidden(out2.last_hidden_state, second["attention_mask"], pooling)
    contrastive, _ = Matry_infonce(q, p, temperature, dims)
    return (0.4 * losses["total_loss"] + 0.6 * contrastive).float(), losses, contrastive


def stable_batch_loss(encoder, alignment, first, second, dims, pooling, temperature, precision, logger):
    device = first["input_ids"].device
    if precision == "fp16":
        cpu_rng = torch.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    result = compute_batch_loss(encoder, alignment, first, second, dims, pooling, temperature, precision)
    forward_precision = precision
    if not torch.isfinite(result[0]) and precision == "fp16":
        components = {key: float(value.detach()) if torch.is_tensor(value) else float(value)
                      for key, value in result[1].items()}
        components["contrastive_loss"] = float(result[2].detach())
        forward_precision = "bf16" if device.type == "cuda" and torch.cuda.is_bf16_supported() else "fp32"
        logger.warning("Non-finite FP16 loss: %s. Retrying the same batch with %s forward.",
                       components, forward_precision)
        del result  # Free the failed autograd graph before retrying.
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state(cuda_rng, device)
        result = compute_batch_loss(encoder, alignment, first, second, dims, pooling, temperature, forward_precision)
    if not torch.isfinite(result[0]):
        components = {key: float(value.detach()) if torch.is_tensor(value) else float(value)
                      for key, value in result[1].items()}
        components["contrastive_loss"] = float(result[2].detach())
        raise FloatingPointError(f"Non-finite MIPIC loss with {forward_precision} forward: {components}")
    return (*result, forward_precision)


def train(args):
    validate_args(args)
    if args.num_workers < 0 or args.base_k < 1 or args.d_att < 1:
        raise ValueError("num_workers must be nonnegative; base_k/d_att must be positive.")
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
    logger.info("Model: %s | device: %s | precision: %s | output: %s", model_name, device, precision, output_dir)
    logger.info("Training data: %s | MTEB tasks: %s | eval after final epoch: %s",
                args.data_path or DATASET_NAME, args.eval_tasks, bool(args.run_eval))
    loader, tokenizer = build_train_loader(
        args.data_path, model_name, args.max_length, args.batch_size, args.num_workers,
        seed=args.seed, max_train_samples=args.max_train_samples)
    logger.info("Training pairs: %s", loader.dataset.metadata)
    # AMP controls forward precision; optimizer parameters/gradients stay FP32.
    # Checkpoints (notably Qwen) may otherwise load native BF16 weights, which
    # CUDA GradScaler cannot unscale on some PyTorch versions.
    encoder = AutoModel.from_pretrained(
        model_name, local_files_only=True, trust_remote_code=True,
        use_kernels=False, torch_dtype=torch.float32).to(
        device=device, dtype=torch.float32)
    if args.gradient_checkpointing:
        encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(encoder.config, "use_cache"):
        encoder.config.use_cache = False
    encoder.embedding_pooling = args.pooling
    dims, layers, pipes = resolve_alignment(model_name, encoder.config, args)
    alignment = TotalAlignmentLoss(
        d_full=encoder.config.hidden_size, matryoshka_dims=dims, align_layers=layers,
        pipeline_pairs=pipes, alpha=0.4, beta=0.4, gamma=0.2,
        base_k=args.base_k, d_att=args.d_att).to(device=device, dtype=torch.float32)
    optimizer = torch.optim.AdamW([
        {"params": encoder.parameters(), "lr": args.lr},
        {"params": alignment.parameters(), "lr": args.lr * 2},
    ], weight_decay=args.weight_decay)
    steps_per_epoch = len(loader)
    total_steps = steps_per_epoch * args.epochs
    scheduler, warmup_steps = build_scheduler(optimizer, total_steps, args)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and precision == "fp16")
    logger.info("Parameter dtype: %s | autocast: %s | GradScaler enabled: %s",
                next(encoder.parameters()).dtype, precision, scaler.is_enabled())
    configuration = {
        **vars(args), "training_data": loader.dataset.metadata,
        "model_name": model_name, "matryoshka_dims": dims,
        "align_layers": layers, "pipeline_pairs": pipes, "warmup_steps": warmup_steps,
        "scheduler": "cosine", "alignment_lr": args.lr * 2,
        "attention_kl_enabled": False, "cka_dtype": "float64", "selected_padding": "keep",
        "gradient_clipping": "separate_encoder_alignment", "singleton_batches": "keep",
        "loss_type": "mipic", "resolved_device": str(device), "resolved_precision": precision,
        "parameter_dtype": "float32", "grad_scaler_enabled": scaler.is_enabled(),
        "loss_math_dtype": "float32", "fp16_nonfinite_retry": "bf16_if_supported_else_fp32",
        "torch_version": str(torch.__version__),
    }
    (output_dir / "training_config.json").write_text(json.dumps(configuration, indent=2) + "\n")
    logger.info("Examples: %d | updates/epoch: %d | dims: %s | alignment layers: %s | pipeline: %s",
                len(loader.dataset), steps_per_epoch, dims, layers, pipes)
    optimizer_steps = 0
    total_samples = total_batches = 0
    train_step_seconds = 0.0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    train_start = perf_counter()
    with (output_dir / "training_metrics.jsonl").open("w") as metrics_log:
        for epoch in range(args.epochs):
            encoder.train()
            alignment.train()
            loss_sum, batches, skipped_steps = 0.0, 0, 0
            epoch_start = perf_counter()
            for batch in loader:
                optimizer.zero_grad(set_to_none=True)
                first, second = batch_inputs(batch, 1, device), batch_inputs(batch, 2, device)
                loss, losses, contrastive, forward_precision = stable_batch_loss(
                    encoder, alignment, first, second, dims, args.pooling, args.temperature, precision, logger)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                encoder_grad_norm = torch.nn.utils.clip_grad_norm_(encoder.parameters(), args.max_grad_norm)
                alignment_grad_norm = torch.nn.utils.clip_grad_norm_(alignment.parameters(), args.max_grad_norm)
                grad_norm = torch.hypot(encoder_grad_norm, alignment_grad_norm)
                if not scaler.is_enabled() and not torch.isfinite(grad_norm):
                    raise FloatingPointError("Non-finite gradients; try fp32 or a lower learning rate.")
                previous_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                optimizer_skipped = scaler.get_scale() < previous_scale
                if not optimizer_skipped:
                    optimizer_steps += 1
                    scheduler.step()
                else:
                    skipped_steps += 1
                values = {key: float(value.detach()) if torch.is_tensor(value) else float(value)
                          for key, value in losses.items()}
                values.update(loss=float(loss.detach()), contrastive_loss=float(contrastive.detach()),
                              epoch=epoch + 1, step=epoch * steps_per_epoch + batches + 1,
                              optimizer_step=optimizer_steps, optimizer_skipped=optimizer_skipped,
                              forward_precision=forward_precision, precision_retry=forward_precision != precision,
                              lr=optimizer.param_groups[0]["lr"], alignment_lr=optimizer.param_groups[1]["lr"],
                              batch_size=first["input_ids"].size(0), grad_scale=scaler.get_scale(),
                              grad_norm=float(grad_norm) if torch.isfinite(grad_norm) else None)
                metrics_log.write(json.dumps(values, allow_nan=False) + "\n")
                loss_sum += values["loss"]
                batches += 1
                total_batches += 1
                total_samples += first["input_ids"].size(0)
                if batches % args.log_every == 0:
                    metrics_log.flush()
                    logger.info("epoch=%d batch=%d loss=%.6f att=%.6f cka=%.6f chain=%.6f updates=%d skipped=%d",
                                epoch + 1, batches, values["loss"], values["att_loss"],
                                values["cka_loss"], values["chain_loss"], optimizer_steps, skipped_steps)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            train_step_seconds += perf_counter() - epoch_start
            metrics_log.flush()
            encoder.save_pretrained(output_dir)
            tokenizer.save_pretrained(output_dir)
            torch.save(alignment.state_dict(), output_dir / "alignment_loss.pt")
            logger.info("Epoch %d complete | mean_loss=%.6f | skipped updates=%d | saved %s",
                        epoch + 1, loss_sum / max(batches, 1), skipped_steps, output_dir)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    train_seconds = perf_counter() - train_start
    log_train_summary(logger, device, train_seconds, total_samples, total_batches,
                      output_dir=output_dir, step_seconds=train_step_seconds)
    if args.run_eval:
        from MIPIC.eval import evaluate_model
        optimizer.zero_grad(set_to_none=True)
        logger.info("Evaluating final epoch %d", args.epochs)
        eval_start = perf_counter()
        eval_results = evaluate_model(encoder, tokenizer, dims, output_dir, epoch=args.epochs,
                                      eval_tasks=args.eval_tasks, eval_splits=args.eval_splits,
                                      eval_languages=args.eval_languages, batch_size=args.eval_batch_size,
                                      max_length=args.eval_max_length, seed=args.seed, eval_data_dir=args.eval_data_dir,
                                      eval_precision=args.eval_precision)
        log_eval_summary(logger, eval_results, perf_counter() - eval_start)
    return encoder


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--model_name", help="Downloaded encoder directory or supported repo ID (offline only)")
    source.add_argument("--model_key", choices=list(MODEL_CONFIGS))
    add_training_data_args(parser)
    parser.add_argument("--output_dir", default="checkpoints/MIPIC")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    add_scheduler_args(parser)
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--matryoshka_dims", type=int, nargs="+", default=None)
    parser.add_argument("--align_layers", type=int, nargs="+", default=None)
    parser.add_argument("--pipeline_pairs", type=int, nargs="+", default=None,
                        help="Flat chain: layer1 dim1 layer2 dim2 ... (hidden_states indices)")
    parser.add_argument("--base_k", type=int, default=64)
    parser.add_argument("--d_att", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--pooling", choices=["mean"], default="mean",
                        help="Masked mean pooling for sentence embeddings")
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


