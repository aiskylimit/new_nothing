import argparse
import gc
import json
import math
from pathlib import Path
import random
import sys
from time import perf_counter
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analysis.constants import (
    METHOD_LABELS,
    MODEL_DIR_NAMES,
    MODEL_DISPLAY_PLAIN,
    TRAINED_METHOD_ORDER,
)
from analysis.results_io import resolve_checkpoint

TRAIN_BENCH_ORDER: Tuple[str, ...] = ("mrl", "ese", "mipic", "spec_mrl", "flag_mrl")
TOTAL_QUORA_PAIRS_DEFAULT = 149_263


def _resolve_device_and_precision(device_arg: str, requested_precision: str):
    import torch

    device = torch.device(device_arg if (torch.cuda.is_available() or device_arg == "cpu") else "cpu")
    if requested_precision == "auto":
        if device.type == "cuda":
            precision = "bf16" if torch.cuda.is_bf16_supported() else "fp16"
        else:
            precision = "fp32"
    else:
        precision = requested_precision
    if device.type == "cpu" and precision != "fp32":
        print(f"[WARN] CPU device does not use {precision}; switching precision to fp32.", flush=True)
        precision = "fp32"
    if device.type == "cuda" and precision == "bf16" and not torch.cuda.is_bf16_supported():
        print("[WARN] GPU does not support bf16; falling back to fp16.", flush=True)
        precision = "fp16"
    return device, precision


def _resolve_model_dir(model_key: str) -> str:
    from utils.model_paths import resolve_local_model

    try:
        return resolve_local_model(MODEL_DIR_NAMES[model_key])
    except FileNotFoundError:
        return resolve_local_model(model_key)


def _split_decay_params(module, weight_decay: float) -> List[Dict]:
    decay, no_decay = [], []
    for name, param in module.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or name.endswith(".bias") or "LayerNorm" in name or "layer_norm" in name:
            no_decay.append(param)
        else:
            decay.append(param)
    groups = []
    if decay:
        groups.append({"params": decay, "weight_decay": weight_decay})
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})
    return groups


def _build_adamw(param_group_specs: Sequence[Tuple[object, float, float]]):
    """Build AdamW with uniform no_decay rules across all methods.

    Each entry in param_group_specs is (module, lr, weight_decay).
    """
    import torch

    groups: List[Dict] = []
    for module, lr, wd in param_group_specs:
        for grp in _split_decay_params(module, wd):
            grp["lr"] = lr
            groups.append(grp)
    return torch.optim.AdamW(groups)


def _move_batch_pair(batch: Dict, device, non_blocking: bool = False):
    first = {k: v.to(device, non_blocking=non_blocking) for k, v in batch["anchor"].items()}
    second = {k: v.to(device, non_blocking=non_blocking) for k, v in batch["positive"].items()}
    return first, second


def _pin_batch(batch: Dict) -> Dict:
    """Pin host tensors in a prefetched anchor/positive batch pair for async H2D transfers."""
    return {
        "anchor": {k: v.pin_memory() for k, v in batch["anchor"].items()},
        "positive": {k: v.pin_memory() for k, v in batch["positive"].items()},
    }


def _build_worst_case_batch(tokenizer, batch_size: int, max_length: int) -> Dict:
    """Create a deterministic fixed-length batch (seq_len=max_length, all mask=1) for peak VRAM."""
    import torch

    tok_id = tokenizer.unk_token_id
    if tok_id is None:
        tok_id = tokenizer.bos_token_id
    if tok_id is None:
        tok_id = tokenizer.eos_token_id
    if tok_id is None:
        tok_id = 1
    if tok_id == tokenizer.pad_token_id:
        tok_id = min(100, max(1, tokenizer.vocab_size - 1))

    ids = torch.full((batch_size, max_length), int(tok_id), dtype=torch.long)
    mask = torch.ones((batch_size, max_length), dtype=torch.long)
    side = {"input_ids": ids, "attention_mask": mask}
    sample_enc = tokenizer(["a"], return_tensors="pt")
    if "token_type_ids" in sample_enc:
        side["token_type_ids"] = torch.zeros((batch_size, max_length), dtype=torch.long)
    return {"anchor": side, "positive": {k: v.clone() for k, v in side.items()}}


def _resolve_mipic_schedule(model_key: str, hidden_size: int, depth: int, dims: List[int]):
    from MIPIC.config import MODEL_CONFIGS

    known = MODEL_CONFIGS.get(model_key, {})
    if known and known.get("d_full") == hidden_size:
        layers = list(known["align_layers"])
        pipes = [list(p) for p in known["pipeline_pairs"]]
        if all(1 <= l <= depth for l in layers) and all(
            1 <= l <= depth for pipe in pipes for l in pipe[::2]
        ):
            return layers, pipes

    layers = sorted(set((max(1, depth // 3), max(1, (2 * depth) // 3))))
    count = min(len(dims), max(2, depth))
    pipe_dims = [dims[round(i * (len(dims) - 1) / (count - 1))] for i in range(count)]
    pipe_layers = [1 + round(i * (depth - 1) / (count - 1)) for i in range(count)]
    pipes = [sum(([layer, dim] for layer, dim in zip(pipe_layers, pipe_dims)), [])]
    return layers, pipes


def _resolve_nested_dims(hidden_size: int) -> List[int]:
    return [d for d in (16, 32, 64, 128, 256, 512) if d < hidden_size] + [hidden_size]


def _make_step_fn(
    method_key: str,
    model_key: str,
    model_path: str,
    device,
    precision: str,
    total_epoch_steps: int,
    pca_batches: List[Dict],
    args,
):
    """Instantiate fresh model, optimizer, scheduler, and zero-sync train step closure."""
    import torch

    from utils.model_paths import load_fp32_encoder
    from utils.pooling import mean_pooling
    from utils.scheduling import build_scheduler

    amp_enabled = precision != "fp32"
    amp_dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and precision == "fp16"))

    encoder = load_fp32_encoder(model_path).to(device=device, dtype=torch.float32)
    if hasattr(encoder.config, "use_cache"):
        encoder.config.use_cache = False
    hidden = encoder.config.hidden_size
    depth = getattr(encoder.config, "num_hidden_layers", 2)
    dims = _resolve_nested_dims(hidden)

    sched_args = argparse.Namespace(warmup_ratio=args.warmup_ratio, warmup_steps=None)
    pca_init_seconds = 0.0
    extra_objs: List[object] = []

    if method_key == "mrl":
        from MRL.loss import Matry_infonce

        model = encoder
        optimizer = _build_adamw([(encoder, args.lr, args.weight_decay)])
        scheduler, _ = build_scheduler(optimizer, total_epoch_steps, sched_args)

        def step_fn(batch):
            optimizer.zero_grad(set_to_none=True)
            first, second = _move_batch_pair(batch, device, non_blocking=(device.type == "cuda"))
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                q = mean_pooling(encoder(**first, return_dict=True).last_hidden_state, first["attention_mask"])
                p = mean_pooling(encoder(**second, return_dict=True).last_hidden_state, second["attention_mask"])
                loss, _ = Matry_infonce(q, p, args.temperature, dims)
                loss = loss.float()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(encoder.parameters(), args.max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

    elif method_key == "ese":
        from ESE.loss import ese_loss

        model = encoder
        optimizer = _build_adamw([(encoder, args.lr, args.weight_decay)])
        scheduler, _ = build_scheduler(optimizer, total_epoch_steps, sched_args)

        def step_fn(batch):
            optimizer.zero_grad(set_to_none=True)
            first, second = _move_batch_pair(batch, device, non_blocking=(device.type == "cuda"))
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                out1 = encoder(**first, output_hidden_states=True, return_dict=True)
                out2 = encoder(**second, output_hidden_states=True, return_dict=True)
            loss, _ = ese_loss(
                out1.hidden_states,
                out2.hidden_states,
                first["attention_mask"],
                second["attention_mask"],
                matryoshka_dims=dims,
                temperature=args.temperature,
                n_layers_per_step=1,
                use_intermediate_layers=True,
                pooling="mean",
            )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(encoder.parameters(), args.max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

    elif method_key == "mipic":
        from MIPIC.loss import Matry_infonce as mipic_mrl_infonce
        from MIPIC.loss import TotalAlignmentLoss

        layers, pipes = _resolve_mipic_schedule(model_key, hidden, depth, dims)
        alignment = TotalAlignmentLoss(
            d_full=hidden,
            matryoshka_dims=list(reversed(dims)),
            align_layers=layers,
            pipeline_pairs=pipes,
            alpha=0.4,
            beta=0.4,
            gamma=0.2,
            base_k=64,
            d_att=64,
        ).to(device=device, dtype=torch.float32)
        extra_objs.append(alignment)
        model = encoder
        optimizer = _build_adamw([
            (encoder, args.lr, args.weight_decay),
            (alignment, args.lr * 2.0, args.weight_decay),
        ])
        scheduler, _ = build_scheduler(optimizer, total_epoch_steps, sched_args)

        def step_fn(batch):
            optimizer.zero_grad(set_to_none=True)
            first, second = _move_batch_pair(batch, device, non_blocking=(device.type == "cuda"))
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                out1 = encoder(**first, output_hidden_states=True, return_dict=True)
                out2 = encoder(**second, output_hidden_states=True, return_dict=True)
            losses1 = alignment(out1.hidden_states, first["attention_mask"])
            losses2 = alignment(out2.hidden_states, second["attention_mask"])
            align_total = 0.5 * (losses1["total_loss"] + losses2["total_loss"])
            q = mean_pooling(out1.last_hidden_state, first["attention_mask"])
            p = mean_pooling(out2.last_hidden_state, second["attention_mask"])
            contrastive, _ = mipic_mrl_infonce(q, p, args.temperature, dims)
            loss = (0.4 * align_total + 0.6 * contrastive).float()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(encoder.parameters(), args.max_grad_norm)
            torch.nn.utils.clip_grad_norm_(alignment.parameters(), args.max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

    elif method_key == "spec_mrl":
        from SpecMRL.model import SpecTextModel

        model = SpecTextModel(encoder).to(device=device, dtype=torch.float32)
        optimizer = _build_adamw([(model, args.lr, args.weight_decay)])
        scheduler, _ = build_scheduler(optimizer, total_epoch_steps, sched_args)

        def step_fn(batch):
            optimizer.zero_grad(set_to_none=True)
            first, second = _move_batch_pair(batch, device, non_blocking=(device.type == "cuda"))
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                q, p = model.encode(first), model.encode(second)
            loss, _ = model.compute_loss_from_reps(q, p, args.temperature)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

    elif method_key == "flag_mrl":
        from FlagMRL3.flagmrl_3 import FlagMRL3Basis
        from FlagMRL3.model import FlagMRL3TextModel

        basis = FlagMRL3Basis(
            dim=hidden,
            m_dims=dims,
            tau=args.temperature,
            lr_u=args.lr_u,
            lambda_rsd=args.lambda_rsd,
            rsd_temp=args.rsd_temp,
            eps=1e-8,
            u_init="pca",
            retraction="newton_schulz",
            seed=args.seed,
        ).to(device)
        model = FlagMRL3TextModel(encoder, basis, pooling="mean")

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        pca_t0 = perf_counter()
        model.eval()
        chunks = []
        collected = 0
        with torch.no_grad():
            for batch in pca_batches:
                first, second = _move_batch_pair(batch, device, non_blocking=(device.type == "cuda"))
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                    e_q = model.encode(first)
                    e_p = model.encode(second)
                chunks.append(e_q.float().cpu())
                chunks.append(e_p.float().cpu())
                collected += int(e_q.size(0))
                if collected >= args.pca_samples:
                    break
        if chunks:
            model.basis.init_from_embeddings(torch.cat(chunks, dim=0))
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        pca_init_seconds = perf_counter() - pca_t0
        del chunks

        optimizer = _build_adamw([(encoder, args.lr, args.weight_decay)])
        scheduler, _ = build_scheduler(optimizer, total_epoch_steps, sched_args)
        eta_u = float(args.lr_u)

        def step_fn(batch):
            optimizer.zero_grad(set_to_none=True)
            first, second = _move_batch_pair(batch, device, non_blocking=(device.type == "cuda"))
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                e_q = model.encode(first)
                e_p = model.encode(second)
                loss_enc, _, u_leaf = basis.compute_encoder_loss(e_q, e_p, require_u_grad=(eta_u > 0.0))
            scaler.scale(loss_enc).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(encoder.parameters(), args.max_grad_norm)
            prev_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            H_u = None
            if u_leaf is not None and u_leaf.grad is not None:
                H_u = u_leaf.grad.detach()
                if scaler.is_enabled() and prev_scale > 0.0:
                    H_u = H_u * (1.0 / prev_scale)
            basis.step_basis(H_u, eta_u=eta_u)

    else:
        raise ValueError(f"Unsupported method_key: {method_key}")

    model.train()
    for obj in extra_objs:
        obj.train()
    cleanup_objs = [model, encoder, optimizer, scheduler, scaler] + extra_objs
    return step_fn, pca_init_seconds, cleanup_objs


def _has_checkpoint_files(path: Path) -> bool:
    if not path.is_dir():
        return False
    return any(
        (path / marker).exists()
        for marker in ("config.json", "encoder", "flagmrl3_config.json", "spec_config.json")
    )


def _load_full_train_summaries(train_root: Path, methods: Optional[Sequence[str]] = None) -> Dict[str, Dict]:
    """Load exact full-epoch training_summary.json metrics from <train_root>/<method_key>/."""
    target_methods = list(methods) if methods is not None else list(TRAINED_METHOD_ORDER)
    out: Dict[str, Dict] = {}
    for method_key in target_methods:
        ckpt_dir = train_root / method_key
        summary_path = ckpt_dir / "training_summary.json"
        if not summary_path.is_file():
            print(f"[WARN] Missing training_summary.json for {method_key}: {summary_path}", flush=True)
            continue
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        precision = None
        grad_ckpt = None
        for cfg_name in ("training_config.json", "train_config.json"):
            cfg_path = ckpt_dir / cfg_name
            if cfg_path.is_file():
                try:
                    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                    precision = cfg.get("resolved_precision") or cfg.get("precision") or precision
                    if "gradient_checkpointing" in cfg:
                        grad_ckpt = bool(cfg["gradient_checkpointing"])
                except Exception:
                    pass

        def _mb_to_gb(val) -> Optional[float]:
            return (float(val) / 1024.0) if val is not None else None

        total_s = summary.get("total_train_seconds")
        step_s = summary.get("train_step_seconds")
        pca_s = float(summary.get("pca_init_seconds") or 0.0)
        total_with_pca = summary.get("total_train_with_pca_seconds")
        if total_with_pca is None and total_s is not None:
            total_with_pca = float(total_s) + pca_s

        total_iters = int(summary.get("total_iterations") or 0)
        step_ms_mean = (
            (float(step_s) * 1000.0 / float(total_iters))
            if (step_s is not None and total_iters > 0)
            else None
        )
        out[method_key] = {
            "gpu_name": summary.get("gpu_name"),
            "precision": precision or "unknown",
            "gradient_checkpointing": grad_ckpt,
            "train_step_ms_mean": step_ms_mean,
            "train_step_ms_median": None,
            "train_step_ms_std": None,
            "pca_init_seconds": pca_s,
            "est_epoch_step_seconds": float(step_s) if step_s is not None else None,
            "est_epoch_total_seconds": float(total_with_pca) if total_with_pca is not None else None,
            "total_train_seconds": float(total_s) if total_s is not None else None,
            "total_epoch_steps": total_iters if total_iters > 0 else None,
            "throughput_sps": (
                float(summary["samples_per_sec"]) if summary.get("samples_per_sec") is not None else None
            ),
            "iterations_per_sec": (
                float(summary["iterations_per_sec"]) if summary.get("iterations_per_sec") is not None else None
            ),
            "vram_alloc_gb": _mb_to_gb(summary.get("peak_vram_allocated_mb")),
            "vram_reserved_gb": _mb_to_gb(summary.get("peak_vram_reserved_mb")),
            "avg_step_peak_vram_gb": _mb_to_gb(summary.get("avg_step_peak_vram_allocated_mb")),
            "avg_step_peak_vram_reserved_gb": _mb_to_gb(summary.get("avg_step_peak_vram_reserved_mb")),
            "avg_end_vram_gb": _mb_to_gb(summary.get("avg_end_vram_allocated_mb")),
            "avg_end_vram_reserved_gb": _mb_to_gb(summary.get("avg_end_vram_reserved_mb")),
            "vram_maxlen256_gb": None,
            "train_source": str(summary_path),
        }
    return out


def _benchmark_training_for_model(model_key: str, device, precision: str, args) -> Dict[str, Dict]:
    import torch

    from utils.data_preparation import build_train_loader
    from utils.mteb_eval import TrainingMemoryTracker

    model_path = _resolve_model_dir(model_key)
    loader, tokenizer = build_train_loader(
        args.data_path,
        model_path,
        max_length=args.max_length,
        batch_size=args.train_batch_size,
        num_workers=0,
        seed=args.seed,
        max_train_samples=args.max_train_samples,
    )
    total_epoch_steps = len(loader)
    max_timed = max(args.train_timed_steps, args.mipic_timed_steps)
    n_train_batches = args.train_warmup_steps + max_timed
    n_pca_batches = int(math.ceil(float(args.pca_samples) / float(args.train_batch_size)))
    need_batches = max(n_train_batches, n_pca_batches)

    prefetched: List[Dict] = []
    for batch in loader:
        prefetched.append(batch)
        if len(prefetched) >= need_batches:
            break
    if not prefetched:
        raise RuntimeError(f"No training batches loaded from {args.data_path}")
    while len(prefetched) < need_batches:
        prefetched.extend(prefetched[: max(1, need_batches - len(prefetched))])

    train_batches = prefetched[:n_train_batches]
    pca_batches = prefetched[:n_pca_batches]
    worst_batch = _build_worst_case_batch(tokenizer, args.train_batch_size, args.max_length)
    if device.type == "cuda":
        train_batches = [_pin_batch(b) for b in train_batches]
        pca_batches = [_pin_batch(b) for b in pca_batches]
        worst_batch = _pin_batch(worst_batch)
    del loader

    requested = getattr(args, "methods", None) or list(TRAIN_BENCH_ORDER)
    selected_methods: List[str] = []
    for m in requested:
        if m in TRAIN_BENCH_ORDER and m not in selected_methods:
            selected_methods.append(m)
    if not selected_methods:
        raise ValueError(f"No valid training benchmark methods in {requested!r}")

    rounds = max(1, int(getattr(args, "train_rounds", 1)))
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"

    print(
        f"[TRAIN BENCH] model={model_key} | methods={selected_methods} | gpu={gpu_name} | "
        f"precision={precision} | bs={args.train_batch_size} | max_len={args.max_length} | "
        f"warmup={args.train_warmup_steps} | timed={args.train_timed_steps} "
        f"(mipic={args.mipic_timed_steps}) | rounds={rounds} | epoch_steps={total_epoch_steps}",
        flush=True,
    )

    # Global cold-start elimination before timing the first method.
    if device.type == "cuda":
        warm_step, _, warm_objs = _make_step_fn(
            selected_methods[0], model_key, model_path, device, precision, total_epoch_steps, pca_batches, args
        )
        for i in range(min(5, len(train_batches))):
            warm_step(train_batches[i])
        torch.cuda.synchronize(device)
        del warm_step, warm_objs
        gc.collect()
        torch.cuda.empty_cache()

    per_method_rounds: Dict[str, List[Dict]] = {m: [] for m in selected_methods}
    for r_idx in range(rounds):
        order = selected_methods if (r_idx % 2 == 0) else list(reversed(selected_methods))
        print(f"  [ROUND {r_idx + 1}/{rounds}] order={order}", flush=True)
        for method_key in order:
            print(f"    [TRAIN r{r_idx + 1}] {model_key}/{method_key} ...", flush=True)
            torch.manual_seed(args.seed)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(args.seed)
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)

            step_fn, pca_init_seconds, cleanup_objs = _make_step_fn(
                method_key, model_key, model_path, device, precision, total_epoch_steps, pca_batches, args
            )

            # Warmup steps (also allocates AdamW m, v optimizer state buffers).
            for i in range(args.train_warmup_steps):
                step_fn(train_batches[i])
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)

            timed_n = args.mipic_timed_steps if method_key == "mipic" else args.train_timed_steps
            step_ms_list: List[float] = []
            mem_tracker = TrainingMemoryTracker(device)

            if device.type == "cuda":
                events: List[Tuple[torch.cuda.Event, torch.cuda.Event]] = []
                for i in range(timed_n):
                    mem_tracker.begin_step()
                    e_start = torch.cuda.Event(enable_timing=True)
                    e_end = torch.cuda.Event(enable_timing=True)
                    e_start.record()
                    step_fn(train_batches[args.train_warmup_steps + i])
                    e_end.record()
                    mem_tracker.end_step()
                    events.append((e_start, e_end))
                torch.cuda.synchronize(device)
                step_ms_list = [float(es.elapsed_time(ee)) for es, ee in events]
                mstats = mem_tracker.stats_mb() or {}

                def _mb_to_gb(val) -> Optional[float]:
                    return (float(val) / 1024.0) if val is not None else None

                vram_alloc_gb = _mb_to_gb(mstats.get("peak_vram_allocated_mb"))
                vram_reserved_gb = _mb_to_gb(mstats.get("peak_vram_reserved_mb"))
                avg_step_peak_vram_gb = _mb_to_gb(mstats.get("avg_step_peak_vram_allocated_mb"))
                avg_step_peak_vram_reserved_gb = _mb_to_gb(mstats.get("avg_step_peak_vram_reserved_mb"))
                avg_end_vram_gb = _mb_to_gb(mstats.get("avg_end_vram_allocated_mb"))
                avg_end_vram_reserved_gb = _mb_to_gb(mstats.get("avg_end_vram_reserved_mb"))

                # Worst-case seq_len=max_length VRAM measurement.
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
                for _ in range(2):
                    step_fn(worst_batch)
                torch.cuda.synchronize(device)
                vram_maxlen_gb = float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 3)
            else:
                for i in range(timed_n):
                    t0 = perf_counter()
                    step_fn(train_batches[args.train_warmup_steps + i])
                    step_ms_list.append((perf_counter() - t0) * 1000.0)
                vram_alloc_gb = None
                vram_reserved_gb = None
                avg_step_peak_vram_gb = None
                avg_step_peak_vram_reserved_gb = None
                avg_end_vram_gb = None
                avg_end_vram_reserved_gb = None
                vram_maxlen_gb = None

            r_mean = float(np.mean(np.asarray(step_ms_list, dtype=np.float64)))
            per_method_rounds[method_key].append({
                "step_ms_list": step_ms_list,
                "step_ms_mean": r_mean,
                "pca_init_seconds": float(pca_init_seconds),
                "timed_n": timed_n,
                "vram_alloc_gb": vram_alloc_gb,
                "vram_reserved_gb": vram_reserved_gb,
                "avg_step_peak_vram_gb": avg_step_peak_vram_gb,
                "avg_step_peak_vram_reserved_gb": avg_step_peak_vram_reserved_gb,
                "avg_end_vram_gb": avg_end_vram_gb,
                "avg_end_vram_reserved_gb": avg_end_vram_reserved_gb,
                "vram_maxlen256_gb": vram_maxlen_gb,
            })
            if vram_alloc_gb is not None:
                print(
                    f"      r{r_idx + 1}: step={r_mean:.2f} ms | pca={pca_init_seconds:.2f}s | "
                    f"peak={vram_alloc_gb:.2f}GB | avg_peak={avg_step_peak_vram_gb:.2f}GB | "
                    f"avg_end={avg_end_vram_gb:.2f}GB | maxlen{args.max_length}={vram_maxlen_gb:.2f}GB",
                    flush=True,
                )
            else:
                print(f"      r{r_idx + 1}: step={r_mean:.2f} ms | pca={pca_init_seconds:.2f}s", flush=True)

            del step_fn, cleanup_objs
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def _agg_opt(vals: List[Optional[float]], fn) -> Optional[float]:
        present = [float(v) for v in vals if v is not None]
        return float(fn(present)) if present else None

    results: Dict[str, Dict] = {}
    for method_key in selected_methods:
        recs = per_method_rounds[method_key]
        all_ms = [v for rec in recs for v in rec["step_ms_list"]]
        arr = np.asarray(all_ms, dtype=np.float64)
        step_ms_mean = float(np.mean(arr))
        step_ms_median = float(np.median(arr))
        step_ms_std = float(np.std(arr))
        round_means = [rec["step_ms_mean"] for rec in recs]
        round_spread_pct = (
            (max(round_means) - min(round_means)) / max(float(np.mean(round_means)), 1e-9) * 100.0
            if len(round_means) > 1
            else 0.0
        )

        pca_init_seconds = float(np.mean([rec["pca_init_seconds"] for rec in recs]))
        est_epoch_step_s = (step_ms_mean / 1000.0) * float(total_epoch_steps)
        est_epoch_total_s = est_epoch_step_s + pca_init_seconds
        throughput_sps = float(args.train_batch_size) / max(step_ms_mean / 1000.0, 1e-9)
        timed_n = int(recs[0]["timed_n"])

        vram_alloc_gb = _agg_opt([rec["vram_alloc_gb"] for rec in recs], max)
        vram_reserved_gb = _agg_opt([rec["vram_reserved_gb"] for rec in recs], max)
        avg_step_peak_vram_gb = _agg_opt([rec["avg_step_peak_vram_gb"] for rec in recs], np.mean)
        avg_step_peak_vram_reserved_gb = _agg_opt([rec["avg_step_peak_vram_reserved_gb"] for rec in recs], np.mean)
        avg_end_vram_gb = _agg_opt([rec["avg_end_vram_gb"] for rec in recs], np.mean)
        avg_end_vram_reserved_gb = _agg_opt([rec["avg_end_vram_reserved_gb"] for rec in recs], np.mean)
        vram_maxlen_gb = _agg_opt([rec["vram_maxlen256_gb"] for rec in recs], max)

        results[method_key] = {
            "gpu_name": gpu_name,
            "precision": precision,
            "train_step_ms_mean": step_ms_mean,
            "train_step_ms_median": step_ms_median,
            "train_step_ms_std": step_ms_std,
            "pca_init_seconds": pca_init_seconds,
            "est_epoch_step_seconds": est_epoch_step_s,
            "est_epoch_total_seconds": est_epoch_total_s,
            "total_train_seconds": est_epoch_step_s,
            "total_epoch_steps": int(total_epoch_steps),
            "throughput_sps": throughput_sps,
            "iterations_per_sec": 1000.0 / max(step_ms_mean, 1e-9),
            "vram_alloc_gb": vram_alloc_gb,
            "vram_reserved_gb": vram_reserved_gb,
            "avg_step_peak_vram_gb": avg_step_peak_vram_gb,
            "avg_step_peak_vram_reserved_gb": avg_step_peak_vram_reserved_gb,
            "avg_end_vram_gb": avg_end_vram_gb,
            "avg_end_vram_reserved_gb": avg_end_vram_reserved_gb,
            "vram_maxlen256_gb": vram_maxlen_gb,
            "train_source": f"controlled_interleaved_{rounds}x{timed_n}",
        }

        rm_str = ", ".join(f"{x:.2f}" for x in round_means)
        if vram_alloc_gb is not None:
            print(
                f"  [SUMMARY] {model_key}/{method_key}: step={step_ms_mean:.2f}±{step_ms_std:.2f} ms "
                f"(median={step_ms_median:.2f}, rounds=[{rm_str}], spread={round_spread_pct:.2f}%) | "
                f"pca={pca_init_seconds:.2f}s | est_ep={est_epoch_total_s / 60.0:.2f}m | "
                f"peak={vram_alloc_gb:.2f}GB | maxlen{args.max_length}={vram_maxlen_gb:.2f}GB | "
                f"avg_peak={avg_step_peak_vram_gb:.2f}GB | avg_end={avg_end_vram_gb:.2f}GB",
                flush=True,
            )
        else:
            print(
                f"  [SUMMARY] {model_key}/{method_key}: step={step_ms_mean:.2f}±{step_ms_std:.2f} ms "
                f"(median={step_ms_median:.2f}, rounds=[{rm_str}], spread={round_spread_pct:.2f}%) | "
                f"pca={pca_init_seconds:.2f}s | est_ep={est_epoch_total_s / 60.0:.2f}m",
                flush=True,
            )
        if round_spread_pct > 2.0:
            print(
                f"  [WARN] Round spread {round_spread_pct:.2f}% > 2.0% for {method_key} — "
                "possible GPU contention or clock throttling!",
                flush=True,
            )

    return results


def _extract_texts_from_corpus(corpus) -> List[str]:
    """Extract stripped strings from a HF Dataset or dict retrieval corpus."""
    texts: List[str] = []
    if hasattr(corpus, "column_names"):
        cols = set(corpus.column_names)
        raw_texts = corpus["text"] if "text" in cols else []
        raw_titles = corpus["title"] if "title" in cols else None
        if raw_titles is not None:
            for title, text in zip(raw_titles, raw_texts):
                t = str(text).strip() if text is not None else ""
                h = str(title).strip() if title is not None else ""
                combined = f"{h} {t}".strip() if h else t
                if combined:
                    texts.append(combined)
        else:
            for text in raw_texts:
                t = str(text).strip() if text is not None else ""
                if t:
                    texts.append(t)
    elif isinstance(corpus, dict):
        for val in corpus.values():
            if isinstance(val, str):
                t = val.strip()
                if t:
                    texts.append(t)
            elif isinstance(val, dict):
                t = str(val.get("text", "") or "").strip()
                h = str(val.get("title", "") or "").strip()
                combined = f"{h} {t}".strip() if h else t
                if combined:
                    texts.append(combined)
    return texts


def _extract_quora_corpus(dataset):
    if isinstance(dataset, dict):
        if "test" in dataset and isinstance(dataset["test"], dict) and "corpus" in dataset["test"]:
            return dataset["test"]["corpus"]
        for val in dataset.values():
            if isinstance(val, dict) and "test" in val and isinstance(val["test"], dict):
                if "corpus" in val["test"]:
                    return val["test"]["corpus"]
    raise ValueError("Could not locate 'corpus' in QuoraRetrieval test split.")


def _load_quora_retrieval_texts(eval_data_dir: str, num_texts: int, seed: int) -> List[str]:
    """Load deduplicated texts from QuoraRetrieval test corpus and sample num_texts deterministically."""
    from utils.mteb_data import load_task, offline_mode

    with offline_mode():
        task = load_task(eval_data_dir, "QuoraRetrieval", splits=["test"], languages=["eng"], seed=seed)
        try:
            corpus = _extract_quora_corpus(task.dataset)
            raw_texts = _extract_texts_from_corpus(corpus)
        finally:
            task.unload_data()

    seen = set()
    unique_texts: List[str] = []
    for t in raw_texts:
        if t not in seen:
            seen.add(t)
            unique_texts.append(t)

    if len(unique_texts) > num_texts:
        rng = np.random.default_rng(seed)
        idx = sorted(rng.choice(len(unique_texts), size=num_texts, replace=False).tolist())
        unique_texts = [unique_texts[i] for i in idx]
    print(f"[DATA] Loaded {len(unique_texts)} unique QuoraRetrieval corpus texts for inference.", flush=True)
    return unique_texts


def _load_inference_model_and_heads(
    ckpt: Path,
    method_key: str,
    device,
    inf_dim: int,
):
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel

    if method_key == "flag_mrl" and (ckpt / "flagmrl3_config.json").is_file():
        from FlagMRL3.model import FlagMRL3TextModel

        model = FlagMRL3TextModel.from_pretrained(ckpt).to(device=device, dtype=torch.float32).eval()
        if hasattr(model.config, "use_cache"):
            model.config.use_cache = False
        U_full = model.basis.U.detach().to(device=device, dtype=torch.float32).contiguous()
        U_m = U_full[:, :inf_dim].contiguous()

        def fixed_fn(h):
            return F.normalize(h.float() @ U_m, p=2, dim=-1)

        def flex_fn(h):
            return F.normalize((h.float() @ U_full)[:, :inf_dim], p=2, dim=-1)

        return model, fixed_fn, flex_fn, [U_full, U_m]

    if method_key == "spec_mrl" and (ckpt / "spec_config.json").is_file():
        from SpecMRL.model import SpecTextModel

        model = SpecTextModel.from_pretrained(ckpt).to(device=device, dtype=torch.float32).eval()
        if hasattr(model.config, "use_cache"):
            model.config.use_cache = False
        basis_full = model.projector.evaluation_basis().detach().to(device=device, dtype=torch.float32).T.contiguous()
        basis_m = basis_full[:, :inf_dim].contiguous()

        def fixed_fn(h):
            return F.normalize(h.float() @ basis_m, p=2, dim=-1)

        def flex_fn(h):
            return F.normalize((h.float() @ basis_full)[:, :inf_dim], p=2, dim=-1)

        return model, fixed_fn, flex_fn, [basis_full, basis_m]

    model = AutoModel.from_pretrained(
        str(ckpt),
        local_files_only=True,
        trust_remote_code=True,
        use_kernels=False,
    ).to(device=device, dtype=torch.float32).eval()
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False

    def fixed_fn(h):
        return F.normalize(h.float()[:, :inf_dim], p=2, dim=-1)

    return model, fixed_fn, None, []


def _benchmark_inference_interleaved(
    model_key: str,
    device,
    precision: str,
    args,
    ckpt_root: Optional[Path] = None,
) -> Dict[str, Dict]:
    import torch
    from transformers import AutoTokenizer

    from utils.pooling import mean_pooling

    amp_enabled = precision != "fp32"
    amp_dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    inf_dim = int(args.inf_dim)

    target_methods = list(getattr(args, "methods", None) or TRAINED_METHOD_ORDER)
    ckpts: Dict[str, Path] = {}
    for method_key in TRAINED_METHOD_ORDER:
        if method_key not in target_methods:
            continue
        if ckpt_root is not None:
            cand = ckpt_root / method_key
            ckpt = cand if _has_checkpoint_files(cand) else None
        else:
            ckpt = resolve_checkpoint(REPO_ROOT, model_key, method_key, require_complete=True)
        if ckpt is None:
            label = str(ckpt_root / method_key) if ckpt_root is not None else "canonical"
            print(f"[WARN] Inference skip {model_key}/{method_key}: checkpoint not found ({label})!", flush=True)
            continue
        ckpts[method_key] = ckpt
    if not ckpts:
        return {}

    texts = _load_quora_retrieval_texts(args.eval_data_dir, args.inf_num_texts, args.seed)
    # Sort by length to match MatryoshkaEncoder._encode_unseen.
    texts.sort(key=len)

    first_ckpt = next(iter(ckpts.values()))
    tokenizer = AutoTokenizer.from_pretrained(str(first_ckpt), local_files_only=True, trust_remote_code=True)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token

    batches: List[Dict[str, torch.Tensor]] = []
    for start in range(0, len(texts), args.inf_batch_size):
        feats = tokenizer(
            texts[start : start + args.inf_batch_size],
            padding=True,
            truncation=True,
            max_length=args.max_length,
            return_tensors="pt",
        )
        if device.type == "cuda":
            feats = {k: v.pin_memory() for k, v in feats.items()}
        batches.append(feats)

    num_texts = len(texts)
    can_keep_all = (not args.low_vram) and (
        device.type != "cuda"
        or (torch.cuda.get_device_properties(device).total_memory >= 32 * (1024 ** 3))
    )
    print(
        f"[INF BENCH] model={model_key} | precision={precision} | n_texts={num_texts} | "
        f"batches={len(batches)} | bs={args.inf_batch_size} | dim={inf_dim} | "
        f"rounds={args.inf_rounds} | keep_all_in_vram={can_keep_all}",
        flush=True,
    )

    loaded: Dict[str, Tuple[object, Callable, Optional[Callable], List]] = {}
    if can_keep_all:
        print("[INF] Sanity check — loaded checkpoints:", flush=True)
        for method_key, ckpt in ckpts.items():
            entry = _load_inference_model_and_heads(ckpt, method_key, device, inf_dim)
            model = entry[0]
            param_dtype = next(model.parameters()).dtype
            use_cache = getattr(model.config, "use_cache", None)
            print(f"  {method_key:10s} | dtype={param_dtype} | use_cache={use_cache} | {ckpt}", flush=True)
            loaded[method_key] = entry

    def _run_pass(model, proj_fn, batch_slice) -> float:
        non_blocking = device.type == "cuda"
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            e_start = torch.cuda.Event(enable_timing=True)
            e_end = torch.cuda.Event(enable_timing=True)
            e_start.record()
            with torch.inference_mode():
                for cpu_feats in batch_slice:
                    feats = {k: v.to(device, non_blocking=non_blocking) for k, v in cpu_feats.items()}
                    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                        out = model(**feats, return_dict=True)
                        pooled = mean_pooling(out.last_hidden_state, feats.get("attention_mask"))
                    _ = proj_fn(pooled)
            e_end.record()
            torch.cuda.synchronize(device)
            return float(e_start.elapsed_time(e_end))
        t0 = perf_counter()
        with torch.inference_mode():
            for cpu_feats in batch_slice:
                out = model(**cpu_feats, return_dict=True)
                pooled = mean_pooling(out.last_hidden_state, cpu_feats.get("attention_mask"))
                _ = proj_fn(pooled)
        return (perf_counter() - t0) * 1000.0

    # Warmup every model before timing.
    warmup_batches = batches[: min(32, len(batches))]
    if can_keep_all:
        for method_key, (model, fixed_fn, flex_fn, _) in loaded.items():
            for _ in range(args.inf_warmup_runs):
                _run_pass(model, fixed_fn, warmup_batches)
                if flex_fn is not None:
                    _run_pass(model, flex_fn, warmup_batches[: min(8, len(warmup_batches))])

    rng = random.Random(args.seed)
    method_keys = list(ckpts.keys())
    fixed_times_ms_per_1k: Dict[str, List[float]] = {k: [] for k in method_keys}
    flex_times_ms_per_1k: Dict[str, List[float]] = {k: [] for k in method_keys}
    scale_1k = 1000.0 / float(num_texts)

    for r_idx in range(args.inf_rounds):
        order = list(method_keys)
        rng.shuffle(order)
        for mk in order:
            if can_keep_all:
                model, fixed_fn, flex_fn, _ = loaded[mk]
                ms_fixed = _run_pass(model, fixed_fn, batches)
                fixed_times_ms_per_1k[mk].append(ms_fixed * scale_1k)
                if flex_fn is not None:
                    ms_flex = _run_pass(model, flex_fn, batches)
                    flex_times_ms_per_1k[mk].append(ms_flex * scale_1k)
            else:
                model, fixed_fn, flex_fn, extras = _load_inference_model_and_heads(
                    ckpts[mk], mk, device, inf_dim
                )
                for _ in range(args.inf_warmup_runs):
                    _run_pass(model, fixed_fn, warmup_batches)
                ms_fixed = _run_pass(model, fixed_fn, batches)
                fixed_times_ms_per_1k[mk].append(ms_fixed * scale_1k)
                if flex_fn is not None:
                    ms_flex = _run_pass(model, flex_fn, batches)
                    flex_times_ms_per_1k[mk].append(ms_flex * scale_1k)
                del model, fixed_fn, flex_fn, extras
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        print(f"  [INF] completed round {r_idx + 1}/{args.inf_rounds}", flush=True)

    # Head-only micro-benchmark on cached pooled GPU tensors (20k vectors).
    head_ms_per_1k: Dict[str, float] = {}
    head_flex_ms_per_1k: Dict[str, float] = {}
    ref_mk = "mrl" if "mrl" in ckpts else method_keys[0]
    if can_keep_all:
        ref_model = loaded[ref_mk][0]
        pooled_chunks = []
        with torch.inference_mode():
            for cpu_feats in batches:
                feats = {k: v.to(device, non_blocking=(device.type == "cuda")) for k, v in cpu_feats.items()}
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                    out = ref_model(**feats, return_dict=True)
                    pooled = mean_pooling(out.last_hidden_state, feats.get("attention_mask"))
                pooled_chunks.append(pooled.float().contiguous())
        head_targets = [(mk, loaded[mk][1], loaded[mk][2]) for mk in method_keys]
    else:
        ref_model, _, _, extras = _load_inference_model_and_heads(ckpts[ref_mk], ref_mk, device, inf_dim)
        pooled_chunks = []
        with torch.inference_mode():
            for cpu_feats in batches:
                feats = {k: v.to(device, non_blocking=(device.type == "cuda")) for k, v in cpu_feats.items()}
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                    out = ref_model(**feats, return_dict=True)
                    pooled = mean_pooling(out.last_hidden_state, feats.get("attention_mask"))
                pooled_chunks.append(pooled.float().contiguous())
        del ref_model, extras
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        head_targets = []
        for mk in method_keys:
            m_tmp, f_fn, fx_fn, _ = _load_inference_model_and_heads(ckpts[mk], mk, device, inf_dim)
            del m_tmp
            head_targets.append((mk, f_fn, fx_fn))

    def _run_head_pass(fn) -> float:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            es = torch.cuda.Event(enable_timing=True)
            ee = torch.cuda.Event(enable_timing=True)
            es.record()
            with torch.inference_mode():
                for chunk in pooled_chunks:
                    _ = fn(chunk)
            ee.record()
            torch.cuda.synchronize(device)
            return float(es.elapsed_time(ee))
        t0 = perf_counter()
        with torch.inference_mode():
            for chunk in pooled_chunks:
                _ = fn(chunk)
        return (perf_counter() - t0) * 1000.0

    for mk, f_fn, fx_fn in head_targets:
        for _ in range(5):
            _run_head_pass(f_fn)
            if fx_fn is not None:
                _run_head_pass(fx_fn)

    head_fixed_samples: Dict[str, List[float]] = {mk: [] for mk, _, _ in head_targets}
    head_flex_samples: Dict[str, List[float]] = {mk: [] for mk, _, _ in head_targets}
    for _ in range(args.head_rounds):
        order = list(head_targets)
        rng.shuffle(order)
        for mk, f_fn, fx_fn in order:
            head_fixed_samples[mk].append(_run_head_pass(f_fn) * scale_1k)
            if fx_fn is not None:
                head_flex_samples[mk].append(_run_head_pass(fx_fn) * scale_1k)

    for mk in method_keys:
        head_ms_per_1k[mk] = float(np.median(head_fixed_samples[mk]))
        if head_flex_samples[mk]:
            head_flex_ms_per_1k[mk] = float(np.median(head_flex_samples[mk]))

    del pooled_chunks, head_targets, loaded
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    out: Dict[str, Dict] = {}
    for mk in method_keys:
        arr = np.asarray(fixed_times_ms_per_1k[mk], dtype=np.float64)
        rec = {
            "inf_ms_per_1k_median": float(np.median(arr)),
            "inf_ms_per_1k_mean": float(np.mean(arr)),
            "inf_ms_per_1k_std": float(np.std(arr)),
            "inf_flex_ms_per_1k_median": None,
            "inf_flex_ms_per_1k_std": None,
            "head_ms_per_1k_median": head_ms_per_1k.get(mk),
            "head_flex_ms_per_1k_median": head_flex_ms_per_1k.get(mk),
            "inf_num_texts": num_texts,
            "inf_ckpt_source": str(ckpts[mk]),
        }
        if flex_times_ms_per_1k[mk]:
            farr = np.asarray(flex_times_ms_per_1k[mk], dtype=np.float64)
            rec["inf_flex_ms_per_1k_median"] = float(np.median(farr))
            rec["inf_flex_ms_per_1k_std"] = float(np.std(farr))
        out[mk] = rec

    # Sanity check across identical-architecture baselines (MRL, ESE, MIPIC).
    ident = [m for m in ("mrl", "ese", "mipic") if m in out]
    if len(ident) >= 2:
        meds = [out[m]["inf_ms_per_1k_median"] for m in ident]
        mean_med = float(np.mean(meds))
        spread_pct = (max(meds) - min(meds)) / max(mean_med, 1e-9) * 100.0
        detail = ", ".join(f"{m}={out[m]['inf_ms_per_1k_median']:.2f}" for m in ident)
        print(f"[SANITY CHECK] Identical-architecture baseline spread: {spread_pct:.2f}% ({detail} ms/1k)", flush=True)
        if spread_pct > 1.5:
            print(
                "[WARN] Spread > 1.5% across identical-architecture checkpoints — "
                "GPU contention or clock throttling likely affected timing!",
                flush=True,
            )

    return out


def _write_markdown_and_latex(df: pd.DataFrame, out_dir: Path, inf_dim: int) -> str:
    md_lines = [
        "# Controlled Efficiency & Scaling Benchmark",
        "",
        f"Inference evaluated on QuoraRetrieval test corpus (fixed `m={inf_dim}` and flexible full-rotation mode where applicable).",
        "",
        "| Model | Method | GPU | Prec. | Step (ms) | PCA (s) | Train+PCA (min) | Time Rel. | Samp/s | Peak VRAM (GB) | MaxLen256 (GB) | Avg Peak (GB) | Avg End (GB) | Res. (GB) | VRAM Rel. | Inf. 64d (ms/1k) | Inf. Flex (ms/1k) | Head 64d (ms/1k) | Head Flex (ms/1k) |",
        "| --- | --- | --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    tex_lines = [
        "% Auto-generated by analysis/run_efficiency.py",
        r"\begin{table*}[t]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3.2pt}",
        r"\renewcommand{\arraystretch}{1.10}",
        r"\begin{tabular}{l|rrrrrr|rrr}",
        r"\toprule",
        r"\textbf{Method} & \textbf{PCA (s)} & \textbf{Train (min)} & \textbf{Peak (GB)} & \textbf{MaxLen (GB)} & \textbf{Avg Peak (GB)} & \textbf{Avg End (GB)} & \textbf{Inf.\ 64d (ms/1k)} & \textbf{Inf.\ Flex (ms/1k)} & \textbf{Head 64d (ms/1k)} \\",
        r"\midrule",
    ]

    for model_key in df["model"].drop_duplicates().tolist():
        sub = df[df["model"] == model_key]
        disp = MODEL_DISPLAY_PLAIN.get(model_key, model_key)
        for idx, row in enumerate(sub.itertuples(index=False)):
            mlabel = METHOD_LABELS[row.method]["short_label"]
            gpu_str = str(row.gpu_name) if (pd.notna(row.gpu_name) and row.gpu_name) else "—"
            if pd.notna(row.train_step_ms_mean) and pd.notna(row.train_step_ms_std):
                step_str = f"{row.train_step_ms_mean:.1f} ± {row.train_step_ms_std:.1f}"
            elif pd.notna(row.train_step_ms_mean):
                step_str = f"{row.train_step_ms_mean:.1f}"
            else:
                step_str = "—"
            pca_str = f"{row.pca_init_seconds:.2f}" if pd.notna(row.pca_init_seconds) else "—"
            ep_str = f"{row.train_time_min:.2f}" if pd.notna(row.train_time_min) else "—"
            t_rel = f"{row.time_ratio:.2f}×" if pd.notna(row.time_ratio) else "—"
            thr_str = f"{row.throughput_sps:.1f}" if pd.notna(row.throughput_sps) else "—"
            vram_str = f"{row.vram_alloc_gb:.2f}" if pd.notna(row.vram_alloc_gb) else "—"
            maxlen_str = f"{row.vram_maxlen256_gb:.2f}" if pd.notna(row.vram_maxlen256_gb) else "—"
            avg_pk_str = f"{row.avg_step_peak_vram_gb:.2f}" if pd.notna(row.avg_step_peak_vram_gb) else "—"
            avg_end_str = f"{row.avg_end_vram_gb:.2f}" if pd.notna(row.avg_end_vram_gb) else "—"
            vres_str = f"{row.vram_reserved_gb:.2f}" if pd.notna(row.vram_reserved_gb) else "—"
            v_rel = f"{row.vram_ratio:.2f}×" if pd.notna(row.vram_ratio) else "—"
            inf_str = (
                f"{row.inf_ms_per_1k_median:.2f} ± {row.inf_ms_per_1k_std:.2f}"
                if pd.notna(row.inf_ms_per_1k_median)
                else "—"
            )
            flex_str = (
                f"{row.inf_flex_ms_per_1k_median:.2f} ± {row.inf_flex_ms_per_1k_std:.2f}"
                if pd.notna(row.inf_flex_ms_per_1k_median)
                else "—"
            )
            head_str = f"{row.head_ms_per_1k_median:.4f}" if pd.notna(row.head_ms_per_1k_median) else "—"
            hflex_str = f"{row.head_flex_ms_per_1k_median:.4f}" if pd.notna(row.head_flex_ms_per_1k_median) else "—"

            md_lines.append(
                f"| {disp if idx == 0 else ''} | {mlabel} | {gpu_str} | `{row.precision}` | {step_str} | {pca_str} | "
                f"{ep_str} | {t_rel} | {thr_str} | {vram_str} | {maxlen_str} | {avg_pk_str} | {avg_end_str} | {vres_str} | {v_rel} | "
                f"{inf_str} | {flex_str} | {head_str} | {hflex_str} |"
            )

            mlabel_tex = f"\\textbf{{{mlabel}}}" if row.method == "flag_mrl" else mlabel
            pca_tex = f"{row.pca_init_seconds:.2f}" if (pd.notna(row.pca_init_seconds) and row.pca_init_seconds > 0) else "--"
            ep_tex = f"{row.train_time_min:.2f}" if pd.notna(row.train_time_min) else "--"
            vram_tex = f"{row.vram_alloc_gb:.2f}" if pd.notna(row.vram_alloc_gb) else "--"
            maxlen_tex = f"{row.vram_maxlen256_gb:.2f}" if pd.notna(row.vram_maxlen256_gb) else "--"
            avg_pk_tex = f"{row.avg_step_peak_vram_gb:.2f}" if pd.notna(row.avg_step_peak_vram_gb) else "--"
            avg_end_tex = f"{row.avg_end_vram_gb:.2f}" if pd.notna(row.avg_end_vram_gb) else "--"
            inf_tex = (
                f"{row.inf_ms_per_1k_median:.2f}$\\pm${row.inf_ms_per_1k_std:.2f}"
                if pd.notna(row.inf_ms_per_1k_median)
                else "--"
            )
            flex_tex = (
                f"{row.inf_flex_ms_per_1k_median:.2f}$\\pm${row.inf_flex_ms_per_1k_std:.2f}"
                if pd.notna(row.inf_flex_ms_per_1k_median)
                else "--"
            )
            head_tex = f"{row.head_ms_per_1k_median:.4f}" if pd.notna(row.head_ms_per_1k_median) else "--"
            tex_lines.append(
                f"{mlabel_tex} & {pca_tex} & {ep_tex} & {vram_tex} & {maxlen_tex} & {avg_pk_tex} & {avg_end_tex} & "
                f"{inf_tex} & {flex_tex} & {head_tex} \\\\"
            )
        tex_lines.append(r"\midrule")

    if tex_lines[-1] == r"\midrule":
        tex_lines[-1] = r"\bottomrule"
    tex_lines.extend([
        r"\end{tabular}",
        r"\caption{Training time, peak/average VRAM, and interleaved inference latency on 20k QuoraRetrieval passages.}",
        r"\label{tab:efficiency}",
        r"\end{table*}",
    ])

    md_text = "\n".join(md_lines) + "\n"
    (out_dir / "table_efficiency.md").write_text(md_text, encoding="utf-8")
    (out_dir / "table_efficiency.tex").write_text("\n".join(tex_lines) + "\n", encoding="utf-8")
    return md_text


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=["bgem3"], choices=["bert", "bgem3", "qwen3"])
    parser.add_argument(
        "--methods",
        nargs="+",
        default=list(TRAIN_BENCH_ORDER),
        choices=list(TRAIN_BENCH_ORDER),
        help="Subset of methods to benchmark (default: all 5)",
    )
    parser.add_argument("--data_path", default=str(REPO_ROOT / "data" / "quora-duplicates-pair.csv"))
    parser.add_argument("--eval_data_dir", default=str(REPO_ROOT / "data" / "mteb"))
    parser.add_argument("--max_train_samples", type=int, default=150000)
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--train_batch_size", type=int, default=64)
    parser.add_argument("--train_precision", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--temperature", type=float, default=0.05)
    parser.add_argument("--pca_samples", type=int, default=4096)
    parser.add_argument("--lr_u", type=float, default=0.05)
    parser.add_argument("--lambda_rsd", type=float, default=1.0)
    parser.add_argument("--rsd_temp", type=float, default=0.1)
    parser.add_argument("--train_warmup_steps", type=int, default=20)
    parser.add_argument("--train_timed_steps", type=int, default=100)
    parser.add_argument("--train_rounds", type=int, default=1, help="Alternating interleaved training rounds")
    parser.add_argument("--mipic_timed_steps", type=int, default=30)
    parser.add_argument("--inf_num_texts", type=int, default=20000)
    parser.add_argument("--inf_batch_size", type=int, default=128)
    parser.add_argument("--inf_dim", type=int, default=64)
    parser.add_argument("--inf_warmup_runs", type=int, default=2)
    parser.add_argument("--inf_rounds", type=int, default=5)
    parser.add_argument("--head_rounds", type=int, default=30)
    parser.add_argument("--low_vram", action="store_true", help="Reload checkpoints sequentially per round")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", default="paper_analysis")
    parser.add_argument(
        "--from_train_root",
        default=None,
        help="Read full-epoch training_summary.json and load inference checkpoints from <dir>/<method>/",
    )
    parser.add_argument("--skip_train_bench", action="store_true")
    parser.add_argument("--skip_inference_bench", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    out_root = Path(args.output_dir)
    if not out_root.is_absolute():
        out_root = REPO_ROOT / out_root
    eff_dir = out_root / "efficiency"
    eff_dir.mkdir(parents=True, exist_ok=True)

    train_root: Optional[Path] = None
    if args.from_train_root:
        train_root = Path(args.from_train_root).expanduser()
        if not train_root.is_absolute():
            train_root = (REPO_ROOT / train_root).resolve()

    import torch

    device, precision = _resolve_device_and_precision(args.device, args.train_precision)
    default_gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    rows: List[Dict] = []

    selected_methods = [m for m in TRAINED_METHOD_ORDER if m in args.methods]
    for model_key in args.models:
        train_res: Dict[str, Dict] = {}
        inf_res: Dict[str, Dict] = {}
        if train_root is not None:
            print(f"[TRAIN SUMMARY] Loading full-epoch summaries from {train_root}", flush=True)
            train_res = _load_full_train_summaries(train_root, methods=selected_methods)
        elif not args.skip_train_bench:
            train_res = _benchmark_training_for_model(model_key, device, precision, args)
        if not args.skip_inference_bench:
            inf_res = _benchmark_inference_interleaved(model_key, device, precision, args, ckpt_root=train_root)

        ref_method = "mrl" if "mrl" in train_res else (next(iter(train_res), None))
        ref_ep_s = train_res.get(ref_method, {}).get("est_epoch_total_seconds") if ref_method else None
        ref_vram = train_res.get(ref_method, {}).get("vram_alloc_gb") if ref_method else None

        for method_key in selected_methods:
            tr = train_res.get(method_key, {})
            ir = inf_res.get(method_key, {})
            if not tr and not ir:
                continue
            ep_s = tr.get("est_epoch_total_seconds")
            v_gb = tr.get("vram_alloc_gb")
            rows.append({
                "model": model_key,
                "method": method_key,
                "gpu_name": tr.get("gpu_name") or default_gpu_name,
                "precision": tr.get("precision", precision),
                "train_step_ms_mean": tr.get("train_step_ms_mean"),
                "train_step_ms_median": tr.get("train_step_ms_median"),
                "train_step_ms_std": tr.get("train_step_ms_std"),
                "pca_init_seconds": tr.get("pca_init_seconds"),
                "est_epoch_step_seconds": tr.get("est_epoch_step_seconds"),
                "est_epoch_total_seconds": ep_s,
                "train_time_min": (ep_s / 60.0) if ep_s is not None else None,
                "time_ratio": (ep_s / ref_ep_s) if (ep_s is not None and ref_ep_s) else None,
                "throughput_sps": tr.get("throughput_sps"),
                "iterations_per_sec": tr.get("iterations_per_sec"),
                "vram_alloc_gb": v_gb,
                "vram_reserved_gb": tr.get("vram_reserved_gb"),
                "avg_step_peak_vram_gb": tr.get("avg_step_peak_vram_gb"),
                "avg_step_peak_vram_reserved_gb": tr.get("avg_step_peak_vram_reserved_gb"),
                "avg_end_vram_gb": tr.get("avg_end_vram_gb"),
                "avg_end_vram_reserved_gb": tr.get("avg_end_vram_reserved_gb"),
                "vram_maxlen256_gb": tr.get("vram_maxlen256_gb"),
                "vram_ratio": (v_gb / ref_vram) if (v_gb is not None and ref_vram) else None,
                "inf_ms_per_1k_median": ir.get("inf_ms_per_1k_median"),
                "inf_ms_per_1k_mean": ir.get("inf_ms_per_1k_mean"),
                "inf_ms_per_1k_std": ir.get("inf_ms_per_1k_std"),
                "inf_flex_ms_per_1k_median": ir.get("inf_flex_ms_per_1k_median"),
                "inf_flex_ms_per_1k_std": ir.get("inf_flex_ms_per_1k_std"),
                "head_ms_per_1k_median": ir.get("head_ms_per_1k_median"),
                "head_flex_ms_per_1k_median": ir.get("head_flex_ms_per_1k_median"),
                "inf_num_texts": ir.get("inf_num_texts"),
                "train_source": tr.get("train_source", ""),
                "inf_ckpt_source": ir.get("inf_ckpt_source", ""),
            })

    if not rows:
        print("[WARN] No efficiency results generated.", flush=True)
        return

    df = pd.DataFrame(rows)
    csv_path = eff_dir / "table_efficiency.csv"
    df.to_csv(csv_path, index=False)
    md_text = _write_markdown_and_latex(df, eff_dir, args.inf_dim)
    print(f"Saved efficiency tables under: {eff_dir}", flush=True)
    print("\n=== EFFICIENCY & SCALING ===", flush=True)
    print(md_text, flush=True)


if __name__ == "__main__":
    main()
