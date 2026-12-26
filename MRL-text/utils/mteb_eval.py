import argparse
from copy import deepcopy
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import random
from time import perf_counter

# Limit OpenBLAS thread contention during MTEB Classification (sklearn LogisticRegression).
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
os.environ.setdefault("TQDM_DISABLE", "1")

import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer
from utils.pooling import last_token_pooling, mean_pooling

from utils.model_paths import resolve_local_model
from utils.mteb_tasks import DEFAULT_EVAL_TASKS, EVAL_TASK_GROUPS
from utils.mteb_results import format_score, write_result_summaries
from utils.mteb_data import DEFAULT_EVAL_DATA_DIR, load_task, offline_evaluation, require_local_tasks


def add_eval_args(parser, *, training=False):
    if training:
        parser.add_argument("--run_eval", type=int, choices=[0, 1], default=1,
                            help="Run selected MTEB tasks once after the final epoch; 0 disables evaluation")
    parser.add_argument("--eval_tasks", nargs="+", default=list(DEFAULT_EVAL_TASKS),
                        help="Override the selected task preset from utils/mteb_tasks.py")
    parser.add_argument("--eval_data_dir", default=str(DEFAULT_EVAL_DATA_DIR),
                        help="Prepared local MTEB data; run bash scripts/utils/prepare_data.sh --eval_only on copied raw files")
    parser.add_argument("--eval_splits", nargs="+", default=["test"])
    parser.add_argument("--eval_languages", nargs="+", default=["eng"])
    parser.add_argument(*(["--eval_batch_size"] if training else ["--eval_batch_size", "--batch_size"]),
                        dest="eval_batch_size", type=int, default=64)
    parser.add_argument("--eval_max_length", type=int, default=256)
    parser.add_argument("--eval_precision", choices=["auto", "fp32", "fp16", "bf16"], default="auto",
                        help="AMP precision for evaluation encoding; auto uses BF16/FP16 on CUDA and FP32 on CPU")


def validate_eval_args(args):
    if args.eval_batch_size < 1 or args.eval_max_length < 1:
        raise ValueError("eval_batch_size and eval_max_length must be positive.")
    if getattr(args, "run_eval", True) and not args.eval_tasks:
        raise ValueError("Specify --eval_tasks to select MTEB benchmarks, or use --run_eval 0 for training only.")
    if getattr(args, "run_eval", True):
        require_local_tasks(args.eval_data_dir, args.eval_tasks, args.eval_splits, args.eval_languages, args.seed)


def evaluation_dims(full_dim, dims=None):
    dims = list(dims) if dims is not None else [d for d in (16, 32, 64, 128, 256, 512) if d < full_dim] + [full_dim]
    if not dims or any(isinstance(d, bool) or not isinstance(d, int) or not 1 <= d <= full_dim for d in dims):
        raise ValueError(f"Evaluation dimensions must be integers in [1, {full_dim}].")
    return sorted(set(dims))


def _resolve_eval_precision(device, precision="auto"):
    if precision == "auto":
        if device.type == "cuda":
            return "bf16" if torch.cuda.is_bf16_supported() else "fp16"
        return "fp32"
    if precision not in {"fp32", "fp16", "bf16"}:
        raise ValueError("eval_precision must be auto, fp32, fp16, or bf16.")
    if device.type == "cpu" and precision != "fp32":
        raise ValueError("CPU evaluation uses fp32. Select --eval_precision fp32 or auto.")
    if device.type == "cuda" and precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise ValueError("This GPU does not support BF16. Use --eval_precision fp16 or auto.")
    return precision


class MatryoshkaEncoder:
    def __init__(self, model, tokenizer, dim, *, pooling="mean", max_length=256, batch_size=64, precision="auto"):
        self.model, self.tokenizer, self.dim = model, tokenizer, dim
        self.pooling, self.max_length, self.batch_size = pooling, max_length, batch_size
        self.precision = precision
        self._full_dim = model.config.hidden_size
        self._use_basis_cache = (
            hasattr(model, "project_embeddings")
            and hasattr(model, "basis")
            and hasattr(model.basis, "U")
        )
        self._text_to_id = {}
        self._raw_blocks = []
        self._raw_cache = None
        self._proj_blocks = []
        self._proj_cache = None
        evaluation_dims(self._full_dim, [dim])
        if pooling not in {"cls", "mean", "last_token"}:
            raise ValueError("pooling must be cls, mean, or last_token.")
        self.mteb_model_meta = None  # Assigned by evaluate_model; keeps the adapter importable without MTEB.

    def set_dim(self, dim):
        evaluation_dims(self._full_dim, [dim])
        self.dim = dim

    def clear_cache(self):
        self._text_to_id.clear()
        self._raw_blocks.clear()
        self._raw_cache = None
        self._proj_blocks.clear()
        self._proj_cache = None

    def _encode_unseen(self, unseen, device):
        # Sort unseen texts by length to minimize padding waste, then restore order.
        order = sorted(range(len(unseen)), key=lambda i: len(unseen[i]))
        resolved = _resolve_eval_precision(device, self.precision)
        amp_enabled = resolved != "fp32"
        amp_dtype = torch.bfloat16 if resolved == "bf16" else torch.float16
        non_blocking = device.type == "cuda"

        pooled_chunks = []
        for start in range(0, len(order), self.batch_size):
            batch_texts = [unseen[i] for i in order[start:start + self.batch_size]]
            features = self.tokenizer(batch_texts, padding=True,
                                      truncation=True, max_length=self.max_length, return_tensors="pt")
            features = {key: value.to(device, non_blocking=non_blocking) for key, value in features.items()}
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                hidden = self.model(**features, return_dict=True).last_hidden_state
            hidden = hidden.float()
            if self.pooling == "cls":
                embeddings = hidden[:, 0]
            elif self.pooling == "last_token":
                embeddings = last_token_pooling(hidden, features["attention_mask"])
            else:
                embeddings = mean_pooling(hidden, features["attention_mask"])
            if hasattr(self.model, "project_sentence_embeddings"):
                # SpecMRL projects pooled vectors before prefix selection.
                embeddings = self.model.project_sentence_embeddings(embeddings)
            pooled_chunks.append(embeddings.detach().cpu())

        sorted_pooled = torch.cat(pooled_chunks, dim=0)
        inv = torch.empty(len(order), dtype=torch.long)
        inv[torch.tensor(order, dtype=torch.long)] = torch.arange(len(order), dtype=torch.long)
        raw_new = sorted_pooled[inv]
        self._raw_blocks.append(raw_new)
        self._raw_cache = None

        if self._use_basis_cache:
            # Precompute e @ U once in FP32 GPU chunks; dim < d slices prefix, dim == d uses raw e.
            U_mat = self.model.basis.U.detach().to(device=device, dtype=torch.float32)
            proj_chunks = []
            with torch.autocast(device_type=device.type, enabled=False):
                for start in range(0, raw_new.size(0), 8192):
                    chunk = raw_new[start:start + 8192].to(device=device, dtype=torch.float32,
                                                           non_blocking=non_blocking)
                    proj_chunks.append((chunk @ U_mat).cpu())
            self._proj_blocks.append(torch.cat(proj_chunks, dim=0))
            self._proj_cache = None

    def _consolidate_cache(self):
        if self._raw_cache is None:
            self._raw_cache = (
                self._raw_blocks[0] if len(self._raw_blocks) == 1
                else torch.cat(self._raw_blocks, dim=0)
            )
            self._raw_blocks = [self._raw_cache]
        if self._use_basis_cache and self._proj_cache is None:
            self._proj_cache = (
                self._proj_blocks[0] if len(self._proj_blocks) == 1
                else torch.cat(self._proj_blocks, dim=0)
            )
            self._proj_blocks = [self._proj_cache]

    def _materialize(self, row_ids, device):
        self._consolidate_cache()
        n = len(row_ids)
        is_identity = (
            n == self._raw_cache.size(0)
            and row_ids[0] == 0
            and row_ids[-1] == n - 1
            and (n <= 1 or bool(np.all(row_ids[1:] == row_ids[:-1] + 1)))
        )
        if self._use_basis_cache:
            source = self._raw_cache if self.dim == self._full_dim else self._proj_cache[:, :self.dim]
            eps = getattr(self.model.basis, "eps", 1e-12)
            generic_project = False
        elif hasattr(self.model, "project_embeddings"):
            source = self._raw_cache
            eps = 1e-12
            generic_project = True
        else:
            source = self._raw_cache[:, :self.dim]
            eps = 1e-12
            generic_project = False

        out = np.empty((n, self.dim), dtype=np.float32)
        chunk_rows = min(65536, max(1, (256 * 1024 * 1024) // max(1, self.dim * 4)))
        non_blocking = device.type == "cuda"
        with torch.autocast(device_type=device.type, enabled=False):
            for start in range(0, n, chunk_rows):
                end = min(start + chunk_rows, n)
                if is_identity:
                    chunk = source[start:end]
                else:
                    chunk = source.index_select(0, torch.from_numpy(row_ids[start:end]))
                chunk = chunk.to(device=device, dtype=torch.float32, non_blocking=non_blocking)
                if generic_project:
                    chunk = self.model.project_embeddings(chunk, target_dim=self.dim)
                else:
                    chunk = F.normalize(chunk, p=2, dim=-1, eps=eps)
                out[start:end] = chunk.cpu().numpy()
        return out

    @torch.inference_mode()
    def encode(self, inputs, *, task_metadata=None, hf_split=None, hf_subset=None, prompt_type=None, **kwargs):
        # Keep the unprompted training protocol for both queries and passages.
        texts = []
        for batch in inputs:
            batch_texts = batch["text"]
            if batch_texts:
                texts.extend(batch_texts)
        if not texts:
            return np.empty((0, self.dim), dtype=np.float32)

        text_to_id = self._text_to_id
        unseen = []
        row_ids = np.empty(len(texts), dtype=np.int64)
        next_id = len(text_to_id)
        for i, text in enumerate(texts):
            idx = text_to_id.get(text)
            if idx is None:
                idx = next_id
                text_to_id[text] = idx
                unseen.append(text)
                next_id += 1
            row_ids[i] = idx

        device = next(self.model.parameters()).device
        if unseen:
            self._encode_unseen(unseen, device)
        return self._materialize(row_ids, device)

    @torch.inference_mode()
    def similarity(self, embeddings1, embeddings2):
        device = next(self.model.parameters()).device
        first = torch.as_tensor(embeddings1, dtype=torch.float32)
        second = torch.as_tensor(embeddings2, dtype=torch.float32)
        if first.ndim == 1:
            first = first.unsqueeze(0)
        if second.ndim == 1:
            second = second.unsqueeze(0)
        n1, n2 = first.size(0), second.size(0)
        if device.type != "cuda" or n1 == 0 or n2 == 0:
            return F.normalize(first, dim=-1) @ F.normalize(second, dim=-1).T
        max_tile_elems = 32_000_000  # ~128 MB float32 tile on GPU
        with torch.autocast(device_type="cuda", enabled=False):
            if n1 * n2 <= max_tile_elems:
                f_gpu = F.normalize(first.to(device, non_blocking=True), dim=-1)
                s_gpu = F.normalize(second.to(device, non_blocking=True), dim=-1)
                return (f_gpu @ s_gpu.T).cpu()
            out = torch.empty((n1, n2), dtype=torch.float32)
            row_chunk = min(n1, 4096)
            col_chunk = max(1, min(n2, max_tile_elems // row_chunk))
            for i0 in range(0, n1, row_chunk):
                i1 = min(i0 + row_chunk, n1)
                f_gpu = F.normalize(first[i0:i1].to(device, non_blocking=True), dim=-1)
                for j0 in range(0, n2, col_chunk):
                    j1 = min(j0 + col_chunk, n2)
                    s_gpu = F.normalize(second[j0:j1].to(device, non_blocking=True), dim=-1)
                    out[i0:i1, j0:j1] = (f_gpu @ s_gpu.T).cpu()
            return out

    @torch.inference_mode()
    def similarity_pairwise(self, embeddings1, embeddings2):
        device = next(self.model.parameters()).device
        first = torch.as_tensor(embeddings1, dtype=torch.float32)
        second = torch.as_tensor(embeddings2, dtype=torch.float32)
        if device.type != "cuda" or first.numel() == 0:
            return (F.normalize(first, dim=-1) * F.normalize(second, dim=-1)).sum(-1)
        with torch.autocast(device_type="cuda", enabled=False):
            f_gpu = F.normalize(first.to(device, non_blocking=True), dim=-1)
            s_gpu = F.normalize(second.to(device, non_blocking=True), dim=-1)
            return (f_gpu * s_gpu).sum(-1).cpu()


def json_safe(value):
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_safe(item) for item in value]
    if hasattr(value, "item"):
        return json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(json_safe(value), indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def format_duration(seconds):
    return f"{seconds:.2f}s ({seconds / 60.0:.2f} min)"


class TrainingMemoryTracker:
    """Zero-sync host-counter tracker for global peak and per-step average CUDA VRAM."""

    def __init__(self, device):
        self.device = device
        self.enabled = (device.type == "cuda") and torch.cuda.is_available()
        self.steps = 0
        self.global_peak_alloc_bytes = 0
        self.global_peak_reserved_bytes = 0
        self.sum_step_peak_alloc_bytes = 0
        self.sum_step_peak_reserved_bytes = 0
        self.sum_end_alloc_bytes = 0
        self.sum_end_reserved_bytes = 0
        if self.enabled:
            torch.cuda.reset_peak_memory_stats(self.device)

    def begin_step(self):
        if self.enabled:
            torch.cuda.reset_peak_memory_stats(self.device)

    def end_step(self):
        if not self.enabled:
            return
        step_peak_alloc = int(torch.cuda.max_memory_allocated(self.device))
        step_peak_res = int(torch.cuda.max_memory_reserved(self.device))
        end_alloc = int(torch.cuda.memory_allocated(self.device))
        end_res = int(torch.cuda.memory_reserved(self.device))
        if step_peak_alloc > self.global_peak_alloc_bytes:
            self.global_peak_alloc_bytes = step_peak_alloc
        if step_peak_res > self.global_peak_reserved_bytes:
            self.global_peak_reserved_bytes = step_peak_res
        self.sum_step_peak_alloc_bytes += step_peak_alloc
        self.sum_step_peak_reserved_bytes += step_peak_res
        self.sum_end_alloc_bytes += end_alloc
        self.sum_end_reserved_bytes += end_res
        self.steps += 1

    def stats_mb(self):
        if not self.enabled:
            return None
        to_mb = 1.0 / (1024.0 ** 2)
        if self.steps == 0:
            peak_alloc = float(torch.cuda.max_memory_allocated(self.device)) * to_mb
            peak_res = float(torch.cuda.max_memory_reserved(self.device)) * to_mb
            return {
                "peak_vram_allocated_mb": round(peak_alloc, 2),
                "peak_vram_reserved_mb": round(peak_res, 2),
                "avg_step_peak_vram_allocated_mb": None,
                "avg_step_peak_vram_reserved_mb": None,
                "avg_end_vram_allocated_mb": None,
                "avg_end_vram_reserved_mb": None,
                "memory_tracked_steps": 0,
            }
        n = float(self.steps)
        return {
            "peak_vram_allocated_mb": round(self.global_peak_alloc_bytes * to_mb, 2),
            "peak_vram_reserved_mb": round(self.global_peak_reserved_bytes * to_mb, 2),
            "avg_step_peak_vram_allocated_mb": round((self.sum_step_peak_alloc_bytes / n) * to_mb, 2),
            "avg_step_peak_vram_reserved_mb": round((self.sum_step_peak_reserved_bytes / n) * to_mb, 2),
            "avg_end_vram_allocated_mb": round((self.sum_end_alloc_bytes / n) * to_mb, 2),
            "avg_end_vram_reserved_mb": round((self.sum_end_reserved_bytes / n) * to_mb, 2),
            "memory_tracked_steps": int(self.steps),
        }


def log_train_summary(
    logger,
    device,
    train_seconds,
    total_samples,
    total_batches,
    output_dir=None,
    *,
    step_seconds=None,
    memory_stats=None,
    pca_init_seconds=None,
):
    """Log training duration, throughput, peak/average CUDA VRAM, and optional PCA init time."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        gpu_name = torch.cuda.get_device_name(device)
        if memory_stats is None:
            peak_alloc_mb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
            peak_reserved_mb = torch.cuda.max_memory_reserved(device) / (1024.0 ** 2)
            avg_step_peak_alloc_mb = None
            avg_step_peak_reserved_mb = None
            avg_end_alloc_mb = None
            avg_end_reserved_mb = None
            tracked_steps = 0
        else:
            peak_alloc_mb = memory_stats.get("peak_vram_allocated_mb")
            peak_reserved_mb = memory_stats.get("peak_vram_reserved_mb")
            avg_step_peak_alloc_mb = memory_stats.get("avg_step_peak_vram_allocated_mb")
            avg_step_peak_reserved_mb = memory_stats.get("avg_step_peak_vram_reserved_mb")
            avg_end_alloc_mb = memory_stats.get("avg_end_vram_allocated_mb")
            avg_end_reserved_mb = memory_stats.get("avg_end_vram_reserved_mb")
            tracked_steps = int(memory_stats.get("memory_tracked_steps", 0))
    else:
        gpu_name = "CPU"
        peak_alloc_mb = peak_reserved_mb = None
        avg_step_peak_alloc_mb = avg_step_peak_reserved_mb = None
        avg_end_alloc_mb = avg_end_reserved_mb = None
        tracked_steps = 0

    measure_seconds = float(train_seconds if step_seconds is None else step_seconds)
    safe_seconds = max(measure_seconds, 1e-9)
    iters_per_sec = float(total_batches) / safe_seconds
    samples_per_sec = float(total_samples) / safe_seconds
    pca_s = float(pca_init_seconds) if pca_init_seconds is not None else 0.0
    total_with_pca = float(train_seconds) + pca_s

    logger.info("Total training time: %s (pure train steps: %s)",
                format_duration(train_seconds), format_duration(measure_seconds))
    if pca_init_seconds is not None and pca_s > 0.0:
        logger.info("PCA init time: %s | Total training + PCA time: %s",
                    format_duration(pca_s), format_duration(total_with_pca))
    logger.info(
        "Avg training speed: %.2f it/s | Throughput: %.2f samples/s (total_iters=%d, total_samples=%d)",
        iters_per_sec, samples_per_sec, int(total_batches), int(total_samples),
    )
    if peak_alloc_mb is not None:
        logger.info(
            "Peak training VRAM: allocated=%.2f GB (%.1f MB) | reserved=%.2f GB (%.1f MB)",
            peak_alloc_mb / 1024.0, peak_alloc_mb,
            peak_reserved_mb / 1024.0, peak_reserved_mb,
        )
        if avg_step_peak_alloc_mb is not None:
            logger.info(
                "Avg step-peak VRAM (incl. activations, %d steps): allocated=%.2f GB (%.1f MB) | reserved=%.2f GB (%.1f MB)",
                tracked_steps,
                avg_step_peak_alloc_mb / 1024.0, avg_step_peak_alloc_mb,
                avg_step_peak_reserved_mb / 1024.0, avg_step_peak_reserved_mb,
            )
        if avg_end_alloc_mb is not None:
            logger.info(
                "Avg steady-state VRAM (end of step, %d steps): allocated=%.2f GB (%.1f MB) | reserved=%.2f GB (%.1f MB)",
                tracked_steps,
                avg_end_alloc_mb / 1024.0, avg_end_alloc_mb,
                avg_end_reserved_mb / 1024.0, avg_end_reserved_mb,
            )
    else:
        logger.info("Peak training VRAM: N/A (CPU)")

    summary = {
        "gpu_name": gpu_name,
        "total_train_seconds": round(float(train_seconds), 2),
        "train_step_seconds": round(measure_seconds, 2),
        "pca_init_seconds": round(pca_s, 2) if pca_init_seconds is not None else 0.0,
        "total_train_with_pca_seconds": round(total_with_pca, 2),
        "total_iterations": int(total_batches),
        "total_samples": int(total_samples),
        "iterations_per_sec": round(iters_per_sec, 2),
        "samples_per_sec": round(samples_per_sec, 2),
        "peak_vram_allocated_mb": round(peak_alloc_mb, 2) if peak_alloc_mb is not None else None,
        "peak_vram_reserved_mb": round(peak_reserved_mb, 2) if peak_reserved_mb is not None else None,
        "avg_step_peak_vram_allocated_mb": (
            round(avg_step_peak_alloc_mb, 2) if avg_step_peak_alloc_mb is not None else None
        ),
        "avg_step_peak_vram_reserved_mb": (
            round(avg_step_peak_reserved_mb, 2) if avg_step_peak_reserved_mb is not None else None
        ),
        "avg_end_vram_allocated_mb": (
            round(avg_end_alloc_mb, 2) if avg_end_alloc_mb is not None else None
        ),
        "avg_end_vram_reserved_mb": (
            round(avg_end_reserved_mb, 2) if avg_end_reserved_mb is not None else None
        ),
        "memory_tracked_steps": int(tracked_steps),
    }
    if output_dir is not None:
        write_json(Path(output_dir) / "training_summary.json", summary)
    return summary


def log_eval_summary(logger, eval_results, eval_seconds):
    """Log eval duration and overall x100 scores into a training logger."""
    logger.info("Total eval time: %s", format_duration(eval_seconds))
    if eval_results and eval_results.get("overall_x100"):
        dims = eval_results["matryoshka_dims"]
        overall = eval_results["overall_x100"]
        overall_line = " | ".join(
            f"dim_{dim}={_format_x100(overall.get(f'dim_{dim}'))}" for dim in dims
        )
        logger.info("Overall (%d tasks, scale x100): %s",
                    len(eval_results.get("completed_tasks", [])), overall_line)


def _mean_x100_by_dim(results, task_names):
    dims = results["matryoshka_dims"]
    means = {}
    for dim in dims:
        dim_scores = results["scores"].get(f"dim_{dim}", {})
        values = [dim_scores.get(t) for t in task_names]
        finite = [float(v) for v in values if v is not None and math.isfinite(v)]
        means[f"dim_{dim}"] = round(sum(finite) / len(finite) * 100.0, 2) if finite else None
    return means


def _format_x100(value):
    return "N/A" if value is None or not math.isfinite(value) else f"{value:.2f}"


def compute_overall_x100(results):
    """Compute per-group and overall averages grouped by dim on scale x100 (2 decimals)."""
    completed = list(results.get("completed_tasks", []))
    overall = _mean_x100_by_dim(results, completed)
    groups = {}
    for group_name, group_tasks in EVAL_TASK_GROUPS.items():
        present = [t for t in completed if t in group_tasks]
        if present:
            groups[group_name] = {"num_tasks": len(present), "scores": _mean_x100_by_dim(results, present)}
    return overall, groups


def format_overall_table(results):
    dims = results["matryoshka_dims"]
    completed = list(results.get("completed_tasks", []))
    if not completed:
        return ""
    overall, groups = compute_overall_x100(results)
    rows = [
        "| Group | Tasks | " + " | ".join(str(dim) for dim in dims) + " |",
        "| --- | ---: | " + " | ".join("---:" for _ in dims) + " |",
    ]
    for group_name, info in groups.items():
        rows.append(
            f"| {group_name} | {info['num_tasks']} | "
            + " | ".join(_format_x100(info["scores"].get(f"dim_{dim}")) for dim in dims)
            + " |"
        )
    rows.append(
        f"| **Overall** | {len(completed)} | "
        + " | ".join(_format_x100(overall.get(f"dim_{dim}")) for dim in dims)
        + " |"
    )
    return "Overall MTEB scores by dimension (scale x100, 2 decimals)\n" + "\n".join(rows) + "\n"


def write_eval_progress(directory, results):
    """Persist completed scores before starting the next dimension or task."""
    dims, epoch = results["matryoshka_dims"], results["epoch"]
    if results.get("completed_tasks"):
        overall, groups = compute_overall_x100(results)
        results["overall_x100"] = overall
        results["group_overall_x100"] = {g: info["scores"] for g, info in groups.items()}
    rows = ["| Task | Metric | " + " | ".join(str(dim) for dim in dims) + " |",
            "| --- | --- | " + " | ".join("---:" for _ in dims) + " |"]
    for name in results["tasks"]:
        rows.append("| " + name + " | " + results["metrics"][name] + " | " + " | ".join(
            format_score(results["scores"].get(f"dim_{dim}", {}).get(name)) for dim in dims) + " |")
    label = f"epoch {epoch}" if epoch is not None else "standalone evaluation"
    progress = (f"Completed tasks: {len(results['completed_tasks'])}/{len(results['requested_tasks'])}; "
                f"status: {results['status']}. N/A means missing or non-finite.")
    if results.get("eval_seconds") is not None:
        progress += f" Eval time: {format_duration(results['eval_seconds'])}."
    summary = f"MTEB main_score by embedding dimension ({label})\n{progress}\n\n" + "\n".join(rows) + "\n"
    if results.get("completed_tasks"):
        summary += "\n" + format_overall_table(results)
    suffixes = [""] + ([f"_epoch_{epoch}"] if epoch is not None else [])
    for suffix in suffixes:
        write_json(directory / f"result{suffix}.json", results)
        path = directory / f"summary{suffix}.txt"
        temporary = path.with_suffix(".txt.tmp")
        temporary.write_text(summary)
        temporary.replace(path)
    write_result_summaries(directory)
    return summary


@offline_evaluation
def evaluate_model(model, tokenizer, dims, output_dir, *, eval_tasks=None, epoch=None,
                   eval_splits=None, eval_languages=None, batch_size=64, max_length=256,
                   pooling=None, seed=42, eval_data_dir=None, eval_precision="auto"):
    eval_data_dir = eval_data_dir or DEFAULT_EVAL_DATA_DIR
    if eval_tasks is None:
        eval_tasks = DEFAULT_EVAL_TASKS
    if not eval_tasks:
        raise ValueError("Provide explicit MTEB task names in --eval_tasks.")
    if batch_size < 1 or max_length < 1:
        raise ValueError("Evaluation batch_size and max_length must be positive.")
    dims = evaluation_dims(model.config.hidden_size, dims)
    pooling = pooling or getattr(model, "embedding_pooling", "mean")
    names = list(dict.fromkeys(eval_tasks))
    splits, languages = list(eval_splits or ["test"]), list(eval_languages or ["eng"])
    require_local_tasks(eval_data_dir, names, splits, languages, seed)
    directory = Path(output_dir).expanduser().resolve()
    raw_dir = directory / ("mteb" if epoch is None else f"mteb_epoch_{epoch}")
    results = {"backend": "mteb", "mteb_version": version("mteb"), "epoch": epoch,
               "model_name": getattr(model.config, "_name_or_path", ""), "output_dir": str(directory),
               "tasks": [], "requested_tasks": names, "completed_tasks": [], "status": "in_progress",
               "eval_splits": splits, "offline": True,
               "eval_data_dir": str(Path(eval_data_dir).expanduser().resolve()),
               "eval_languages": languages, "matryoshka_dims": dims, "pooling": pooling,
               "max_length": max_length, "seed": seed, "metrics": {}, "scores": {}, "raw_results": {},
               "dataset_load_seconds": {}, "eval_seconds": None}
    eval_start = perf_counter()
    was_training = model.training
    python_state, numpy_state = random.getstate(), np.random.get_state()
    try:
        model.eval()
        devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
        with torch.random.fork_rng(devices=devices):
            import mteb
            from mteb.models.model_meta import ModelMeta

            raw_by_dim = {}
            for name in names:
                adapter = MatryoshkaEncoder(model, tokenizer, dims[0], pooling=pooling,
                                            max_length=max_length, batch_size=batch_size,
                                            precision=eval_precision)
                prepared_task = task = None
                try:
                    random.seed(seed)
                    np.random.seed(seed)
                    torch.manual_seed(seed)
                    start_load = perf_counter()
                    prepared_task = load_task(eval_data_dir, name, splits=splits, languages=languages, seed=seed)
                    task_name = prepared_task.metadata.name
                    results["dataset_load_seconds"][task_name] = perf_counter() - start_load
                    print(f"{task_name}: dataset ready in "
                          f"{results['dataset_load_seconds'][task_name]:.2f}s; reusing across {len(dims)} dims")
                    results["tasks"].append(task_name)
                    results["metrics"][task_name] = prepared_task.metadata.main_score
                    # Transforms can consume RNG state. Every dim starts from the same post-load state.
                    loaded_python_state, loaded_numpy_state = random.getstate(), np.random.get_state()
                    for dim in dims:
                        random.setstate(loaded_python_state)
                        np.random.set_state(loaded_numpy_state)
                        # Copy task-local RNGs/configuration, but share the prepared dataset in RAM.
                        task = deepcopy(prepared_task, {id(prepared_task.dataset): prepared_task.dataset})
                        adapter.set_dim(dim)
                        adapter.mteb_model_meta = ModelMeta.create_empty(overwrites={
                            "name": f"local/{directory.name}", "revision": f"epoch-{epoch}-dim-{dim}",
                            "embed_dim": dim, "max_tokens": max_length,
                            "modalities": ["text"], "similarity_fn_name": "cosine"})
                        # Recompute scores for each dimension/epoch; reuse data and full embeddings.
                        # None selects serial dataset loading; num_proc=0 is invalid for datasets.
                        with torch.random.fork_rng(devices=devices):
                            model_result = mteb.evaluate(adapter, tasks=[task], cache=None, overwrite_strategy="always",
                                                         co2_tracker=False, raise_error=True, num_proc=None,
                                                         encode_kwargs={"batch_size": batch_size})
                        key = f"dim_{dim}"
                        results["scores"].setdefault(key, {}).update({
                            result.task_name: result.get_score() for result in model_result.task_results})
                        raw = model_result.model_dump(mode="json")
                        if key not in raw_by_dim:
                            raw_by_dim[key] = raw
                        else:
                            raw_by_dim[key]["task_results"].extend(raw["task_results"])
                        raw_path = raw_dir / key / "results.json"
                        # Save each finished task so a later failure does not discard its raw scores.
                        write_json(raw_path, raw_by_dim[key])
                        results["raw_results"][key] = str(raw_path.relative_to(directory))
                        write_eval_progress(directory, results)
                        print(f"{task_name} | dim={dim} | {results['metrics'][task_name]}="
                              f"{format_score(results['scores'][key].get(task_name))}", flush=True)
                    # Save the completed task and cumulative table before loading the next task.
                    results["completed_tasks"].append(task_name)
                    if len(results["completed_tasks"]) == len(names):
                        results["status"] = "complete"
                        results["eval_seconds"] = round(perf_counter() - eval_start, 2)
                    summary = write_eval_progress(directory, results)
                    print(f"Task complete: {task_name} "
                          f"({len(results['completed_tasks'])}/{len(names)}). "
                          f"Summary updated: {directory / 'summary.txt'}", flush=True)
                    print(summary, flush=True)
                finally:
                    adapter.clear_cache()
                    if task is not None:
                        task.unload_data()
                    if prepared_task is not None:
                        prepared_task.unload_data()

    finally:
        model.train(was_training)
        random.setstate(python_state)
        np.random.set_state(numpy_state)
    eval_seconds = results.get("eval_seconds")
    if eval_seconds is None:
        eval_seconds = round(perf_counter() - eval_start, 2)
        results["eval_seconds"] = eval_seconds
    if results.get("overall_x100"):
        overall_line = " | ".join(
            f"dim_{dim}={_format_x100(results['overall_x100'].get(f'dim_{dim}'))}" for dim in dims
        )
        print(f"\nOverall ({len(results['completed_tasks'])} tasks, scale x100): {overall_line}", flush=True)
    print(f"Total eval time: {format_duration(eval_seconds)}", flush=True)
    print(f"MTEB results: {directory / 'result.json'}")
    print(f"All epochs: {directory / 'summary_all_epochs.txt'} | CSV: {directory / 'results.csv'}")
    return json_safe(results)


@offline_evaluation
def evaluate(checkpoint_dir=None, *, method="mrl", model_name=None, model_key=None,
             matryoshka_dims=None, device=None, output_dir=None, pooling=None,
             eval_tasks=None, eval_splits=None, eval_languages=None,
             eval_batch_size=64, eval_max_length=256, seed=42, eval_data_dir=None,
             eval_precision="auto"):
    eval_data_dir = eval_data_dir or DEFAULT_EVAL_DATA_DIR
    if eval_tasks is None:
        eval_tasks = DEFAULT_EVAL_TASKS
    if not eval_tasks:
        raise ValueError("Provide --eval_tasks with the selected MTEB task names.")
    require_local_tasks(eval_data_dir, eval_tasks, eval_splits or ["test"], eval_languages or ["eng"], seed)
    checkpoint = Path(checkpoint_dir).expanduser().resolve() if checkpoint_dir else None
    config_path = checkpoint / "training_config.json" if checkpoint else None
    configuration = json.loads(config_path.read_text()) if config_path and config_path.is_file() else {}
    if checkpoint and (checkpoint / "spec_config.json").is_file():
        from SpecMRL.model import SpecTextModel

        if pooling not in {None, "mean"}:
            raise ValueError("SpecMRL checkpoints require mean pooling.")
        model = SpecTextModel.from_pretrained(checkpoint)
        source = str(checkpoint)
        pooling = model.embedding_pooling
    elif method == "spec_mrl" or configuration.get("loss_type") == "spec_mrl":
        raise ValueError("SpecMRL evaluation requires a checkpoint with spec_config.json and projection state.")
    elif checkpoint and (checkpoint / "flagmrl3_config.json").is_file():
        from FlagMRL3.model import FlagMRL3TextModel

        model = FlagMRL3TextModel.from_pretrained(checkpoint, local_files_only=True)
        source = str(checkpoint)
        pooling = pooling or model.embedding_pooling
        if matryoshka_dims is None:
            matryoshka_dims = model.basis.m_dims
    elif (checkpoint and method == "flag_mrl_3") or configuration.get("method") == "flag_mrl_3":
        raise ValueError("FlagMRL-3 evaluation requires a checkpoint with flagmrl3_config.json and flagmrl3_basis.pt.")
    else:
        if not checkpoint and not model_name:
            if not model_key:
                raise ValueError("Provide a checkpoint, model_name, or model_key.")
            from MRL.config import MODEL_CONFIGS

            model_name = MODEL_CONFIGS[model_key]["model_name"]
        source = resolve_local_model(str(checkpoint) if checkpoint else model_name)
        model = AutoModel.from_pretrained(
            source, local_files_only=True, trust_remote_code=True, use_kernels=False)
        pooling = pooling or configuration.get("pooling", "mean")
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("Tokenizer needs a pad token or EOS token for batching.")
        tokenizer.pad_token = tokenizer.eos_token
    dims = evaluation_dims(model.config.hidden_size, matryoshka_dims if matryoshka_dims is not None
                           else configuration.get("matryoshka_dims"))
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model.to(device=device, dtype=torch.float32).eval()
    model.embedding_pooling = pooling
    output_dir = output_dir or checkpoint or Path("results") / "original" / (model_key or Path(source).name)
    return evaluate_model(model, tokenizer, dims, output_dir, eval_tasks=eval_tasks,
                          eval_splits=eval_splits, eval_languages=eval_languages,
                          batch_size=eval_batch_size, max_length=eval_max_length, pooling=pooling, seed=seed,
                          eval_data_dir=eval_data_dir, eval_precision=eval_precision)


def main(method="mrl", argv=None):
    from MRL.config import MODEL_CONFIGS

    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint_dir")
    source.add_argument("--model_name", help="Downloaded encoder directory or supported repo ID (offline only)")
    source.add_argument("--model_key", choices=list(MODEL_CONFIGS))
    parser.add_argument("--matryoshka_dims", nargs="+", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--pooling", choices=["cls", "mean", "last_token"], default=None)
    parser.add_argument("--seed", type=int, default=42)
    add_eval_args(parser)
    args = parser.parse_args(argv)
    validate_eval_args(args)
    return evaluate(method=method, **vars(args))
