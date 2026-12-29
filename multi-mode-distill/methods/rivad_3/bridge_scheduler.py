"""Information-Theoretic Bridge Decomposition & Soft Mode Mixing scheduler (RIVAD-3)."""

from __future__ import annotations

import json
import math
import os
import random
import time
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from common.checkpoints import append_json
from common.modeling import align_vocab_logits
from common.utils import print_rank, save_rank
from data_utils.lm_datasets import _pack_example
from methods.rivad.losses import align_response_logits
from methods.rivad.on_policy import StudentGenBlockDataset, _extract_base_sample
from methods.rivad.scheduler import teacher_batch_for_response
from methods.rivad_3.arguments import MODES
from methods.rivad_3.self_distill import prepare_self_distill_batches


def _normalize_device(device: torch.device | int | str) -> torch.device:
    if isinstance(device, int):
        return torch.device(f"cuda:{device}")
    return torch.device(device)


def _unwrap_module(model: nn.Module) -> nn.Module:
    current = model
    while hasattr(current, "module"):
        current = current.module
    return current


def _is_distributed() -> bool:
    return dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1


def _chunk_list(items: list[Any], chunk_size: int) -> list[list[Any]]:
    return [items[i : i + chunk_size] for i in range(0, len(items), chunk_size)]


def _align_count_for_dp(requested: int, available: int, dp_world_size: int, label: str) -> int:
    if available < dp_world_size:
        raise ValueError(
            f"{label} requires at least {dp_world_size} samples (one per GPU rank), got {available}"
        )
    count = min(int(requested), int(available))
    if dp_world_size > 1:
        count = max(dp_world_size, (count // dp_world_size) * dp_world_size)
    return count


def _collate_canonical_indices(dataset, indices: list[int]):
    items = [dataset[idx] for idx in indices]
    return dataset.collate(items)


def _pack_rollout_pairs(
    pairs: list[tuple[list[int], list[int]]],
    base_dataset,
    tokenizer,
    self_distill_metas: list[tuple[Any, Any]] | None = None,
) -> list[dict[str, Any]]:
    eos_id = getattr(tokenizer, "eos_token_id", None)
    packed_samples: list[dict[str, Any]] = []
    for row_idx, (p_ids, r_ids) in enumerate(pairs):
        if not r_ids and eos_id is not None:
            r_ids = [eos_id]
        packed = _pack_example(
            p_ids,
            r_ids,
            base_dataset.max_length,
            base_dataset.max_prompt_length,
            response="",
            marker_count=0,
        )
        if self_distill_metas is not None:
            steps, record = self_distill_metas[row_idx]
            packed["self_distill_steps"] = steps
            packed["self_distill_record"] = record
        packed_samples.append(packed)
    return packed_samples


def allocate_block_steps(weights: dict[str, float], block_steps: int) -> dict[str, int]:
    """Allocate integer step counts summing exactly to block_steps via largest-remainder rounding."""
    if int(block_steps) < 1:
        raise ValueError(f"block_steps must be >= 1, got {block_steps}")
    total_steps = int(block_steps)

    clean_weights: dict[str, float] = {}
    for mode in MODES:
        val = float(weights.get(mode, 0.0))
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"Weight for mode {mode!r} must be finite and >= 0, got {val}")
        clean_weights[mode] = val

    weight_sum = sum(clean_weights.values())
    if weight_sum <= 0.0:
        raise ValueError(f"Sum of mode weights must be > 0, got {weight_sum}")

    norm_weights = {mode: clean_weights[mode] / weight_sum for mode in MODES}
    quotas = {mode: norm_weights[mode] * total_steps for mode in MODES}
    counts = {mode: int(math.floor(quotas[mode])) for mode in MODES}
    remainder = total_steps - sum(counts.values())

    if remainder > 0:
        order = sorted(
            MODES,
            key=lambda m: (quotas[m] - counts[m], norm_weights[m], -MODES.index(m)),
            reverse=True,
        )
        for mode in order[:remainder]:
            counts[mode] += 1
    return counts


def interleave_step_modes(step_counts: dict[str, int]) -> list[str]:
    """Produce a smooth proportionally interleaved step mode sequence (deficit/Bresenham)."""
    remaining: dict[str, int] = {}
    for mode in MODES:
        val = int(step_counts.get(mode, 0))
        if val < 0:
            raise ValueError(f"Step count for mode {mode!r} must be >= 0, got {val}")
        remaining[mode] = val

    total = sum(remaining.values())
    if total == 0:
        return []

    targets = {mode: remaining[mode] for mode in MODES}
    emitted = dict.fromkeys(MODES, 0)
    plan: list[str] = []
    for t in range(total):
        candidates = [mode for mode in MODES if remaining[mode] > 0]
        picked = max(
            candidates,
            key=lambda m: (
                (t + 1) * (targets[m] / total) - emitted[m],
                targets[m],
                -MODES.index(m),
            ),
        )
        plan.append(picked)
        emitted[picked] += 1
        remaining[picked] -= 1
    return plan


def broadcast_mode(mode: str, device: torch.device | int | str) -> str:
    if not _is_distributed():
        return mode
    routing_device = _normalize_device(device) if dist.get_backend() == "nccl" else torch.device("cpu")
    mode_id = MODES.index(mode) if dist.get_rank() == 0 else 0
    decision = torch.tensor(mode_id, dtype=torch.long, device=routing_device)
    dist.broadcast(decision, src=0)
    return MODES[int(decision.item())]


def broadcast_step_plan(step_plan: list[str], device: torch.device | int | str) -> list[str]:
    if not _is_distributed():
        return list(step_plan)
    routing_device = _normalize_device(device) if dist.get_backend() == "nccl" else torch.device("cpu")
    if dist.get_rank() == 0:
        tensor = torch.tensor([MODES.index(m) for m in step_plan], dtype=torch.long, device=routing_device)
    else:
        tensor = torch.empty(len(step_plan), dtype=torch.long, device=routing_device)
    dist.broadcast(tensor, src=0)
    return [MODES[int(idx)] for idx in tensor.tolist()]


def _chunked_fkl_per_token(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    chunk_tokens: int = 512,
) -> torch.Tensor:
    """Compute non-negative, inf-safe full-vocab Forward KL D_KL(teacher || student) per token.

    Takes aligned [N, V] response logits and returns a float64 1D tensor of length N.
    """
    student_logits, teacher_logits = align_vocab_logits(student_logits, teacher_logits)
    n = student_logits.shape[0]
    if n == 0:
        return torch.zeros(0, dtype=torch.float64, device=student_logits.device)

    step = int(chunk_tokens) if chunk_tokens and int(chunk_tokens) > 0 else n
    out = torch.empty(n, dtype=torch.float64, device=student_logits.device)
    for start in range(0, n, step):
        end = min(n, start + step)
        s = student_logits[start:end]
        t = teacher_logits[start:end]
        inf_mask = torch.isinf(s) | torch.isinf(t)
        log_p = F.log_softmax(t, dim=-1, dtype=torch.float32)
        log_q = F.log_softmax(s, dim=-1, dtype=torch.float32)
        p = F.softmax(t, dim=-1, dtype=torch.float32)
        safe_log_p = torch.where(inf_mask, torch.zeros_like(log_p), log_p)
        safe_log_q = torch.where(inf_mask, torch.zeros_like(log_q), log_q)
        per_tok = torch.where(
            inf_mask, torch.zeros_like(log_p), p * (safe_log_p - safe_log_q)
        ).sum(dim=-1)
        out[start:end] = per_tok.clamp_min(0.0).double()
    return out


def _chunked_ce_sum(
    student_logits: torch.Tensor,
    labels: torch.Tensor,
    chunk_tokens: int = 512,
) -> float:
    """Compute exact sum of cross-entropy over aligned [N, V] response logits in chunks."""
    n = student_logits.shape[0]
    if n == 0:
        return 0.0
    step = int(chunk_tokens) if chunk_tokens and int(chunk_tokens) > 0 else n
    total = 0.0
    for start in range(0, n, step):
        end = min(n, start + step)
        loss_sum = F.cross_entropy(
            student_logits[start:end].float(),
            labels[start:end],
            reduction="sum",
        )
        total += float(loss_sum.item())
    return total


class BridgeDevEvaluator:
    """Estimates (D_off, D_roll, D_oracle_to_s, D_oracle_to_ref) on fixed dev via no-grad forwards."""

    def __init__(
        self,
        args,
        dev_dataset,
        tokenizer,
        dp_rank: int = 0,
        dp_world_size: int = 1,
    ):
        self.args = args
        self.dev_dataset = dev_dataset
        self.tokenizer = tokenizer
        self.dp_rank = int(dp_rank)
        self.dp_world_size = int(dp_world_size)
        self.pad_id = (
            tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        )

        dev_len = len(dev_dataset)
        rng = random.Random(int(args.self_distill_eval_seed))
        all_indices = list(range(dev_len))
        rng.shuffle(all_indices)

        dev_n = _align_count_for_dp(
            args.bridge_dev_size, dev_len, self.dp_world_size, "D_dev"
        )
        self.dev_indices = all_indices[:dev_n]
        self.local_dev_indices = self.dev_indices[self.dp_rank :: self.dp_world_size]

    def _eval_batch_size(self) -> int:
        override = int(getattr(self.args, "bridge_eval_batch_size", 0) or 0)
        if override > 0:
            return override
        eval_bs = int(getattr(self.args, "eval_batch_size", 0) or 0)
        if eval_bs > 0:
            return eval_bs
        return max(1, int(getattr(self.args, "batch_size", 1)))

    def evaluate(
        self,
        model: nn.Module,
        teacher_model: nn.Module,
        student_generator,
        device: torch.device | int | str,
        block_idx: int = 0,
        reference_model: nn.Module | None = None,
    ) -> dict[str, Any]:
        del block_idx
        target_device = _normalize_device(device)
        raw_model = _unwrap_module(model)
        privileged_source = str(getattr(self.args, "privileged_source", "teacher"))
        use_priv_teacher = privileged_source == "teacher"
        ref_source = (
            None
            if use_priv_teacher
            else (_unwrap_module(reference_model) if reference_model is not None else raw_model)
        )
        eval_bs = self._eval_batch_size()
        chunk_tokens = int(getattr(self.args, "bridge_eval_chunk_tokens", 512))
        eval_seed = int(getattr(self.args, "self_distill_eval_seed", 1234))

        canon_kl_sum = 0.0
        canon_ce_sum = 0.0
        canon_tokens = 0.0
        roll_kl_sum = 0.0
        oracle_to_s_kl_sum = 0.0
        oracle_to_ref_kl_sum = 0.0
        ctx_gain_kl_sum = 0.0
        roll_tokens = 0.0
        pos_bridge_samples = 0.0
        eval_samples = 0.0
        local_truncated = 0.0
        local_resp_tokens = 0.0
        eval_gen_seconds = 0.0

        was_training = raw_model.training
        ckpt_flags: list[tuple[nn.Module, bool]] = []
        raw_model.eval()
        for module in raw_model.modules():
            if getattr(module, "gradient_checkpointing", False):
                ckpt_flags.append((module, bool(module.gradient_checkpointing)))
                module.gradient_checkpointing = False

        ref_was_training = False
        ref_ckpt_flags: list[tuple[nn.Module, bool]] = []
        if ref_source is not None and ref_source is not raw_model:
            ref_was_training = ref_source.training
            ref_source.eval()
            for module in ref_source.modules():
                if getattr(module, "gradient_checkpointing", False):
                    ref_ckpt_flags.append((module, bool(module.gradient_checkpointing)))
                    module.gradient_checkpointing = False

        try:
            # Pass 1: Canonical dev (x, y+) -> D_off = KL(p_T || q_theta), val_canon_ce.
            with torch.no_grad():
                for idx_chunk in _chunk_list(self.local_dev_indices, eval_bs):
                    model_batch, no_model_batch, gen_data, _, _ = _collate_canonical_indices(
                        self.dev_dataset, idx_chunk
                    )
                    self.dev_dataset.move_to_device(
                        model_batch, no_model_batch, gen_data, target_device
                    )
                    t_batch = teacher_batch_for_response(self.args, model_batch)
                    s_out = raw_model(**model_batch, use_cache=False, return_dict=True)
                    t_out = teacher_model(**t_batch, use_cache=False, return_dict=True)
                    s_logits, t_logits, resp_labels = align_response_logits(
                        s_out.logits,
                        no_model_batch["label"],
                        t_out.logits,
                        no_model_batch["label"],
                    )
                    fkl_per_tok = _chunked_fkl_per_token(s_logits, t_logits, chunk_tokens)
                    canon_kl_sum += float(fkl_per_tok.sum().item())
                    canon_ce_sum += _chunked_ce_sum(s_logits, resp_labels, chunk_tokens)
                    canon_tokens += float(resp_labels.numel())
                    del s_out, t_out, s_logits, t_logits, fkl_per_tok

            # Pass 2: 1-shot shared dev rollout (x, y_hat) -> D_roll, D_oracle_to_s, D_oracle_to_ref (Zero-Copy).
            local_prompt_ids: list[list[int]] = []
            local_self_metas: list[tuple[Any, Any]] = []
            for idx in self.local_dev_indices:
                base_sample = _extract_base_sample(self.dev_dataset, idx)
                local_prompt_ids.append(list(base_sample["prompt_ids"]))
                if "self_distill_steps" not in base_sample or "self_distill_record" not in base_sample:
                    raise ValueError(
                        "BridgeDevEvaluator requires canonical self_distill_steps and self_distill_record on dev"
                    )
                local_self_metas.append(
                    (base_sample["self_distill_steps"], base_sample["self_distill_record"])
                )

            gen_started = time.perf_counter()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            rollout_pairs = student_generator.run_sample_prompts(
                model, local_prompt_ids, target_device, do_sample=True
            )
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            eval_gen_seconds = time.perf_counter() - gen_started

            eos_id = getattr(self.tokenizer, "eos_token_id", None)
            max_new_tokens = int(self.args.max_length - self.args.max_prompt_length)
            for _, r_ids in rollout_pairs:
                effective_r = r_ids if r_ids else ([eos_id] if eos_id is not None else [])
                is_truncated = (
                    eos_id is not None
                    and (not effective_r or effective_r[-1] != eos_id)
                    and len(effective_r) >= max_new_tokens
                )
                local_truncated += float(int(is_truncated))
                local_resp_tokens += float(len(effective_r))

            rollout_samples = _pack_rollout_pairs(
                rollout_pairs, self.dev_dataset, self.tokenizer, self_distill_metas=local_self_metas
            )
            rollout_ds = StudentGenBlockDataset(
                rollout_samples, self.pad_id, self.args.model_type, include_self_distill_meta=True
            )

            with torch.no_grad():
                for start in range(0, len(rollout_samples), eval_bs):
                    end = min(len(rollout_samples), start + eval_bs)
                    chunk_samples = rollout_samples[start:end]
                    chunk_sample_ids = self.local_dev_indices[start:end]
                    model_batch, no_model_batch = rollout_ds.collate(chunk_samples)
                    StudentGenBlockDataset.move_to_device(
                        model_batch, no_model_batch, target_device
                    )
                    # Deterministic per-sample RNG keeps each dev item's privileged context consistent.
                    row_rngs = [
                        random.Random(eval_seed + int(sample_id)) for sample_id in chunk_sample_ids
                    ]
                    s_batch, s_meta, ref_batch, ref_meta = prepare_self_distill_batches(
                        self.args, self.tokenizer, model_batch, no_model_batch, row_rngs
                    )
                    if use_priv_teacher:
                        # Privileged Hindsight Teacher p_T^* = p_T(. | x, c, y_hat_<i).
                        # Order forwards so t_out and t_ctx_out are never simultaneously in VRAM.
                        s_out = raw_model(**s_batch, use_cache=False, return_dict=True)
                        t_out = teacher_model(
                            **teacher_batch_for_response(self.args, s_batch),
                            use_cache=False,
                            return_dict=True,
                        )
                        s_logits, t_logits_s, s_resp_labels = align_response_logits(
                            s_out.logits, s_meta["label"], t_out.logits, s_meta["label"]
                        )
                        del s_out, t_out
                        roll_per_tok = _chunked_fkl_per_token(s_logits, t_logits_s, chunk_tokens)

                        t_ctx_out = teacher_model(
                            **teacher_batch_for_response(self.args, ref_batch),
                            use_cache=False,
                            return_dict=True,
                        )
                        t_ctx_mask = ref_meta["label"] != -100
                        if not torch.equal(s_resp_labels, ref_meta["label"][t_ctx_mask]):
                            raise ValueError(
                                "Student and privileged teacher response token IDs differ"
                            )
                        t_ctx_logits = t_ctx_out.logits[t_ctx_mask]
                        del t_ctx_out

                        priv_per_tok = _chunked_fkl_per_token(
                            s_logits, t_ctx_logits, chunk_tokens
                        )
                        ctx_gain_per_tok = _chunked_fkl_per_token(
                            t_logits_s, t_ctx_logits, chunk_tokens
                        )

                        roll_kl_sum += float(roll_per_tok.sum().item())
                        oracle_to_s_kl_sum += float(priv_per_tok.sum().item())
                        ctx_gain_kl_sum += float(ctx_gain_per_tok.sum().item())
                        roll_tokens += float(roll_per_tok.numel())

                        row_lengths = (s_meta["label"] != -100).sum(dim=-1).tolist()
                        cursor = 0
                        for length in row_lengths:
                            length_int = int(length)
                            if length_int > 0:
                                sample_priv_kl = float(
                                    priv_per_tok[cursor : cursor + length_int].mean().item()
                                )
                                sample_roll_kl = float(
                                    roll_per_tok[cursor : cursor + length_int].mean().item()
                                )
                                if sample_priv_kl > sample_roll_kl:
                                    pos_bridge_samples += 1.0
                                eval_samples += 1.0
                                cursor += length_int
                        del (
                            s_logits,
                            t_logits_s,
                            t_ctx_logits,
                            roll_per_tok,
                            priv_per_tok,
                            ctx_gain_per_tok,
                        )
                    else:
                        # Order forwards so t_out and t_ctx_out are never simultaneously in GPU memory.
                        s_out = raw_model(**s_batch, use_cache=False, return_dict=True)
                        t_batch = teacher_batch_for_response(self.args, s_batch)
                        t_out = teacher_model(**t_batch, use_cache=False, return_dict=True)
                        s_logits, t_logits_s, _ = align_response_logits(
                            s_out.logits, s_meta["label"], t_out.logits, s_meta["label"]
                        )
                        roll_per_tok = _chunked_fkl_per_token(s_logits, t_logits_s, chunk_tokens)
                        del t_out, t_logits_s

                        # Symmetric Oracle Privileged Teacher p_T^* = p_T(. | x, c, y_hat_<i).
                        ref_out = ref_source(**ref_batch, use_cache=False, return_dict=True)
                        t_ctx_batch = teacher_batch_for_response(self.args, ref_batch)
                        t_ctx_out = teacher_model(**t_ctx_batch, use_cache=False, return_dict=True)
                        s_logits_ctx, t_ctx_logits_s, _ = align_response_logits(
                            s_out.logits, s_meta["label"], t_ctx_out.logits, ref_meta["label"]
                        )
                        ref_logits_ctx, t_ctx_logits_r, _ = align_response_logits(
                            ref_out.logits, ref_meta["label"], t_ctx_out.logits, ref_meta["label"]
                        )
                        oracle_to_s_per_tok = _chunked_fkl_per_token(
                            s_logits_ctx, t_ctx_logits_s, chunk_tokens
                        )
                        oracle_to_ref_per_tok = _chunked_fkl_per_token(
                            ref_logits_ctx, t_ctx_logits_r, chunk_tokens
                        )

                        roll_kl_sum += float(roll_per_tok.sum().item())
                        oracle_to_s_kl_sum += float(oracle_to_s_per_tok.sum().item())
                        oracle_to_ref_kl_sum += float(oracle_to_ref_per_tok.sum().item())
                        roll_tokens += float(roll_per_tok.numel())

                        row_lengths = (s_meta["label"] != -100).sum(dim=-1).tolist()
                        cursor = 0
                        for length in row_lengths:
                            length_int = int(length)
                            if length_int > 0:
                                sample_o2s_kl = float(
                                    oracle_to_s_per_tok[cursor : cursor + length_int].mean().item()
                                )
                                sample_o2r_kl = float(
                                    oracle_to_ref_per_tok[cursor : cursor + length_int].mean().item()
                                )
                                if sample_o2s_kl > sample_o2r_kl:
                                    pos_bridge_samples += 1.0
                                eval_samples += 1.0
                                cursor += length_int
                        del (
                            s_out,
                            ref_out,
                            t_ctx_out,
                            s_logits,
                            s_logits_ctx,
                            t_ctx_logits_s,
                            ref_logits_ctx,
                            t_ctx_logits_r,
                            roll_per_tok,
                            oracle_to_s_per_tok,
                            oracle_to_ref_per_tok,
                        )
        finally:
            if ref_source is not None and ref_source is not raw_model:
                for module, flag in ref_ckpt_flags:
                    module.gradient_checkpointing = flag
                ref_source.train(ref_was_training)
            for module, flag in ckpt_flags:
                module.gradient_checkpointing = flag
            raw_model.train(was_training)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        stats = torch.tensor(
            [
                canon_kl_sum,
                canon_ce_sum,
                canon_tokens,
                roll_kl_sum,
                oracle_to_s_kl_sum,
                oracle_to_ref_kl_sum,
                ctx_gain_kl_sum,
                roll_tokens,
                pos_bridge_samples,
                eval_samples,
                local_truncated,
                local_resp_tokens,
            ],
            dtype=torch.float64,
            device=target_device,
        )
        if _is_distributed():
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)

        (
            g_canon_kl_sum,
            g_canon_ce_sum,
            g_canon_tokens,
            g_roll_kl_sum,
            g_oracle_to_s_kl_sum,
            g_oracle_to_ref_kl_sum,
            g_ctx_gain_kl_sum,
            g_roll_tokens,
            g_pos_bridge_samples,
            g_eval_samples,
            g_truncated,
            g_resp_tokens,
        ) = [float(x) for x in stats.tolist()]

        if g_canon_tokens <= 0.0:
            raise ValueError("BridgeDevEvaluator found no valid canonical response tokens")
        if g_roll_tokens <= 0.0:
            raise ValueError("BridgeDevEvaluator found no valid rollout response tokens")

        d_off = g_canon_kl_sum / g_canon_tokens
        val_canon_ce = g_canon_ce_sum / g_canon_tokens
        d_roll = g_roll_kl_sum / g_roll_tokens
        d_oracle_to_s = g_oracle_to_s_kl_sum / g_roll_tokens
        d_oracle_to_ref = 0.0 if use_priv_teacher else g_oracle_to_ref_kl_sum / g_roll_tokens
        d_ctx_gain = g_ctx_gain_kl_sum / g_roll_tokens if use_priv_teacher else 0.0
        for name, val in (
            ("d_off", d_off),
            ("val_canon_ce", val_canon_ce),
            ("d_roll", d_roll),
            ("d_oracle_to_s", d_oracle_to_s),
            ("d_oracle_to_ref", d_oracle_to_ref),
            ("d_ctx_gain", d_ctx_gain),
        ):
            if not math.isfinite(val):
                raise FloatingPointError(f"Non-finite bridge metric {name}={val}")

        delta_bridge = d_ctx_gain if use_priv_teacher else (d_oracle_to_s - d_oracle_to_ref)
        denom_samples = max(1.0, g_eval_samples)
        dev_total = float(len(self.dev_indices))
        return {
            "d_off": d_off,
            "val_canon_ce": val_canon_ce,
            "d_roll": d_roll,
            "d_oracle_to_s": d_oracle_to_s,
            "d_oracle_to_ref": d_oracle_to_ref,
            "d_ctx_gain": d_ctx_gain,
            "delta_bridge": delta_bridge,
            "privileged_source": privileged_source,
            "bridge_positive_sample_ratio": g_pos_bridge_samples / denom_samples,
            "dev_truncation_rate": g_truncated / max(1.0, dev_total),
            "dev_avg_resp_tokens": g_resp_tokens / max(1.0, dev_total),
            "dev_size": int(len(self.dev_indices)),
            "eval_gen_seconds": float(eval_gen_seconds),
        }


class BridgeSoftScheduler:
    """Two-tier Information-Theoretic Bridge Decomposition scheduler with EMA soft mixing."""

    MODES = MODES

    def __init__(
        self,
        ema_lambda: float = 0.6,
        gamma: float = 3.0,
        eps: float = 1e-8,
        hard_switch: bool = False,
        disable_bridge_gate: bool = False,
        privileged_source: str = "teacher",
    ):
        if not math.isfinite(ema_lambda) or not (0.0 < ema_lambda <= 1.0):
            raise ValueError("ema_lambda must be finite and in (0, 1]")
        if not math.isfinite(gamma) or gamma <= 0.0:
            raise ValueError("gamma must be finite and > 0")
        if not math.isfinite(eps) or eps <= 0.0:
            raise ValueError("eps must be finite and > 0")
        if privileged_source not in ("teacher", "student"):
            raise ValueError(f"privileged_source must be 'teacher' or 'student', got {privileged_source!r}")

        self.ema_lambda = float(ema_lambda)
        self.gamma = float(gamma)
        self.eps = float(eps)
        self.hard_switch = bool(hard_switch)
        self.disable_bridge_gate = bool(disable_bridge_gate)
        self.privileged_source = privileged_source

        self.weights: dict[str, float] = {
            "off_policy": 1.0,
            "self_distill": 0.0,
            "on_policy": 0.0,
        }
        self.has_prev_weights = False
        self.step_counts = dict.fromkeys(MODES, 0)
        self.block_counts = dict.fromkeys(MODES, 0)
        self.active_block_counts = dict.fromkeys(MODES, 0)

    def record_warmup_block(self):
        self.weights = {"off_policy": 1.0, "self_distill": 0.0, "on_policy": 0.0}
        self.has_prev_weights = True
        self.block_counts["off_policy"] += 1
        self.active_block_counts["off_policy"] += 1

    def record_step(self, mode: str):
        if mode not in self.step_counts:
            raise ValueError(f"Unknown distillation mode: {mode}")
        self.step_counts[mode] += 1

    def decide_block_allocation(
        self, metrics: dict[str, float], block_steps: int
    ) -> tuple[list[str], dict[str, Any]]:
        if int(block_steps) < 1:
            raise ValueError(f"block_steps must be >= 1, got {block_steps}")
        required = (
            ("d_off", "d_roll", "d_oracle_to_s", "d_ctx_gain")
            if self.privileged_source == "teacher"
            else ("d_off", "d_roll", "d_oracle_to_s", "d_oracle_to_ref")
        )
        for key in required:
            if key not in metrics:
                raise ValueError(f"Missing bridge metric {key!r}")
            if not math.isfinite(float(metrics[key])):
                raise FloatingPointError(f"Non-finite bridge metric {key!r}: {metrics[key]}")

        d_off = float(metrics["d_off"])
        d_roll = float(metrics["d_roll"])
        d_oracle_to_s = float(metrics["d_oracle_to_s"])

        # Tier 1: Direct support discrepancy weighting across canonical vs rollout support.
        a_off = max(d_off, 0.0) ** self.gamma
        a_roll = max(d_roll, 0.0) ** self.gamma
        if a_off + a_roll <= self.eps:
            raw_w_off = 0.5
        else:
            raw_w_off = a_off / (a_off + a_roll)
        raw_w_roll = 1.0 - raw_w_off

        # Tier 2: Hindsight information gain (teacher) or symmetric oracle bridge (student).
        if self.privileged_source == "teacher":
            d_ctx_gain = float(metrics["d_ctx_gain"])
            delta_bridge = d_ctx_gain
            rho_bridge = (
                0.5
                if self.disable_bridge_gate
                else min(1.0, max(0.0, d_ctx_gain / (d_oracle_to_s + self.eps)))
            )
        else:
            d_oracle_to_ref = float(metrics["d_oracle_to_ref"])
            delta_bridge = d_oracle_to_s - d_oracle_to_ref
            rho_bridge = (
                0.5
                if self.disable_bridge_gate
                else min(1.0, max(0.0, delta_bridge / (d_oracle_to_s + self.eps)))
            )

        raw_weights = {
            "off_policy": raw_w_off,
            "self_distill": raw_w_roll * rho_bridge,
            "on_policy": raw_w_roll * (1.0 - rho_bridge),
        }

        if self.has_prev_weights:
            smoothed = {
                m: (1.0 - self.ema_lambda) * self.weights[m] + self.ema_lambda * raw_weights[m]
                for m in MODES
            }
        else:
            smoothed = dict(raw_weights)
        w_sum = sum(smoothed.values())
        smoothed = {m: smoothed[m] / w_sum for m in MODES}
        self.weights = smoothed
        self.has_prev_weights = True

        if self.hard_switch:
            selected = max(MODES, key=lambda m: (self.weights[m], -MODES.index(m)))
            step_allocation = {m: (int(block_steps) if m == selected else 0) for m in MODES}
            step_plan = [selected] * int(block_steps)
            reason = "bridge_hard_switch"
        else:
            step_allocation = allocate_block_steps(self.weights, int(block_steps))
            step_plan = interleave_step_modes(step_allocation)
            reason = (
                "bridge_soft_mix_no_gate" if self.disable_bridge_gate else "bridge_soft_mix"
            )

        dominant = max(MODES, key=lambda m: (step_allocation[m], self.weights[m], -MODES.index(m)))
        self.block_counts[dominant] += 1
        for mode in MODES:
            if step_allocation[mode] > 0:
                self.active_block_counts[mode] += 1

        info = {
            "selected_mode": dominant,
            "reason": reason,
            "weights": {m: float(self.weights[m]) for m in MODES},
            "raw_weights": {m: float(raw_weights[m]) for m in MODES},
            "step_allocation": {m: int(step_allocation[m]) for m in MODES},
            "rho_bridge": float(rho_bridge),
            "delta_bridge": float(delta_bridge),
            "block_counts": self.block_counts.copy(),
            "active_block_counts": self.active_block_counts.copy(),
            "step_counts": self.step_counts.copy(),
        }
        return step_plan, info


def run_bridge_block_decision(
    args,
    model: nn.Module,
    teacher_model: nn.Module,
    student_generator,
    dev_evaluator: BridgeDevEvaluator,
    scheduler: BridgeSoftScheduler,
    device: torch.device | int | str,
    global_step: int,
    block_idx: int,
    block_steps: int,
    dp_rank: int = 0,
    reference_model: nn.Module | None = None,
) -> tuple[list[str], dict[str, Any]]:
    """Evaluate (D_off, D_roll, D_oracle_to_s, D_oracle_to_ref) on dev, allocate steps, broadcast plan."""
    decision_started = time.perf_counter()

    metrics = dev_evaluator.evaluate(
        model=model,
        teacher_model=teacher_model,
        student_generator=student_generator,
        device=device,
        block_idx=block_idx,
        reference_model=reference_model,
    )
    step_plan, decision_log = scheduler.decide_block_allocation(metrics, block_steps=block_steps)
    step_plan = broadcast_step_plan(step_plan, device)

    step_allocation = {m: step_plan.count(m) for m in MODES}
    selected_mode = max(
        MODES, key=lambda m: (step_allocation[m], decision_log["weights"][m], -MODES.index(m))
    )
    decision_log["step_allocation"] = step_allocation
    decision_log["selected_mode"] = selected_mode
    decision_log["global_step"] = int(global_step)
    decision_log["block_idx"] = int(block_idx)
    decision_log["block_steps"] = int(block_steps)
    decision_log["decision_seconds"] = time.perf_counter() - decision_started
    decision_log.update(metrics)

    w = decision_log["weights"]
    if metrics.get("privileged_source", scheduler.privileged_source) == "teacher":
        priv_str = (
            f"d_priv={metrics['d_oracle_to_s']:.4f} | d_ctx={metrics['d_ctx_gain']:.4f}"
        )
    else:
        priv_str = (
            f"d_o2s={metrics['d_oracle_to_s']:.4f} | d_o2r={metrics['d_oracle_to_ref']:.4f}"
        )
    summary_line = (
        f"bridge | block: {block_idx} | step: {global_step}"
        f" | w=(off={w['off_policy']:.3f}, self={w['self_distill']:.3f}, on={w['on_policy']:.3f})"
        f" | alloc=(off={step_allocation['off_policy']}, self={step_allocation['self_distill']}, on={step_allocation['on_policy']})"
        f" | d_off={metrics['d_off']:.4f} | d_roll={metrics['d_roll']:.4f}"
        f" | {priv_str}"
        f" | rho={decision_log['rho_bridge']:.3f} | pos_frac={metrics['bridge_positive_sample_ratio']:.3f}"
        f" | val_ce={metrics['val_canon_ce']:.4f} | time={decision_log['decision_seconds']:.2f}s"
    )
    sched_log = "scheduler | " + json.dumps(decision_log, sort_keys=True, allow_nan=False)
    print_rank(summary_line)
    print_rank(sched_log)
    if args.save and (not _is_distributed() or dp_rank == 0):
        save_rank(summary_line, os.path.join(args.save, "log.txt"))
        save_rank(sched_log, os.path.join(args.save, "log.txt"))
        append_json(os.path.join(args.save, "scheduler.jsonl"), decision_log)
    return step_plan, decision_log
