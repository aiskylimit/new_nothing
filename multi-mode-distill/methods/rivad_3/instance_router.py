"""3-Regime Teacher x Student Instance Routing for RIVAD-3.

Partitions every training prompt in a rollout block into three disjoint regimes:
  1. `on_policy`:    teacher_correct=True,  student_valid=True  -> p_T(. | x, y_hat)
  2. `off_policy`:   teacher_correct=True,  student_valid=False -> p_T(. | x, y_teacher)
  3. `self_distill`: teacher_correct=False -> Privileged teacher p_T*(. | x, hint, r)
     - sub-regime `priv_on_student`: r = y_hat   when student_valid=True
     - sub-regime `priv_on_sft`:     r = y_sft   when student_valid=False
"""

from __future__ import annotations

import math
import multiprocessing
import os
import random
import time
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.data import Dataset

from common.batching import pack_trajectories
from common.checkpoints import append_json
from data_utils.step_splitting import split_text_steps
from methods.rivad.losses import get_distil_loss, resolve_loss_type
from methods.rivad.on_policy import _clip_text, _extract_base_sample
from methods.rivad.scheduler import teacher_batch_for_response
from methods.rivad.self_distill import render_context_prompt
from methods.rivad_3.arguments import DEFAULT_ANSWER_HINT_TEMPLATE, MODES
from methods.rivad_3.pad_loss import pad_opd_loss
from methods.rivad_3.self_distill import _fit_reference_prompt, select_context_step_indices
from tools.ensure_math_boxed import extract_last_boxed
from tools.verify_teacher_ultrainteract import (
    _load_math_verify,
    _normalize_boxed,
    _parse_boxed,
    _safe_verify,
)


def _get_teacher_response_text(record: dict[str, Any]) -> str:
    val = record.get("output") or record.get("response") or record.get("generated_text") or ""
    if isinstance(val, list):
        val = val[0] if val else ""
    return val if isinstance(val, str) else ""


def _get_original_response_text(record: dict[str, Any]) -> str:
    val = record.get("original_response") or ""
    return val if isinstance(val, str) else ""


def _verify_pair_worker(
    task: tuple[int, str, str, int, bool]
) -> tuple[int, bool]:
    """Picklable worker checking symbolic equivalence of two extracted \\boxed{} strings."""
    idx, pred_boxed, gold_boxed, timeout, allow_string_fallback = task
    if _normalize_boxed(pred_boxed) == _normalize_boxed(gold_boxed):
        return idx, True
    parse_fn, verify_fn, gold_config, pred_config, _ = _load_math_verify(
        allow_string_fallback=allow_string_fallback
    )
    if parse_fn is None or verify_fn is None:
        return idx, False
    gold_parsed = _parse_boxed(gold_boxed, parse_fn, gold_config, timeout, is_gold=True)
    pred_parsed = _parse_boxed(pred_boxed, parse_fn, pred_config, timeout, is_gold=False)
    return idx, _safe_verify(verify_fn, gold_parsed, pred_parsed, timeout)


def verify_dataset_teacher_correctness(
    raw_records: list[dict[str, Any]],
    dp_rank: int,
    dp_world_size: int,
    device,
    num_workers: int = 8,
    timeout: int = 2,
    allow_string_fallback: bool = True,
) -> tuple[list[bool], dict[str, Any]]:
    """Grade teacher canonical outputs against SFT gold answers on \\boxed{...}.

    Runs once on rank 0 at startup and broadcasts a uint8 flag tensor to all ranks.
    """
    started = time.perf_counter()
    total = len(raw_records)
    flags: list[bool] = [True] * total
    stats: dict[str, Any] = {
        "disabled": False,
        "total": total,
        "teacher_correct": 0,
        "teacher_wrong": 0,
        "teacher_no_boxed": 0,
        "gold_no_boxed": 0,
        "fast_matched": 0,
        "symbolic_checked": 0,
        "symbolic_matched": 0,
        "teacher_accuracy": 1.0,
        "regime3_ratio": 0.0,
        "verifier_backend": "none",
        "seconds": 0.0,
    }

    if total == 0:
        return flags, stats

    if dp_rank == 0:
        symbolic_tasks: list[tuple[int, str, str, int, bool]] = []
        gold_no_boxed = 0
        teacher_no_boxed = 0
        fast_matched = 0

        for idx, record in enumerate(raw_records):
            gold_boxed = extract_last_boxed(_get_original_response_text(record))
            if gold_boxed is None:
                # Non-math or unboxed gold: conservatively keep as teacher_correct=True.
                flags[idx] = True
                gold_no_boxed += 1
                continue
            teacher_boxed = extract_last_boxed(_get_teacher_response_text(record))
            if teacher_boxed is None:
                flags[idx] = False
                teacher_no_boxed += 1
                continue
            if _normalize_boxed(teacher_boxed) == _normalize_boxed(gold_boxed):
                flags[idx] = True
                fast_matched += 1
                continue
            flags[idx] = False
            symbolic_tasks.append((idx, teacher_boxed, gold_boxed, int(timeout), allow_string_fallback))

        symbolic_matched = 0
        backend = "fast_string_only"
        if symbolic_tasks:
            _, _, _, _, backend = _load_math_verify(allow_string_fallback=allow_string_fallback)
            if num_workers > 1 and len(symbolic_tasks) >= 32:
                ctx = multiprocessing.get_context("spawn")
                with ctx.Pool(processes=int(num_workers)) as pool:
                    results = pool.imap_unordered(_verify_pair_worker, symbolic_tasks, chunksize=16)
                    for idx, ok in results:
                        flags[idx] = bool(ok)
                        if ok:
                            symbolic_matched += 1
            else:
                for task in symbolic_tasks:
                    idx, ok = _verify_pair_worker(task)
                    flags[idx] = bool(ok)
                    if ok:
                        symbolic_matched += 1

        correct_count = sum(1 for flag in flags if flag)
        wrong_count = total - correct_count
        stats.update(
            {
                "teacher_correct": int(correct_count),
                "teacher_wrong": int(wrong_count),
                "teacher_no_boxed": int(teacher_no_boxed),
                "gold_no_boxed": int(gold_no_boxed),
                "fast_matched": int(fast_matched),
                "symbolic_checked": int(len(symbolic_tasks)),
                "symbolic_matched": int(symbolic_matched),
                "teacher_accuracy": correct_count / max(1, total),
                "regime3_ratio": wrong_count / max(1, total),
                "verifier_backend": backend,
                "seconds": time.perf_counter() - started,
            }
        )

    if dist.is_available() and dist.is_initialized() and dp_world_size > 1:
        flag_tensor = torch.tensor(
            [1 if f else 0 for f in flags], dtype=torch.uint8, device=device
        )
        dist.broadcast(flag_tensor, src=0)
        flags = [bool(x) for x in flag_tensor.cpu().tolist()]

    return flags, stats


def _answers_match_fast_or_symbolic(
    pred_boxed: str,
    gold_boxed: str,
    timeout: int = 2,
    allow_string_fallback: bool = True,
) -> bool:
    if _normalize_boxed(pred_boxed) == _normalize_boxed(gold_boxed):
        return True
    parse_fn, verify_fn, gold_config, pred_config, _ = _load_math_verify(
        allow_string_fallback=allow_string_fallback
    )
    if parse_fn is None or verify_fn is None:
        return False
    gold_parsed = _parse_boxed(gold_boxed, parse_fn, gold_config, timeout, is_gold=True)
    pred_parsed = _parse_boxed(pred_boxed, parse_fn, pred_config, timeout, is_gold=False)
    return _safe_verify(verify_fn, gold_parsed, pred_parsed, timeout)


def _build_privileged_prompt(
    args,
    tokenizer,
    record: dict[str, Any],
    steps: list[str],
    gold_boxed: str | None,
    student_prompt: list[int],
    response_len: int,
    rng: random.Random,
) -> tuple[list[int], int]:
    """Construct privileged teacher prompt IDs within teacher token budget.

    Falls back cleanly to `(list(student_prompt), 0)` if hint/steps cannot fit.
    """
    budget = min(int(args.t_max_prompt_length), int(args.t_max_length) - int(response_len))
    if budget <= 0:
        return list(student_prompt), 0

    context_mode = getattr(args, "instance_priv_context_mode", "answer_hint")
    keep_final_step = bool(getattr(args, "self_distill_keep_final_step", False))
    hint_template = getattr(args, "instance_answer_hint_template", DEFAULT_ANSWER_HINT_TEMPLATE)

    if context_mode == "answer_hint" and gold_boxed is not None:
        hint_text = hint_template.format(answer=gold_boxed)
        hint_tokens = len(tokenizer.encode(hint_text, add_special_tokens=False))
        rendered = render_context_prompt(record, tokenizer, hint_text, template="{context}")
        ref_ids = tokenizer.encode(rendered, add_special_tokens=False)
        if len(ref_ids) <= budget:
            return ref_ids, hint_tokens
        return list(student_prompt), 0

    # `sft_steps`, `answer_plus_steps`, or fallback from `answer_hint` when gold_boxed is None.
    selected_indices = select_context_step_indices(
        steps,
        float(getattr(args, "self_distill_context_drop_ratio", 0.4)),
        rng,
        keep_final_step=keep_final_step,
    )
    context_steps = [steps[i] for i in selected_indices]
    if context_mode == "answer_plus_steps" and gold_boxed is not None:
        context_steps = [f"Verified final answer: \\boxed{{{gold_boxed}}}"] + context_steps

    if not context_steps:
        return list(student_prompt), 0

    ref_ids, _, context_tokens = _fit_reference_prompt(
        record,
        tokenizer,
        context_steps,
        args.self_distill_context_template,
        args.step_separator,
        budget,
        int(args.self_distill_context_max_tokens),
        keep_final_step=keep_final_step,
    )
    if not ref_ids or len(ref_ids) > budget:
        return list(student_prompt), 0
    return ref_ids, int(context_tokens)


class Instance3RegimeBlockDataset(Dataset):
    """Rank-local dataset holding uniformly-shaped routed trajectories for one block."""

    def __init__(self, items: list[dict[str, Any]]):
        self.items = list(items)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.items[idx]

    @staticmethod
    def collate(
        items: list[dict[str, Any]],
        pad_id: int,
        model_type: str,
        max_length: int,
        t_max_length: int,
        device,
    ):
        student_prompts = [item["student_prompt_ids"] for item in items]
        teacher_prompts = [item["teacher_prompt_ids"] for item in items]
        responses = [item["response_ids"] for item in items]
        row_modes = [item["mode"] for item in items]
        context_tokens = torch.tensor(
            [int(item["context_tokens"]) for item in items],
            dtype=torch.long,
            device=device,
        )
        student_batch, student_meta = pack_trajectories(
            student_prompts, responses, pad_id, model_type, max_length, device
        )
        teacher_batch, teacher_meta = pack_trajectories(
            teacher_prompts, responses, pad_id, model_type, t_max_length, device
        )
        student_meta["self_distill_context_tokens"] = context_tokens
        student_meta["student_correct"] = [bool(item.get("student_correct", False)) for item in items]
        return student_batch, student_meta, teacher_batch, teacher_meta, row_modes, context_tokens


class FilteredLongestTrainDataset(Dataset):
    """Deterministic wrapper keeping the K longest training examples by reference length."""

    def __init__(self, base_dataset, indices: list[int], filter_stats: dict[str, Any]):
        self.base_dataset = base_dataset
        self._indices = list(indices)
        self.filter_stats = dict(filter_stats)
        self.samples = None  # Force _extract_base_sample to index through __getitem__.
        base_raw = getattr(base_dataset, "raw", None)
        self.raw = [base_raw[i] for i in self._indices] if base_raw is not None else None
        self.max_length = getattr(base_dataset, "max_length", None)
        self.max_prompt_length = getattr(base_dataset, "max_prompt_length", None)
        self.collate = base_dataset.collate
        if hasattr(base_dataset, "move_to_device"):
            self.move_to_device = base_dataset.move_to_device

    def __len__(self) -> int:
        return len(self._indices)

    def __getitem__(self, idx: int):
        return self.base_dataset[self._indices[idx]]


def filter_train_dataset_longest_k(base_dataset, k: int) -> tuple[Any, dict[str, Any]]:
    """Select the top `k` longest examples by reference text length (tie-broken by index)."""
    raw_list = getattr(base_dataset, "raw", None)
    total = len(base_dataset)
    if k <= 0 or k >= total or not raw_list or len(raw_list) != total:
        return base_dataset, {
            "enabled": False,
            "original_total": int(total),
            "kept": int(total),
            "dropped": 0,
        }

    lengths: list[tuple[int, int]] = []
    for idx, rec in enumerate(raw_list):
        ref_text = (_get_original_response_text(rec) or _get_teacher_response_text(rec)).strip()
        lengths.append((len(ref_text), idx))

    ranked = sorted(lengths, key=lambda pair: (-pair[0], pair[1]))
    kept_pairs = ranked[: int(k)]
    dropped_pairs = ranked[int(k) :]
    kept_indices = sorted(idx for _, idx in kept_pairs)

    kept_lens = [length for length, _ in kept_pairs]
    dropped_lens = [length for length, _ in dropped_pairs]
    stats: dict[str, Any] = {
        "enabled": True,
        "original_total": int(total),
        "kept": int(len(kept_indices)),
        "dropped": int(len(dropped_pairs)),
        "min_kept_chars": int(min(kept_lens)) if kept_lens else 0,
        "max_dropped_chars": int(max(dropped_lens)) if dropped_lens else 0,
        "mean_kept_chars": float(sum(kept_lens) / max(1, len(kept_lens))),
    }
    return FilteredLongestTrainDataset(base_dataset, kept_indices, stats), stats


def compute_teacher_nll_per_sample(
    teacher_model,
    args,
    prompts: list[list[int]],
    responses: list[list[int]],
    pad_id: int,
    device,
    batch_size: int = 8,
) -> list[float]:
    """Compute per-sample mean float32 NLL of `responses` under frozen `teacher_model`."""
    if not prompts:
        return []
    if teacher_model is None:
        raise ValueError("teacher_model is required for teacher_nll trust-region scoring")

    bs = max(1, int(batch_size))
    was_training = teacher_model.training
    teacher_model.eval()
    nlls: list[float] = []
    try:
        with torch.no_grad():
            for start in range(0, len(prompts), bs):
                b_prompts = prompts[start : start + bs]
                b_responses = responses[start : start + bs]
                t_batch, t_meta = pack_trajectories(
                    b_prompts, b_responses, pad_id, args.teacher_model_type, args.t_max_length, device
                )
                t_batch = teacher_batch_for_response(args, t_batch)
                logits = teacher_model(**t_batch, use_cache=False, return_dict=True).logits
                labels = t_meta["label"]
                for row in range(logits.shape[0]):
                    mask = labels[row] != -100
                    if not bool(mask.any()):
                        nlls.append(float("inf"))
                        continue
                    row_nll = F.cross_entropy(
                        logits[row, mask].float(),
                        labels[row, mask],
                        reduction="mean",
                    ).item()
                    nlls.append(float(row_nll) if math.isfinite(row_nll) else float("inf"))
    finally:
        if was_training:
            teacher_model.train()
    return nlls


def calibrate_teacher_trust_region(
    teacher_model,
    args,
    dev_dataset,
    pad_id: int,
    device,
    dp_rank: int = 0,
    dp_world_size: int = 1,
) -> tuple[float, dict[str, Any]]:
    """Estimate teacher canonical NLL (mu_T, sigma_T) on dev_dataset and set tau = mu_T + kappa * sigma_T."""
    started = time.perf_counter()
    dev_n = min(len(dev_dataset), max(1, int(getattr(args, "bridge_dev_size", 128))))
    local_indices = list(range(dev_n))[dp_rank::dp_world_size]
    eval_bs = int(getattr(args, "bridge_eval_batch_size", 0)) or int(
        getattr(args, "eval_batch_size", 0) or args.batch_size
    )
    kappa = float(getattr(args, "instance_trust_kappa", 2.0))

    prompts: list[list[int]] = []
    responses: list[list[int]] = []
    for idx in local_indices:
        sample = _extract_base_sample(dev_dataset, idx)
        p_ids = list(sample["prompt_ids"])[-int(args.max_prompt_length) :]
        max_resp_len = max(1, min(int(args.max_length) - len(p_ids), int(args.t_max_length) - 1))
        r_ids = [int(tok) for tok in sample["label"] if tok != -100][:max_resp_len]
        if p_ids and r_ids:
            prompts.append(p_ids)
            responses.append(r_ids)

    local_nlls = compute_teacher_nll_per_sample(
        teacher_model=teacher_model,
        args=args,
        prompts=prompts,
        responses=responses,
        pad_id=pad_id,
        device=device,
        batch_size=eval_bs,
    )
    finite_nlls = [v for v in local_nlls if math.isfinite(v)]
    local_stats = torch.tensor(
        [
            float(len(finite_nlls)),
            float(sum(finite_nlls)),
            float(sum(v * v for v in finite_nlls)),
        ],
        dtype=torch.float64,
        device=device,
    )
    if dist.is_available() and dist.is_initialized() and dp_world_size > 1:
        dist.all_reduce(local_stats, op=dist.ReduceOp.SUM)

    count = max(1.0, float(local_stats[0].item()))
    mu_t = float(local_stats[1].item()) / count
    var_t = max(0.0, float(local_stats[2].item()) / count - mu_t * mu_t)
    sigma_t = math.sqrt(var_t)
    threshold = mu_t + kappa * sigma_t

    stats: dict[str, Any] = {
        "dev_size": int(local_stats[0].item()),
        "mu_t": mu_t,
        "sigma_t": sigma_t,
        "kappa": kappa,
        "trust_threshold": threshold,
        "seconds": time.perf_counter() - started,
    }
    return threshold, stats


def build_instance_3regime_block_dataset(
    args,
    model,
    student_generator,
    tokenizer,
    base_dataset,
    teacher_correct_flags: list[bool],
    device,
    block_idx: int,
    block_steps: int,
    prompt_cursor,
    context_rng: random.Random,
    dp_rank: int = 0,
    dp_world_size: int = 1,
    teacher_model=None,
    trust_threshold: float | None = None,
) -> tuple[Instance3RegimeBlockDataset, dict[str, Any]]:
    """Run one batched student rollout and route every instance into 3 disjoint regimes."""
    local_needed = block_steps * args.batch_size * args.gradient_accumulation_steps
    needed = local_needed * dp_world_size
    if needed < 1:
        raise ValueError("Block must require at least one generated sample")

    student_criterion = getattr(args, "instance_student_criterion", "teacher_nll")
    tw_policy = getattr(args, "instance_teacher_wrong_policy", "skip_double_fail")
    disable_privileged = bool(getattr(args, "instance_disable_privileged", False))
    keep_student_rollout = bool(getattr(args, "instance_keep_student_rollout", False))
    is_pure_on_gated = student_criterion == "pure_on_gated"

    dropped_teacher_wrong_before_gen = 0
    if is_pure_on_gated and tw_policy == "drop_all" and not disable_privileged:
        if not any(teacher_correct_flags):
            raise ValueError("pure_on_gated with drop_all found zero teacher-correct training examples")
        all_indices: list[int] = []
        fetch_chunk = max(needed, 64)
        while len(all_indices) < needed:
            batch_idx_list = prompt_cursor.take(fetch_chunk)
            for idx in batch_idx_list:
                if teacher_correct_flags[idx]:
                    all_indices.append(idx)
                    if len(all_indices) == needed:
                        break
                else:
                    dropped_teacher_wrong_before_gen += 1
        local_indices = all_indices[dp_rank::dp_world_size]
    elif (
        is_pure_on_gated
        and tw_policy == "skip_double_fail"
        and not disable_privileged
        and not keep_student_rollout
    ):
        tw_ratio = sum(0 if f else 1 for f in teacher_correct_flags) / max(
            1, len(teacher_correct_flags)
        )
        raw_needed = math.ceil(needed * 1.08 / max(0.20, 1.0 - tw_ratio))
        raw_needed = ((raw_needed + dp_world_size - 1) // dp_world_size) * dp_world_size
        all_indices = prompt_cursor.take(raw_needed)
        local_indices = all_indices[dp_rank::dp_world_size]
    else:
        all_indices = prompt_cursor.take(needed)
        local_indices = all_indices[dp_rank::dp_world_size]

    base_samples: list[dict[str, Any]] = []
    prompt_id_lists: list[list[int]] = []
    for idx in local_indices:
        base_sample = _extract_base_sample(base_dataset, idx)
        base_samples.append(base_sample)
        prompt_id_lists.append(list(base_sample["prompt_ids"]))

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    pairs = student_generator.run_sample_prompts(
        model, prompt_id_lists, device, do_sample=True
    )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    eos_id = getattr(tokenizer, "eos_token_id", None)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (eos_id or 0)
    max_new_tokens = int(args.max_length - args.max_prompt_length)
    require_boxed = not bool(getattr(args, "instance_no_require_boxed", False))
    verify_timeout = int(getattr(args, "instance_verify_timeout", 2))
    allow_priv_sft_fallback = bool(getattr(args, "instance_allow_priv_sft_fallback", False))
    raw_list = getattr(base_dataset, "raw", None)

    decoded_responses = tokenizer.batch_decode(
        [r_ids if r_ids else ([eos_id] if eos_id is not None else []) for _, r_ids in pairs],
        skip_special_tokens=True,
    )

    prepared_rows: list[tuple[list[int], list[int], bool, bool, int]] = []
    nll_positions: list[int] = []
    nll_prompts: list[list[int]] = []
    nll_responses: list[list[int]] = []
    for row_idx, ((p_ids, r_ids), dataset_idx, base_sample) in enumerate(
        zip(pairs, local_indices, base_samples)
    ):
        r_ids = list(r_ids) if r_ids else ([eos_id] if eos_id is not None else [])
        is_truncated = (
            eos_id is not None
            and (not r_ids or r_ids[-1] != eos_id)
            and len(r_ids) >= max_new_tokens
        )
        teacher_correct = True if disable_privileged else bool(teacher_correct_flags[dataset_idx])
        student_prompt = list(p_ids)[-int(args.max_prompt_length) :]
        if not student_prompt:
            student_prompt = list(base_sample["prompt_ids"])[-int(args.max_prompt_length) :]
        max_resp_len = max(1, min(int(args.max_length) - len(student_prompt), int(args.t_max_length) - 1))
        prepared_rows.append((student_prompt, r_ids, is_truncated, teacher_correct, max_resp_len))

        needs_nll = (
            student_criterion == "teacher_nll"
            and not keep_student_rollout
            and (teacher_correct or allow_priv_sft_fallback)
        )
        if needs_nll:
            nll_positions.append(row_idx)
            nll_prompts.append(student_prompt)
            nll_responses.append(r_ids[:max_resp_len])

    row_nlls: dict[int, float] = {}
    if nll_positions:
        if teacher_model is None or trust_threshold is None:
            raise ValueError("teacher_nll criterion requires teacher_model and calibrated trust_threshold")
        eval_bs = int(getattr(args, "bridge_eval_batch_size", 0)) or int(
            getattr(args, "eval_batch_size", 0) or args.batch_size
        )
        computed_nlls = compute_teacher_nll_per_sample(
            teacher_model=teacher_model,
            args=args,
            prompts=nll_prompts,
            responses=nll_responses,
            pad_id=pad_id,
            device=device,
            batch_size=eval_bs,
        )
        for pos, val in zip(nll_positions, computed_nlls):
            row_nlls[pos] = val

    items: list[dict[str, Any]] = []
    local_counts = {
        "generated": 0,
        "truncated": 0,
        "response_tokens": 0,
        "student_valid": 0,
        "student_correct": 0,
        "on_policy": 0,
        "off_policy": 0,
        "self_distill": 0,
        "priv_on_student": 0,
        "priv_on_sft": 0,
        "tc_sc": 0,
        "tc_sw_on": 0,
        "tc_sw_off": 0,
        "tw_sc_priv": 0,
        "tw_sw_priv": 0,
        "tw_sw_skipped": 0,
        "resampled_pad": 0,
        "trained_samples": 0,
        "teacher_correct": 0,
        "teacher_wrong": 0,
        "context_tokens": 0,
        "out_of_trust": 0,
        "nll_count": 0,
    }
    local_nll_sum = 0.0
    previews: list[dict[str, Any]] = []
    fallback_items: list[dict[str, Any]] = []

    for row_idx, (
        (student_prompt, r_ids, is_truncated, teacher_correct, max_resp_len),
        decoded_text,
        dataset_idx,
        base_sample,
    ) in enumerate(zip(prepared_rows, decoded_responses, local_indices, base_samples)):
        record = base_sample.get("self_distill_record")
        if record is None and raw_list is not None and dataset_idx < len(raw_list):
            record = raw_list[dataset_idx]
        if record is None:
            record = {}

        orig_text = _get_original_response_text(record)
        gold_boxed = extract_last_boxed(orig_text) if orig_text else None
        student_boxed = extract_last_boxed(decoded_text)
        sample_nll = row_nlls.get(row_idx)
        out_of_trust = False
        student_correct = False
        student_broken = False
        skipped = False
        cell_name = ""
        is_verifier_2x2 = student_criterion == "verifier_2x2"

        if is_pure_on_gated:
            student_correct = (
                student_boxed is not None
                and gold_boxed is not None
                and _answers_match_fast_or_symbolic(
                    student_boxed,
                    gold_boxed,
                    timeout=verify_timeout,
                    allow_string_fallback=True,
                )
            )
            student_valid = (not is_truncated) and (not require_boxed or student_boxed is not None)
            local_counts["student_correct"] += int(student_correct)
        elif is_verifier_2x2:
            student_correct = (
                student_boxed is not None
                and gold_boxed is not None
                and _answers_match_fast_or_symbolic(
                    student_boxed,
                    gold_boxed,
                    timeout=verify_timeout,
                    allow_string_fallback=True,
                )
            )
            student_broken = (not student_correct) and (
                is_truncated or (require_boxed and student_boxed is None)
            )
            student_valid = not student_broken
            local_counts["student_correct"] += int(student_correct)
        elif keep_student_rollout:
            student_valid = True
        elif student_criterion == "teacher_nll":
            if sample_nll is not None:
                if math.isfinite(sample_nll):
                    local_nll_sum += sample_nll
                    local_counts["nll_count"] += 1
                student_valid = (
                    len(r_ids) > 0
                    and math.isfinite(sample_nll)
                    and sample_nll <= float(trust_threshold)
                )
                out_of_trust = not student_valid
                if out_of_trust:
                    local_counts["out_of_trust"] += 1
            else:
                student_valid = True
        else:
            student_valid = (not is_truncated) and (not require_boxed or student_boxed is not None)
            if student_valid and student_criterion == "correct_answer" and gold_boxed is not None:
                student_valid = _answers_match_fast_or_symbolic(
                    student_boxed,
                    gold_boxed,
                    timeout=verify_timeout,
                    allow_string_fallback=True,
                )

        canonical_y = [int(tok) for tok in base_sample["label"] if tok != -100]
        if not canonical_y and eos_id is not None:
            canonical_y = [int(eos_id)]

        priv_sub = ""
        context_tokens = 0
        teacher_prompt = list(student_prompt)

        if is_pure_on_gated:
            if teacher_correct or tw_policy == "drop_all":
                local_counts["teacher_correct"] += 1
                mode = "on_policy"
                response_ids = r_ids[:max_resp_len]
                cell_name = "tc_sc" if student_correct else "tc_sw_on"
            else:
                local_counts["teacher_wrong"] += 1
                if (
                    tw_policy == "skip_double_fail"
                    and (not student_correct)
                    and (not keep_student_rollout)
                ):
                    skipped = True
                    mode = "self_distill"
                    priv_sub = "priv_on_student"
                    response_ids = r_ids[:max_resp_len]
                    cell_name = "tw_sw_priv"
                    local_counts["tw_sw_skipped"] += 1
                else:
                    mode = "self_distill"
                    priv_sub = "priv_on_student"
                    response_ids = r_ids[:max_resp_len]
                    cell_name = "tw_sc_priv" if student_correct else "tw_sw_priv"
                    steps = base_sample.get("self_distill_steps")
                    if steps is None:
                        steps = split_text_steps(orig_text, args.step_separator) if orig_text else []
                    teacher_prompt, context_tokens = _build_privileged_prompt(
                        args=args,
                        tokenizer=tokenizer,
                        record=record,
                        steps=steps,
                        gold_boxed=gold_boxed,
                        student_prompt=student_prompt,
                        response_len=len(response_ids),
                        rng=context_rng,
                    )
        elif teacher_correct:
            local_counts["teacher_correct"] += 1
            if is_verifier_2x2:
                if keep_student_rollout or not student_broken:
                    mode = "on_policy"
                    response_ids = r_ids[:max_resp_len]
                    cell_name = "tc_sc" if student_correct else "tc_sw_on"
                else:
                    mode = "off_policy"
                    response_ids = canonical_y[:max_resp_len]
                    cell_name = "tc_sw_off"
            elif keep_student_rollout or student_valid:
                mode = "on_policy"
                response_ids = r_ids[:max_resp_len]
            else:
                mode = "off_policy"
                response_ids = canonical_y[:max_resp_len]
        else:
            local_counts["teacher_wrong"] += 1
            mode = "self_distill"
            if is_verifier_2x2:
                use_student_priv = keep_student_rollout or student_correct
                if use_student_priv:
                    priv_sub = "priv_on_student"
                    response_ids = r_ids[:max_resp_len]
                    cell_name = "tw_sc_priv"
                else:
                    priv_sub = "priv_on_sft"
                    if orig_text:
                        sft_ids = tokenizer.encode(orig_text, add_special_tokens=False)
                        if eos_id is not None:
                            sft_ids = sft_ids + [int(eos_id)]
                    else:
                        sft_ids = []
                    if sft_ids:
                        response_ids = sft_ids[:max_resp_len]
                    elif r_ids:
                        response_ids = r_ids[:max_resp_len]
                    else:
                        response_ids = canonical_y[:max_resp_len]
                    cell_name = "tw_sw_priv"
            elif (not allow_priv_sft_fallback) or keep_student_rollout or student_valid:
                priv_sub = "priv_on_student"
                response_ids = r_ids[:max_resp_len]
            else:
                priv_sub = "priv_on_sft"
                if orig_text:
                    sft_ids = tokenizer.encode(orig_text, add_special_tokens=False)
                    if eos_id is not None:
                        sft_ids = sft_ids + [int(eos_id)]
                else:
                    sft_ids = []
                if sft_ids:
                    response_ids = sft_ids[:max_resp_len]
                elif r_ids:
                    response_ids = r_ids[:max_resp_len]
                else:
                    response_ids = canonical_y[:max_resp_len]

            steps = base_sample.get("self_distill_steps")
            if steps is None:
                steps = split_text_steps(orig_text, args.step_separator) if orig_text else []
            teacher_prompt, context_tokens = _build_privileged_prompt(
                args=args,
                tokenizer=tokenizer,
                record=record,
                steps=steps,
                gold_boxed=gold_boxed,
                student_prompt=student_prompt,
                response_len=len(response_ids),
                rng=context_rng,
            )

        if not response_ids:
            fallback_tok = eos_id if eos_id is not None else 0
            response_ids = [int(fallback_tok)]

        if len(teacher_prompt) + len(response_ids) > int(args.t_max_length):
            teacher_prompt = list(student_prompt)
            context_tokens = 0

        local_counts["generated"] += 1
        local_counts["truncated"] += int(is_truncated)
        local_counts["response_tokens"] += len(r_ids)
        local_counts["student_valid"] += int(student_valid)

        packed_item = {
            "student_prompt_ids": student_prompt,
            "teacher_prompt_ids": teacher_prompt,
            "response_ids": response_ids,
            "mode": mode,
            "context_tokens": int(context_tokens),
            "priv_sub": priv_sub,
            "cell_name": cell_name,
            "student_correct": bool(student_correct),
        }
        if not skipped:
            items.append(packed_item)
        elif len(fallback_items) < local_needed:
            fallback_items.append(packed_item)

        if row_idx < 8 and dp_rank == 0:
            if is_pure_on_gated:
                if tw_policy == "drop_all":
                    preview_mode = "pure_on_drop_tw"
                elif tw_policy == "priv_all":
                    preview_mode = "pure_on_priv_all"
                else:
                    preview_mode = "pure_on_gated"
            elif keep_student_rollout:
                preview_mode = "selective_on_priv"
            elif is_verifier_2x2:
                preview_mode = "verifier_2x2"
            else:
                preview_mode = "instance_3regime"
            preview_item = {
                "mode": preview_mode,
                "routed_mode": mode,
                "priv_sub": priv_sub or None,
                "teacher_correct": teacher_correct,
                "student_valid": student_valid,
                "teacher_nll": (
                    round(sample_nll, 4)
                    if (sample_nll is not None and math.isfinite(sample_nll))
                    else None
                ),
                "out_of_trust": out_of_trust,
                "block_idx": int(block_idx),
                "dataset_idx": int(dataset_idx),
                "is_truncated": is_truncated,
                "student_boxed": student_boxed,
                "gold_boxed": gold_boxed,
                "response_tokens": len(r_ids),
                "context_tokens": int(context_tokens),
                "student_response": _clip_text(decoded_text, head=400, tail=400),
            }
            if is_verifier_2x2 or is_pure_on_gated:
                preview_item["student_correct"] = student_correct
            if is_verifier_2x2:
                preview_item["student_broken"] = student_broken
            if is_pure_on_gated:
                preview_item["skipped"] = skipped
            previews.append(preview_item)

    # Normalize kept items to exact `local_needed` for skip_double_fail oversampling.
    pad_rng = random.Random(int(args.seed) + int(block_idx) * 7919 + int(dp_rank))
    if len(items) >= local_needed:
        items = items[:local_needed]
    elif len(items) > 0:
        shortfall = local_needed - len(items)
        local_counts["resampled_pad"] += shortfall
        pool = list(items)
        for _ in range(shortfall):
            items.append(dict(pad_rng.choice(pool)))
    elif fallback_items:
        while len(items) < local_needed:
            items.append(dict(fallback_items[len(items) % len(fallback_items)]))
            local_counts["resampled_pad"] += 1

    # Count trained regimes/cells strictly from final normalized `items`.
    local_counts["trained_samples"] = len(items)
    for it in items:
        local_counts[it["mode"]] += 1
        ps = it.get("priv_sub")
        if ps:
            local_counts[ps] += 1
        cn = it.get("cell_name")
        if cn:
            local_counts[cn] += 1
        local_counts["context_tokens"] += int(it["context_tokens"])

    # Deterministic rank-local shuffle so every optimizer step sees a smooth i.i.d. regime mix.
    shuffle_rng = random.Random(int(args.seed) + int(block_idx) * 9973 + int(dp_rank))
    shuffle_rng.shuffle(items)

    stat_keys = [
        "generated",
        "truncated",
        "response_tokens",
        "student_valid",
        "student_correct",
        "on_policy",
        "off_policy",
        "self_distill",
        "priv_on_student",
        "priv_on_sft",
        "tc_sc",
        "tc_sw_on",
        "tc_sw_off",
        "tw_sc_priv",
        "tw_sw_priv",
        "tw_sw_skipped",
        "resampled_pad",
        "trained_samples",
        "teacher_correct",
        "teacher_wrong",
        "context_tokens",
        "out_of_trust",
        "nll_count",
    ]
    totals = torch.tensor([local_counts[k] for k in stat_keys], dtype=torch.long, device=device)
    nll_sum_t = torch.tensor([local_nll_sum], dtype=torch.float64, device=device)
    if dist.is_available() and dist.is_initialized() and dp_world_size > 1:
        dist.all_reduce(totals, op=dist.ReduceOp.SUM)
        dist.all_reduce(nll_sum_t, op=dist.ReduceOp.SUM)
    reduced = {k: int(totals[i].item()) for i, k in enumerate(stat_keys)}
    denom_gen = max(1, reduced["generated"])
    denom_trained = max(1, reduced["trained_samples"])

    regime_counts = {m: reduced[m] for m in MODES}
    regime_weights = {m: reduced[m] / denom_trained for m in MODES}
    is_v2x2 = student_criterion == "verifier_2x2"
    has_cells = is_v2x2 or is_pure_on_gated
    if is_pure_on_gated:
        if tw_policy == "drop_all":
            mode_label = "pure_on_drop_tw"
        elif tw_policy == "priv_all":
            mode_label = "pure_on_priv_all"
        else:
            mode_label = "pure_on_gated"
    elif keep_student_rollout:
        mode_label = "selective_on_priv"
    elif disable_privileged:
        mode_label = "instance_2regime"
    else:
        mode_label = "verifier_2x2" if is_v2x2 else "instance_3regime"

    out_of_trust_rate = None
    if student_criterion == "teacher_nll" and not keep_student_rollout:
        nll_checked = reduced["teacher_correct"] + (
            reduced["teacher_wrong"] if allow_priv_sft_fallback else 0
        )
        out_of_trust_rate = reduced["out_of_trust"] / max(1, nll_checked)

    cell_counts = (
        {
            "tc_sc": reduced["tc_sc"],
            "tc_sw_on": reduced["tc_sw_on"],
            "tc_sw_off": reduced["tc_sw_off"],
            "tw_sc_priv": reduced["tw_sc_priv"],
            "tw_sw_priv": reduced["tw_sw_priv"],
        }
        if has_cells
        else None
    )

    stats: dict[str, Any] = {
        "mode": mode_label,
        "block_idx": int(block_idx),
        "block_steps": int(block_steps),
        "needed": int(needed),
        "trained_samples": reduced["trained_samples"],
        "generated": reduced["generated"],
        "truncated": reduced["truncated"],
        "truncation_rate": reduced["truncated"] / denom_gen,
        "avg_response_tokens": reduced["response_tokens"] / denom_gen,
        "student_valid": reduced["student_valid"],
        "student_valid_rate": reduced["student_valid"] / denom_gen,
        "student_correct": reduced["student_correct"] if has_cells else None,
        "student_correct_rate": (reduced["student_correct"] / denom_gen) if has_cells else None,
        "cell_counts": cell_counts,
        "tw_sw_skipped": reduced["tw_sw_skipped"],
        "dropped_teacher_wrong": int(dropped_teacher_wrong_before_gen),
        "resampled_pad": reduced["resampled_pad"],
        "teacher_correct": reduced["teacher_correct"],
        "teacher_wrong": reduced["teacher_wrong"],
        "regime_counts": regime_counts,
        "regime_weights": regime_weights,
        "priv_on_student": reduced["priv_on_student"],
        "priv_on_sft": reduced["priv_on_sft"],
        "avg_context_tokens": reduced["context_tokens"] / max(1, reduced["self_distill"]),
        "avg_rollout_nll": (
            float(nll_sum_t.item()) / reduced["nll_count"] if reduced["nll_count"] > 0 else None
        ),
        "trust_threshold": float(trust_threshold) if trust_threshold is not None else None,
        "out_of_trust_rate": out_of_trust_rate,
    }

    if args.save and dp_rank == 0:
        os.makedirs(args.save, exist_ok=True)
        append_json(os.path.join(args.save, "student_gen_block_stats.jsonl"), stats)
        samples_path = os.path.join(args.save, "student_gen_block_samples.jsonl")
        for preview in previews:
            append_json(samples_path, preview)

    return Instance3RegimeBlockDataset(items), stats


def compute_mixed_regime_loss(
    args,
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    response_labels: torch.Tensor,
    student_meta_label: torch.Tensor,
    row_modes: list[str],
    epoch: int = 0,
    return_metrics: bool = False,
    row_student_correct: list[bool] | None = None,
):
    """Compute exact KD loss for a mixed-regime microbatch.

    Uses a single vectorized call when `self_distill` shares the same loss type
    as `on_policy`/`off_policy` (including `pad_opd`); otherwise computes the
    exact token-weighted average across subsets.
    """
    base_loss_type = resolve_loss_type(args, mode="on_policy")
    priv_loss_type = resolve_loss_type(args, mode="self_distill")
    seq_lens_all = [int(x) for x in (student_meta_label != -100).sum(dim=-1).tolist()]
    prefix_wrong_only = bool(getattr(args, "pad_prefix_wrong_only", False))
    seq_apply_prefix_all = (
        [not bool(ok) for ok in row_student_correct]
        if (prefix_wrong_only and row_student_correct is not None)
        else None
    )

    def _eval_subset(l_type, s_log, t_log, r_lab, mode_name, s_lens, s_apply_pre):
        if l_type == "pad_opd":
            return pad_opd_loss(
                s_log,
                t_log,
                r_lab,
                s_lens,
                args,
                return_metrics=return_metrics,
                seq_apply_prefix=s_apply_pre,
            )
        loss_val = get_distil_loss(
            args,
            t_log,
            {"label": r_lab},
            s_log,
            mode=mode_name,
            epoch=epoch,
        )
        return (loss_val, None) if return_metrics else loss_val

    if priv_loss_type == base_loss_type:
        return _eval_subset(
            base_loss_type,
            student_logits,
            teacher_logits,
            response_labels,
            "on_policy",
            seq_lens_all,
            seq_apply_prefix_all,
        )

    supervised = student_meta_label != -100
    row_is_priv = torch.tensor(
        [m == "self_distill" for m in row_modes],
        dtype=torch.bool,
        device=student_meta_label.device,
    )
    tok_is_priv = row_is_priv.unsqueeze(1).expand_as(student_meta_label)[supervised]
    if tok_is_priv.numel() != response_labels.numel():
        raise ValueError(
            f"Mixed-regime token mask mismatch: {tok_is_priv.numel()} vs {response_labels.numel()}"
        )

    n_priv = int(tok_is_priv.sum().item())
    n_base = int(tok_is_priv.numel()) - n_priv
    if n_priv == 0:
        return _eval_subset(
            base_loss_type,
            student_logits,
            teacher_logits,
            response_labels,
            "on_policy",
            seq_lens_all,
            seq_apply_prefix_all,
        )
    if n_base == 0:
        return _eval_subset(
            priv_loss_type,
            student_logits,
            teacher_logits,
            response_labels,
            "self_distill",
            seq_lens_all,
            seq_apply_prefix_all,
        )

    priv_lens = [L for L, m in zip(seq_lens_all, row_modes) if m == "self_distill"]
    base_lens = [L for L, m in zip(seq_lens_all, row_modes) if m != "self_distill"]
    priv_apply_pre = (
        [ap for ap, m in zip(seq_apply_prefix_all, row_modes) if m == "self_distill"]
        if seq_apply_prefix_all is not None
        else None
    )
    base_apply_pre = (
        [ap for ap, m in zip(seq_apply_prefix_all, row_modes) if m != "self_distill"]
        if seq_apply_prefix_all is not None
        else None
    )
    tok_is_base = ~tok_is_priv

    priv_res = _eval_subset(
        priv_loss_type,
        student_logits[tok_is_priv],
        teacher_logits[tok_is_priv],
        response_labels[tok_is_priv],
        "self_distill",
        priv_lens,
        priv_apply_pre,
    )
    base_res = _eval_subset(
        base_loss_type,
        student_logits[tok_is_base],
        teacher_logits[tok_is_base],
        response_labels[tok_is_base],
        "on_policy",
        base_lens,
        base_apply_pre,
    )

    total = float(n_priv + n_base)
    if return_metrics:
        priv_loss, priv_m = priv_res
        base_loss, base_m = base_res
        loss = (priv_loss * n_priv + base_loss * n_base) / total
        merged_m = priv_m if priv_m is not None else base_m
        if priv_m is not None and base_m is not None:
            merged_m = {
                k: (priv_m[k] * n_priv + base_m[k] * n_base) / total for k in priv_m
            }
        return loss, merged_m
    return (priv_res * n_priv + base_res * n_base) / total
