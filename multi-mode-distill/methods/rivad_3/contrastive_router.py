"""Contrastive KD routers for RIVAD-3:
  1. `distillm2`: ICML 2025 source-contrastive baseline (SFKL(y_t) + SRKL(y_s), no verifier).
  2. `outcome_priv`: Outcome-Contrastive Privileged KD (OCPD) over K student rollouts:
     - Case 1 (mixed_on_policy): correct y+ (SFKL) vs wrong y- (SRKL), Privileged Teacher if Teacher wrong.
     - Case 2 (all_correct):     both SRKL on correct student rollouts (no false negative demotion).
     - Case 3 (all_wrong):       hard-case recovery: y_t (Teacher right) or y_SFT + Priv-Teacher (Teacher wrong)
                                 as SFKL positive vs wrong student rollout y- as SRKL negative.
     Optional SimPO-style length-normalized contrastive margin applies exclusively to Case 1 pairs.
"""

from __future__ import annotations

import os
import random
import time
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torch.utils.data import Dataset

from common.batching import pack_trajectories
from common.checkpoints import append_json
from common.modeling import align_vocab_logits
from data_utils.step_splitting import split_text_steps
from methods.rivad.on_policy import _clip_text, _extract_base_sample
from methods.rivad_3.instance_router import (
    _answers_match_fast_or_symbolic,
    _build_privileged_prompt,
    _get_original_response_text,
)
from methods.rivad_3.pad_loss import _per_token_skewed_kls
from tools.ensure_math_boxed import extract_last_boxed


class ContrastivePairBlockDataset(Dataset):
    """Dataset of (positive, negative) sequence pairs for contrastive KD."""

    def __init__(self, pairs: list[dict[str, Any]]):
        self.pairs = list(pairs)

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.pairs[idx]

    @staticmethod
    def collate(
        pairs: list[dict[str, Any]],
        pad_id: int,
        model_type: str,
        max_length: int,
        t_max_length: int,
        device,
    ):
        student_prompts: list[list[int]] = []
        teacher_prompts: list[list[int]] = []
        responses: list[list[int]] = []
        row_loss_kinds: list[str] = []
        context_tokens_list: list[int] = []
        pair_is_case1: list[bool] = []
        pair_cases: list[str] = []

        for pair in pairs:
            pos = pair["pos"]
            neg = pair["neg"]
            student_prompts.append(pos["student_prompt_ids"])
            student_prompts.append(neg["student_prompt_ids"])
            teacher_prompts.append(pos["teacher_prompt_ids"])
            teacher_prompts.append(neg["teacher_prompt_ids"])
            responses.append(pos["response_ids"])
            responses.append(neg["response_ids"])
            row_loss_kinds.append(pos["loss_kind"])
            row_loss_kinds.append(neg["loss_kind"])
            context_tokens_list.append(int(pos.get("context_tokens", 0)))
            context_tokens_list.append(int(neg.get("context_tokens", 0)))
            pair_is_case1.append(bool(pair.get("is_case1_on_pair", False)))
            pair_cases.append(str(pair.get("case_name", "")))

        student_batch, student_meta = pack_trajectories(
            student_prompts, responses, pad_id, model_type, max_length, device
        )
        teacher_batch, teacher_meta = pack_trajectories(
            teacher_prompts, responses, pad_id, model_type, t_max_length, device
        )
        context_tokens = torch.tensor(context_tokens_list, dtype=torch.long, device=device)
        student_meta["self_distill_context_tokens"] = context_tokens
        pair_meta = {
            "row_loss_kinds": row_loss_kinds,
            "pair_is_case1": pair_is_case1,
            "pair_cases": pair_cases,
            "context_tokens": context_tokens,
        }
        return student_batch, student_meta, teacher_batch, teacher_meta, pair_meta


def _pick_preferred_candidate(
    candidates: list[tuple[list[int], bool, str]],
    rng: random.Random,
) -> tuple[list[int], bool, str]:
    """Prefer non-truncated candidates when selecting a representative rollout."""
    non_trunc = [c for c in candidates if not c[1]]
    pool = non_trunc if non_trunc else candidates
    return pool[rng.randrange(len(pool))]


def build_contrastive_block_dataset(
    args,
    model,
    student_generator,
    tokenizer,
    base_dataset,
    teacher_correct_flags: list[bool] | None,
    device,
    block_idx: int,
    block_steps: int,
    prompt_cursor,
    context_rng: random.Random,
    dp_rank: int = 0,
    dp_world_size: int = 1,
) -> tuple[ContrastivePairBlockDataset, dict[str, Any]]:
    """Generate K rollouts/prompt and construct (pos, neg) training pairs for one block."""
    mode = str(getattr(args, "contrastive_mode", "outcome_priv"))
    if mode not in ("distillm2", "outcome_priv"):
        raise ValueError(f"Unsupported contrastive_mode: {mode!r}")

    if int(args.batch_size) < 2 or int(args.batch_size) % 2 != 0:
        raise ValueError(
            f"Contrastive routing requires even batch_size >= 2 (got {args.batch_size})"
        )

    pairs_per_micro = int(args.batch_size) // 2
    local_pairs_needed = block_steps * pairs_per_micro * int(args.gradient_accumulation_steps)
    total_pairs_needed = local_pairs_needed * int(dp_world_size)
    if total_pairs_needed < 1:
        raise ValueError("Contrastive block must require at least one pair")

    num_rollouts = 1 if mode == "distillm2" else max(1, int(args.contrastive_num_rollouts))
    all_indices = prompt_cursor.take(total_pairs_needed)
    local_indices = all_indices[dp_rank::dp_world_size]

    raw_list = getattr(base_dataset, "raw", None)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    verify_timeout = int(getattr(args, "instance_verify_timeout", 2))

    base_samples: list[dict[str, Any]] = []
    prompt_id_lists: list[list[int]] = []
    for idx in local_indices:
        sample = _extract_base_sample(base_dataset, idx)
        base_samples.append(sample)
        prompt_id_lists.append(list(sample["prompt_ids"]))

    gen_started = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if hasattr(student_generator, "run_sample_prompts_k"):
        gen_outputs = student_generator.run_sample_prompts_k(
            model, prompt_id_lists, device, num_samples=num_rollouts, do_sample=True
        )
    else:
        collected: list[list[list[int]]] = [[] for _ in prompt_id_lists]
        norm_prompts: list[list[int]] | None = None
        for _ in range(num_rollouts):
            single = student_generator.run_sample_prompts(
                model, prompt_id_lists, device, do_sample=True
            )
            if norm_prompts is None:
                norm_prompts = [p for p, _ in single]
            for i, (_, r_ids) in enumerate(single):
                collected[i].append(r_ids)
        gen_outputs = list(zip(norm_prompts or prompt_id_lists, collected))
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gen_seconds = time.perf_counter() - gen_started

    # Flatten candidate token lists for batched CPU decoding (skip for distillm2 if only previews needed).
    cand_groups: list[tuple[list[int], list[tuple[list[int], bool, int]]]] = []
    flat_to_decode: list[list[int]] = []
    flat_slices: list[slice] = []
    fallback_tok = int(eos_id) if eos_id is not None else 0

    for p_ids, raw_cands in gen_outputs:
        student_prompt = list(p_ids)[-int(args.max_prompt_length) :]
        max_resp_len = max(
            1, min(int(args.max_length) - len(student_prompt), int(args.t_max_length) - 1)
        )
        start = len(flat_to_decode)
        normalized_cands: list[tuple[list[int], bool, int]] = []
        for raw_r in raw_cands:
            r_ids = list(raw_r) if raw_r else [fallback_tok]
            is_trunc = (
                eos_id is not None
                and (not r_ids or r_ids[-1] != eos_id)
                and len(r_ids) >= (int(args.max_length) - int(args.max_prompt_length))
            )
            r_ids = r_ids[:max_resp_len]
            if not r_ids:
                r_ids = [fallback_tok]
            normalized_cands.append((r_ids, is_trunc, max_resp_len))
            flat_to_decode.append(r_ids)
        cand_groups.append((student_prompt, normalized_cands))
        flat_slices.append(slice(start, len(flat_to_decode)))

    decoded_all = (
        tokenizer.batch_decode(flat_to_decode, skip_special_tokens=True)
        if flat_to_decode
        else []
    )

    select_rng = random.Random(int(args.seed) + int(block_idx) * 13337 + int(dp_rank))
    pairs: list[dict[str, Any]] = []
    previews: list[dict[str, Any]] = []
    local_counts: dict[str, int] = {
        "pairs": 0,
        "rollouts": 0,
        "truncated": 0,
        "response_tokens": 0,
        "rollout_correct": 0,
        "prompt_pass_at_k": 0,
        "teacher_correct": 0,
        "teacher_wrong": 0,
        "case1_mixed": 0,
        "case2_all_correct": 0,
        "case3_all_wrong": 0,
        "case1_priv": 0,
        "case2_priv": 0,
        "case3_priv": 0,
        "context_tokens": 0,
    }

    for row_idx, (dataset_idx, base_sample, (student_prompt, norm_cands), sl) in enumerate(
        zip(local_indices, base_samples, cand_groups, flat_slices)
    ):
        cand_texts = decoded_all[sl]
        max_resp_len = norm_cands[0][2]
        local_counts["rollouts"] += len(norm_cands)
        for r_ids, is_trunc, _ in norm_cands:
            local_counts["truncated"] += int(is_trunc)
            local_counts["response_tokens"] += len(r_ids)

        canonical_y = [int(tok) for tok in base_sample["label"] if tok != -100][:max_resp_len]
        if not canonical_y:
            canonical_y = [fallback_tok]

        record = base_sample.get("self_distill_record")
        if record is None and raw_list is not None and dataset_idx < len(raw_list):
            record = raw_list[dataset_idx]
        if record is None:
            record = {}

        if mode == "distillm2":
            y_s = norm_cands[0][0]
            pair = {
                "pos": {
                    "student_prompt_ids": list(student_prompt),
                    "teacher_prompt_ids": list(student_prompt),
                    "response_ids": canonical_y,
                    "loss_kind": "sfkl",
                    "context_tokens": 0,
                },
                "neg": {
                    "student_prompt_ids": list(student_prompt),
                    "teacher_prompt_ids": list(student_prompt),
                    "response_ids": y_s,
                    "loss_kind": "srkl",
                    "context_tokens": 0,
                },
                "case_name": "distillm2",
                "is_case1_on_pair": False,
                "teacher_correct": True,
                "uses_privileged": False,
            }
            pairs.append(pair)
            local_counts["pairs"] += 1
            if row_idx < 6 and dp_rank == 0:
                previews.append(
                    {
                        "mode": "distillm2",
                        "block_idx": int(block_idx),
                        "dataset_idx": int(dataset_idx),
                        "case_name": "distillm2",
                        "student_response": _clip_text(cand_texts[0], head=300, tail=300),
                    }
                )
            continue

        # outcome_priv (OCPD): verify all K rollouts against gold_boxed.
        orig_text = _get_original_response_text(record)
        gold_boxed = extract_last_boxed(orig_text) if orig_text else None
        teacher_correct = (
            bool(teacher_correct_flags[dataset_idx])
            if teacher_correct_flags is not None and dataset_idx < len(teacher_correct_flags)
            else True
        )
        local_counts["teacher_correct"] += int(teacher_correct)
        local_counts["teacher_wrong"] += int(not teacher_correct)

        correct_cands: list[tuple[list[int], bool, str]] = []
        wrong_cands: list[tuple[list[int], bool, str]] = []
        for (r_ids, is_trunc, _), txt in zip(norm_cands, cand_texts):
            pred_boxed = extract_last_boxed(txt)
            is_ok = (
                pred_boxed is not None
                and gold_boxed is not None
                and _answers_match_fast_or_symbolic(
                    pred_boxed,
                    gold_boxed,
                    timeout=verify_timeout,
                    allow_string_fallback=True,
                )
            )
            if is_ok:
                correct_cands.append((r_ids, is_trunc, txt))
            else:
                wrong_cands.append((r_ids, is_trunc, txt))

        local_counts["rollout_correct"] += len(correct_cands)
        if correct_cands:
            local_counts["prompt_pass_at_k"] += 1

        def _make_teacher_prompt(resp_len: int) -> tuple[list[int], int]:
            if teacher_correct:
                return list(student_prompt), 0
            steps = base_sample.get("self_distill_steps")
            if steps is None:
                steps = split_text_steps(orig_text, args.step_separator) if orig_text else []
            tp, ctx_tok = _build_privileged_prompt(
                args=args,
                tokenizer=tokenizer,
                record=record,
                steps=steps,
                gold_boxed=gold_boxed,
                student_prompt=student_prompt,
                response_len=resp_len,
                rng=context_rng,
            )
            if len(tp) + resp_len > int(args.t_max_length):
                return list(student_prompt), 0
            return tp, int(ctx_tok)

        if correct_cands and wrong_cands:
            # Case 1: 100% On-Policy Outcome-Contrastive Pair (y+ SFKL vs y- SRKL).
            pos_r, _, pos_txt = _pick_preferred_candidate(correct_cands, select_rng)
            neg_r, _, neg_txt = _pick_preferred_candidate(wrong_cands, select_rng)
            max_pair_len = max(len(pos_r), len(neg_r))
            pos_tp, pos_ctx = _make_teacher_prompt(len(pos_r))
            neg_tp, neg_ctx = _make_teacher_prompt(len(neg_r))
            pair = {
                "pos": {
                    "student_prompt_ids": list(student_prompt),
                    "teacher_prompt_ids": pos_tp,
                    "response_ids": pos_r,
                    "loss_kind": "sfkl",
                    "context_tokens": pos_ctx,
                },
                "neg": {
                    "student_prompt_ids": list(student_prompt),
                    "teacher_prompt_ids": neg_tp,
                    "response_ids": neg_r,
                    "loss_kind": "srkl",
                    "context_tokens": neg_ctx,
                },
                "case_name": "case1_mixed",
                "is_case1_on_pair": True,
                "teacher_correct": teacher_correct,
                "uses_privileged": not teacher_correct,
            }
            local_counts["case1_mixed"] += 1
            if not teacher_correct:
                local_counts["case1_priv"] += 1
            local_counts["context_tokens"] += pos_ctx + neg_ctx
            del max_pair_len
        elif correct_cands and not wrong_cands:
            # Case 2: All K rollouts correct -> pure SRKL (no false negative demotion).
            pos_r, _, pos_txt = _pick_preferred_candidate(correct_cands, select_rng)
            if len(correct_cands) >= 2:
                alt_pool = [c for c in correct_cands if c[0] is not pos_r]
                neg_r, _, neg_txt = _pick_preferred_candidate(alt_pool, select_rng)
            else:
                neg_r, neg_txt = pos_r, pos_txt
            pos_tp, pos_ctx = _make_teacher_prompt(len(pos_r))
            neg_tp, neg_ctx = _make_teacher_prompt(len(neg_r))
            pair = {
                "pos": {
                    "student_prompt_ids": list(student_prompt),
                    "teacher_prompt_ids": pos_tp,
                    "response_ids": pos_r,
                    "loss_kind": "srkl",
                    "context_tokens": pos_ctx,
                },
                "neg": {
                    "student_prompt_ids": list(student_prompt),
                    "teacher_prompt_ids": neg_tp,
                    "response_ids": neg_r,
                    "loss_kind": "srkl",
                    "context_tokens": neg_ctx,
                },
                "case_name": "case2_all_correct",
                "is_case1_on_pair": False,
                "teacher_correct": teacher_correct,
                "uses_privileged": not teacher_correct,
            }
            local_counts["case2_all_correct"] += 1
            if not teacher_correct:
                local_counts["case2_priv"] += 1
            local_counts["context_tokens"] += pos_ctx + neg_ctx
        else:
            # Case 3: All K rollouts wrong -> Verified Hard-Case Recovery.
            neg_r, _, neg_txt = _pick_preferred_candidate(wrong_cands, select_rng)
            if teacher_correct:
                pos_r = canonical_y
                pos_txt = "<canonical_teacher>"
            else:
                if orig_text:
                    sft_ids = tokenizer.encode(orig_text, add_special_tokens=False)
                    if eos_id is not None:
                        sft_ids = sft_ids + [int(eos_id)]
                    pos_r = sft_ids[:max_resp_len] if sft_ids else canonical_y
                else:
                    pos_r = canonical_y
                pos_txt = "<verified_sft>"
            if not pos_r:
                pos_r = [fallback_tok]
            pos_tp, pos_ctx = _make_teacher_prompt(len(pos_r))
            neg_tp, neg_ctx = _make_teacher_prompt(len(neg_r))
            pair = {
                "pos": {
                    "student_prompt_ids": list(student_prompt),
                    "teacher_prompt_ids": pos_tp,
                    "response_ids": pos_r,
                    "loss_kind": "sfkl",
                    "context_tokens": pos_ctx,
                },
                "neg": {
                    "student_prompt_ids": list(student_prompt),
                    "teacher_prompt_ids": neg_tp,
                    "response_ids": neg_r,
                    "loss_kind": "srkl",
                    "context_tokens": neg_ctx,
                },
                "case_name": "case3_all_wrong",
                "is_case1_on_pair": False,
                "teacher_correct": teacher_correct,
                "uses_privileged": not teacher_correct,
            }
            local_counts["case3_all_wrong"] += 1
            if not teacher_correct:
                local_counts["case3_priv"] += 1
            local_counts["context_tokens"] += pos_ctx + neg_ctx

        pairs.append(pair)
        local_counts["pairs"] += 1
        if row_idx < 6 and dp_rank == 0:
            previews.append(
                {
                    "mode": "outcome_priv",
                    "block_idx": int(block_idx),
                    "dataset_idx": int(dataset_idx),
                    "case_name": pair["case_name"],
                    "teacher_correct": teacher_correct,
                    "uses_privileged": pair["uses_privileged"],
                    "num_correct_of_k": len(correct_cands),
                    "gold_boxed": gold_boxed,
                    "pos_preview": _clip_text(pos_txt, head=200, tail=200),
                    "neg_preview": _clip_text(neg_txt, head=200, tail=200),
                }
            )

    # Reduce stats across ranks.
    stat_keys = [
        "pairs",
        "rollouts",
        "truncated",
        "response_tokens",
        "rollout_correct",
        "prompt_pass_at_k",
        "teacher_correct",
        "teacher_wrong",
        "case1_mixed",
        "case2_all_correct",
        "case3_all_wrong",
        "case1_priv",
        "case2_priv",
        "case3_priv",
        "context_tokens",
    ]
    totals = torch.tensor([local_counts[k] for k in stat_keys], dtype=torch.long, device=device)
    if dist.is_available() and dist.is_initialized() and dp_world_size > 1:
        dist.all_reduce(totals, op=dist.ReduceOp.SUM)
    red = {k: int(totals[i].item()) for i, k in enumerate(stat_keys)}
    denom_pairs = max(1, red["pairs"])
    denom_rollouts = max(1, red["rollouts"])
    priv_total = red["case1_priv"] + red["case2_priv"] + red["case3_priv"]

    stats: dict[str, Any] = {
        "mode": mode,
        "block_idx": int(block_idx),
        "block_steps": int(block_steps),
        "num_rollouts_per_prompt": int(num_rollouts),
        "pairs": red["pairs"],
        "rollouts": red["rollouts"],
        "truncation_rate": red["truncated"] / denom_rollouts,
        "avg_response_tokens": red["response_tokens"] / denom_rollouts,
        "rollout_correct_rate": (red["rollout_correct"] / denom_rollouts) if mode == "outcome_priv" else None,
        "prompt_pass_at_k": (red["prompt_pass_at_k"] / denom_pairs) if mode == "outcome_priv" else None,
        "teacher_correct": red["teacher_correct"] if mode == "outcome_priv" else None,
        "teacher_wrong": red["teacher_wrong"] if mode == "outcome_priv" else None,
        "case_counts": {
            "case1_mixed": red["case1_mixed"],
            "case2_all_correct": red["case2_all_correct"],
            "case3_all_wrong": red["case3_all_wrong"],
            "case1_priv": red["case1_priv"],
            "case2_priv": red["case2_priv"],
            "case3_priv": red["case3_priv"],
        },
        "avg_context_tokens": red["context_tokens"] / max(1, priv_total * 2),
        "gen_seconds": gen_seconds,
    }

    if args.save and dp_rank == 0:
        os.makedirs(args.save, exist_ok=True)
        append_json(os.path.join(args.save, "student_gen_block_stats.jsonl"), stats)
        samples_path = os.path.join(args.save, "student_gen_block_samples.jsonl")
        for preview in previews:
            append_json(samples_path, preview)

    return ContrastivePairBlockDataset(pairs), stats


def _per_token_skewed_kls_vec(
    s: torch.Tensor,
    t: torch.Tensor,
    alpha_sfkl: torch.Tensor,
    alpha_srkl: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Inf-safe float32 (sfkl, srkl) for [M, V] logits with per-token [M] skew alphas."""
    inf_mask = torch.isinf(s) | torch.isinf(t)
    log_p = F.log_softmax(t, dim=-1, dtype=torch.float32)
    log_q = F.log_softmax(s, dim=-1, dtype=torch.float32)
    p = F.softmax(t, dim=-1, dtype=torch.float32)
    q = F.softmax(s, dim=-1, dtype=torch.float32)

    safe_log_p = torch.where(inf_mask, torch.zeros_like(log_p), log_p)
    safe_log_q = torch.where(inf_mask, torch.zeros_like(log_q), log_q)

    a1 = alpha_sfkl.to(dtype=torch.float32).clamp(0.0, 1.0).unsqueeze(-1)
    a2 = alpha_srkl.to(dtype=torch.float32).clamp(0.0, 1.0).unsqueeze(-1)

    log_a1 = torch.log(a1.clamp_min(1e-12))
    log_1ma1 = torch.log((1.0 - a1).clamp_min(1e-12))
    sfkl_mix = torch.logaddexp(log_a1 + safe_log_p, log_1ma1 + safe_log_q)
    sfkl_mix = torch.where(a1 <= 0.0, safe_log_q, sfkl_mix)
    sfkl_mix = torch.where(a1 >= 1.0, safe_log_p, sfkl_mix)

    log_a2 = torch.log(a2.clamp_min(1e-12))
    log_1ma2 = torch.log((1.0 - a2).clamp_min(1e-12))
    srkl_mix = torch.logaddexp(log_1ma2 + safe_log_p, log_a2 + safe_log_q)
    srkl_mix = torch.where(a2 <= 0.0, safe_log_p, srkl_mix)
    srkl_mix = torch.where(a2 >= 1.0, safe_log_q, srkl_mix)

    sfkl = torch.where(inf_mask, torch.zeros_like(log_p), p * (safe_log_p - sfkl_mix)).sum(dim=-1)
    srkl = torch.where(inf_mask, torch.zeros_like(log_q), q * (safe_log_q - srkl_mix)).sum(dim=-1)
    return sfkl, srkl


def _collect_token_target_logps(
    s: torch.Tensor,
    t: torch.Tensor,
    labels: torch.Tensor,
    chunk_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute detached float32 (student_tok_logps, teacher_tok_logps) at target labels in bounded chunks."""
    n = int(s.shape[0])
    step = n if (chunk_tokens <= 0 or n <= chunk_tokens) else int(chunk_tokens)
    s_parts: list[torch.Tensor] = []
    t_parts: list[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, n, step):
            end = min(start + step, n)
            sc = s[start:end]
            tc = t[start:end]
            lc = labels[start:end].clamp_min(0).clamp_max(sc.shape[-1] - 1)
            inf_mask = torch.isinf(sc) | torch.isinf(tc)
            log_q = F.log_softmax(sc, dim=-1, dtype=torch.float32)
            log_p = F.log_softmax(tc, dim=-1, dtype=torch.float32)
            safe_log_q = torch.where(inf_mask, torch.zeros_like(log_q), log_q)
            safe_log_p = torch.where(inf_mask, torch.zeros_like(log_p), log_p)
            idx = lc.unsqueeze(-1)
            s_parts.append(safe_log_q.gather(dim=-1, index=idx).squeeze(-1))
            t_parts.append(safe_log_p.gather(dim=-1, index=idx).squeeze(-1))
    return torch.cat(s_parts, dim=0), torch.cat(t_parts, dim=0)


def _chunk_pair_kl(
    s_c: torch.Tensor,
    t_c: torch.Tensor,
    w_c: torch.Tensor,
    is_sfkl_c: torch.Tensor,
    a1_c: torch.Tensor,
    a2_c: torch.Tensor,
) -> torch.Tensor:
    sfkl, srkl = _per_token_skewed_kls_vec(s_c, t_c, a1_c, a2_c)
    per_tok = torch.where(is_sfkl_c, sfkl, srkl)
    return (w_c * per_tok).sum()


def _chunk_token_nll(
    s_c: torch.Tensor,
    labels_c: torch.Tensor,
) -> torch.Tensor:
    log_q = F.log_softmax(s_c, dim=-1, dtype=torch.float32)
    safe_lab = labels_c.clamp_min(0).clamp_max(s_c.shape[-1] - 1)
    return -log_q.gather(dim=-1, index=safe_lab.unsqueeze(-1)).squeeze(-1)


def compute_contrastive_kd_loss(
    args,
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    response_labels: torch.Tensor,
    student_meta_label: torch.Tensor,
    pair_meta: dict[str, Any],
    progress: float = 1.0,
    alpha_state: dict[str, float | None] | None = None,
) -> tuple[torch.Tensor, dict[str, float | None]]:
    """Compute bounded-VRAM chunked Contrastive KD matching official DistiLLM-2 schedules (+ Case-1 margin)."""
    student_logits, teacher_logits = align_vocab_logits(student_logits, teacher_logits)
    n = int(student_logits.shape[0])
    pos_weight = float(getattr(args, "contrastive_pos_weight", 0.5))
    prog = min(1.0, max(0.0, float(progress)))
    if bool(getattr(args, "contrastive_gradual_beta", False)):
        # Exact official DistiLLM-2 formula (distillm_trainer.py:1074-1078), normalized so weights sum to 1.
        beta_t = 1.0 + 0.5 * min(1.0, 2.0 * prog)
        eff_pos_w = 0.5 * (2.0 - beta_t)
        eff_neg_w = 0.5 * beta_t
    else:
        eff_pos_w = pos_weight
        eff_neg_w = 1.0 - pos_weight
        beta_t = 2.0 * eff_neg_w

    base_a1 = float(getattr(args, "contrastive_base_alpha_1", getattr(args, "skew_alpha", 0.1)))
    base_a2 = float(getattr(args, "contrastive_base_alpha_2", getattr(args, "skew_alpha", 0.1)))
    adaptive_alpha = bool(getattr(args, "contrastive_adaptive_alpha", False))

    if n == 0 or response_labels.numel() == 0:
        empty = student_logits.reshape(-1)[:0].sum().float()
        return empty, {
            "kd_loss": 0.0,
            "kd_pos": 0.0,
            "kd_neg": 0.0,
            "margin_loss": 0.0,
            "margin_acc": 0.0,
            "case1_pairs": 0.0,
            "beta": beta_t,
            "mean_alpha_1": base_a1,
            "mean_alpha_2": base_a2,
            "logps_logqs_pos": None,
            "logqs_logps_neg": None,
        }

    seq_lens = [int(x) for x in (student_meta_label != -100).sum(dim=-1).tolist()]
    if sum(seq_lens) != n:
        raise ValueError(
            f"Contrastive seq_lens sum ({sum(seq_lens)}) != response tokens ({n})"
        )
    row_loss_kinds: list[str] = pair_meta["row_loss_kinds"]
    pair_is_case1: list[bool] = pair_meta["pair_is_case1"]
    if len(row_loss_kinds) != len(seq_lens) or len(seq_lens) % 2 != 0:
        raise ValueError(
            f"Expected even number of rows matching row_loss_kinds; got {len(seq_lens)} vs {len(row_loss_kinds)}"
        )

    margin_w = float(getattr(args, "contrastive_margin_weight", 0.0))
    margin_beta = float(getattr(args, "contrastive_margin_beta", 2.0))
    margin_gamma = float(getattr(args, "contrastive_margin_gamma", 0.5))
    chunk_tokens = int(getattr(args, "pad_loss_chunk_tokens", 512))

    device = student_logits.device
    pos_tok_mask = torch.zeros(n, dtype=torch.bool, device=device)
    is_sfkl_mask = torch.zeros(n, dtype=torch.bool, device=device)
    row_slices: list[slice] = []
    offset = 0
    for r_idx, L in enumerate(seq_lens):
        sl = slice(offset, offset + L)
        row_slices.append(sl)
        if L > 0:
            if r_idx % 2 == 0:
                pos_tok_mask[sl] = True
            if row_loss_kinds[r_idx] == "sfkl":
                is_sfkl_mask[sl] = True
        offset += L

    # Exact official DistiLLM-2 adaptive skew alpha (distillm_trainer.py:1147-1187).
    a1_tok = torch.full((n,), base_a1, dtype=torch.float32, device=device)
    a2_tok = torch.full((n,), base_a2, dtype=torch.float32, device=device)
    logps_logqs_pos_vals: list[float] = []
    logqs_logps_neg_vals: list[float] = []
    if adaptive_alpha:
        s_tok_lp, t_tok_lp = _collect_token_target_logps(
            student_logits.detach(), teacher_logits.detach(), response_labels, chunk_tokens
        )
        anchor_logp_logq = alpha_state.get("logp_logq") if alpha_state is not None else None
        anchor_logq_logp = alpha_state.get("logq_logp") if alpha_state is not None else None
        with torch.no_grad():
            for r_idx, L in enumerate(seq_lens):
                if L <= 0:
                    continue
                sl = row_slices[r_idx]
                p_geo = float(torch.exp(t_tok_lp[sl].mean()).item())
                q_geo = float(torch.exp(s_tok_lp[sl].mean()).item())
                if r_idx % 2 == 0:
                    delta_pos = p_geo - q_geo
                    logps_logqs_pos_vals.append(delta_pos)
                    if anchor_logp_logq is not None and base_a1 > 1e-2:
                        anchor_1 = (1.0 - base_a1) * float(anchor_logp_logq)
                        denom = delta_pos + 1e-5
                        raw_a1 = (1.0 - anchor_1 / denom) if abs(denom) > 1e-12 else base_a1
                        a1_r = min(base_a1, max(1e-2, raw_a1))
                        a1_tok[sl] = a1_r
                else:
                    delta_neg = q_geo - p_geo
                    logqs_logps_neg_vals.append(delta_neg)
                    if anchor_logq_logp is not None and base_a2 > 1e-2:
                        anchor_2 = (1.0 - base_a2) * float(anchor_logq_logp)
                        denom = delta_neg + 1e-5
                        raw_a2 = (1.0 - anchor_2 / denom) if abs(denom) > 1e-12 else base_a2
                        a2_r = min(base_a2, max(1e-2, raw_a2))
                        a2_tok[sl] = a2_r

    # Per-sequence KL averaging matching official DistiLLM-2 (average_log_prob=True, losses.mean()).
    num_pairs = len(seq_lens) // 2
    valid_pairs = max(
        1,
        sum(1 for i in range(num_pairs) if seq_lens[2 * i] > 0 or seq_lens[2 * i + 1] > 0),
    )
    n_pos_rows = sum(1 for i in range(num_pairs) if seq_lens[2 * i] > 0)
    n_neg_rows = sum(1 for i in range(num_pairs) if seq_lens[2 * i + 1] > 0)

    weights = torch.zeros(n, dtype=torch.float32, device=device)
    pos_eval_w = torch.zeros(n, dtype=torch.float32, device=device)
    neg_eval_w = torch.zeros(n, dtype=torch.float32, device=device)
    for i in range(num_pairs):
        L_pos = seq_lens[2 * i]
        L_neg = seq_lens[2 * i + 1]
        if L_pos > 0 and L_neg > 0:
            weights[row_slices[2 * i]] = eff_pos_w / float(valid_pairs * L_pos)
            weights[row_slices[2 * i + 1]] = eff_neg_w / float(valid_pairs * L_neg)
        elif L_pos > 0:
            weights[row_slices[2 * i]] = 1.0 / float(valid_pairs * L_pos)
        elif L_neg > 0:
            weights[row_slices[2 * i + 1]] = 1.0 / float(valid_pairs * L_neg)
        if L_pos > 0:
            pos_eval_w[row_slices[2 * i]] = 1.0 / float(max(1, n_pos_rows) * L_pos)
        if L_neg > 0:
            neg_eval_w[row_slices[2 * i + 1]] = 1.0 / float(max(1, n_neg_rows) * L_neg)

    step = n if (chunk_tokens <= 0 or n <= chunk_tokens) else int(chunk_tokens)
    use_ckpt = student_logits.requires_grad and chunk_tokens > 0 and n > chunk_tokens

    kd_total: torch.Tensor | None = None
    pos_sum_det = 0.0
    neg_sum_det = 0.0
    for start in range(0, n, step):
        end = min(start + step, n)
        s_c = student_logits[start:end]
        t_c = teacher_logits[start:end]
        w_c = weights[start:end]
        is_c = is_sfkl_mask[start:end]
        a1_c = a1_tok[start:end]
        a2_c = a2_tok[start:end]
        if use_ckpt:
            part = checkpoint(
                _chunk_pair_kl, s_c, t_c, w_c, is_c, a1_c, a2_c, use_reentrant=False
            )
        else:
            part = _chunk_pair_kl(s_c, t_c, w_c, is_c, a1_c, a2_c)
        kd_total = part if kd_total is None else (kd_total + part)

        with torch.no_grad():
            sfkl_d, srkl_d = _per_token_skewed_kls_vec(s_c.detach(), t_c.detach(), a1_c, a2_c)
            pt_d = torch.where(is_c, sfkl_d, srkl_d)
            pos_sum_det += float((pt_d * pos_eval_w[start:end]).sum().item())
            neg_sum_det += float((pt_d * neg_eval_w[start:end]).sum().item())

    kd_loss = kd_total if kd_total is not None else student_logits.reshape(-1)[:0].sum().float()
    kd_pos_val = pos_sum_det
    kd_neg_val = neg_sum_det

    margin_loss_val = 0.0
    margin_acc_val = 0.0
    active_case1_indices = [
        i
        for i, flag in enumerate(pair_is_case1)
        if flag and seq_lens[2 * i] > 0 and seq_lens[2 * i + 1] > 0
    ]
    total_loss = kd_loss

    if margin_w > 0.0 and active_case1_indices:
        # Compute length-normalized sequence log-probs in bounded chunks over only Case-1 tokens.
        case1_tok_mask = torch.zeros(n, dtype=torch.bool, device=device)
        for i in active_case1_indices:
            case1_tok_mask[row_slices[2 * i]] = True
            case1_tok_mask[row_slices[2 * i + 1]] = True

        nll_parts: list[torch.Tensor] = []
        for start in range(0, n, step):
            end = min(start + step, n)
            cm = case1_tok_mask[start:end]
            if not bool(cm.any()):
                continue
            s_c = student_logits[start:end][cm]
            l_c = response_labels[start:end][cm]
            if use_ckpt:
                part_nll = checkpoint(_chunk_token_nll, s_c, l_c, use_reentrant=False)
            else:
                part_nll = _chunk_token_nll(s_c, l_c)
            nll_parts.append(part_nll)

        nll_flat = torch.cat(nll_parts, dim=0)
        cursor = 0
        margins: list[torch.Tensor] = []
        correct_order = 0
        pair_lps: dict[int, float | torch.Tensor] = {}
        active_set = set(active_case1_indices)
        for r_idx, L in enumerate(seq_lens):
            p_idx = r_idx // 2
            if p_idx in active_set:
                seg = nll_flat[cursor : cursor + L]
                cursor += L
                avg_lp = -seg.mean()
                if r_idx % 2 == 0:
                    pair_lps[p_idx] = avg_lp
                else:
                    lp_pos = pair_lps[p_idx]
                    lp_neg = avg_lp
                    margins.append(
                        F.softplus(-margin_beta * (lp_pos - lp_neg - margin_gamma))
                    )
                    if float((lp_pos - lp_neg).detach().item()) > 0.0:
                        correct_order += 1

        margin_loss = torch.stack(margins).mean()
        total_loss = kd_loss + margin_w * margin_loss
        margin_loss_val = float(margin_loss.detach().item())
        margin_acc_val = correct_order / float(len(active_case1_indices))

    mean_a1 = float(a1_tok[pos_tok_mask].mean().item()) if bool(pos_tok_mask.any()) else base_a1
    mean_a2 = float(a2_tok[~pos_tok_mask].mean().item()) if bool((~pos_tok_mask).any()) else base_a2
    mean_lp_lq = (
        sum(logps_logqs_pos_vals) / float(len(logps_logqs_pos_vals))
        if logps_logqs_pos_vals
        else None
    )
    mean_lq_lp = (
        sum(logqs_logps_neg_vals) / float(len(logqs_logps_neg_vals))
        if logqs_logps_neg_vals
        else None
    )

    return total_loss, {
        "kd_loss": float(kd_loss.detach().item()),
        "kd_pos": kd_pos_val,
        "kd_neg": kd_neg_val,
        "margin_loss": margin_loss_val,
        "margin_acc": margin_acc_val,
        "case1_pairs": float(len(active_case1_indices)),
        "beta": beta_t,
        "mean_alpha_1": mean_a1,
        "mean_alpha_2": mean_a2,
        "logps_logqs_pos": mean_lp_lq,
        "logqs_logps_neg": mean_lq_lp,
    }
