"""Verified on-policy block generation using colocated vLLM."""

from __future__ import annotations

import math
import os
import random
import re
from typing import Any

import torch
import torch.distributed as dist
from torch.utils.data import Dataset

from common.checkpoints import append_json
from data_utils.lm_datasets import _pack_example
from tools.ensure_math_boxed import extract_last_boxed

_WS_RE = re.compile(r"\s+")


def _normalize_boxed(expr: str) -> str:
    value = expr.strip()
    if value.startswith("$") and value.endswith("$") and len(value) >= 2:
        value = value[1:-1].strip()
    value = value.rstrip(".,;")
    return _WS_RE.sub("", value)


def _load_math_verify():
    try:
        from latex2sympy2_extended import NormalizationConfig
        from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify

        gold_config = [LatexExtractionConfig(), ExprExtractionConfig()]
        pred_config = [
            LatexExtractionConfig(
                normalization_config=NormalizationConfig(
                    nits=False,
                    malformed_operators=False,
                    basic_latex=True,
                    equations=True,
                    boxed="all",
                    units=True,
                ),
                boxed_match_priority=0,
                try_extract_without_anchor=False,
            ),
            ExprExtractionConfig(),
        ]
        return parse, verify, gold_config, pred_config, "math_verify"
    except ImportError:
        return None, None, None, None, "boxed_string_fallback"


def _safe_parse(parse_fn, text: str, config: list[Any], timeout: int, first_match: bool = False) -> list[Any]:
    if parse_fn is None or not text:
        return []
    kwargs: dict[str, Any] = {"extraction_config": config}
    if first_match:
        kwargs["extraction_mode"] = "first_match"
    try:
        return list(parse_fn(text, parsing_timeout=timeout, **kwargs))
    except TypeError:
        try:
            return list(parse_fn(text, **kwargs))
        except Exception:
            return []
    except Exception:
        return []


def _safe_verify(verify_fn, gold_parsed: list[Any], pred_parsed: list[Any], timeout: int) -> bool:
    if verify_fn is None or not gold_parsed or not pred_parsed:
        return False
    try:
        return bool(verify_fn(gold_parsed, pred_parsed, timeout_seconds=timeout))
    except TypeError:
        try:
            return bool(verify_fn(gold_parsed, pred_parsed))
        except Exception:
            return False
    except Exception:
        return False


def _clip_text(text: str, head: int = 400, tail: int = 400) -> str:
    if len(text) <= head + tail + 5:
        return text
    return f"{text[:head]}\n...\n{text[-tail:]}"


class MathAnswerVerifier:
    """Verify student-generated math responses against canonical boxed answers."""

    def __init__(self, tokenizer, max_new_tokens: int, timeout: int = 2):
        self.tokenizer = tokenizer
        self.eos_id = getattr(tokenizer, "eos_token_id", None)
        self.max_new_tokens = int(max_new_tokens)
        self.timeout = int(timeout)
        self._gold_cache: dict[int, tuple[str | None, list[Any]]] = {}
        (
            self._parse_fn,
            self._verify_fn,
            self._gold_config,
            self._pred_config,
            self.backend,
        ) = _load_math_verify()

    def _get_gold(self, dataset_idx: int, reference_text: str) -> tuple[str | None, list[Any]]:
        if dataset_idx in self._gold_cache:
            return self._gold_cache[dataset_idx]
        gold_boxed = extract_last_boxed(reference_text)
        if self._parse_fn is None:
            parsed: list[Any] = []
        elif gold_boxed is not None:
            parsed = _safe_parse(
                self._parse_fn,
                f"\\boxed{{{gold_boxed}}}",
                self._gold_config,
                timeout=self.timeout,
            )
            if not parsed:
                parsed = _safe_parse(
                    self._parse_fn,
                    f"${gold_boxed}$" if "$" not in gold_boxed else gold_boxed,
                    self._gold_config,
                    timeout=self.timeout,
                )
        else:
            parsed = _safe_parse(
                self._parse_fn,
                reference_text,
                self._pred_config,
                timeout=self.timeout,
                first_match=True,
            )
        entry = (gold_boxed, parsed)
        self._gold_cache[dataset_idx] = entry
        return entry

    def verify_one(
        self,
        dataset_idx: int,
        reference_text: str,
        response_ids: list[int],
        decoded_response: str,
    ) -> dict[str, Any]:
        is_truncated = (
            self.eos_id is not None
            and (not response_ids or response_ids[-1] != self.eos_id)
            and len(response_ids) >= self.max_new_tokens
        )
        gold_boxed, gold_parsed = self._get_gold(dataset_idx, reference_text)
        pred_boxed = extract_last_boxed(decoded_response)
        has_boxed = pred_boxed is not None
        gold_ok = (gold_boxed is not None) or bool(gold_parsed)
        is_correct = False

        if gold_boxed is not None and pred_boxed is not None:
            if _normalize_boxed(gold_boxed) == _normalize_boxed(pred_boxed):
                is_correct = True

        if not is_correct and self._parse_fn is not None and gold_parsed:
            pred_target = f"\\boxed{{{pred_boxed}}}" if pred_boxed is not None else decoded_response
            pred_parsed = _safe_parse(
                self._parse_fn,
                pred_target,
                self._pred_config,
                timeout=self.timeout,
                first_match=True,
            )
            if pred_parsed:
                is_correct = _safe_verify(self._verify_fn, gold_parsed, pred_parsed, self.timeout)

        return {
            "is_correct": is_correct,
            "has_boxed": has_boxed,
            "gold_ok": gold_ok,
            "is_truncated": is_truncated,
            "response_tokens": len(response_ids),
            "gold_boxed": gold_boxed,
            "pred_boxed": pred_boxed,
        }


class PromptCursor:
    """Deterministic shuffled cursor over dataset indices shared identically across ranks."""

    def __init__(self, size: int, seed: int = 42):
        if size < 1:
            raise ValueError("Dataset size must be >= 1")
        self.size = int(size)
        self._rng = random.Random(int(seed))
        self._order: list[int] = []
        self._pos = 0

    def take(self, count: int) -> list[int]:
        if count < 0:
            raise ValueError("count must be >= 0")
        picked: list[int] = []
        while len(picked) < count:
            if self._pos >= len(self._order):
                self._order = list(range(self.size))
                self._rng.shuffle(self._order)
                self._pos = 0
            remaining = count - len(picked)
            take_n = min(remaining, len(self._order) - self._pos)
            picked.extend(self._order[self._pos : self._pos + take_n])
            self._pos += take_n
        return picked


class OnPolicyBlockDataset(Dataset):
    """Rank-local dataset holding verified on-policy trajectories for one block."""

    def __init__(self, samples: list[dict[str, Any]], pad_id: int, model_type: str):
        self.samples = list(samples)
        self.pad_id = pad_id
        self.model_type = model_type

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.samples[idx]

    def collate(self, items: list[dict[str, Any]]):
        width = max(len(item["input_ids"]) for item in items)
        model_data = {
            "input_ids": torch.full((len(items), width), self.pad_id, dtype=torch.long),
            "attention_mask": torch.zeros((len(items), width), dtype=torch.long),
        }
        no_model_data = {
            "label": torch.full((len(items), width), -100, dtype=torch.long),
        }
        if self.model_type == "gpt2":
            model_data["position_ids"] = torch.zeros((len(items), width), dtype=torch.long)
        for row, item in enumerate(items):
            size = len(item["input_ids"])
            model_data["input_ids"][row, :size] = torch.tensor(item["input_ids"], dtype=torch.long)
            model_data["attention_mask"][row, :size] = 1
            no_model_data["label"][row, :size] = torch.tensor(item["label"], dtype=torch.long)
            if "position_ids" in model_data:
                model_data["position_ids"][row, :size] = torch.arange(size, dtype=torch.long)
        no_model_data["loss_mask"] = (no_model_data["label"] != -100).float()
        return model_data, no_model_data

    @staticmethod
    def move_to_device(model_data, no_model_data, device):
        for batch in (model_data, no_model_data):
            for key, value in batch.items():
                if isinstance(value, torch.Tensor):
                    batch[key] = value.to(device)
        return model_data, no_model_data


def _extract_prompt_and_ref(base_dataset, idx: int) -> tuple[list[int], str]:
    samples = getattr(base_dataset, "samples", None)
    answers = getattr(base_dataset, "answers", None)
    sample = samples[idx][0] if samples is not None else base_dataset[idx][0]
    prompt_ids = list(sample["prompt_ids"])
    if answers and idx < len(answers) and answers[idx]:
        ref_text = answers[idx][0]
    else:
        ref_text = sample.get("response", "")
    return prompt_ids, ref_text


def _select_audit_rows(audit_rows: list[dict[str, Any]], limit: int = 16) -> list[dict[str, Any]]:
    correct_rows = [r for r in audit_rows if r["is_correct"]]
    wrong_rows = [r for r in audit_rows if not r["is_correct"]]
    selected = correct_rows[:8] + wrong_rows[: limit - min(len(correct_rows), 8)]
    if len(selected) < limit:
        chosen = {id(r) for r in selected}
        for row in audit_rows:
            if id(row) not in chosen:
                selected.append(row)
                if len(selected) >= limit:
                    break
    return selected


def generate_on_policy_block_dataset(
    args,
    model,
    student_generator,
    tokenizer,
    base_dataset,
    device,
    block_idx: int,
    block_steps: int,
    verifier: MathAnswerVerifier,
    prompt_cursor: PromptCursor,
    dp_rank: int = 0,
    dp_world_size: int = 1,
    prev_pass_rate: float | None = None,
):
    """Generate and verify on-policy trajectories until a block of `block_steps` is filled."""
    samples_per_step = args.batch_size * args.gradient_accumulation_steps * dp_world_size
    needed = block_steps * samples_per_step
    max_rounds = int(getattr(args, "on_policy_max_gen_rounds", 10))
    round_max_prompts = int(getattr(args, "on_policy_round_max_prompts", 0) or 0)
    min_verified_ratio = float(getattr(args, "on_policy_min_verified_ratio", 0.10))
    distributed = dist.is_available() and dist.is_initialized() and dp_world_size > 1

    deduped: list[tuple[int, list[int], list[int], str]] = []
    seen: set[tuple[int, tuple[int, ...]]] = set()
    all_audit: list[dict[str, Any]] = []
    total_generated = 0
    total_verified = 0
    total_boxed = 0
    total_gold_ok = 0
    total_truncated = 0
    total_tokens = 0
    rounds_run = 0

    for round_idx in range(1, max_rounds + 1):
        if len(deduped) >= needed:
            break
        rounds_run = round_idx
        remaining = needed - len(deduped)
        if total_generated > 0:
            est_rate = max(0.05, min(1.0, total_verified / total_generated))
        else:
            est_rate = max(0.10, min(1.0, prev_pass_rate if prev_pass_rate is not None else 0.5))

        raw_req = int(math.ceil((remaining / est_rate) * 1.15))
        min_req = max(dp_world_size, samples_per_step)
        max_req = min(len(base_dataset), max(needed * 2, 4096))
        if round_max_prompts > 0:
            max_req = min(max_req, round_max_prompts)
        raw_req = max(min(min_req, max_req), min(raw_req, max_req))

        round_indices = prompt_cursor.take(raw_req)
        local_indices = round_indices[dp_rank::dp_world_size]

        local_accepted: list[tuple[int, list[int], list[int], str]] = []
        local_audit: list[dict[str, Any]] = []
        local_totals = {
            "generated": 0,
            "verified": 0,
            "boxed": 0,
            "gold_ok": 0,
            "truncated": 0,
            "response_tokens": 0,
        }

        if local_indices:
            prompt_refs = [_extract_prompt_and_ref(base_dataset, idx) for idx in local_indices]
            prompt_id_lists = [p for p, _ in prompt_refs]
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            pairs = student_generator.run_sample_prompts(
                model, prompt_id_lists, device, do_sample=True
            )
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            decoded_responses = tokenizer.batch_decode(
                [resp for _, resp in pairs], skip_special_tokens=True
            )
            for orig_idx, (p_ids, r_ids), (_, ref_text), decoded in zip(
                local_indices, pairs, prompt_refs, decoded_responses
            ):
                res = verifier.verify_one(orig_idx, ref_text, r_ids, decoded)
                local_totals["generated"] += 1
                local_totals["verified"] += int(res["is_correct"])
                local_totals["boxed"] += int(res["has_boxed"])
                local_totals["gold_ok"] += int(res["gold_ok"])
                local_totals["truncated"] += int(res["is_truncated"])
                local_totals["response_tokens"] += int(res["response_tokens"])

                if res["is_correct"]:
                    local_accepted.append((int(orig_idx), p_ids, r_ids, decoded))

                if len(all_audit) + len(local_audit) < 16:
                    local_audit.append(
                        {
                            "block_idx": int(block_idx),
                            "round": int(round_idx),
                            "dataset_idx": int(orig_idx),
                            "gold_boxed": res["gold_boxed"],
                            "pred_boxed": res["pred_boxed"],
                            "is_correct": res["is_correct"],
                            "has_boxed": res["has_boxed"],
                            "is_truncated": res["is_truncated"],
                            "response_tokens": res["response_tokens"],
                            "reference_tail": ref_text[-400:],
                            "student_response": _clip_text(decoded, head=400, tail=400),
                        }
                    )

        if distributed:
            gathered_accepted = [None] * dp_world_size
            gathered_totals = [None] * dp_world_size
            gathered_audit = [None] * dp_world_size
            dist.all_gather_object(gathered_accepted, local_accepted)
            dist.all_gather_object(gathered_totals, local_totals)
            dist.all_gather_object(gathered_audit, local_audit)
        else:
            gathered_accepted = [local_accepted]
            gathered_totals = [local_totals]
            gathered_audit = [local_audit]

        for rank_items in gathered_accepted:
            for item in rank_items:
                dedup_key = (item[0], tuple(item[2]))
                if dedup_key in seen:
                    continue
                seen.add(dedup_key)
                deduped.append(item)

        for totals in gathered_totals:
            total_generated += totals["generated"]
            total_verified += totals["verified"]
            total_boxed += totals["boxed"]
            total_gold_ok += totals["gold_ok"]
            total_truncated += totals["truncated"]
            total_tokens += totals["response_tokens"]

        if dp_rank == 0:
            for rank_rows in gathered_audit:
                all_audit.extend(rank_rows)

    denom = max(1, total_generated)
    min_required = max(1, int(math.ceil(needed * min_verified_ratio)))
    stats = {
        "block_idx": int(block_idx),
        "block_steps": int(block_steps),
        "needed": int(needed),
        "rounds": int(rounds_run),
        "generated": int(total_generated),
        "verified": int(total_verified),
        "unique_verified": len(deduped),
        "repeated": 0,
        "pass_rate": total_verified / denom,
        "boxed_rate": total_boxed / denom,
        "gold_ok_rate": total_gold_ok / denom,
        "truncation_rate": total_truncated / denom,
        "avg_response_tokens": total_tokens / denom,
        "fallback_to_off_policy": False,
        "backend": verifier.backend,
    }

    if len(deduped) < min_required:
        stats["fallback_to_off_policy"] = True
        if args.save and dp_rank == 0:
            os.makedirs(args.save, exist_ok=True)
            append_json(os.path.join(args.save, "on_policy_block_stats.jsonl"), stats)
        return None, stats

    shuffle_rng = random.Random(int(args.seed) + 7919 * int(block_idx))
    pool = list(deduped)
    shuffle_rng.shuffle(pool)

    if len(pool) >= needed:
        selected = pool[:needed]
        stats["repeated"] = 0
    else:
        selected = []
        while len(selected) < needed:
            cycle = list(pool)
            shuffle_rng.shuffle(cycle)
            take_n = min(len(cycle), needed - len(selected))
            selected.extend(cycle[:take_n])
        stats["repeated"] = needed - len(pool)

    rank_items = selected[dp_rank::dp_world_size]
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    packed_samples = [
        _pack_example(
            p_ids,
            r_ids,
            base_dataset.max_length,
            base_dataset.max_prompt_length,
            decoded,
            marker_count=0,
        )
        for _, p_ids, r_ids, decoded in rank_items
    ]
    block_dataset = OnPolicyBlockDataset(packed_samples, pad_id, args.model_type)

    if args.save and dp_rank == 0:
        os.makedirs(args.save, exist_ok=True)
        append_json(os.path.join(args.save, "on_policy_block_stats.jsonl"), stats)
        samples_path = os.path.join(args.save, "on_policy_block_samples.jsonl")
        for row in _select_audit_rows(all_audit, limit=16):
            append_json(samples_path, row)

    return block_dataset, stats
