from __future__ import annotations

import os
import random
import re
from typing import Any

import torch
import torch.distributed as dist
from torch.utils.data import Dataset

from common.checkpoints import append_json
from data_utils.lm_datasets import _pack_example, complete_visible_steps_with_spans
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


class EpochBufferVerifier:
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


def build_verified_sample(base_dataset, orig_idx: int, prompt_ids: list[int],
                          response_ids: list[int], decoded_response: str):
    """Build a pickle-safe CPU ``(sample, None)`` pair matching ``LMTrainDataset``."""
    sample = _pack_example(
        prompt_ids,
        response_ids,
        base_dataset.max_length,
        base_dataset.max_prompt_length,
        decoded_response,
        marker_count=0,
    )
    sample["step_spans"] = []
    sample["marker_count"] = 0
    sample["is_epoch_buffer"] = True
    if base_dataset.needs_self_distill_context:
        try:
            step_texts, step_token_spans = complete_visible_steps_with_spans(
                sample, base_dataset.tokenizer, base_dataset.separator
            )
        except (ValueError, NotImplementedError):
            step_texts, step_token_spans = [], []
        sample["self_distill_steps"] = step_texts
        sample["self_distill_step_token_spans"] = step_token_spans
        sample["self_distill_record"] = base_dataset.raw[orig_idx]
    return sample, None


class MergedEpochDataset(Dataset):
    """Concatenation of the base canonical dataset and verified epoch-buffer samples."""

    def __init__(self, base_dataset, extra_samples):
        self.base_dataset = base_dataset
        self.extra_samples = list(extra_samples)

    def __len__(self):
        return len(self.base_dataset) + len(self.extra_samples)

    def __getitem__(self, idx):
        if idx < 0:
            idx += len(self)
        if not 0 <= idx < len(self):
            raise IndexError(idx)
        base_len = len(self.base_dataset)
        if idx < base_len:
            return self.base_dataset[idx]
        return self.extra_samples[idx - base_len]

    def collate(self, samples):
        model_data, no_model_data, gen_data, t_data, t_meta = self.base_dataset.collate(samples)
        no_model_data["is_epoch_buffer"] = torch.tensor(
            [bool(pair[0].get("is_epoch_buffer", False)) for pair in samples],
            dtype=torch.bool,
        )
        return model_data, no_model_data, gen_data, t_data, t_meta

    @staticmethod
    def move_to_device(model_data, no_model_data, gen_data, device):
        for batch in (model_data, no_model_data, gen_data):
            if batch is not None:
                for key, value in batch.items():
                    if isinstance(value, torch.Tensor):
                        batch[key] = value.to(device)
        return model_data, no_model_data, gen_data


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


def generate_verified_epoch_buffer(
    args,
    model,
    student_generator,
    tokenizer,
    base_dataset,
    device,
    epoch: int,
    verifier: EpochBufferVerifier,
    dp_rank: int = 0,
    dp_world_size: int = 1,
):
    """Generate a ratio of base prompts, verify against ground truth, and sync across ranks."""
    ratio = float(getattr(args, "epoch_buffer_ratio", 0.25))
    if not 0.0 <= ratio <= 1.0:
        raise ValueError(f"--epoch-buffer-ratio must be in [0, 1], got {ratio}")

    empty_stats = {
        "epoch": int(epoch),
        "generated": 0,
        "verified": 0,
        "accepted": 0,
        "pass_rate": 0.0,
        "boxed_rate": 0.0,
        "gold_ok_rate": 0.0,
        "truncation_rate": 0.0,
        "avg_response_tokens": 0.0,
        "backend": verifier.backend,
    }
    if ratio <= 0.0 or len(base_dataset) == 0:
        return [], empty_stats

    num_to_gen = min(len(base_dataset), max(1, int(round(len(base_dataset) * ratio))))
    if not student_generator.use_vllm and dp_world_size > 1 and len(base_dataset) >= dp_world_size:
        num_to_gen = max(dp_world_size, num_to_gen)

    selected_indices = random.Random(int(args.seed) + 31337 * int(epoch)).sample(
        range(len(base_dataset)), num_to_gen
    )
    local_indices = selected_indices[dp_rank::dp_world_size]

    keep_unverified = bool(getattr(args, "epoch_buffer_keep_unverified", False))
    max_samples = int(getattr(args, "epoch_buffer_max_samples", 0) or 0)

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
        pairs = student_generator.run_sample_prompts(model, prompt_id_lists, device)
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

            if keep_unverified or res["is_correct"]:
                local_accepted.append((int(orig_idx), p_ids, r_ids, decoded))

            if len(local_audit) < 16:
                local_audit.append(
                    {
                        "epoch": int(epoch),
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

    distributed = dist.is_available() and dist.is_initialized() and dp_world_size > 1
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

    deduped: list[tuple[int, list[int], list[int], str]] = []
    seen: set[tuple[int, tuple[int, ...]]] = set()
    for rank_items in gathered_accepted:
        for item in rank_items:
            dedup_key = (item[0], tuple(item[2]))
            if dedup_key in seen:
                continue
            seen.add(dedup_key)
            deduped.append(item)

    if max_samples > 0 and len(deduped) > max_samples:
        deduped = deduped[:max_samples]

    total_gen = sum(t["generated"] for t in gathered_totals)
    total_verified = sum(t["verified"] for t in gathered_totals)
    total_boxed = sum(t["boxed"] for t in gathered_totals)
    total_gold_ok = sum(t["gold_ok"] for t in gathered_totals)
    total_truncated = sum(t["truncated"] for t in gathered_totals)
    total_tokens = sum(t["response_tokens"] for t in gathered_totals)
    denom = max(1, total_gen)

    agg_stats = {
        "epoch": int(epoch),
        "ratio": ratio,
        "keep_unverified": keep_unverified,
        "generated": total_gen,
        "verified": total_verified,
        "accepted": len(deduped),
        "pass_rate": total_verified / denom,
        "boxed_rate": total_boxed / denom,
        "gold_ok_rate": total_gold_ok / denom,
        "truncation_rate": total_truncated / denom,
        "avg_response_tokens": total_tokens / denom,
        "backend": verifier.backend,
    }

    extra_samples = [
        build_verified_sample(base_dataset, orig_idx, p_ids, r_ids, decoded)
        for orig_idx, p_ids, r_ids, decoded in deduped
    ]

    if args.save and dp_rank == 0:
        os.makedirs(args.save, exist_ok=True)
        append_json(os.path.join(args.save, "epoch_buffer_stats.jsonl"), agg_stats)
        all_audit = [row for rank_rows in gathered_audit for row in rank_rows]
        correct_rows = [r for r in all_audit if r["is_correct"]]
        wrong_rows = [r for r in all_audit if not r["is_correct"]]
        selected_audit = correct_rows[:8] + wrong_rows[: 16 - min(len(correct_rows), 8)]
        if len(selected_audit) < 16:
            chosen = set(id(r) for r in selected_audit)
            for r in all_audit:
                if id(r) not in chosen:
                    selected_audit.append(r)
                    if len(selected_audit) >= 16:
                        break
        samples_path = os.path.join(args.save, "epoch_buffer_samples.jsonl")
        for row in selected_audit:
            append_json(samples_path, row)

    return extra_samples, agg_stats
