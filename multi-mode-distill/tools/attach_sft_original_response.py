"""Attach original SFT responses from openbmb/UltraInteract_sft (Math_CoT) to math_boxed JSONL.

For each row in ``generated_train_math_boxed*.jsonl``:
1. Match its raw prompt against ``openbmb/UltraInteract_sft`` filtered to
   ``task == "Math_CoT"`` (exact normalized match first, then body-normalized fallback).
2. If unmatched (or empty response), drop the row.
3. Add the matched SFT ``response`` as ``original_response`` while keeping the
   teacher ``output``/``response`` field untouched, writing atomically (in-place
   by default when ``--output-jsonl`` is omitted).
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any

from data_utils.records import get_raw_prompt
from tools.ensure_math_boxed import (
    _first_response_text,
    _read_jsonl,
    deduplicate_records,
    extract_last_boxed,
    write_jsonl_atomic,
)
from tools.verify_teacher_ultrainteract import (
    _iter_sft_rows,
    _write_json_atomic,
    normalize_prompt_body,
    normalize_prompt_exact,
)


def has_valid_original_response(record: dict[str, Any]) -> bool:
    """Return True if ``record`` has a non-empty string ``original_response`` field."""
    orig = record.get("original_response")
    return isinstance(orig, str) and bool(orig.strip())


def file_has_original_response(path: str) -> bool:
    """Return True iff ``path`` exists, has >=1 non-empty JSONL row, and all have ``original_response``."""
    if not path or not os.path.isfile(path):
        return False
    count = 0
    try:
        with open(path, "r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                obj = json.loads(line)
                if not isinstance(obj, dict) or not has_valid_original_response(obj):
                    return False
                count += 1
    except (OSError, json.JSONDecodeError):
        return False
    return count > 0


def _store_index_response(index: dict[str, str], key: str, response: str) -> None:
    if not key:
        return
    existing = index.get(key)
    if existing is None:
        index[key] = response
        return
    # Defensive tie-break: keep the first response, upgrading only if it lacks \boxed{}
    # and the newer response contains a balanced \boxed{}.
    if extract_last_boxed(existing) is None and extract_last_boxed(response) is not None:
        index[key] = response


def load_sft_math_cot_response_index(
    sft_source: str,
    split: str = "train",
) -> tuple[dict[str, str], dict[str, str], dict[str, int]]:
    """Build exact and body-normalized ``instruction -> response`` maps for ``task == 'Math_CoT'``."""
    exact_index: dict[str, str] = {}
    body_index: dict[str, str] = {}
    total_sft_rows = 0
    math_cot_rows = 0

    for row in _iter_sft_rows(sft_source, split=split):
        total_sft_rows += 1
        task = str(row.get("task", "")).strip().lower()
        if task != "math_cot":
            continue
        instruction = row.get("instruction")
        response = row.get("response")
        if (
            not isinstance(instruction, str)
            or not instruction.strip()
            or not isinstance(response, str)
            or not response.strip()
        ):
            continue
        math_cot_rows += 1
        _store_index_response(exact_index, normalize_prompt_exact(instruction), response)
        _store_index_response(body_index, normalize_prompt_body(instruction), response)

    sft_stats = {
        "total_sft_rows": total_sft_rows,
        "math_cot_rows": math_cot_rows,
        "unique_exact_prompts": len(exact_index),
        "unique_body_prompts": len(body_index),
    }
    return exact_index, body_index, sft_stats


def _extract_teacher_prompt(record: dict[str, Any]) -> str:
    try:
        return get_raw_prompt(record, None)
    except ValueError:
        return str(record.get("prompt", ""))


def _compute_original_response_stats(records: list[dict[str, Any]]) -> dict[str, Any]:
    from data_utils.step_splitting import split_reasoning_step_spans

    if not records:
        return {
            "original_response_boxed_count": 0,
            "step_count_min": 0,
            "step_count_mean": 0.0,
            "step_count_max": 0,
            "single_step_count": 0,
        }

    boxed_count = 0
    step_counts: list[int] = []
    single_step_count = 0
    for rec in records:
        orig = rec["original_response"]
        if extract_last_boxed(orig) is not None:
            boxed_count += 1
        normalized = orig.replace("\r\n", "\n").replace("\r", "\n")
        n_steps = len(split_reasoning_step_spans(normalized, "\n"))
        step_counts.append(n_steps)
        if n_steps <= 1:
            single_step_count += 1

    return {
        "original_response_boxed_count": boxed_count,
        "step_count_min": min(step_counts),
        "step_count_mean": sum(step_counts) / len(step_counts),
        "step_count_max": max(step_counts),
        "single_step_count": single_step_count,
    }


def _print_summary(summary: dict[str, Any], output_jsonl: str) -> None:
    mc = summary["match_counts"]
    sft_stats = summary["sft_stats"]
    ctx_stats = summary["context_stats"]
    total_unique = summary["unique_input_rows"]
    kept = summary["kept_rows"]
    keep_pct = (100.0 * kept / total_unique) if total_unique > 0 else 0.0
    print(
        f"[sft-context] Done -> {output_jsonl} | "
        f"input={summary['input_rows']} (unique={total_unique}, dups={summary['input_dups_dropped']}) | "
        f"kept={kept}/{total_unique} ({keep_pct:.2f}%)"
    )
    print(
        f"[sft-context] SFT Math_CoT: rows={sft_stats['math_cot_rows']}/{sft_stats['total_sft_rows']}, "
        f"unique_exact={sft_stats['unique_exact_prompts']}, unique_body={sft_stats['unique_body_prompts']}"
    )
    print(
        f"[sft-context] Match: exact={mc['exact']}, body_fallback={mc['body_fallback']}, "
        f"unmatched_dropped={mc['unmatched_dropped']}"
    )
    print(
        f"[sft-context] original_response: boxed={ctx_stats['original_response_boxed_count']}/{kept}, "
        f"steps(min={ctx_stats['step_count_min']}, mean={ctx_stats['step_count_mean']:.2f}, "
        f"max={ctx_stats['step_count_max']}, single_step={ctx_stats['single_step_count']})"
    )


def attach_sft_original_response(
    records: list[dict[str, Any]],
    output_jsonl: str,
    sft_source: str,
    *,
    sft_split: str = "train",
    force: bool = False,
    summary_json: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Attach SFT ``Math_CoT`` ``response`` as ``original_response``, dropping unmatched rows."""
    summary_path = summary_json or f"{output_jsonl}.sft_context_summary.json"

    if (
        not force
        and os.path.exists(output_jsonl)
        and records
        and all(has_valid_original_response(rec) for rec in records)
    ):
        print(
            f"[sft-context] Reusing existing {output_jsonl} "
            f"({len(records)} rows already have original_response)"
        )
        if os.path.exists(summary_path):
            with open(summary_path, "r", encoding="utf-8") as handle:
                existing_summary = json.load(handle)
        else:
            existing_summary = {"reused": True, "kept_rows": len(records)}
        return records, existing_summary

    unique_records, input_dups = deduplicate_records(records)
    print(f"[sft-context] Loading SFT Math_CoT response index from: {sft_source} (split={sft_split})")
    exact_index, body_index, sft_stats = load_sft_math_cot_response_index(
        sft_source, split=sft_split
    )
    print(
        f"[sft-context] Indexed {sft_stats['math_cot_rows']} Math_CoT rows "
        f"({sft_stats['unique_exact_prompts']} exact, {sft_stats['unique_body_prompts']} body prompts)"
    )

    match_counts = {"exact": 0, "body_fallback": 0, "unmatched_dropped": 0}
    attached_records: list[dict[str, Any]] = []

    for rec in unique_records:
        raw_prompt = _extract_teacher_prompt(rec)
        matched_response = exact_index.get(normalize_prompt_exact(raw_prompt))
        if matched_response is not None:
            match_counts["exact"] += 1
        else:
            matched_response = body_index.get(normalize_prompt_body(raw_prompt))
            if matched_response is not None:
                match_counts["body_fallback"] += 1

        if not isinstance(matched_response, str) or not matched_response.strip():
            match_counts["unmatched_dropped"] += 1
            continue

        updated = dict(rec)
        updated["original_response"] = matched_response
        attached_records.append(updated)

    context_stats = _compute_original_response_stats(attached_records)
    summary = {
        "sft_source": sft_source,
        "sft_split": sft_split,
        "input_rows": len(records),
        "unique_input_rows": len(unique_records),
        "input_dups_dropped": input_dups,
        "kept_rows": len(attached_records),
        "sft_stats": sft_stats,
        "match_counts": match_counts,
        "context_stats": context_stats,
    }

    write_jsonl_atomic(attached_records, output_jsonl)
    _write_json_atomic(summary, summary_path)
    _print_summary(summary, output_jsonl)
    return attached_records, summary


def _cli_main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Attach original SFT response (task=Math_CoT) from openbmb/UltraInteract_sft "
            "as 'original_response' onto math_boxed JSONL (in-place by default), dropping unmatched rows."
        )
    )
    parser.add_argument("--input-jsonl", required=True, help="Input math_boxed JSONL file")
    parser.add_argument(
        "--output-jsonl",
        default=None,
        help="Output JSONL file (defaults to --input-jsonl for in-place atomic update)",
    )
    parser.add_argument(
        "--sft-source",
        default="openbmb/UltraInteract_sft",
        help="Local mirror path (.jsonl/.json/.parquet/.arrow/dir) or HF dataset ID",
    )
    parser.add_argument("--sft-split", default="train")
    parser.add_argument("--summary-json", default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    output_jsonl = args.output_jsonl or args.input_jsonl
    raw_records = _read_jsonl(args.input_jsonl)
    records = [r for r in raw_records if _first_response_text(r).strip()]
    skipped_empty = len(raw_records) - len(records)
    print(
        f"[sft-context] Loaded {len(records)} nonempty rows from {args.input_jsonl} "
        f"(skipped_empty={skipped_empty})"
    )
    attach_sft_original_response(
        records,
        output_jsonl,
        args.sft_source,
        sft_split=args.sft_split,
        force=args.force,
        summary_json=args.summary_json,
    )


if __name__ == "__main__":
    _cli_main()
