"""Reverse-lookup and verify teacher math_boxed data against openbmb/UltraInteract_sft.

For each teacher row (defaulting to ``generated_train_math_boxed*.jsonl``):
1. Reverse-lookup its raw prompt in ``openbmb/UltraInteract_sft`` (``task == "Math_CoT"``).
   If not found, drop it (``dropped_not_in_sft``).
2. Extract ``\\boxed{...}`` from both teacher response and SFT reference response(s).
   If either side lacks a balanced ``\\boxed{...}``, drop it.
3. Verify equivalence strictly on ``\\boxed{...}`` using ``math_verify`` (matching
   ``scripts/eval/eval_math.py``). Keep only verified-correct rows.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from data_utils.records import get_raw_prompt
from tools.ensure_math_boxed import (
    _first_response_text,
    _read_jsonl,
    deduplicate_records,
    extract_last_boxed,
    write_jsonl_atomic,
)

MATH_PROMPT_MARKER = (
    "Solve the following math problem step-by-step.\n"
    "Simplify your answer as much as possible."
)
BOXED_HEADER_RE = re.compile(
    r"^\s*Present\s+your\s+final\s+answer\s+as\s+\\boxed\{Your\s+Answer\}\.?\s*",
    re.IGNORECASE,
)
_WS_RE = re.compile(r"\s+")
_DATA_METADATA_FILENAMES = {
    "dataset_info.json",
    "dataset_infos.json",
    "dataset_dict.json",
    "state.json",
}
STATUS_KEYS = (
    "kept_correct",
    "dropped_not_in_sft",
    "dropped_no_boxed_teacher",
    "dropped_no_boxed_sft",
    "dropped_gold_conflict",
    "dropped_wrong",
)


def normalize_prompt_exact(text: str) -> str:
    """Normalize CRLF/CR newlines and trim outer whitespace."""
    return text.replace("\r\n", "\n").replace("\r", "\n").strip()


def normalize_prompt_body(text: str) -> str:
    """Strip common math prompt header lines and collapse whitespace for fallback matching."""
    norm = normalize_prompt_exact(text)
    if norm.startswith(MATH_PROMPT_MARKER):
        norm = norm[len(MATH_PROMPT_MARKER) :].lstrip()
    norm = BOXED_HEADER_RE.sub("", norm)
    return _WS_RE.sub(" ", norm).strip()


def _normalize_boxed(expr: str) -> str:
    value = expr.strip()
    if value.startswith("$") and value.endswith("$") and len(value) >= 2:
        value = value[1:-1].strip()
    value = value.rstrip(".,;")
    return _WS_RE.sub("", value)


def _write_json_atomic(payload: dict[str, Any], output_path: str) -> None:
    parent = os.path.dirname(os.path.abspath(output_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp_path = f"{output_path}.tmp.{os.getpid()}"
    try:
        with open(tmp_path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, output_path)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def _iter_sft_rows(sft_source: str, split: str = "train"):
    """Yield row dicts from a local JSONL/JSON/parquet/arrow path or HuggingFace Hub dataset ID."""
    path = Path(sft_source)
    if path.is_file():
        suffix = path.suffix.lower()
        if suffix == ".jsonl":
            with path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        yield json.loads(line)
            return
        if suffix == ".json":
            with path.open("r", encoding="utf-8") as handle:
                obj = json.load(handle)
            if isinstance(obj, list):
                yield from obj
            elif isinstance(obj, dict):
                if "rows" in obj and isinstance(obj["rows"], list):
                    for item in obj["rows"]:
                        yield item["row"] if isinstance(item, dict) and "row" in item else item
                else:
                    yield obj
            return
        if suffix == ".parquet":
            import datasets

            ds = datasets.load_dataset("parquet", data_files={split: [str(path)]}, split=split)
            for row in ds:
                yield dict(row)
            return
        raise ValueError(f"Unsupported SFT file format: {path}")

    if path.is_dir():
        if (path / "dataset_info.json").is_file() or (path / "dataset_dict.json").is_file():
            import datasets

            ds = datasets.load_from_disk(str(path))
            if isinstance(ds, datasets.DatasetDict):
                chosen = split if split in ds else next(iter(ds))
                ds = ds[chosen]
            for row in ds:
                yield dict(row)
            return

        search_root = path / "data" if (path / "data").is_dir() else path
        parquet_files = sorted(
            p
            for p in search_root.rglob("*.parquet")
            if p.is_file() and not any(part.startswith(".") for part in p.relative_to(search_root).parts)
        )
        if parquet_files:
            matched = [p for p in parquet_files if split in p.stem.lower()] or parquet_files
            import datasets

            ds = datasets.load_dataset(
                "parquet", data_files={split: [str(p) for p in matched]}, split=split
            )
            for row in ds:
                yield dict(row)
            return

        json_files = sorted(
            p
            for p in search_root.rglob("*.jsonl")
            if p.is_file()
            and p.name.lower() not in _DATA_METADATA_FILENAMES
            and not any(part.startswith(".") for part in p.relative_to(search_root).parts)
        )
        if not json_files:
            json_files = sorted(
                p
                for p in search_root.rglob("*.json")
                if p.is_file()
                and p.name.lower() not in _DATA_METADATA_FILENAMES
                and not any(part.startswith(".") for part in p.relative_to(search_root).parts)
            )
        if json_files:
            matched = [p for p in json_files if split in p.stem.lower()] or json_files
            for jf in matched:
                yield from _iter_sft_rows(str(jf), split=split)
            return

        arrow_files = sorted(
            p
            for p in search_root.rglob("*.arrow")
            if p.is_file() and not any(part.startswith(".") for part in p.relative_to(search_root).parts)
        )
        if arrow_files:
            import datasets

            ds = datasets.load_from_disk(str(arrow_files[0].parent))
            if isinstance(ds, datasets.DatasetDict):
                chosen = split if split in ds else next(iter(ds))
                ds = ds[chosen]
            for row in ds:
                yield dict(row)
            return

        raise FileNotFoundError(
            f"No dataset files (.parquet/.jsonl/.json/.arrow) found under {path}"
        )

    # Otherwise treat as a HuggingFace Hub dataset ID (e.g. openbmb/UltraInteract_sft).
    import datasets

    ds = datasets.load_dataset(sft_source, split=split)
    for row in ds:
        yield dict(row)


def _new_index_entry() -> dict[str, Any]:
    return {
        "datasets": set(),
        "gold_boxed": [],
        "gold_norm_set": set(),
        "sft_rows": 0,
    }


def _update_index(index: dict[str, dict[str, Any]], key: str, dataset_name: str, gold_boxed: str | None) -> None:
    if not key:
        return
    entry = index.get(key)
    if entry is None:
        entry = _new_index_entry()
        index[key] = entry
    entry["sft_rows"] += 1
    if dataset_name:
        entry["datasets"].add(dataset_name)
    if gold_boxed is not None:
        norm = _normalize_boxed(gold_boxed)
        if norm and norm not in entry["gold_norm_set"]:
            entry["gold_norm_set"].add(norm)
            entry["gold_boxed"].append(gold_boxed)


def load_sft_math_cot_index(
    sft_source: str,
    split: str = "train",
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, int]]:
    """Build exact and body-normalized lookup indices for ``task == 'Math_CoT'`` rows."""
    exact_index: dict[str, dict[str, Any]] = {}
    body_index: dict[str, dict[str, Any]] = {}
    total_sft_rows = 0
    math_cot_rows = 0

    for row in _iter_sft_rows(sft_source, split=split):
        total_sft_rows += 1
        task = str(row.get("task", "")).strip().lower()
        if task != "math_cot":
            continue
        instruction = row.get("instruction")
        if not isinstance(instruction, str) or not instruction.strip():
            continue
        math_cot_rows += 1
        response = row.get("response", "")
        gold_boxed = extract_last_boxed(response) if isinstance(response, str) else None
        dataset_name = str(row.get("dataset", "") or "unknown")

        exact_key = normalize_prompt_exact(instruction)
        body_key = normalize_prompt_body(instruction)
        _update_index(exact_index, exact_key, dataset_name, gold_boxed)
        _update_index(body_index, body_key, dataset_name, gold_boxed)

    prompts_with_boxed = sum(1 for e in exact_index.values() if e["gold_boxed"])
    sft_stats = {
        "total_sft_rows": total_sft_rows,
        "math_cot_rows": math_cot_rows,
        "unique_exact_prompts": len(exact_index),
        "unique_body_prompts": len(body_index),
        "prompts_with_boxed": prompts_with_boxed,
    }
    return exact_index, body_index, sft_stats


_WORKER_VERIFIER_CACHE: dict[bool, tuple[Any, Any, Any, Any, str]] = {}


def _load_math_verify(allow_string_fallback: bool = False):
    cached = _WORKER_VERIFIER_CACHE.get(allow_string_fallback)
    if cached is not None:
        return cached
    try:
        from latex2sympy2_extended import NormalizationConfig
        from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify

        # Match scripts/eval/eval_math.py extraction configs.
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
        result = (parse, verify, gold_config, pred_config, "math_verify")
    except ImportError as exc:
        if not allow_string_fallback:
            raise ImportError(
                "math_verify and latex2sympy2_extended are required for strict \\boxed{} verification "
                "(pass --allow-string-fallback only for debugging)."
            ) from exc
        result = (None, None, None, None, "boxed_string_fallback")
    _WORKER_VERIFIER_CACHE[allow_string_fallback] = result
    return result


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


def _parse_boxed(expr: str, parse_fn, config: list[Any], timeout: int, is_gold: bool) -> list[Any]:
    if parse_fn is None:
        return []
    parsed = _safe_parse(
        parse_fn,
        f"\\boxed{{{expr}}}",
        config,
        timeout=timeout,
        first_match=(not is_gold),
    )
    if not parsed and is_gold:
        wrapped = expr if "$" in expr else f"${expr}$"
        parsed = _safe_parse(parse_fn, wrapped, config, timeout=timeout, first_match=False)
    return parsed


def _collapse_gold_classes(
    unique_golds: list[str],
    parse_fn,
    verify_fn,
    gold_config,
    timeout: int,
) -> list[tuple[str, list[Any]]]:
    """Group algebraically equivalent gold \\boxed{} answers into equivalence classes."""
    classes: list[tuple[str, list[Any]]] = []
    for raw in unique_golds:
        norm = _normalize_boxed(raw)
        parsed = _parse_boxed(raw, parse_fn, gold_config, timeout, is_gold=True)
        matched = False
        for rep_raw, rep_parsed in classes:
            if norm == _normalize_boxed(rep_raw):
                matched = True
                break
            if verify_fn is not None and rep_parsed and parsed:
                if _safe_verify(verify_fn, rep_parsed, parsed, timeout):
                    matched = True
                    break
        if not matched:
            classes.append((raw, parsed))
    return classes


def _verify_symbolic_task(
    task: tuple[int, str, list[str], str, int, bool]
) -> tuple[int, str]:
    row_idx, pred_boxed, unique_golds, multi_gold_policy, timeout, allow_string_fallback = task
    parse_fn, verify_fn, gold_config, pred_config, _ = _load_math_verify(
        allow_string_fallback=allow_string_fallback
    )

    if len(unique_golds) <= 1:
        gold_raw = unique_golds[0]
        if _normalize_boxed(pred_boxed) == _normalize_boxed(gold_raw):
            return row_idx, "kept_correct"
        if parse_fn is None:
            return row_idx, "dropped_wrong"
        gold_parsed = _parse_boxed(gold_raw, parse_fn, gold_config, timeout, is_gold=True)
        pred_parsed = _parse_boxed(pred_boxed, parse_fn, pred_config, timeout, is_gold=False)
        if _safe_verify(verify_fn, gold_parsed, pred_parsed, timeout):
            return row_idx, "kept_correct"
        return row_idx, "dropped_wrong"

    classes = _collapse_gold_classes(unique_golds, parse_fn, verify_fn, gold_config, timeout)
    if multi_gold_policy == "consensus" and len(classes) > 1:
        return row_idx, "dropped_gold_conflict"

    pred_norm = _normalize_boxed(pred_boxed)
    for raw in unique_golds:
        if pred_norm == _normalize_boxed(raw):
            return row_idx, "kept_correct"

    if parse_fn is None:
        return row_idx, "dropped_wrong"

    pred_parsed = _parse_boxed(pred_boxed, parse_fn, pred_config, timeout, is_gold=False)
    for _, gold_parsed in classes:
        if gold_parsed and pred_parsed and _safe_verify(verify_fn, gold_parsed, pred_parsed, timeout):
            return row_idx, "kept_correct"
    return row_idx, "dropped_wrong"


def _extract_teacher_prompt(record: dict[str, Any]) -> str:
    try:
        return get_raw_prompt(record, None)
    except ValueError:
        return str(record.get("prompt", ""))


def _print_summary(summary: dict[str, Any], output_jsonl: str) -> None:
    sc = summary["status_counts"]
    mc = summary["match_counts"]
    print(
        f"[sft-verify] Done -> {output_jsonl} | "
        f"input={summary['input_rows']} (unique={summary['unique_input_rows']}, dups={summary['input_dups_dropped']}) | "
        f"backend={summary['backend']} | policy={summary['multi_gold_policy']}"
    )
    print(
        f"[sft-verify] SFT Math_CoT: rows={summary['sft_stats']['math_cot_rows']}/"
        f"{summary['sft_stats']['total_sft_rows']}, "
        f"unique_prompts={summary['sft_stats']['unique_exact_prompts']}, "
        f"with_boxed={summary['sft_stats']['prompts_with_boxed']}"
    )
    print(
        f"[sft-verify] Match: exact={mc['exact']}, body_fallback={mc['body_fallback']}, "
        f"unmatched={mc['unmatched']}"
    )
    print(
        f"[sft-verify] Kept: {sc['kept_correct']}/{summary['unique_input_rows']} "
        f"({100.0 * summary['keep_rate_of_total']:.2f}%) | "
        f"acc_of_verifiable={100.0 * summary['accuracy_of_verifiable']:.2f}%"
    )
    print(
        "[sft-verify] Dropped: "
        f"not_in_sft={sc['dropped_not_in_sft']}, "
        f"no_boxed_teacher={sc['dropped_no_boxed_teacher']}, "
        f"no_boxed_sft={sc['dropped_no_boxed_sft']}, "
        f"gold_conflict={sc['dropped_gold_conflict']}, "
        f"wrong={sc['dropped_wrong']}"
    )
    per_ds = summary.get("per_dataset", {})
    if per_ds:
        print("[sft-verify] Per-dataset breakdown:")
        for ds_name, stats in sorted(per_ds.items(), key=lambda kv: -kv[1]["total_matched"]):
            print(
                f"  - {ds_name}: matched={stats['total_matched']}, kept={stats['kept_correct']}, "
                f"wrong={stats['dropped_wrong']}, no_boxed_t={stats['dropped_no_boxed_teacher']}, "
                f"no_boxed_s={stats['dropped_no_boxed_sft']}, conflict={stats['dropped_gold_conflict']}, "
                f"acc={100.0 * stats['accuracy']:.2f}%"
            )


def prepare_verified_math_records(
    records: list[dict[str, Any]],
    output_jsonl: str,
    sft_source: str,
    *,
    sft_split: str = "train",
    multi_gold_policy: str = "consensus",
    num_workers: int = 8,
    timeout: int = 3,
    force: bool = False,
    summary_json: str | None = None,
    audit_jsonl: str | None = None,
    max_audit_per_reason: int = 50,
    allow_string_fallback: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Filter teacher math records to those matching SFT ``Math_CoT`` \\boxed{} answers."""
    if multi_gold_policy not in ("consensus", "any"):
        raise ValueError(
            f"multi_gold_policy must be 'consensus' or 'any', got {multi_gold_policy!r}"
        )
    if num_workers < 1:
        raise ValueError("--num-workers must be >= 1")
    if timeout < 1:
        raise ValueError("--timeout must be >= 1")

    summary_path = summary_json or f"{output_jsonl}.summary.json"
    audit_path = audit_jsonl or f"{output_jsonl}.dropped_audit.jsonl"

    if os.path.exists(output_jsonl) and not force:
        reused_raw = _read_jsonl(output_jsonl)
        reused, dropped_dups = deduplicate_records(reused_raw)
        print(
            f"[sft-verify] Reusing existing {output_jsonl} "
            f"({len(reused)} unique rows, {dropped_dups} dup dropped)"
        )
        if os.path.exists(summary_path):
            with open(summary_path, "r", encoding="utf-8") as handle:
                existing_summary = json.load(handle)
        else:
            existing_summary = {"reused": True, "unique_kept_rows": len(reused)}
        return reused, existing_summary

    # Validate backend upfront before scanning SFT.
    _, _, _, _, backend = _load_math_verify(allow_string_fallback=allow_string_fallback)

    unique_records, input_dups = deduplicate_records(records)
    print(f"[sft-verify] Loading SFT Math_CoT index from: {sft_source} (split={sft_split})")
    exact_index, body_index, sft_stats = load_sft_math_cot_index(sft_source, split=sft_split)
    print(
        f"[sft-verify] Indexed {sft_stats['math_cot_rows']} Math_CoT rows "
        f"({sft_stats['unique_exact_prompts']} exact prompts, "
        f"{sft_stats['prompts_with_boxed']} with \\boxed{{}})"
    )

    statuses: list[str] = [""] * len(unique_records)
    matched_datasets: list[str] = [""] * len(unique_records)
    pred_boxes: list[str | None] = [None] * len(unique_records)
    gold_boxes_list: list[list[str]] = [[] for _ in range(len(unique_records))]
    match_counts = {"exact": 0, "body_fallback": 0, "unmatched": 0}
    symbolic_queue: list[tuple[int, str, list[str], str, int, bool]] = []

    for idx, rec in enumerate(unique_records):
        raw_prompt = _extract_teacher_prompt(rec)
        exact_key = normalize_prompt_exact(raw_prompt)
        entry = exact_index.get(exact_key)
        if entry is not None:
            match_counts["exact"] += 1
        else:
            body_key = normalize_prompt_body(raw_prompt)
            entry = body_index.get(body_key)
            if entry is not None:
                match_counts["body_fallback"] += 1

        if entry is None:
            match_counts["unmatched"] += 1
            statuses[idx] = "dropped_not_in_sft"
            continue

        matched_datasets[idx] = (
            sorted(entry["datasets"])[0] if entry["datasets"] else "unknown"
        )
        unique_golds = entry["gold_boxed"]
        gold_boxes_list[idx] = unique_golds

        pred_boxed = extract_last_boxed(_first_response_text(rec))
        pred_boxes[idx] = pred_boxed
        if pred_boxed is None:
            statuses[idx] = "dropped_no_boxed_teacher"
            continue
        if not unique_golds:
            statuses[idx] = "dropped_no_boxed_sft"
            continue

        # Fast path: single unique normalized gold matching normalized prediction.
        if len(unique_golds) == 1 and _normalize_boxed(pred_boxed) == _normalize_boxed(unique_golds[0]):
            statuses[idx] = "kept_correct"
            continue

        symbolic_queue.append(
            (idx, pred_boxed, unique_golds, multi_gold_policy, timeout, allow_string_fallback)
        )

    if symbolic_queue:
        print(
            f"[sft-verify] Verifying {len(symbolic_queue)} rows via {backend} "
            f"(workers={num_workers}, timeout={timeout}s)..."
        )
        if num_workers <= 1 or len(symbolic_queue) <= 32:
            for task in symbolic_queue:
                row_idx, status = _verify_symbolic_task(task)
                statuses[row_idx] = status
        else:
            pool_size = min(num_workers, len(symbolic_queue))
            with multiprocessing.Pool(processes=pool_size) as pool:
                for row_idx, status in pool.imap_unordered(
                    _verify_symbolic_task, symbolic_queue, chunksize=64
                ):
                    statuses[row_idx] = status

    status_counts = {key: 0 for key in STATUS_KEYS}
    per_dataset_raw: dict[str, dict[str, int]] = defaultdict(
        lambda: {
            "total_matched": 0,
            "kept_correct": 0,
            "dropped_wrong": 0,
            "dropped_no_boxed_teacher": 0,
            "dropped_no_boxed_sft": 0,
            "dropped_gold_conflict": 0,
        }
    )
    verified_records: list[dict[str, Any]] = []
    audit_counts: dict[str, int] = defaultdict(int)
    audit_rows: list[dict[str, Any]] = []

    for idx, (rec, status) in enumerate(zip(unique_records, statuses)):
        status_counts[status] += 1
        ds_name = matched_datasets[idx]
        if status != "dropped_not_in_sft":
            ds_entry = per_dataset_raw[ds_name]
            ds_entry["total_matched"] += 1
            ds_entry[status] += 1

        if status == "kept_correct":
            verified_records.append(rec)
        else:
            if max_audit_per_reason < 0 or audit_counts[status] < max_audit_per_reason:
                audit_counts[status] += 1
                resp = _first_response_text(rec)
                audit_rows.append(
                    {
                        "row_idx": idx,
                        "reason": status,
                        "dataset": ds_name or None,
                        "pred_boxed": pred_boxes[idx],
                        "gold_boxed": gold_boxes_list[idx],
                        "prompt_head": _extract_teacher_prompt(rec)[:300],
                        "teacher_tail": resp[-300:],
                    }
                )

    per_dataset: dict[str, dict[str, Any]] = {}
    for ds_name, stats in per_dataset_raw.items():
        denom = stats["kept_correct"] + stats["dropped_wrong"] + stats["dropped_no_boxed_teacher"]
        per_dataset[ds_name] = {
            **stats,
            "accuracy": (stats["kept_correct"] / denom) if denom > 0 else 0.0,
        }

    total_unique = len(unique_records)
    verifiable_denom = (
        status_counts["kept_correct"]
        + status_counts["dropped_wrong"]
        + status_counts["dropped_no_boxed_teacher"]
    )
    summary = {
        "backend": backend,
        "sft_source": sft_source,
        "sft_split": sft_split,
        "multi_gold_policy": multi_gold_policy,
        "input_rows": len(records),
        "unique_input_rows": total_unique,
        "input_dups_dropped": input_dups,
        "sft_stats": sft_stats,
        "match_counts": match_counts,
        "status_counts": status_counts,
        "keep_rate_of_total": (
            status_counts["kept_correct"] / total_unique if total_unique > 0 else 0.0
        ),
        "accuracy_of_verifiable": (
            status_counts["kept_correct"] / verifiable_denom if verifiable_denom > 0 else 0.0
        ),
        "per_dataset": per_dataset,
    }

    write_jsonl_atomic(verified_records, output_jsonl)
    _write_json_atomic(summary, summary_path)
    write_jsonl_atomic(audit_rows, audit_path)
    _print_summary(summary, output_jsonl)
    return verified_records, summary


def _cli_main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Reverse-lookup teacher math_boxed JSONL rows in openbmb/UltraInteract_sft "
            "(task=Math_CoT) and keep only rows whose \\boxed{} answer matches."
        )
    )
    parser.add_argument("--input-jsonl", required=True, help="Teacher boxed JSONL file")
    parser.add_argument("--output-jsonl", required=True, help="Output verified JSONL file")
    parser.add_argument(
        "--sft-source",
        default="openbmb/UltraInteract_sft",
        help="Local mirror path (.jsonl/.json/.parquet/.arrow/dir) or HF dataset ID",
    )
    parser.add_argument("--sft-split", default="train")
    parser.add_argument(
        "--multi-gold-policy",
        choices=["consensus", "any"],
        default="consensus",
        help="How to handle prompts with multiple distinct SFT gold \\boxed{} values",
    )
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--timeout", type=int, default=3)
    parser.add_argument("--summary-json", default=None)
    parser.add_argument("--audit-jsonl", default=None)
    parser.add_argument(
        "--max-audit-per-reason",
        type=int,
        default=50,
        help="Max dropped examples saved per reason (-1 for all)",
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--allow-string-fallback",
        action="store_true",
        help="Allow normalized string matching if math_verify is unavailable (debug only)",
    )
    args = parser.parse_args()

    raw_records = _read_jsonl(args.input_jsonl)
    records = [r for r in raw_records if _first_response_text(r).strip()]
    skipped_empty = len(raw_records) - len(records)
    print(
        f"[sft-verify] Loaded {len(records)} nonempty rows from {args.input_jsonl} "
        f"(skipped_empty={skipped_empty})"
    )
    prepare_verified_math_records(
        records,
        args.output_jsonl,
        args.sft_source,
        sft_split=args.sft_split,
        multi_gold_policy=args.multi_gold_policy,
        num_workers=args.num_workers,
        timeout=args.timeout,
        force=args.force,
        summary_json=args.summary_json,
        audit_jsonl=args.audit_jsonl,
        max_audit_per_reason=args.max_audit_per_reason,
        allow_string_fallback=args.allow_string_fallback,
    )


if __name__ == "__main__":
    _cli_main()
