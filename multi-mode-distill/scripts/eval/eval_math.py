#!/usr/bin/env python3
"""Offline vLLM evaluator and task-aware grader for math & reasoning benchmarks.

Supported tasks:
  math500, amc23, aime24, aime25, aime26, gsm8k, gsm_plus, hendrycks_math,
  theoremqa, svamp, asdiv, mmlu_pro_math, gpqa_diamond
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing
import os
import random
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

DEFAULT_MATH_TASKS = ("math500", "aime24")
SUPPORTED_MATH_TASKS = (
    "math500",
    "amc23",
    "aime24",
    "aime25",
    "aime26",
    "gsm8k",
    "gsm_plus",
    "hendrycks_math",
    "theoremqa",
    "svamp",
    "asdiv",
    "mmlu_pro_math",
    "gpqa_diamond",
)
DEFAULT_PASS_KS = (1, 3, 5)
TASK_DIRECTORIES = {
    task: (
        "mmlu_pro" if task == "mmlu_pro_math"
        else "gpqa" if task == "gpqa_diamond"
        else task
    )
    for task in SUPPORTED_MATH_TASKS
}
DATA_EXTENSIONS = (".parquet", ".jsonl", ".json", ".csv", ".arrow")
METADATA_FILENAMES = {"dataset_info.json", "dataset_infos.json", "dataset_dict.json", "state.json"}
IMAGE_COLUMNS = ("Picture", "picture", "image", "images")
PROBLEM_KEYS = ("problem", "question", "Question", "Problem", "prompt")
ANSWER_KEYS = ("answer", "Answer", "final_answer", "solution", "target")

MATH_PROMPT_PREFIX = (
    "Solve the following math problem step-by-step.\n"
    "Simplify your answer as much as possible. "
    "Present your final answer as \\boxed{Your Answer}.\n"
)
MCQ_PROMPT_PREFIX = (
    "Solve the following multiple-choice math problem step-by-step.\n"
    "Select the single best option letter (e.g., A, B, C, ...) and "
    "present your final answer as \\boxed{Letter}.\n"
)
SCIENCE_MCQ_PROMPT_PREFIX = (
    "Solve the following multiple-choice science problem step-by-step.\n"
    "Select the single best option letter (A, B, C, or D) and "
    "present your final answer as \\boxed{Letter}.\n"
)
QWEN_MATH_SYSTEM_PROMPT = "Please reason step by step, and put your final answer within \\boxed{}."
QWEN_MCQ_SYSTEM_PROMPT = (
    "Please reason step by step, select the single best option letter, "
    "and put the option letter within \\boxed{}."
)

_WS_RE = re.compile(r"\s+")
_ASDIV_UNIT_RE = re.compile(r"\s*\([^)]*\)\s*$")
_TEXT_WRAP_RE = re.compile(r"^\\(?:text|mathrm|mathbf|textbf)\{(.*)\}$")
_MCQ_FALLBACK_RE = re.compile(
    r"(?:final\s+)?answer\s*(?:is|:)\s*\(?([A-J])\)?(?=[\s.,;:!?)}\]]|$)",
    re.IGNORECASE,
)
_BOOL_TOKEN_RE = re.compile(r"\b(true|false|yes|no)\b", re.IGNORECASE)
_NONE_SYNONYMS = (
    "none",
    "n/a",
    "na",
    "unanswerable",
    "impossible",
    "cannot be determined",
    "insufficient information",
    "no solution",
    "not enough information",
)
_MATH_VERIFY_CACHE: dict[str, Any] = {}


def _get_math_verify() -> tuple[Any, Any, list[Any], list[Any], str]:
    """Lazily import and cache math_verify extractors; degrade cleanly if unavailable."""
    if "bundle" in _MATH_VERIFY_CACHE:
        return _MATH_VERIFY_CACHE["bundle"]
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
        bundle = (parse, verify, gold_config, pred_config, "math_verify")
    except ImportError:
        bundle = (None, None, [], [], "string_fallback")
    _MATH_VERIFY_CACHE["bundle"] = bundle
    return bundle


def eval_data_root() -> Path:
    configured = os.environ.get("EVAL_DATA_DIR")
    if configured:
        return Path(configured).expanduser().resolve()
    return Path(__file__).resolve().parents[2] / "data" / "eval"


def parse_tasks(raw: str) -> list[str]:
    tasks = [task.strip() for task in raw.split(",") if task.strip()]
    if not tasks:
        raise ValueError("--tasks must contain at least one task")
    unknown = [task for task in tasks if task not in TASK_DIRECTORIES]
    if unknown:
        supported = ", ".join(SUPPORTED_MATH_TASKS)
        raise ValueError(f"Unsupported math tasks: {', '.join(unknown)} (supported: {supported})")
    return tasks


def parse_pass_ks(raw: str | None) -> tuple[int, ...] | None:
    if raw is None or not raw.strip():
        return None
    values: list[int] = []
    for part in raw.split(","):
        token = part.strip()
        if not token:
            continue
        k_val = int(token)
        if k_val < 1:
            raise ValueError(f"--pass-ks values must be >= 1, got {k_val}")
        values.append(k_val)
    return tuple(sorted(set(values))) if values else None


def find_data_files(task_dir: Path) -> tuple[str, list[Path]]:
    search_root = task_dir / "data" if (task_dir / "data").is_dir() else task_dir
    for ext in DATA_EXTENSIONS:
        files = sorted(
            path
            for path in search_root.rglob(f"*{ext}")
            if path.is_file()
            and path.name.lower() not in METADATA_FILENAMES
            and not any(part.startswith(".") for part in path.relative_to(search_root).parts)
        )
        if files:
            return ext, files
    raise FileNotFoundError(
        f"No data files ({', '.join(DATA_EXTENSIONS)}) found under {task_dir}.\n"
        "Download the assets declared in download.txt before running math eval."
    )


def local_task_dir(task_name: str, data_root: Path | None = None) -> Path:
    root = data_root or eval_data_root()
    task_dir = root / TASK_DIRECTORIES[task_name]
    if not task_dir.is_dir():
        raise FileNotFoundError(
            f"Missing math dataset mirror for '{task_name}': {task_dir}\n"
            "Download the assets declared in download.txt before running math eval."
        )
    return task_dir


def _pick_split_files(files: list[Path]) -> list[Path]:
    # Prefer exact split token prefixes so e.g. `test` never accidentally merges `testmini`.
    for split in ("test", "validation", "val", "train"):
        exact = [
            path
            for path in files
            if path.stem.lower() == split
            or path.stem.lower().startswith(f"{split}-")
            or path.stem.lower().startswith(f"{split}_")
        ]
        if exact:
            return exact
    for split in ("test", "validation", "val", "train"):
        matched = [path for path in files if split in path.stem.lower()]
        if matched:
            return matched
    return files


def _combine_body_question(body: Any, question: Any) -> str:
    b_str = str(body).strip() if body is not None else ""
    q_str = str(question).strip() if question is not None else ""
    if b_str and q_str:
        return f"{b_str}\n{q_str}" if not b_str.endswith("\n") else f"{b_str}{q_str}"
    return b_str or q_str


def _extract_row_fields(row: dict[str, Any], task_name: str, index: int) -> dict[str, Any]:
    problem = next(
        (str(row[key]).strip() for key in PROBLEM_KEYS if row.get(key) is not None and str(row[key]).strip()),
        None,
    )
    if problem is None:
        raise ValueError(f"Task '{task_name}' row {index} is missing a problem/question field")

    answer_key = next(
        (key for key in ANSWER_KEYS if row.get(key) is not None and str(row[key]).strip()),
        None,
    )
    if answer_key is None:
        raise ValueError(f"Task '{task_name}' row {index} is missing an answer field")

    gold = str(row[answer_key]).strip()
    row_id = str(row.get("id", row.get("unique_id", index)))
    return {"id": row_id, "problem": problem, "answer": gold, "answer_type": "math"}


def _extract_task_rows(rows: list[dict[str, Any]], task_name: str) -> list[dict[str, Any]]:
    extracted: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        if task_name == "svamp":
            problem = str(row.get("question_concat") or "").strip()
            if not problem:
                problem = _combine_body_question(row.get("Body"), row.get("Question"))
            gold = str(row.get("Answer", "")).strip()
            row_id = str(row.get("ID", row.get("id", idx)))
            if not problem or not gold:
                continue
            extracted.append({"id": row_id, "problem": problem, "answer": gold, "answer_type": "math"})
        elif task_name == "asdiv":
            problem = _combine_body_question(row.get("body"), row.get("question"))
            raw_gold = str(row.get("answer", "")).strip()
            gold = _ASDIV_UNIT_RE.sub("", raw_gold).strip() or raw_gold
            row_id = str(row.get("id", idx))
            if not problem or not gold:
                continue
            extracted.append({"id": row_id, "problem": problem, "answer": gold, "answer_type": "math"})
        elif task_name == "theoremqa":
            problem = str(row.get("Question", row.get("question", ""))).strip()
            gold = str(row.get("Answer", row.get("answer", ""))).strip()
            raw_type = str(row.get("Answer_type", row.get("answer_type", ""))).strip().lower()
            if raw_type in ("bool", "boolean"):
                ans_type = "bool"
            elif raw_type == "option":
                ans_type = "option"
            else:
                ans_type = "math"
            row_id = str(row.get("id", idx))
            if not problem or not gold:
                continue
            extracted.append({"id": row_id, "problem": problem, "answer": gold, "answer_type": ans_type})
        elif task_name == "gsm8k":
            problem = str(row.get("question", row.get("problem", ""))).strip()
            raw_ans = str(row.get("answer", "")).strip()
            gold = raw_ans.rsplit("####", 1)[-1].strip() if "####" in raw_ans else raw_ans
            row_id = str(row.get("id", idx))
            if not problem or not gold:
                continue
            extracted.append({"id": row_id, "problem": problem, "answer": gold, "answer_type": "math"})
        elif task_name == "hendrycks_math":
            problem = str(row.get("problem", row.get("question", ""))).strip()
            solution = str(row.get("solution", "")).strip()
            gold = _extract_last_boxed(solution) or str(row.get("answer", "")).strip()
            row_id = str(row.get("unique_id", row.get("id", idx)))
            if not problem or not gold:
                continue
            extracted.append({"id": row_id, "problem": problem, "answer": gold, "answer_type": "math"})
        elif task_name == "gpqa_diamond":
            question = str(row.get("Question", row.get("question", ""))).strip()
            correct = str(row.get("Correct Answer", "")).strip()
            incorrects = [str(row.get(f"Incorrect Answer {j}", "")).strip() for j in (1, 2, 3)]
            if not question or not correct or any(not x for x in incorrects):
                continue
            opts = [correct, *incorrects]
            random.Random(42 + idx).shuffle(opts)
            ans_idx = opts.index(correct)
            gold_letter = chr(ord("A") + ans_idx)
            opt_lines = [f"{chr(ord('A') + i)}. {opt}" for i, opt in enumerate(opts)]
            problem = f"{question}\nOptions:\n" + "\n".join(opt_lines)
            row_id = str(row.get("Record ID", row.get("id", idx)))
            extracted.append(
                {
                    "id": row_id,
                    "problem": problem,
                    "answer": gold_letter,
                    "answer_type": "mcq",
                    "num_options": 4,
                    "gold_option_text": correct,
                    "prompt_domain": "science",
                }
            )
        elif task_name == "gsm_plus":
            problem = str(row.get("question", row.get("problem", ""))).strip()
            gold = str(row.get("answer", "")).strip()
            row_id = str(row.get("id", idx))
            if not problem or not gold:
                continue
            ans_type = "none_str" if gold.lower() == "none" else "math"
            extracted.append({"id": row_id, "problem": problem, "answer": gold, "answer_type": ans_type})
        elif task_name == "mmlu_pro_math":
            category = str(row.get("category", "")).strip().lower()
            if category != "math":
                continue
            question = str(row.get("question", "")).strip()
            options = row.get("options") or []
            if not isinstance(options, (list, tuple)) or not options or not question:
                continue
            opt_lines = [f"{chr(ord('A') + i)}. {str(opt).strip()}" for i, opt in enumerate(options)]
            problem = f"{question}\nOptions:\n" + "\n".join(opt_lines)
            raw_ans = str(row.get("answer", "")).strip()
            if len(raw_ans) == 1 and raw_ans.upper() in "ABCDEFGHIJ":
                gold_letter = raw_ans.upper()
                ans_idx = ord(gold_letter) - ord("A")
            elif row.get("answer_index") is not None:
                ans_idx = int(row["answer_index"])
                gold_letter = chr(ord("A") + ans_idx)
            else:
                continue
            gold_opt_text = str(options[ans_idx]).strip() if 0 <= ans_idx < len(options) else ""
            row_id = str(row.get("question_id", row.get("id", idx)))
            extracted.append(
                {
                    "id": row_id,
                    "problem": problem,
                    "answer": gold_letter,
                    "answer_type": "mcq",
                    "num_options": len(options),
                    "gold_option_text": gold_opt_text,
                }
            )
        else:
            extracted.append(_extract_row_fields(row, task_name, idx))
    return extracted


def _load_rows_python_fallback(ext: str, files: list[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in files:
        if ext == ".jsonl":
            with open(path, "r", encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        rows.append(json.loads(line))
        elif ext == ".json":
            with open(path, "r", encoding="utf-8") as handle:
                loaded = json.load(handle)
            if isinstance(loaded, list):
                rows.extend(loaded)
            elif isinstance(loaded, dict):
                rows.append(loaded)
        elif ext == ".csv":
            with open(path, "r", encoding="utf-8", newline="") as handle:
                rows.extend(csv.DictReader(handle))
        else:
            raise RuntimeError(f"Cannot load {ext} without HuggingFace 'datasets' installed")
    return rows


def _drop_image_columns(ds: Any) -> Any:
    cols = getattr(ds, "column_names", None)
    if not cols:
        return ds
    to_drop = [col for col in IMAGE_COLUMNS if col in cols]
    return ds.remove_columns(to_drop) if to_drop else ds


def load_local_math_dataset(task_name: str, data_root: Path | None = None) -> list[dict[str, Any]]:
    task_dir = local_task_dir(task_name, data_root=data_root)
    if task_name == "gsm8k" and (task_dir / "main").is_dir():
        ext, all_files = find_data_files(task_dir / "main")
    else:
        ext, all_files = find_data_files(task_dir)
    if task_name == "gpqa_diamond":
        diamond_files = [p for p in all_files if "diamond" in p.stem.lower()]
        if diamond_files:
            all_files = diamond_files
    selected_files = _pick_split_files(all_files)

    rows: list[dict[str, Any]]
    if ext in {".jsonl", ".json", ".csv"}:
        try:
            import datasets

            loader = "json" if ext in {".jsonl", ".json"} else "csv"
            ds = datasets.load_dataset(loader, data_files={"test": [str(p) for p in selected_files]}, split="test")
            ds = _drop_image_columns(ds)
            rows = [dict(row) for row in ds]
        except ImportError:
            rows = _load_rows_python_fallback(ext, selected_files)
    elif ext == ".parquet":
        import datasets

        ds = datasets.load_dataset("parquet", data_files={"test": [str(p) for p in selected_files]}, split="test")
        ds = _drop_image_columns(ds)
        rows = [dict(row) for row in ds]
    else:  # .arrow
        import datasets

        ds = datasets.load_from_disk(str(selected_files[0].parent))
        if isinstance(ds, datasets.DatasetDict):
            split_name = next((s for s in ("test", "validation", "train") if s in ds), next(iter(ds)))
            ds = ds[split_name]
        ds = _drop_image_columns(ds)
        rows = [dict(row) for row in ds]

    return _extract_task_rows(rows, task_name)


def _extract_last_boxed(text: str) -> str | None:
    """Return the content of the last complete brace-balanced ``\\boxed{...}``."""
    if not text:
        return None
    marker = "\\boxed{"
    idx = text.rfind(marker)
    while idx != -1:
        start = idx + len(marker)
        depth = 1
        pos = start
        n = len(text)
        while pos < n and depth > 0:
            ch = text[pos]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            pos += 1
        if depth == 0:
            content = text[start : pos - 1].strip()
            return content if content else None
        idx = text.rfind(marker, 0, idx)
    return None


def _strip_latex_wrapper(text: str) -> str:
    value = text.strip()
    if value.startswith("$") and value.endswith("$") and len(value) >= 2:
        value = value[1:-1].strip()
    for _ in range(3):
        m = _TEXT_WRAP_RE.match(value)
        if not m:
            break
        value = m.group(1).strip()
    return value.strip()


def _normalize_simple(text: str) -> str:
    value = _strip_latex_wrapper(text).rstrip(".,;").strip()
    return _WS_RE.sub("", value).lower()


def _wrap_gold_for_latex(gold: str) -> str:
    stripped = gold.strip()
    if not stripped:
        return ""
    if "$" in stripped or "\\boxed{" in stripped or "\\[" in stripped:
        return stripped
    return f"${stripped}$"


def parse_gold(gold: str, timeout: int = 3) -> list[Any]:
    parse_fn, _, gold_config, _, _ = _get_math_verify()
    if parse_fn is None:
        return []
    wrapped = _wrap_gold_for_latex(gold)
    if not wrapped:
        return []
    try:
        return list(parse_fn(wrapped, extraction_config=gold_config, parsing_timeout=timeout))
    except TypeError:
        try:
            return list(parse_fn(wrapped, extraction_config=gold_config))
        except Exception:
            return []
    except Exception:
        return []


def parse_prediction(response: str, timeout: int = 3) -> list[Any]:
    parse_fn, _, _, pred_config, _ = _get_math_verify()
    if parse_fn is None or not response:
        return []
    try:
        return list(
            parse_fn(
                response,
                extraction_config=pred_config,
                extraction_mode="first_match",
                parsing_timeout=timeout,
            )
        )
    except TypeError:
        try:
            return list(parse_fn(response, extraction_config=pred_config))
        except Exception:
            return []
    except Exception:
        return []


def verify_parsed(gold_parsed: list[Any], pred_parsed: list[Any], timeout: int = 3) -> bool:
    _, verify_fn, _, _, _ = _get_math_verify()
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


def format_parsed(parsed: list[Any]) -> str:
    return str(parsed[-1]) if parsed else ""


def _extract_mcq_letter(text: str, gold_option_text: str = "", gold_letter: str = "") -> str:
    boxed = _extract_last_boxed(text)
    if boxed is not None:
        inner = _strip_latex_wrapper(boxed).strip()
        cleaned = re.sub(r"^[(\[]+|[)\].:,;]+$", "", inner).strip()
        if len(cleaned) == 1 and cleaned.upper() in "ABCDEFGHIJ":
            return cleaned.upper()
        lead = re.match(r"^\(?([A-J])\)?[.):\s]", cleaned, re.IGNORECASE)
        if lead:
            return lead.group(1).upper()
        if gold_option_text and gold_letter and _normalize_simple(inner) == _normalize_simple(gold_option_text):
            return gold_letter.upper()
        return cleaned.upper()
    m_all = _MCQ_FALLBACK_RE.findall(text or "")
    if m_all:
        return m_all[-1].upper()
    return ""


def _normalize_bool(text: str) -> str:
    val = _strip_latex_wrapper(text).strip().rstrip(".,;").lower()
    if val in ("true", "yes"):
        return "true"
    if val in ("false", "no"):
        return "false"
    return ""


def _extract_bool(text: str) -> str:
    boxed = _extract_last_boxed(text)
    if boxed is not None:
        norm = _normalize_bool(boxed)
        if norm:
            return norm
    matches = _BOOL_TOKEN_RE.findall(text or "")
    if matches:
        return _normalize_bool(matches[-1])
    return ""


def _normalize_option(text: str) -> str:
    val = _strip_latex_wrapper(text).strip().lower()
    val = re.sub(r"^[(\[]+|[)\].:,;]+$", "", val).strip()
    return _WS_RE.sub("", val)


def _normalize_none_str(text: str) -> str:
    val = _strip_latex_wrapper(text).strip().lower().rstrip(".,;")
    if val in _NONE_SYNONYMS:
        return "none"
    for syn in _NONE_SYNONYMS:
        if syn != "na" and syn in val:
            return "none"
    return val


def _extract_none_str(text: str) -> str:
    boxed = _extract_last_boxed(text)
    if boxed is not None:
        return _normalize_none_str(boxed)
    tail = (text or "")[-200:]
    low = tail.lower()
    for syn in _NONE_SYNONYMS:
        if syn not in ("na", "none") and syn in low:
            return "none"
        if syn == "none" and re.search(r"\bnone\b", low):
            return "none"
    return ""


def unbiased_pass_at_k(n: int, c: int, k: int) -> float:
    if n < k:
        raise ValueError(f"Cannot compute pass@{k} with only n={n} samples")
    if n - c < k:
        return 1.0
    return 1.0 - (math.comb(n - c, k) / math.comb(n, k))


def resolve_pass_ks(n: int, extra_ks: tuple[int, ...] = DEFAULT_PASS_KS) -> list[int]:
    return sorted({pk for pk in (*extra_ks, n) if 1 <= pk <= n})


def _grade_record_worker(
    task: tuple[dict[str, Any], list[str], list[int], int]
) -> tuple[int, dict[int, float], bool, dict[str, Any]]:
    record, generations, ks, timeout = task
    gold = str(record["answer"])
    answer_type = str(record.get("answer_type", "math"))

    pred_strings: list[str] = []
    corrects: list[bool] = []
    maj_pred = ""
    maj_correct = False

    if answer_type in ("mcq", "bool", "option", "none_str"):
        if answer_type == "mcq":
            gold_norm = gold.strip().upper()
            gold_opt = str(record.get("gold_option_text", ""))
            for text in generations:
                pred = _extract_mcq_letter(text, gold_option_text=gold_opt, gold_letter=gold_norm)
                pred_strings.append(pred)
                corrects.append(bool(pred) and pred == gold_norm)
        elif answer_type == "bool":
            gold_norm = _normalize_bool(gold)
            for text in generations:
                pred = _extract_bool(text)
                pred_strings.append(pred)
                corrects.append(bool(pred) and pred == gold_norm)
        elif answer_type == "option":
            gold_norm = _normalize_option(gold)
            for text in generations:
                boxed = _extract_last_boxed(text)
                pred = _normalize_option(boxed) if boxed is not None else ""
                pred_strings.append(pred)
                corrects.append(bool(pred) and pred == gold_norm)
        else:  # none_str
            gold_norm = "none"
            for text in generations:
                pred = _extract_none_str(text)
                pred_strings.append(pred)
                corrects.append(pred == gold_norm)

        counts: dict[str, int] = {}
        for pred in pred_strings:
            if pred:
                counts[pred] = counts.get(pred, 0) + 1
        if counts:
            maj_pred = max(counts, key=lambda key: counts[key])
            maj_correct = maj_pred == gold_norm
    else:
        parse_fn, verify_fn, _, _, _ = _get_math_verify()
        gold_norm = _normalize_simple(gold)
        gold_parsed: list[Any] | None = None
        parsed_preds: list[list[Any]] = []
        norm_preds: list[str] = []

        for text in generations:
            boxed = _extract_last_boxed(text)
            boxed_norm = _normalize_simple(boxed) if boxed is not None else ""
            if boxed_norm and gold_norm and boxed_norm == gold_norm:
                pred_strings.append(boxed.strip() if boxed is not None else "")
                norm_preds.append(boxed_norm)
                parsed_preds.append([])
                corrects.append(True)
                continue

            if parse_fn is not None and verify_fn is not None:
                if gold_parsed is None:
                    gold_parsed = parse_gold(gold, timeout=timeout)
                pred_parsed = parse_prediction(text, timeout=timeout)
                ok = verify_parsed(gold_parsed, pred_parsed, timeout=timeout)
                parsed_preds.append(pred_parsed)
                p_str = format_parsed(pred_parsed) or (boxed.strip() if boxed is not None else "")
                pred_strings.append(p_str)
                norm_preds.append(_normalize_simple(p_str) if p_str else "")
                corrects.append(ok)
            else:
                parsed_preds.append([])
                pred_strings.append(boxed.strip() if boxed is not None else "")
                norm_preds.append(boxed_norm)
                corrects.append(False)

        clusters: list[dict[str, Any]] = []
        for pred_parsed, pred_str, n_str, is_ok in zip(parsed_preds, pred_strings, norm_preds, corrects):
            if not n_str and not pred_parsed:
                continue
            matched = None
            for cluster in clusters:
                if n_str and cluster["norm"] == n_str:
                    matched = cluster
                    break
                if verify_fn is not None and cluster["parsed"] and pred_parsed:
                    if verify_parsed(cluster["parsed"], pred_parsed, timeout=timeout):
                        matched = cluster
                        break
            if matched is not None:
                matched["count"] += 1
                if is_ok:
                    matched["correct"] = True
            else:
                clusters.append(
                    {
                        "parsed": pred_parsed,
                        "str": pred_str,
                        "norm": n_str,
                        "count": 1,
                        "correct": is_ok,
                    }
                )
        if clusters:
            best = max(clusters, key=lambda item: item["count"])
            maj_pred = best["str"]
            if best["correct"]:
                maj_correct = True
            elif verify_fn is not None and best["parsed"]:
                if gold_parsed is None:
                    gold_parsed = parse_gold(gold, timeout=timeout)
                maj_correct = verify_parsed(gold_parsed, best["parsed"], timeout=timeout)

    c = sum(1 for flag in corrects if flag)
    n = len(generations)
    pass_vals = {pk: unbiased_pass_at_k(n, c, pk) for pk in ks}
    sample_log: dict[str, Any] = {
        "id": record["id"],
        "problem": record["problem"],
        "gold": gold,
        "answer_type": answer_type,
        "predictions": pred_strings,
        "correct": corrects,
        "num_correct": c,
        "pass": c > 0,
        "maj_prediction": maj_pred,
        "maj_correct": maj_correct,
        "responses": generations,
    }
    return c, pass_vals, maj_correct, sample_log


def compute_task_metrics(
    records: list[dict[str, Any]],
    responses_per_problem: list[list[str]],
    k: int,
    timeout: int = 3,
    pass_ks: tuple[int, ...] | None = None,
    grade_workers: int = 1,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    total_problems = len(records)
    if total_problems == 0:
        raise ValueError("Cannot compute metrics for an empty dataset")

    ks = resolve_pass_ks(k, pass_ks if pass_ks is not None else DEFAULT_PASS_KS)
    tasks = [
        (record, generations, ks, timeout)
        for record, generations in zip(records, responses_per_problem)
    ]

    if grade_workers > 1 and total_problems >= 64:
        ctx = multiprocessing.get_context("spawn")
        with ctx.Pool(processes=int(grade_workers)) as pool:
            results = pool.map(_grade_record_worker, tasks, chunksize=32)
    else:
        results = [_grade_record_worker(task) for task in tasks]

    total_correct_samples = 0
    pass_sums = {pk: 0.0 for pk in ks}
    maj_count = 0
    sample_logs: list[dict[str, Any]] = []
    for c, pass_vals, maj_correct, sample_log in results:
        total_correct_samples += c
        for pk in ks:
            pass_sums[pk] += pass_vals[pk]
        if maj_correct:
            maj_count += 1
        sample_logs.append(sample_log)

    metrics: dict[str, float] = {
        "num_problems": total_problems,
        "k": k,
        f"avg@{k}": total_correct_samples / (total_problems * k),
    }
    for pk in ks:
        metrics[f"pass@{pk}"] = pass_sums[pk] / total_problems
    metrics[f"maj@{k}"] = maj_count / total_problems
    return metrics, sample_logs


def format_prompts(
    records_or_problems: list[Any],
    tokenizer: Any,
    use_chat_template: bool,
    prompt_style: str = "ultrainteract",
) -> list[str]:
    prompts: list[str] = []
    has_chat_template = use_chat_template and bool(getattr(tokenizer, "chat_template", None))
    for item in records_or_problems:
        if isinstance(item, dict):
            problem = str(item["problem"])
            is_mcq = str(item.get("answer_type", "math")) == "mcq"
            prompt_domain = str(item.get("prompt_domain", "math"))
        else:
            problem = str(item)
            is_mcq = False
            prompt_domain = "math"

        if prompt_style == "qwen-math":
            sys_msg = QWEN_MCQ_SYSTEM_PROMPT if is_mcq else QWEN_MATH_SYSTEM_PROMPT
            messages = [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": problem},
            ]
            plain = f"{sys_msg}\n\n{problem}"
        elif prompt_style == "ultrainteract":
            if is_mcq:
                prefix = SCIENCE_MCQ_PROMPT_PREFIX if prompt_domain == "science" else MCQ_PROMPT_PREFIX
            else:
                prefix = MATH_PROMPT_PREFIX
            content = f"{prefix}{problem}"
            messages = [{"role": "user", "content": content}]
            plain = content
        else:
            raise ValueError(f"Unsupported prompt_style: {prompt_style!r}")

        if has_chat_template:
            prompts.append(
                tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
        else:
            prompts.append(plain)
    return prompts


def _visible_gpu_ids() -> list[str]:
    raw = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if raw:
        return [gpu.strip() for gpu in raw.split(",") if gpu.strip()]
    import torch

    count = torch.cuda.device_count()
    return [str(idx) for idx in range(count)] if count > 0 else [""]


_TRANSIENT_VLLM_INIT_MARKERS = (
    "engine core initialization failed",
    "eaddrinuse",
    "address already in use",
    "distnetworkerror",
    "tcpstore",
)


def _is_transient_vllm_init_error(exc: BaseException) -> bool:
    message = str(exc).lower()
    return any(marker in message for marker in _TRANSIENT_VLLM_INIT_MARKERS)


def _collect_eval_stop_token_ids(tokenizer: Any, use_chat_template: bool) -> list[int] | None:
    """Include EOS and Gemma `<end_of_turn>` stop token IDs when chat templates are active."""
    if not use_chat_template:
        return None
    vocab = tokenizer.get_vocab() if hasattr(tokenizer, "get_vocab") else {}
    if "<end_of_turn>" not in vocab:
        return None
    stop_ids: list[int] = []
    eos = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos, int):
        stop_ids.append(int(eos))
    elif isinstance(eos, (list, tuple)):
        for tok_id in eos:
            if isinstance(tok_id, int) and int(tok_id) not in stop_ids:
                stop_ids.append(int(tok_id))
    eot_id = tokenizer.convert_tokens_to_ids("<end_of_turn>")
    unk_id = getattr(tokenizer, "unk_token_id", None)
    if isinstance(eot_id, int) and eot_id != unk_id and int(eot_id) not in stop_ids:
        stop_ids.append(int(eot_id))
    return stop_ids or None


def _generate_on_single_gpu(
    gpu_id: str,
    prompts: list[str],
    config: dict[str, Any],
    worker_idx: int = 0,
) -> list[list[str]]:
    if gpu_id:
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu_id

    if worker_idx > 0:
        time.sleep(worker_idx * 1.0)

    from vllm import LLM, SamplingParams

    lora_path = config["lora_path"]
    llm_kwargs: dict[str, Any] = {
        "model": config["model_path"],
        "dtype": config["dtype"],
        "max_model_len": config["max_model_len"],
        "tensor_parallel_size": 1,
        "enable_prefix_caching": True,
        "enable_chunked_prefill": True,
        "seed": config["seed"],
    }
    lora_request = None
    if lora_path:
        from vllm.lora.request import LoRARequest

        llm_kwargs["enable_lora"] = True
        llm_kwargs["max_lora_rank"] = config["max_lora_rank"]
        lora_request = LoRARequest("eval_adapter", 1, lora_path)

    max_attempts = 4
    llm = None
    for attempt in range(1, max_attempts + 1):
        try:
            llm = LLM(**llm_kwargs)
            break
        except (RuntimeError, OSError) as exc:
            if not _is_transient_vllm_init_error(exc) or attempt >= max_attempts:
                raise
            delay = 1.5 * attempt + random.uniform(0.2, 1.2)
            print(
                f"[eval_math] Transient vLLM init error on GPU {gpu_id} "
                f"(attempt {attempt}/{max_attempts}): {exc}. Retrying in {delay:.1f}s...",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(delay)
    assert llm is not None
    temp = float(config["temperature"])
    top_p = 1.0 if temp == 0.0 else float(config["top_p"])
    n_samples = 1 if temp == 0.0 else int(config["k"])
    sp_kwargs: dict[str, Any] = {
        "n": n_samples,
        "temperature": temp,
        "top_p": top_p,
        "max_tokens": config["max_gen_toks"],
        "seed": config["seed"],
    }
    if config.get("stop_token_ids"):
        sp_kwargs["stop_token_ids"] = config["stop_token_ids"]
    sampling_params = SamplingParams(**sp_kwargs)
    outputs = llm.generate(prompts, sampling_params, lora_request=lora_request)
    return [[candidate.text for candidate in item.outputs] for item in outputs]


def _gpu_worker(
    gpu_id: str,
    indexed_prompts: list[tuple[int, str]],
    config: dict[str, Any],
    out_path: str,
    worker_idx: int = 0,
) -> None:
    indices = [idx for idx, _ in indexed_prompts]
    prompts = [prompt for _, prompt in indexed_prompts]
    generations = _generate_on_single_gpu(gpu_id, prompts, config, worker_idx=worker_idx)
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(list(zip(indices, generations)), handle, ensure_ascii=False)


def generate_all(prompts: list[str], config: dict[str, Any]) -> list[list[str]]:
    if not prompts:
        return []
    gpu_ids = _visible_gpu_ids()
    if len(gpu_ids) <= 1:
        return _generate_on_single_gpu(gpu_ids[0], prompts, config)

    shards: list[list[tuple[int, str]]] = [[] for _ in gpu_ids]
    for idx, prompt in enumerate(prompts):
        shards[idx % len(gpu_ids)].append((idx, prompt))

    ctx = multiprocessing.get_context("spawn")
    with tempfile.TemporaryDirectory(prefix="eval_math_") as tmpdir:
        jobs: list[tuple[multiprocessing.Process, Path]] = []
        for worker_idx, (gpu_id, shard) in enumerate(zip(gpu_ids, shards)):
            if not shard:
                continue
            out_path = Path(tmpdir) / f"worker_{worker_idx}.json"
            proc = ctx.Process(
                target=_gpu_worker,
                args=(gpu_id, shard, config, str(out_path), worker_idx),
            )
            proc.start()
            jobs.append((proc, out_path))

        for proc, _ in jobs:
            proc.join()

        failed = [proc.exitcode for proc, _ in jobs if proc.exitcode != 0]
        if failed:
            raise RuntimeError(f"vLLM worker exited with status {failed[0]}")

        merged: list[list[str]] = [[] for _ in prompts]
        for _, out_path in jobs:
            with open(out_path, "r", encoding="utf-8") as handle:
                for idx, generations in json.load(handle):
                    merged[idx] = generations
    return merged


def save_raw_generations(
    output_dir: Path,
    task: str,
    records: list[dict[str, Any]],
    generations: list[list[str]],
) -> None:
    path = output_dir / f"{task}_generations.jsonl"
    with open(path, "w", encoding="utf-8") as handle:
        for record, responses in zip(records, generations):
            row: dict[str, Any] = {
                "id": record["id"],
                "problem": record["problem"],
                "answer": record["answer"],
                "answer_type": record.get("answer_type", "math"),
                "responses": responses,
            }
            if "num_options" in record:
                row["num_options"] = record["num_options"]
            if "gold_option_text" in record:
                row["gold_option_text"] = record["gold_option_text"]
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def grade_and_report(
    output_dir: Path,
    tasks: list[str],
    all_records: dict[str, list[dict[str, Any]]],
    all_generations: dict[str, list[list[str]]],
    config_meta: dict[str, Any],
    pass_ks: tuple[int, ...] | None = None,
    grade_workers: int = 16,
) -> dict[str, Any]:
    k = len(next(iter(all_generations.values()))[0])
    ks = resolve_pass_ks(k, pass_ks if pass_ks is not None else DEFAULT_PASS_KS)
    metric_keys = [f"avg@{k}", *[f"pass@{pk}" for pk in ks], f"maj@{k}"]
    task_results: dict[str, dict[str, float]] = {}
    _, _, _, _, grader_name = _get_math_verify()

    header = f"{'Task':<15} {'N':>6}" + "".join(f" {key:>9}" for key in metric_keys)
    sep = "-" * len(header)
    print(f"\nMath Evaluation Summary (k={k}, grader={grader_name}, workers={grade_workers}):")
    print(header)
    print(sep)
    for task in tasks:
        records = all_records[task]
        generations = all_generations[task]
        metrics, sample_logs = compute_task_metrics(
            records,
            generations,
            k=k,
            pass_ks=pass_ks,
            grade_workers=grade_workers,
        )
        task_results[task] = metrics

        samples_path = output_dir / f"{task}_samples.jsonl"
        with open(samples_path, "w", encoding="utf-8") as handle:
            for row in sample_logs:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

        row_str = f"{task:<15} {metrics['num_problems']:>6}" + "".join(
            f" {metrics[key] * 100:>8.2f}%" for key in metric_keys
        )
        print(row_str)

    macro_average = {
        key: sum(m[key] for m in task_results.values()) / len(task_results)
        for key in metric_keys
    }
    total_n = sum(m["num_problems"] for m in task_results.values())
    print(sep)
    print(
        f"{'macro_avg':<15} {total_n:>6}"
        + "".join(f" {macro_average[key] * 100:>8.2f}%" for key in metric_keys)
    )

    summary = {
        "config": {
            **config_meta,
            "tasks": tasks,
            "pass_ks": ks,
            "grader": grader_name,
            "grade_workers": int(grade_workers),
        },
        "results": task_results,
        "macro_average": macro_average,
    }
    with open(output_dir / "results.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")
    return summary


def cmd_check(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(description="Validate local math benchmark mirrors.")
    parser.add_argument("--tasks", default=",".join(DEFAULT_MATH_TASKS))
    args = parser.parse_args(argv)
    tasks = parse_tasks(args.tasks)

    root = eval_data_root()
    counts: list[str] = []
    for task in tasks:
        rows = load_local_math_dataset(task, data_root=root)
        if not rows:
            raise ValueError(f"Math dataset '{task}' under {root / TASK_DIRECTORIES[task]} is empty")
        counts.append(f"{task}={len(rows)}")
    print(f"Validated {len(tasks)} math benchmarks from {root}: {', '.join(counts)}")


def cmd_run(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(description="Evaluate a model on math benchmarks via vLLM.")
    parser.add_argument("--tasks", default=",".join(DEFAULT_MATH_TASKS))
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--lora-path", default="")
    parser.add_argument("--max-lora-rank", type=int, default=16)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--max-gen-toks", type=int, default=5120)
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--pass-ks", default="")
    parser.add_argument("--grade-workers", type=int, default=16)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--prompt-style", default="ultrainteract", choices=["ultrainteract", "qwen-math"])
    parser.add_argument("--chat-template-model-path", default="")
    parser.add_argument("--no-chat-template", action="store_true")
    args = parser.parse_args(argv)

    tasks = parse_tasks(args.tasks)
    pass_ks = parse_pass_ks(args.pass_ks)
    if args.k < 1:
        parser.error("--k must be >= 1")
    if args.grade_workers < 1:
        parser.error("--grade-workers must be >= 1")
    if args.temperature == 0.0 and args.k > 1:
        print(
            f"[eval_math] Warning: temperature=0.0 requires n=1 in vLLM; clamping --k {args.k} -> 1",
            file=sys.stderr,
            flush=True,
        )
        args.k = 1

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    data_root = eval_data_root()

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    chat_template_source = args.chat_template_model_path.strip()
    if (
        not args.no_chat_template
        and not getattr(tokenizer, "chat_template", None)
        and chat_template_source
    ):
        template_tok = AutoTokenizer.from_pretrained(chat_template_source)
        if getattr(template_tok, "chat_template", None):
            tokenizer.chat_template = template_tok.chat_template
            print(f"[eval_math] Adopted chat_template from {chat_template_source}", flush=True)
    effective_chat = (not args.no_chat_template) and bool(getattr(tokenizer, "chat_template", None))
    stop_token_ids = _collect_eval_stop_token_ids(tokenizer, effective_chat)

    all_records: dict[str, list[dict[str, Any]]] = {}
    flat_prompts: list[str] = []
    task_slices: dict[str, slice] = {}
    for task in tasks:
        records = load_local_math_dataset(task, data_root=data_root)
        all_records[task] = records
        prompts = format_prompts(
            records,
            tokenizer,
            use_chat_template=not args.no_chat_template,
            prompt_style=args.prompt_style,
        )
        start = len(flat_prompts)
        flat_prompts.extend(prompts)
        task_slices[task] = slice(start, len(flat_prompts))

    config = {
        "model_path": args.model_path,
        "lora_path": args.lora_path.strip(),
        "max_lora_rank": args.max_lora_rank,
        "dtype": args.dtype,
        "max_model_len": args.max_model_len,
        "max_gen_toks": args.max_gen_toks,
        "k": args.k,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "seed": args.seed,
        "stop_token_ids": stop_token_ids,
    }
    raw_generations = generate_all(flat_prompts, config)

    all_generations: dict[str, list[list[str]]] = {}
    for task in tasks:
        task_gens = raw_generations[task_slices[task]]
        all_generations[task] = task_gens
        # Persist raw vLLM generations before grading so scoring never loses GPU work.
        save_raw_generations(output_dir, task, all_records[task], task_gens)

    grade_and_report(
        output_dir,
        tasks,
        all_records,
        all_generations,
        {
            **config,
            "prompt_style": args.prompt_style,
            "use_chat_template": not args.no_chat_template,
            "chat_template_model_path": chat_template_source,
        },
        pass_ks=pass_ks,
        grade_workers=args.grade_workers,
    )


def cmd_grade(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(description="Re-grade saved math generations on CPU.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--tasks", default="")
    parser.add_argument("--pass-ks", default="")
    parser.add_argument("--grade-workers", type=int, default=16)
    args = parser.parse_args(argv)

    pass_ks = parse_pass_ks(args.pass_ks)
    if args.grade_workers < 1:
        parser.error("--grade-workers must be >= 1")

    output_dir = Path(args.output_dir)
    if args.tasks.strip():
        tasks = parse_tasks(args.tasks)
    else:
        tasks = [
            task
            for task in SUPPORTED_MATH_TASKS
            if (output_dir / f"{task}_generations.jsonl").is_file()
            or (output_dir / f"{task}_samples.jsonl").is_file()
        ]
        if not tasks:
            raise FileNotFoundError(f"No *_generations.jsonl or *_samples.jsonl files found under {output_dir}")

    all_records: dict[str, list[dict[str, Any]]] = {}
    all_generations: dict[str, list[list[str]]] = {}
    for task in tasks:
        source_path = output_dir / f"{task}_generations.jsonl"
        if not source_path.is_file():
            source_path = output_dir / f"{task}_samples.jsonl"
        if not source_path.is_file():
            raise FileNotFoundError(f"Missing saved generations for '{task}' under {output_dir}")

        records: list[dict[str, Any]] = []
        generations: list[list[str]] = []
        with open(source_path, "r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                gold = row.get("answer") if row.get("answer") is not None else row.get("gold", "")
                rec: dict[str, Any] = {
                    "id": str(row["id"]),
                    "problem": row["problem"],
                    "answer": str(gold),
                    "answer_type": row.get("answer_type", "math"),
                }
                if "num_options" in row:
                    rec["num_options"] = row["num_options"]
                if "gold_option_text" in row:
                    rec["gold_option_text"] = row["gold_option_text"]
                records.append(rec)
                generations.append(list(row["responses"]))
        all_records[task] = records
        all_generations[task] = generations

    existing_config: dict[str, Any] = {}
    results_path = output_dir / "results.json"
    if results_path.is_file():
        existing_config = json.loads(results_path.read_text(encoding="utf-8")).get("config", {})

    grade_and_report(
        output_dir,
        tasks,
        all_records,
        all_generations,
        existing_config,
        pass_ks=pass_ks,
        grade_workers=args.grade_workers,
    )


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in {"check", "run", "grade"}:
        raise SystemExit("Usage: eval_math.py {check|run|grade} [options]")
    command, rest = sys.argv[1], sys.argv[2:]
    if command == "check":
        cmd_check(rest)
    elif command == "grade":
        cmd_grade(rest)
    else:
        cmd_run(rest)


if __name__ == "__main__":
    try:
        main()
    except FileNotFoundError as error:
        raise SystemExit(str(error)) from None
