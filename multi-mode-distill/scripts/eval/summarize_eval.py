#!/usr/bin/env python3
"""Summarize 5-task math evaluation results into a unified Markdown table and JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


DEFAULT_MATH_TASKS = ("math500", "aime24")
DEFAULT_LM_MATH_TASKS = ("gsm8k", "gsm_plus", "minerva_math")

_LM_METRIC_PRIORITIES = {
    "minerva_math": [
        ("math_verify,none", "math_verify_stderr,none", "math_verify"),
        ("exact_match,none", "exact_match_stderr,none", "exact_match"),
    ],
    "_default": [
        ("exact_match,flexible-extract", "exact_match_stderr,flexible-extract", "exact_match (flexible)"),
        ("exact_match,strict-match", "exact_match_stderr,strict-match", "exact_match (strict)"),
        ("math_verify,none", "math_verify_stderr,none", "math_verify"),
        ("exact_match,none", "exact_match_stderr,none", "exact_match"),
    ],
}


def _parse_csv_tasks(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(",") if item.strip()]


def _fmt_pct(value: float | None) -> str:
    if value is None:
        return "N/A"
    return f"{value * 100:.2f}%"


def _load_math_results(eval_dir: Path, math_tasks: list[str]) -> dict[str, dict[str, Any]]:
    results_path = eval_dir / "math" / "results.json"
    if not results_path.is_file():
        return {}
    payload = json.loads(results_path.read_text(encoding="utf-8"))
    config = payload.get("config", {})
    raw_results = payload.get("results", {})
    extracted: dict[str, dict[str, Any]] = {}

    for task in math_tasks:
        metrics = raw_results.get(task)
        if not isinstance(metrics, dict):
            continue
        k = config.get("k")
        if k is None:
            for key in metrics:
                if key.startswith("avg@"):
                    k = key.split("@", 1)[1]
                    break
        avg_key = f"avg@{k}" if k is not None else None
        pass_k_key = f"pass@{k}" if k is not None else None
        primary_key = next(
            (
                candidate
                for candidate in ("pass@8", pass_k_key, avg_key, "pass@1")
                if candidate and candidate in metrics and metrics.get(candidate) is not None
            ),
            None,
        )
        if primary_key is None:
            continue
        primary_score = float(metrics[primary_key])
        metric_label = primary_key

        detail_parts: list[str] = []
        for key, value in metrics.items():
            if key in ("num_problems", primary_key):
                continue
            if key.startswith(("avg@", "pass@", "maj@")) and isinstance(value, (int, float)):
                detail_parts.append(f"{key}={_fmt_pct(float(value))}")
        n_val = metrics.get("num_problems")
        if isinstance(n_val, (int, float)):
            detail_parts.append(f"N={int(n_val)}")

        extracted[task] = {
            "task": task,
            "source": str(results_path),
            "metric": metric_label,
            "score": primary_score,
            "stderr": None,
            "details": ", ".join(detail_parts),
            "raw_metrics": metrics,
            "num_problems": int(n_val) if isinstance(n_val, (int, float)) else None,
        }
    return extracted


def _find_lm_eval_files(eval_dir: Path) -> list[Path]:
    general_dir = eval_dir / "general"
    math_results = (eval_dir / "math" / "results.json").resolve()
    summary_json = (eval_dir / "summary.json").resolve()

    candidates: list[Path] = []
    if general_dir.is_dir():
        candidates = [p for p in general_dir.rglob("results*.json") if p.is_file()]
    if not candidates and eval_dir.is_dir():
        for path in eval_dir.rglob("results*.json"):
            if not path.is_file():
                continue
            resolved = path.resolve()
            if resolved in (math_results, summary_json):
                continue
            candidates.append(path)

    # Sort oldest-to-newest so later runs overwrite earlier entries for the same task.
    candidates.sort(key=lambda p: (p.stat().st_mtime, p.name))
    return candidates


def _extract_lm_task_entry(
    task: str,
    metrics: dict[str, Any],
    source_path: Path,
    n_samples: int | None,
) -> dict[str, Any] | None:
    priorities = _LM_METRIC_PRIORITIES.get(task, _LM_METRIC_PRIORITIES["_default"])
    chosen = None
    for value_key, stderr_key, label in priorities:
        raw_val = metrics.get(value_key)
        if isinstance(raw_val, (int, float)):
            raw_err = metrics.get(stderr_key)
            stderr = float(raw_err) if isinstance(raw_err, (int, float)) else None
            chosen = (value_key, float(raw_val), stderr, label)
            break
    if chosen is None:
        return None

    value_key, score, stderr, label = chosen
    detail_parts: list[str] = []
    strict_val = metrics.get("exact_match,strict-match")
    if value_key != "exact_match,strict-match" and isinstance(strict_val, (int, float)):
        detail_parts.append(f"strict={_fmt_pct(float(strict_val))}")
    if n_samples is not None:
        detail_parts.append(f"N={n_samples}")

    return {
        "task": task,
        "source": str(source_path),
        "metric": label,
        "score": score,
        "stderr": stderr,
        "details": ", ".join(detail_parts),
        "raw_metrics": metrics,
        "num_problems": n_samples,
    }


def _load_lm_eval_results(eval_dir: Path, lm_tasks: list[str]) -> dict[str, dict[str, Any]]:
    extracted: dict[str, dict[str, Any]] = {}
    for path in _find_lm_eval_files(eval_dir):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(payload, dict):
            continue
        results = payload.get("results", {})
        groups = payload.get("groups", {})
        n_samples_map = payload.get("n-samples", {})

        for task in lm_tasks:
            metrics = None
            if isinstance(results, dict) and isinstance(results.get(task), dict):
                metrics = results[task]
            elif isinstance(groups, dict) and isinstance(groups.get(task), dict):
                metrics = groups[task]
            if metrics is None:
                continue

            n_samples = None
            if isinstance(n_samples_map, dict) and isinstance(n_samples_map.get(task), dict):
                eff = n_samples_map[task].get("effective")
                if isinstance(eff, (int, float)):
                    n_samples = int(eff)

            entry = _extract_lm_task_entry(task, metrics, path, n_samples)
            if entry is not None:
                extracted[task] = entry
    return extracted


def build_summary(
    eval_dir: Path,
    math_tasks: list[str],
    lm_math_tasks: list[str],
    title: str | None = None,
) -> tuple[dict[str, Any], str]:
    ordered_tasks = [*math_tasks, *lm_math_tasks]
    math_entries = _load_math_results(eval_dir, math_tasks)
    lm_entries = _load_lm_eval_results(eval_dir, lm_math_tasks)
    merged = {**lm_entries, **math_entries}

    rows: list[dict[str, Any]] = []
    available_scores: list[float] = []
    missing_tasks: list[str] = []

    for task in ordered_tasks:
        entry = merged.get(task)
        if entry is None:
            missing_tasks.append(task)
            rows.append(
                {
                    "task": task,
                    "metric": "N/A",
                    "score": None,
                    "stderr": None,
                    "details": "missing",
                    "source": None,
                    "num_problems": None,
                }
            )
        else:
            available_scores.append(entry["score"])
            rows.append(entry)

    macro_avg = sum(available_scores) / len(available_scores) if available_scores else None
    total_tasks = len(ordered_tasks)
    completed_tasks = len(available_scores)
    avg_label = (
        f"{total_tasks}-Task Macro Avg"
        if completed_tasks == total_tasks
        else f"{completed_tasks}/{total_tasks}-Task Macro Avg"
    )

    heading = title or (eval_dir.parent.name if eval_dir.name == "evaluation" else eval_dir.name)
    lines = [
        f"## Math Evaluation Summary: {heading}",
        "",
        "| Task | Metric | Score | Details |",
        "| --- | --- | ---: | --- |",
    ]
    for row in rows:
        if row["score"] is None:
            score_str = "N/A"
        elif row["stderr"] is not None:
            score_str = f"{_fmt_pct(row['score'])} (±{_fmt_pct(row['stderr'])})"
        else:
            score_str = _fmt_pct(row["score"])
        lines.append(f"| `{row['task']}` | {row['metric']} | {score_str} | {row['details']} |")

    lines.append(f"| **{avg_label}** | unweighted mean | **{_fmt_pct(macro_avg)}** | {completed_tasks}/{total_tasks} tasks |")
    markdown = "\n".join(lines) + "\n"

    summary = {
        "title": heading,
        "eval_dir": str(eval_dir),
        "tasks": ordered_tasks,
        "completed_tasks": completed_tasks,
        "total_tasks": total_tasks,
        "missing_tasks": missing_tasks,
        "macro_average": macro_avg,
        "results": {row["task"]: row for row in rows},
    }
    return summary, markdown


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a 5-task math evaluation summary table.")
    parser.add_argument("--eval-dir", required=True, help="Evaluation output directory.")
    parser.add_argument("--math-tasks", default=",".join(DEFAULT_MATH_TASKS))
    parser.add_argument("--lm-math-tasks", default=",".join(DEFAULT_LM_MATH_TASKS))
    parser.add_argument("--title", default=None, help="Optional heading label for the summary table.")
    parser.add_argument("--no-save", action="store_true", help="Print table without writing summary files.")
    args = parser.parse_args()

    eval_dir = Path(args.eval_dir)
    math_tasks = _parse_csv_tasks(args.math_tasks)
    lm_math_tasks = _parse_csv_tasks(args.lm_math_tasks)
    summary, markdown = build_summary(eval_dir, math_tasks, lm_math_tasks, title=args.title)

    print()
    print(markdown, end="")

    if not args.no_save:
        eval_dir.mkdir(parents=True, exist_ok=True)
        (eval_dir / "summary.md").write_text(markdown, encoding="utf-8")
        (eval_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved summary to {eval_dir / 'summary.md'} and {eval_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
