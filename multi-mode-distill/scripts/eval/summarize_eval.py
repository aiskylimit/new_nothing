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
        ("exact_match,get-answer", "exact_match_stderr,get-answer", "exact_match (get-answer)"),
        ("math_verify,none", "math_verify_stderr,none", "math_verify"),
        ("exact_match,none", "exact_match_stderr,none", "exact_match"),
        ("acc_norm,none", "acc_norm_stderr,none", "acc_norm"),
        ("acc,none", "acc_stderr,none", "acc"),
        ("pass@1,create_test", "pass@1_stderr,create_test", "pass@1"),
        ("pass_at_1,none", "pass_at_1_stderr,none", "pass@1"),
    ],
}


def _parse_csv_tasks(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(",") if item.strip()]


def _fmt_pct(value: float | None) -> str:
    if value is None:
        return "N/A"
    return f"{value * 100:.2f}%"


def _load_math_results(
    eval_dir: Path,
    math_tasks: list[str],
    primary_metric: str | None = None,
) -> dict[str, dict[str, Any]]:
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
        candidates = (
            (primary_metric, "pass@8", pass_k_key, avg_key, "pass@1")
            if primary_metric
            else ("pass@8", pass_k_key, avg_key, "pass@1")
        )
        primary_key = next(
            (
                candidate
                for candidate in candidates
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
    code_dir = eval_dir / "code"
    math_results = (eval_dir / "math" / "results.json").resolve()
    summary_json = (eval_dir / "summary.json").resolve()

    candidates: list[Path] = []
    for subdir in (general_dir, code_dir):
        if subdir.is_dir():
            candidates.extend(p for p in subdir.rglob("results*.json") if p.is_file())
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
    primary_metric: str | None = None,
) -> tuple[dict[str, Any], str]:
    ordered_tasks = [*math_tasks, *lm_math_tasks]
    math_entries = _load_math_results(eval_dir, math_tasks, primary_metric=primary_metric)
    lm_entries = _load_lm_eval_results(eval_dir, lm_math_tasks) if lm_math_tasks else {}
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
                    "raw_metrics": {},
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
    present_rows = [row for row in rows if row["score"] is not None]
    all_have_p1_p5 = (
        not lm_math_tasks
        and bool(present_rows)
        and all(
            isinstance(row.get("raw_metrics", {}).get("pass@1"), (int, float))
            and isinstance(row.get("raw_metrics", {}).get("pass@5"), (int, float))
            for row in present_rows
        )
    )

    macro_p1: float | None = None
    macro_p5: float | None = None
    if all_have_p1_p5:
        p1_vals = [float(row["raw_metrics"]["pass@1"]) for row in present_rows]
        p5_vals = [float(row["raw_metrics"]["pass@5"]) for row in present_rows]
        macro_p1 = sum(p1_vals) / len(p1_vals)
        macro_p5 = sum(p5_vals) / len(p5_vals)
        lines = [
            f"## Math Evaluation Summary: {heading}",
            "",
            "| Task | pass@1 | pass@5 | Details |",
            "| --- | ---: | ---: | --- |",
        ]
        for row in rows:
            rm = row.get("raw_metrics", {})
            if row["score"] is None:
                lines.append(f"| `{row['task']}` | N/A | N/A | {row['details']} |")
            else:
                detail_bits: list[str] = []
                for key, val in rm.items():
                    if key.startswith(("maj@", "pass@")) and key not in ("pass@1", "pass@5") and isinstance(val, (int, float)):
                        detail_bits.append(f"{key}={_fmt_pct(float(val))}")
                n_val = row.get("num_problems")
                if n_val is not None:
                    detail_bits.append(f"N={int(n_val)}")
                lines.append(
                    f"| `{row['task']}` | {_fmt_pct(float(rm['pass@1']))} | {_fmt_pct(float(rm['pass@5']))} | {', '.join(detail_bits)} |"
                )
        lines.append(
            f"| **{avg_label}** | **{_fmt_pct(macro_p1)}** | **{_fmt_pct(macro_p5)}** | {completed_tasks}/{total_tasks} tasks |"
        )
    else:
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

    summary: dict[str, Any] = {
        "title": heading,
        "eval_dir": str(eval_dir),
        "tasks": ordered_tasks,
        "completed_tasks": completed_tasks,
        "total_tasks": total_tasks,
        "missing_tasks": missing_tasks,
        "macro_average": macro_avg,
        "results": {row["task"]: row for row in rows},
    }
    if macro_p1 is not None and macro_p5 is not None:
        summary["macro_average_pass_at_1"] = macro_p1
        summary["macro_average_pass_at_5"] = macro_p5
    return summary, markdown


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a math evaluation summary table.")
    parser.add_argument("--eval-dir", required=True, help="Evaluation output directory.")
    parser.add_argument("--math-tasks", default=",".join(DEFAULT_MATH_TASKS))
    parser.add_argument("--lm-math-tasks", default=",".join(DEFAULT_LM_MATH_TASKS))
    parser.add_argument("--primary-metric", default=None, help="Optional primary metric (e.g. pass@5 or pass@1).")
    parser.add_argument("--title", default=None, help="Optional heading label for the summary table.")
    parser.add_argument("--no-save", action="store_true", help="Print table without writing summary files.")
    args = parser.parse_args()

    eval_dir = Path(args.eval_dir)
    math_tasks = _parse_csv_tasks(args.math_tasks)
    lm_math_tasks = _parse_csv_tasks(args.lm_math_tasks)
    summary, markdown = build_summary(
        eval_dir,
        math_tasks,
        lm_math_tasks,
        title=args.title,
        primary_metric=args.primary_metric,
    )

    print()
    print(markdown, end="")

    if not args.no_save:
        eval_dir.mkdir(parents=True, exist_ok=True)
        (eval_dir / "summary.md").write_text(markdown, encoding="utf-8")
        (eval_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved summary to {eval_dir / 'summary.md'} and {eval_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
