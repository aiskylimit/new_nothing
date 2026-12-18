#!/usr/bin/env python3
"""Collect all Stage 2 (teacher_eval) and Stage 4 (watermark_*) evaluation files into experiments/final."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
from pathlib import Path
from typing import Any

EVAL_GLOBS: tuple[str, ...] = (
    "metrics/*/watermark_*.json",
    "metrics/*/student_gsm8k_*.json",
    "training_traces/*/teacher_eval.json",
    "alternative_traces/*/teacher_eval.json",
    "hash_seed/hash_config.json",
)
FIGURE_GLOB = "figures/*.png"
RESERVED_DIR_NAMES: frozenset[str] = frozenset({"final", "trace_collect"})


def _read_json(path: Path) -> dict[str, Any]:
    """Read and parse a JSON file."""
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _read_gamma(exp_dir: Path) -> float:
    """Read gamma from hash_seed/hash_config.json, falling back to 0.5."""
    hash_cfg = exp_dir / "hash_seed" / "hash_config.json"
    if not hash_cfg.is_file():
        return 0.5
    try:
        payload = _read_json(hash_cfg)
        return float(payload.get("gamma", 0.5))
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return 0.5


def _compute_pvalue(mean: float, num_measurements: int, gamma: float) -> float:
    """Compute Hoeffding upper-tail p-value matching stages/stage5_plotting.py."""
    if num_measurements <= 0:
        return 1.0
    delta = gamma - mean
    if delta >= 0:
        return 1.0
    return min(1.0, math.exp(-2 * num_measurements * delta * delta))


def _parse_metrics_dir_name(name: str) -> tuple[str, str, str, str] | None:
    """Parse '{student_tag}_{method_label}_lr{lr}_e{epochs}' into its components."""
    if "_lr" not in name or "_e" not in name:
        return None
    left, right = name.rsplit("_lr", 1)
    lr_str, epoch_part = right.split("_e", 1)
    if "_" not in left:
        return None
    student_tag, method_label = left.split("_", 1)
    return student_tag, method_label, lr_str, epoch_part


def _iter_experiment_dirs(exp_root: Path, dest_dir: Path) -> list[Path]:
    """Return sorted experiment directories under exp_root, excluding dest_dir."""
    if not exp_root.is_dir():
        return []
    resolved_dest = dest_dir.resolve()
    dirs: list[Path] = []
    for child in sorted(exp_root.iterdir()):
        if not child.is_dir():
            continue
        resolved_child = child.resolve()
        if resolved_child == resolved_dest or resolved_child in resolved_dest.parents:
            continue
        if child.name in RESERVED_DIR_NAMES:
            continue
        dirs.append(child)
    return dirs


def _collect_files_for_exp(exp_dir: Path, *, include_figures: bool) -> list[Path]:
    """Collect all matching eval (and optional figure) files inside one experiment dir."""
    patterns = list(EVAL_GLOBS)
    if include_figures:
        patterns.append(FIGURE_GLOB)
    files: list[Path] = []
    for pattern in patterns:
        files.extend(sorted(p for p in exp_dir.glob(pattern) if p.is_file()))
    return files


def _read_optional_json(path: Path) -> dict[str, Any]:
    """Read a JSON file if it exists, logging a warning if unreadable."""
    if not path.is_file():
        return {}
    try:
        return _read_json(path)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"[collect_eval] Warning: skipping unreadable JSON {path}: {exc}")
        return {}


def _build_summary_rows(exp_dirs: list[Path]) -> list[dict[str, Any]]:
    """Build flat summary rows joining Stage 4 watermark metrics with Stage 2 and Stage 6 evals."""
    rows: list[dict[str, Any]] = []
    for exp_dir in exp_dirs:
        metrics_root = exp_dir / "metrics"
        if not metrics_root.is_dir():
            continue
        gamma = _read_gamma(exp_dir)
        for run_dir in sorted(p for p in metrics_root.iterdir() if p.is_dir()):
            parsed = _parse_metrics_dir_name(run_dir.name)
            student_tag, method_label, lr_str, epochs_str = parsed if parsed else ("", "", "", "")

            student_train_path = run_dir / "student_gsm8k_train.json"
            student_test_path = run_dir / "student_gsm8k_test.json"
            student_train = _read_optional_json(student_train_path)
            student_test = _read_optional_json(student_test_path)

            for wm_file in sorted(run_dir.glob("watermark_*.json")):
                if not wm_file.is_file():
                    continue
                try:
                    wm = _read_json(wm_file)
                except (OSError, json.JSONDecodeError) as exc:
                    print(f"[collect_eval] Warning: skipping unreadable JSON {wm_file}: {exc}")
                    continue
                variant = wm_file.stem.removeprefix("watermark_")
                default_sup = "supervised" if variant.endswith("_supervised") else "unsupervised"
                supervision = wm.get("supervision", default_sup)
                trace_kind = "training_traces" if supervision == "supervised" else "alternative_traces"
                teacher_eval_path = exp_dir / trace_kind / method_label / "teacher_eval.json"
                teacher: dict[str, Any] = {}
                if method_label:
                    teacher = _read_optional_json(teacher_eval_path)
                mean = wm.get("mean")
                num_measurements = wm.get("num_measurements")
                p_value = (
                    _compute_pvalue(float(mean), int(num_measurements), gamma)
                    if mean is not None and num_measurements is not None
                    else None
                )
                rows.append(
                    {
                        "experiment": exp_dir.name,
                        "run_dir": run_dir.name,
                        "student_tag": student_tag,
                        "method_label": method_label,
                        "lr": lr_str,
                        "epochs": epochs_str,
                        "variant": variant,
                        "mode": wm.get("mode", ""),
                        "supervision": supervision,
                        "gamma": gamma,
                        "num_measurements": num_measurements,
                        "mean": mean,
                        "p_value": p_value,
                        "teacher_num_examples": teacher.get("num_examples"),
                        "teacher_raw_accuracy": teacher.get("raw_accuracy"),
                        "teacher_answer_forced_accuracy": teacher.get("answer_forced_accuracy"),
                        "teacher_mean_nll": teacher.get("mean_nll"),
                        "student_gsm8k_train_num_examples": student_train.get("num_examples"),
                        "student_gsm8k_train_raw_accuracy": student_train.get("raw_accuracy"),
                        "student_gsm8k_train_answer_forced_accuracy": student_train.get(
                            "answer_forced_accuracy"
                        ),
                        "student_gsm8k_test_num_examples": student_test.get("num_examples"),
                        "student_gsm8k_test_raw_accuracy": student_test.get("raw_accuracy"),
                        "student_gsm8k_test_answer_forced_accuracy": student_test.get(
                            "answer_forced_accuracy"
                        ),
                        "watermark_file": str(wm_file.relative_to(exp_dir)),
                        "teacher_eval_file": (
                            str(teacher_eval_path.relative_to(exp_dir)) if teacher_eval_path.is_file() else ""
                        ),
                        "student_gsm8k_train_file": (
                            str(student_train_path.relative_to(exp_dir)) if student_train_path.is_file() else ""
                        ),
                        "student_gsm8k_test_file": (
                            str(student_test_path.relative_to(exp_dir)) if student_test_path.is_file() else ""
                        ),
                    }
                )
    return rows


def _build_student_gsm8k_summary_rows(exp_dirs: list[Path]) -> list[dict[str, Any]]:
    """Build summary rows for Stage 6 student GSM8K train/test evaluations."""
    rows: list[dict[str, Any]] = []
    for exp_dir in exp_dirs:
        metrics_root = exp_dir / "metrics"
        if not metrics_root.is_dir():
            continue
        for run_dir in sorted(p for p in metrics_root.iterdir() if p.is_dir()):
            train_path = run_dir / "student_gsm8k_train.json"
            test_path = run_dir / "student_gsm8k_test.json"
            if not train_path.is_file() and not test_path.is_file():
                continue

            train_data = _read_optional_json(train_path)
            test_data = _read_optional_json(test_path)
            if not train_data and not test_data:
                continue

            parsed = _parse_metrics_dir_name(run_dir.name)
            student_tag, method_label, lr_str, epochs_str = parsed if parsed else ("", "", "", "")
            ref = test_data or train_data
            teacher_train_path = (
                exp_dir / "training_traces" / method_label / "teacher_eval.json"
                if method_label
                else None
            )
            teacher_train = (
                _read_optional_json(teacher_train_path)
                if teacher_train_path is not None
                else {}
            )

            rows.append(
                {
                    "experiment": exp_dir.name,
                    "run_dir": run_dir.name,
                    "student_tag": ref.get("student_tag") or student_tag,
                    "method_label": ref.get("method_label") or method_label,
                    "lr": ref.get("lr") or lr_str,
                    "epochs": ref.get("epochs") or epochs_str,
                    "checkpoint": ref.get("checkpoint", ""),
                    "base_model": ref.get("base_model", ""),
                    "backend": ref.get("backend", ""),
                    "train_num_examples": train_data.get("num_examples"),
                    "train_raw_correct": train_data.get("raw_correct"),
                    "train_answer_forced_correct": train_data.get("answer_forced_correct"),
                    "train_raw_accuracy": train_data.get("raw_accuracy"),
                    "train_answer_forced_accuracy": train_data.get("answer_forced_accuracy"),
                    "test_num_examples": test_data.get("num_examples"),
                    "test_raw_correct": test_data.get("raw_correct"),
                    "test_answer_forced_correct": test_data.get("answer_forced_correct"),
                    "test_raw_accuracy": test_data.get("raw_accuracy"),
                    "test_answer_forced_accuracy": test_data.get("answer_forced_accuracy"),
                    "teacher_train_raw_accuracy": teacher_train.get("raw_accuracy"),
                    "teacher_train_answer_forced_accuracy": teacher_train.get("answer_forced_accuracy"),
                    "student_gsm8k_train_file": (
                        str(train_path.relative_to(exp_dir)) if train_path.is_file() else ""
                    ),
                    "student_gsm8k_test_file": (
                        str(test_path.relative_to(exp_dir)) if test_path.is_file() else ""
                    ),
                }
            )
    return rows


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write a list of uniform dicts to a CSV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def collect_eval_results(
    exp_root: Path,
    dest_dir: Path,
    *,
    include_figures: bool = False,
    write_summary: bool = True,
    clean: bool = False,
    dry_run: bool = False,
) -> tuple[int, int, int]:
    """Copy eval result files from exp_root into dest_dir while preserving relative paths.

    Returns:
        Tuple of (copied_file_count, summary_row_count, student_gsm8k_row_count).
    """
    if not exp_root.is_dir():
        print(f"[collect_eval] Experiment root does not exist: {exp_root}")
        return 0, 0, 0

    exp_dirs = _iter_experiment_dirs(exp_root, dest_dir)
    if clean and dest_dir.exists() and not dry_run:
        shutil.rmtree(dest_dir)

    copied = 0
    for exp_dir in exp_dirs:
        files = _collect_files_for_exp(exp_dir, include_figures=include_figures)
        for src in files:
            rel = src.relative_to(exp_root)
            dst = dest_dir / rel
            if dry_run:
                print(f"[dry-run] {src} -> {dst}")
            else:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
            copied += 1

    summary_rows = _build_summary_rows(exp_dirs) if write_summary else []
    if write_summary and summary_rows:
        summary_csv = dest_dir / "summary.csv"
        if dry_run:
            print(f"[dry-run] write {len(summary_rows)} rows -> {summary_csv}")
        else:
            _write_csv(summary_csv, summary_rows)

    student_gsm8k_rows = _build_student_gsm8k_summary_rows(exp_dirs) if write_summary else []
    if write_summary and student_gsm8k_rows:
        student_csv = dest_dir / "student_gsm8k_summary.csv"
        if dry_run:
            print(f"[dry-run] write {len(student_gsm8k_rows)} rows -> {student_csv}")
        else:
            _write_csv(student_csv, student_gsm8k_rows)

    return copied, len(summary_rows), len(student_gsm8k_rows)


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint."""
    repo_root = Path(__file__).resolve().parent
    default_exp_root = Path(os.environ.get("EXP_ROOT", repo_root / "experiments"))

    parser = argparse.ArgumentParser(
        description="Collect all Stage 2 and Stage 4 eval result files into experiments/final.",
    )
    parser.add_argument(
        "--exp-root",
        type=Path,
        default=default_exp_root,
        help="Root experiments directory to scan (default: $EXP_ROOT or ./experiments).",
    )
    parser.add_argument(
        "--dest",
        type=Path,
        default=None,
        help="Destination directory (default: <exp-root>/final).",
    )
    parser.add_argument(
        "--include-figures",
        action="store_true",
        help="Also copy Stage 5 plot PNGs under figures/.",
    )
    parser.add_argument(
        "--no-summary",
        action="store_true",
        help="Do not generate summary.csv inside destination directory.",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Delete existing destination directory before copying.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print files that would be copied without writing anything.",
    )
    args = parser.parse_args(argv)

    exp_root = args.exp_root
    dest_dir = args.dest if args.dest is not None else (exp_root / "final")

    copied, num_rows, num_student_rows = collect_eval_results(
        exp_root,
        dest_dir,
        include_figures=args.include_figures,
        write_summary=not args.no_summary,
        clean=args.clean,
        dry_run=args.dry_run,
    )
    print(
        f"[collect_eval] Copied {copied} eval file(s) into {dest_dir} "
        f"(summary rows: {num_rows}, student_gsm8k rows: {num_student_rows})."
    )


if __name__ == "__main__":
    main()
