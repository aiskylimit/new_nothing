#!/usr/bin/env python3
"""Aggregate evaluation results across models and methods into Markdown, CSV, and JSON."""

from __future__ import annotations

import argparse
import csv
import fnmatch
import json
import os
import re
from pathlib import Path
from typing import Any


DEFAULT_RESULTS_ROOT = "results/rivad-3"
DEFAULT_EVAL_DIR_NAME = "evaluation_7task_k5"
DEFAULT_TASKS = (
    "gsm_plus",
    "math500",
    "theoremqa",
    "svamp",
    "asdiv",
    "amc23",
    "mmlu_pro_math",
)
DEFAULT_METRICS = ("pass@1", "pass@5")

PREFERRED_MODEL_ORDER = (
    "qwen2.5-1.5B-Instruct",
    "qwen2.5-1.5B",
    "qwen2.5-0.5B-Instruct",
    "gemma-3-1b-it",
    "gemma-3-1b-pt",
)

METHOD_PATTERNS: tuple[tuple[str, str, int], ...] = (
    ("base_model", "Base (Untrained)", 0),
    ("ablation_off_only", "Off-only", 10),
    ("ablation_on_only_b10", "On-only (b10)", 21),
    ("ablation_on_only_b1", "Stepwise On-only (b1)", 22),
    ("ablation_on_only", "On-only", 20),
    ("ablation_pureon_drop_tw", "Filtered-Teacher On-only", 25),
    ("baseline_distillm2", "DistiLLM-2 (ICML25)", 26),
    ("ablation_priv_teacher_only", "Priv-Teacher-only", 30),
    ("ablation_priv_only", "Priv-Teacher-only", 30),
    ("ablation_self_only", "Self-only", 35),
    ("ocpd_priv_margin", "OCPD + Margin (Ours)", 39),
    ("ocpd_priv", "OCPD (Ours)", 38),
    ("ablation_tr2r", "2-Regime (no Priv)", 40),
    ("inst2r_", "2-Regime (no Priv)", 40),
    ("ablation_sel_onpriv", "Selective On+Priv", 45),
    ("ablation_asym_pad_opd_nopriv", "Asym PAD-OPD w/o Priv", 46),
    ("ablation_asym_pad_opd_skip_df", "Asym PAD-OPD + Skip-DF", 47),
    ("ablation_asym_pad_opd_allseq", "Asym PAD-OPD All-Seq Prefix", 48),
    ("asym_pad_opd_priv_all", "Asym PAD-OPD + PrivAll (Ours)", 49),
    ("ablation_clean_pad_opd_nopriv", "Clean PAD-OPD w/o Priv", 50),
    ("ablation_clean_pad_opd_noprefix", "Clean PAD-OPD w/o Prefix-Trust", 51),
    ("ablation_clean_pad_opd_noadapt", "Clean PAD-OPD w/o Adaptive-Div", 52),
    ("ablation_clean_pad_opd_skip_df", "Clean PAD-OPD + Skip-DF", 53),
    ("clean_pad_opd_priv_all", "Clean PAD-OPD + PrivAll (Ours)", 54),
    ("ablation_pad_opd_nopriv", "PAD-OPD w/o Priv", 55),
    ("ablation_pad_opd_noprefix", "PAD-OPD w/o Prefix-Trust", 56),
    ("ablation_pad_opd_nopiv", "PAD-OPD w/o Pivotal+SeqNorm", 57),
    ("ablation_pad_opd_noadapt", "PAD-OPD w/o Adaptive-Div", 58),
    ("ablation_pad_opd_skip_df", "PAD-OPD + Skip-DF", 59),
    ("pad_opd_priv_all", "PAD-OPD + PrivAll (Ours)", 60),
    ("ablation_pureon_priv_all", "PureOn + PrivAll", 61),
    ("pureon_skip_df", "PureOn-Gated (Ours)", 62),
    ("v2x2_", "Verifier-2x2 (Ours)", 63),
    ("tr3r_", "3-Regime Trust-Region", 64),
    ("inst3r_", "3-Regime Instance", 65),
    ("bridge_", "Bridge", 70),
)

_RUN_TAG_RE = re.compile(r"(e\d+_k\d+_len\d+|k\d+_len\d+|len\d+)")


def _parse_csv(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(",") if item.strip()]


def _safe_name(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip())
    return cleaned.strip("_") or "all"


def _fmt_pct(value: float | None, *, bold: bool = False) -> str:
    if value is None:
        return "N/A"
    text = f"{value * 100:.2f}%"
    return f"**{text}**" if bold else text


def _fmt_delta(value: float | None, baseline: float | None) -> str:
    if value is None or baseline is None:
        return "—"
    diff = (value - baseline) * 100.0
    if abs(diff) < 1e-9:
        return "0.00"
    return f"{diff:+.2f}"


def _parse_step_num(step_str: str) -> int:
    match = re.search(r"(\d+)", step_str)
    return int(match.group(1)) if match else -1


def _infer_method(run_name: str) -> tuple[str, int]:
    lower = run_name.lower()
    for prefix, label, order in METHOD_PATTERNS:
        if lower.startswith(prefix) or prefix in lower:
            return label, order
    return run_name, 90


def _extract_cfg_tag(run_name: str) -> str | None:
    match = _RUN_TAG_RE.search(run_name)
    return match.group(1) if match else None


def _matches_pattern(text: str, pattern: str) -> bool:
    try:
        return re.search(pattern, text) is not None
    except re.error:
        return pattern in text


def _model_sort_key(model_name: str) -> tuple[int, str]:
    try:
        return (PREFERRED_MODEL_ORDER.index(model_name), model_name.lower())
    except ValueError:
        return (len(PREFERRED_MODEL_ORDER), model_name.lower())


def _parse_eval_rel_path(rel_parts: tuple[str, ...]) -> tuple[str, str, str, str, str]:
    """Parse <model>/<run_name>/<hparams>/<step>/<eval_dir> with graceful fallbacks."""
    n = len(rel_parts)
    if n >= 5:
        model = rel_parts[0]
        run_name = rel_parts[1]
        eval_dir_name = rel_parts[-1]
        step = rel_parts[-2]
        hparams = "/".join(rel_parts[2:-2])
    elif n == 4:
        model = rel_parts[0]
        run_name = rel_parts[1]
        hparams = ""
        step = rel_parts[2]
        eval_dir_name = rel_parts[3]
    elif n == 3:
        model = rel_parts[0]
        run_name = rel_parts[1]
        hparams = ""
        step = "unknown"
        eval_dir_name = rel_parts[2]
    elif n == 2:
        model = "default"
        run_name = rel_parts[0]
        hparams = ""
        step = "unknown"
        eval_dir_name = rel_parts[1]
    else:
        model = "default"
        run_name = rel_parts[0] if n == 1 else "unknown"
        hparams = ""
        step = "unknown"
        eval_dir_name = rel_parts[0] if n == 1 else "unknown"
    return model, run_name, hparams, step, eval_dir_name


def _load_training_metadata(eval_dir: Path) -> dict[str, Any]:
    candidates = [
        eval_dir.parent.parent / "training_summary.json",
        eval_dir.parent / "training_summary.json",
    ]
    ts_path = next((p for p in candidates if p.is_file()), None)
    if ts_path is None:
        return {
            "routing_pct": None,
            "routing_source": None,
            "tau_trust": None,
            "routing_str": "—",
        }
    try:
        payload = json.loads(ts_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {
            "routing_pct": None,
            "routing_source": None,
            "tau_trust": None,
            "routing_str": "—",
        }

    counts = None
    source_key = None
    mode_keys = ("on_policy", "off_policy", "self_distill")
    for key in ("regime_sample_counts", "mode_step_counts"):
        raw = payload.get(key)
        if isinstance(raw, dict) and raw:
            numeric = {
                k: float(raw[k])
                for k in mode_keys
                if isinstance(raw.get(k), (int, float))
            }
            if sum(numeric.values()) > 0:
                counts = numeric
                source_key = key
                break

    routing_pct = None
    routing_str = "—"
    if counts is not None:
        total = sum(counts.values())
        on_val = counts.get("on_policy", 0.0) / total * 100.0
        off_val = counts.get("off_policy", 0.0) / total * 100.0
        priv_val = counts.get("self_distill", 0.0) / total * 100.0
        routing_pct = {
            "on_policy": round(on_val, 2),
            "off_policy": round(off_val, 2),
            "self_distill": round(priv_val, 2),
        }
        routing_str = f"{on_val:.1f}/{off_val:.1f}/{priv_val:.1f}"

    tau_trust = None
    tr_cal = payload.get("trust_region_calibration")
    if isinstance(tr_cal, dict):
        raw_tau = tr_cal.get("trust_threshold")
        if raw_tau is None:
            raw_tau = tr_cal.get("tau_trust")
        if isinstance(raw_tau, (int, float)):
            tau_trust = float(raw_tau)

    return {
        "routing_pct": routing_pct,
        "routing_source": source_key,
        "tau_trust": tau_trust,
        "routing_str": routing_str,
    }


def _load_eval_metrics(eval_dir: Path) -> tuple[dict[str, dict[str, float]], str | None, float]:
    """Load per-task metric dicts from summary.json or fallback math/results.json."""
    summary_path = eval_dir / "summary.json"
    math_path = eval_dir / "math" / "results.json"
    task_metrics: dict[str, dict[str, float]] = {}

    if summary_path.is_file():
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
        raw_results = payload.get("results", {})
        if isinstance(raw_results, dict):
            for task, entry in raw_results.items():
                if not isinstance(entry, dict):
                    continue
                m_map: dict[str, float] = {}
                raw_m = entry.get("raw_metrics")
                if isinstance(raw_m, dict):
                    for k, v in raw_m.items():
                        if isinstance(v, (int, float)) and not isinstance(v, bool):
                            m_map[k] = float(v)
                score = entry.get("score")
                if isinstance(score, (int, float)) and not isinstance(score, bool):
                    m_map.setdefault("score", float(score))
                if m_map:
                    task_metrics[task] = m_map
        return task_metrics, str(summary_path), summary_path.stat().st_mtime

    if math_path.is_file():
        payload = json.loads(math_path.read_text(encoding="utf-8"))
        raw_results = payload.get("results", {})
        if isinstance(raw_results, dict):
            for task, raw_m in raw_results.items():
                if not isinstance(raw_m, dict):
                    continue
                m_map = {
                    k: float(v)
                    for k, v in raw_m.items()
                    if isinstance(v, (int, float)) and not isinstance(v, bool)
                }
                if m_map:
                    task_metrics[task] = m_map
        return task_metrics, str(math_path), math_path.stat().st_mtime

    return {}, None, 0.0


def _discover_eval_dirs(results_root: Path, eval_dir_name: str) -> list[Path]:
    if not results_root.exists():
        return []
    is_glob = any(ch in eval_dir_name for ch in ("*", "?", "["))
    found: list[Path] = []
    for root, dirs, _files in os.walk(results_root):
        root_path = Path(root)
        # Avoid recursing inside matched eval directories themselves.
        next_dirs: list[str] = []
        for d in sorted(dirs):
            matched = fnmatch.fnmatch(d, eval_dir_name) if is_glob else (d == eval_dir_name)
            candidate = root_path / d
            if matched and (
                (candidate / "summary.json").is_file()
                or (candidate / "math" / "results.json").is_file()
            ):
                found.append(candidate)
            else:
                next_dirs.append(d)
        dirs[:] = next_dirs
    return sorted(found)


def _compute_metric_avg(
    task_metrics: dict[str, dict[str, float]],
    tasks: list[str],
    metric: str,
) -> tuple[float | None, int]:
    vals: list[float] = []
    for task in tasks:
        m_map = task_metrics.get(task)
        if not m_map:
            continue
        val = m_map.get(metric)
        if isinstance(val, (int, float)):
            vals.append(float(val))
    if not vals:
        return None, 0
    return sum(vals) / len(vals), len(vals)


def _disambiguate_labels(runs: list[dict[str, Any]], *, all_steps: bool) -> None:
    counts: dict[str, int] = {}
    for run in runs:
        lbl = run["short_label"]
        counts[lbl] = counts.get(lbl, 0) + 1

    # First pass: append cfg tag or step when colliding.
    proposed: dict[int, str] = {}
    for idx, run in enumerate(runs):
        lbl = run["short_label"]
        if counts[lbl] > 1:
            parts = []
            cfg_tag = run.get("cfg_tag")
            if cfg_tag:
                parts.append(cfg_tag)
            if all_steps:
                parts.append(f"step={run['step']}")
            if parts:
                lbl = f"{lbl} ({', '.join(parts)})"
        proposed[idx] = lbl

    # Second pass: fall back to run_name (+ step if all_steps) if still colliding.
    prop_counts: dict[str, int] = {}
    for lbl in proposed.values():
        prop_counts[lbl] = prop_counts.get(lbl, 0) + 1

    for idx, run in enumerate(runs):
        lbl = proposed[idx]
        if prop_counts[lbl] > 1:
            suffix = f" (step={run['step']})" if all_steps else ""
            lbl = f"{run['run_name']}{suffix}"
        run["display_label"] = lbl


def _find_on_only_baseline(runs: list[dict[str, Any]], target: dict[str, Any]) -> dict[str, Any] | None:
    candidates = [r for r in runs if r["short_label"] == "On-only"]
    if not candidates:
        candidates = [r for r in runs if r["short_label"] == "On-only (b10)"]
    if not candidates:
        return None
    if len(candidates) == 1:
        return candidates[0]
    target_tag = target.get("cfg_tag")
    if target_tag:
        same_tag = [r for r in candidates if r.get("cfg_tag") == target_tag]
        if same_tag:
            same_tag.sort(key=lambda r: (r["step_num"], r["mtime"]), reverse=True)
            return same_tag[0]
    candidates.sort(key=lambda r: (r["step_num"], r["mtime"]), reverse=True)
    return candidates[0]


def _render_markdown(
    grouped: dict[str, list[dict[str, Any]]],
    tasks: list[str],
    metrics: list[str],
    results_root: Path,
    eval_dir_name: str,
) -> str:
    lines = [
        "# Aggregated Evaluation Results",
        "",
        f"- **Results root:** `{results_root}`",
        f"- **Eval dir pattern:** `{eval_dir_name}`",
        f"- **Tasks ({len(tasks)}):** {', '.join(f'`{t}`' for t in tasks)}",
        f"- **Metrics:** {', '.join(f'`{m}`' for m in metrics)}",
        "",
    ]

    if not grouped:
        lines.append("_No matching evaluation runs found._")
        return "\n".join(lines) + "\n"

    for model_name in sorted(grouped.keys(), key=_model_sort_key):
        runs = grouped[model_name]
        lines.append(f"## {model_name}")
        lines.append("")

        # 1) Overview table
        lines.append("### Overview")
        lines.append("")
        if metrics == ["pass@1", "pass@5"]:
            lines.append(
                "| Method | Step | Tasks | pass@1 Avg | Δp@1 vs On | pass@5 Avg | Δp@5 vs On | maj@5 Avg | Routing (On/Off/Priv) |"
            )
            lines.append(
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
            )
            best_p1 = max(
                (r["metric_avgs"].get("pass@1") for r in runs if r["metric_avgs"].get("pass@1") is not None),
                default=None,
            )
            best_p5 = max(
                (r["metric_avgs"].get("pass@5") for r in runs if r["metric_avgs"].get("pass@5") is not None),
                default=None,
            )
            best_maj5 = max(
                (r["metric_avgs"].get("maj@5") for r in runs if r["metric_avgs"].get("maj@5") is not None),
                default=None,
            )
            for run in runs:
                base = _find_on_only_baseline(runs, run)
                p1 = run["metric_avgs"].get("pass@1")
                p5 = run["metric_avgs"].get("pass@5")
                maj5 = run["metric_avgs"].get("maj@5")
                b_p1 = base["metric_avgs"].get("pass@1") if base is not None else None
                b_p5 = base["metric_avgs"].get("pass@5") if base is not None else None
                p1_str = _fmt_pct(p1, bold=(p1 is not None and best_p1 is not None and abs(p1 - best_p1) < 1e-9))
                p5_str = _fmt_pct(p5, bold=(p5 is not None and best_p5 is not None and abs(p5 - best_p5) < 1e-9))
                maj5_str = _fmt_pct(
                    maj5, bold=(maj5 is not None and best_maj5 is not None and abs(maj5 - best_maj5) < 1e-9)
                )
                tau = run.get("tau_trust")
                routing_cell = run["routing_str"]
                if tau is not None:
                    routing_cell = f"{routing_cell} (τ={tau:.3f})"
                tasks_cell = f"{run['completed_tasks']}/{len(tasks)}"
                lines.append(
                    f"| {run['display_label']} | {run['step']} | {tasks_cell} | {p1_str} | "
                    f"{_fmt_delta(p1, b_p1)} | {p5_str} | {_fmt_delta(p5, b_p5)} | "
                    f"{maj5_str} | {routing_cell} |"
                )
        else:
            ov_headers = ["Method", "Step", "Tasks"]
            ov_align = ["---", "---:", "---:"]
            for m in metrics:
                ov_headers.extend([f"{m} Avg", f"Δ{m} vs On"])
                ov_align.extend(["---:", "---:"])
            ov_headers.append("Routing (On/Off/Priv)")
            ov_align.append("---:")
            lines.append("| " + " | ".join(ov_headers) + " |")
            lines.append("| " + " | ".join(ov_align) + " |")
            best_by_m = {
                m: max(
                    (r["metric_avgs"].get(m) for r in runs if r["metric_avgs"].get(m) is not None),
                    default=None,
                )
                for m in metrics
            }
            for run in runs:
                base = _find_on_only_baseline(runs, run)
                tasks_cell = f"{run['completed_tasks']}/{len(tasks)}"
                row_cells = [run["display_label"], str(run["step"]), tasks_cell]
                for m in metrics:
                    mv = run["metric_avgs"].get(m)
                    bv = base["metric_avgs"].get(m) if base is not None else None
                    bm = best_by_m[m]
                    row_cells.append(
                        _fmt_pct(mv, bold=(mv is not None and bm is not None and abs(mv - bm) < 1e-9))
                    )
                    row_cells.append(_fmt_delta(mv, bv))
                tau = run.get("tau_trust")
                routing_cell = run["routing_str"]
                if tau is not None:
                    routing_cell = f"{routing_cell} (τ={tau:.3f})"
                row_cells.append(routing_cell)
                lines.append("| " + " | ".join(row_cells) + " |")
        lines.append("")

        # 2) Per-task table for each requested metric
        for metric in metrics:
            lines.append(f"### Per-Task: `{metric}`")
            lines.append("")
            header_cols = ["Method", *tasks, "Macro Avg", "Δ vs On"]
            align_cols = ["---", *(["---:"] * (len(tasks) + 2))]
            lines.append("| " + " | ".join(header_cols) + " |")
            lines.append("| " + " | ".join(align_cols) + " |")

            col_best: dict[str, float | None] = {}
            for task in tasks:
                vals = [
                    r["task_metrics"].get(task, {}).get(metric)
                    for r in runs
                    if isinstance(r["task_metrics"].get(task, {}).get(metric), (int, float))
                ]
                col_best[task] = max(vals) if vals else None
            avg_vals = [
                r["metric_avgs"].get(metric)
                for r in runs
                if r["metric_avgs"].get(metric) is not None
            ]
            best_avg = max(avg_vals) if avg_vals else None

            for run in runs:
                base = _find_on_only_baseline(runs, run)
                row_cells = [run["display_label"]]
                for task in tasks:
                    val = run["task_metrics"].get(task, {}).get(metric)
                    best_v = col_best[task]
                    is_best = val is not None and best_v is not None and abs(val - best_v) < 1e-9
                    row_cells.append(_fmt_pct(val, bold=is_best))
                avg_v = run["metric_avgs"].get(metric)
                is_best_avg = avg_v is not None and best_avg is not None and abs(avg_v - best_avg) < 1e-9
                row_cells.append(_fmt_pct(avg_v, bold=is_best_avg))
                b_avg = base["metric_avgs"].get(metric) if base is not None else None
                row_cells.append(_fmt_delta(avg_v, b_avg))
                lines.append("| " + " | ".join(row_cells) + " |")
            lines.append("")

    return "\n".join(lines)


def _write_csv(
    csv_path: Path,
    grouped: dict[str, list[dict[str, Any]]],
    tasks: list[str],
    metrics: list[str],
) -> None:
    fieldnames = [
        "model",
        "method",
        "run_name",
        "step",
        "eval_dir_name",
        "completed_tasks",
        "total_tasks",
        "tau_trust",
        "routing_on_pct",
        "routing_off_pct",
        "routing_priv_pct",
    ]
    all_metrics_for_csv = list(dict.fromkeys([*metrics, "pass@1", "pass@5", "maj@5"]))
    for metric in all_metrics_for_csv:
        fieldnames.append(f"{metric}_macro_avg")
        fieldnames.append(f"{metric}_delta_vs_on")
    for metric in metrics:
        for task in tasks:
            fieldnames.append(f"{task}:{metric}")
    fieldnames.append("source")

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for model_name in sorted(grouped.keys(), key=_model_sort_key):
            runs = grouped[model_name]
            for run in runs:
                base = _find_on_only_baseline(runs, run)
                rp = run.get("routing_pct") or {}
                row: dict[str, Any] = {
                    "model": model_name,
                    "method": run["display_label"],
                    "run_name": run["run_name"],
                    "step": run["step"],
                    "eval_dir_name": run["eval_dir_name"],
                    "completed_tasks": run["completed_tasks"],
                    "total_tasks": len(tasks),
                    "tau_trust": (
                        f"{run['tau_trust']:.6f}" if run.get("tau_trust") is not None else ""
                    ),
                    "routing_on_pct": rp.get("on_policy", ""),
                    "routing_off_pct": rp.get("off_policy", ""),
                    "routing_priv_pct": rp.get("self_distill", ""),
                    "source": run["source"],
                }
                for metric in all_metrics_for_csv:
                    avg_v = run["metric_avgs"].get(metric)
                    b_avg = base["metric_avgs"].get(metric) if base is not None else None
                    row[f"{metric}_macro_avg"] = f"{avg_v * 100:.4f}" if avg_v is not None else ""
                    row[f"{metric}_delta_vs_on"] = (
                        f"{(avg_v - b_avg) * 100:+.4f}"
                        if avg_v is not None and b_avg is not None
                        else ""
                    )
                for metric in metrics:
                    for task in tasks:
                        val = run["task_metrics"].get(task, {}).get(metric)
                        row[f"{task}:{metric}"] = f"{val * 100:.4f}" if val is not None else ""
                writer.writerow(row)


def aggregate(args: argparse.Namespace) -> tuple[dict[str, Any], str]:
    results_root = Path(args.results_root)
    eval_dir_name = args.eval_dir_name
    requested_metrics = _parse_csv(args.metrics)
    eval_dirs = _discover_eval_dirs(results_root, eval_dir_name)

    raw_runs: list[dict[str, Any]] = []
    discovered_tasks: set[str] = set()

    for eval_dir in eval_dirs:
        rel_parts = eval_dir.relative_to(results_root).parts
        model, run_name, hparams, step, dir_name = _parse_eval_rel_path(rel_parts)
        match_key = f"{model}/{run_name}/{dir_name}"

        if args.filter and not _matches_pattern(match_key, args.filter):
            continue
        if args.exclude and _matches_pattern(match_key, args.exclude):
            continue

        task_metrics, source, mtime = _load_eval_metrics(eval_dir)
        if not task_metrics:
            continue
        discovered_tasks.update(task_metrics.keys())
        short_label, method_order = _infer_method(run_name)
        meta = _load_training_metadata(eval_dir)

        raw_runs.append(
            {
                "model": model,
                "run_name": run_name,
                "hparams": hparams,
                "step": step,
                "step_num": _parse_step_num(step),
                "eval_dir_name": dir_name,
                "eval_dir": str(eval_dir),
                "source": source,
                "mtime": mtime,
                "short_label": short_label,
                "display_label": short_label,
                "method_order": method_order,
                "cfg_tag": _extract_cfg_tag(run_name),
                "task_metrics": task_metrics,
                "routing_pct": meta["routing_pct"],
                "routing_source": meta["routing_source"],
                "tau_trust": meta["tau_trust"],
                "routing_str": meta["routing_str"],
            }
        )

    # Deduplicate to latest step per (model, run_name, eval_dir_name) unless --all-steps.
    if args.all_steps:
        selected_runs = raw_runs
    else:
        latest_map: dict[tuple[str, str, str], dict[str, Any]] = {}
        for run in raw_runs:
            key = (run["model"], run["run_name"], run["eval_dir_name"])
            prev = latest_map.get(key)
            if prev is None or (run["step_num"], run["mtime"]) > (prev["step_num"], prev["mtime"]):
                latest_map[key] = run
        selected_runs = list(latest_map.values())

    if args.metrics.strip().lower() == "auto":
        discovered_metrics: set[str] = set()
        for run in selected_runs:
            for m_map in run["task_metrics"].values():
                discovered_metrics.update(m_map.keys())
        if "pass@1" in discovered_metrics and "pass@5" in discovered_metrics:
            requested_metrics = ["pass@1", "pass@5"]
        elif "pass@1" in discovered_metrics and "pass@8" in discovered_metrics:
            requested_metrics = ["pass@1", "pass@8", "maj@8"]
        elif "pass@1" in discovered_metrics:
            requested_metrics = ["pass@1"]
        else:
            requested_metrics = ["score"]

    if args.tasks.strip().lower() == "auto":
        tasks = sorted(discovered_tasks)
    else:
        tasks = _parse_csv(args.tasks)

    overview_metrics = list(dict.fromkeys([*requested_metrics, "pass@1", "pass@5", "maj@5"]))
    for run in selected_runs:
        metric_avgs: dict[str, float | None] = {}
        completed_counts: dict[str, int] = {}
        for m in overview_metrics:
            avg_v, cnt = _compute_metric_avg(run["task_metrics"], tasks, m)
            metric_avgs[m] = avg_v
            completed_counts[m] = cnt
        run["metric_avgs"] = metric_avgs
        run["completed_tasks"] = max(
            (sum(1 for t in tasks if t in run["task_metrics"]),), default=0
        )
        run["completed_by_metric"] = completed_counts

    grouped: dict[str, list[dict[str, Any]]] = {}
    for run in selected_runs:
        grouped.setdefault(run["model"], []).append(run)

    for model_name, runs in grouped.items():
        runs.sort(key=lambda r: (r["method_order"], r["run_name"], r["step_num"]))
        _disambiguate_labels(runs, all_steps=args.all_steps)

    markdown = _render_markdown(grouped, tasks, requested_metrics, results_root, eval_dir_name)

    json_payload: dict[str, Any] = {
        "results_root": str(results_root),
        "eval_dir_name": eval_dir_name,
        "tasks": tasks,
        "metrics": requested_metrics,
        "filter": args.filter,
        "exclude": args.exclude,
        "all_steps": bool(args.all_steps),
        "models": {},
    }
    for model_name in sorted(grouped.keys(), key=_model_sort_key):
        runs = grouped[model_name]
        model_entries = []
        for run in runs:
            base = _find_on_only_baseline(runs, run)
            deltas = {}
            for m in overview_metrics:
                v = run["metric_avgs"].get(m)
                bv = base["metric_avgs"].get(m) if base is not None else None
                deltas[m] = (v - bv) if (v is not None and bv is not None) else None
            entry = {k: v for k, v in run.items() if k != "mtime"}
            entry["delta_vs_on"] = deltas
            model_entries.append(entry)
        json_payload["models"][model_name] = model_entries

    if not args.no_save:
        safe_tag = _safe_name(eval_dir_name)
        md_path = Path(args.output_md) if args.output_md else results_root / f"aggregated_{safe_tag}.md"
        csv_path = Path(args.output_csv) if args.output_csv else results_root / f"aggregated_{safe_tag}.csv"
        json_path = Path(args.output_json) if args.output_json else results_root / f"aggregated_{safe_tag}.json"

        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(markdown, encoding="utf-8")
        _write_csv(csv_path, grouped, tasks, requested_metrics)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(json_payload, indent=2) + "\n", encoding="utf-8")

        print(f"Saved Markdown: {md_path}")
        print(f"Saved CSV:      {csv_path}")
        print(f"Saved JSON:     {json_path}")
        print()

    return json_payload, markdown


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Aggregate math evaluation results across models and methods."
    )
    parser.add_argument("--results-root", default=DEFAULT_RESULTS_ROOT)
    parser.add_argument(
        "--eval-dir-name",
        default=DEFAULT_EVAL_DIR_NAME,
        help="Evaluation subdirectory name or glob pattern (e.g. evaluation_7task_k5 or evaluation*).",
    )
    parser.add_argument(
        "--tasks",
        default=",".join(DEFAULT_TASKS),
        help="Comma-separated ordered task list, or 'auto' to discover all tasks.",
    )
    parser.add_argument(
        "--metrics",
        default=",".join(DEFAULT_METRICS),
        help="Comma-separated metrics for per-task tables (e.g. pass@1,pass@5,maj@5), or 'auto'.",
    )
    parser.add_argument(
        "--filter",
        default=None,
        help="Regex or substring filter matched against <model>/<run_name>/<eval_dir>.",
    )
    parser.add_argument(
        "--exclude",
        default=None,
        help="Regex or substring exclusion matched against <model>/<run_name>/<eval_dir>.",
    )
    parser.add_argument(
        "--all-steps",
        action="store_true",
        help="Include all checkpoints instead of keeping only the latest step per run.",
    )
    parser.add_argument("--output-md", default=None)
    parser.add_argument("--output-csv", default=None)
    parser.add_argument("--output-json", default=None)
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Print Markdown summary to stdout without writing files.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    _payload, markdown = aggregate(args)
    print(markdown, end="")


if __name__ == "__main__":
    main()
