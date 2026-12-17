#!/usr/bin/env python3
"""Compare Shrinkage LoRA-ADFP (lora-ads-*) against existing 1-epoch ADFP (ads)."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from stages.stage5_plotting import (
    _parse_metrics_name,
    _teacher_metric,
    compute_pvalue,
    parse_exp_meta,
    read_gamma,
)

RESERVED_DIR_NAMES = frozenset({"final", "trace_collect"})


@dataclass(slots=True)
class EvalPoint:
    """Single watermark + teacher quality evaluation point."""

    exp_name: str
    run_dir: str
    student_tag: str
    method_label: str
    method_group: str
    family: str
    lam: float | None
    lr: str
    epochs: str
    variant: str
    teacher_metric: float
    teacher_label: str
    mean: float
    num_measurements: int
    p_value: float
    log10_p: float
    student_test_acc: float | None = None


def _read_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _extract_lambda(method_label: str) -> float | None:
    if "-lambda" in method_label:
        raw = method_label.rsplit("-lambda", 1)[-1]
    elif method_label.startswith("ads-"):
        raw = method_label.split("-", 1)[-1].replace("lambda", "")
    else:
        return None
    raw = raw.replace("_", ".")
    try:
        return float(raw)
    except ValueError:
        return None


def _method_family(method_label: str) -> Tuple[str, str]:
    """Return (family, method_group) for a method_label."""
    if method_label.startswith(("lora-ads", "lora_ads")):
        group = method_label.rsplit("-lambda", 1)[0] if "-lambda" in method_label else "lora-ads"
        return "lora_ads", group
    if method_label.startswith("ads"):
        return "ads", "ads"
    if method_label.startswith("radioactive"):
        return "radioactive", "radioactive"
    if method_label.startswith("control"):
        return "control", "control"
    return "other", method_label


def _iter_exp_dirs(exp_root: Path, exp_dir: Path | None) -> List[Path]:
    if exp_dir is not None:
        return [exp_dir] if exp_dir.is_dir() else []
    if not exp_root.is_dir():
        return []
    return [
        p
        for p in sorted(exp_root.iterdir())
        if p.is_dir() and p.name not in RESERVED_DIR_NAMES
    ]


def collect_points_for_comparison(
    exp_dir: Path,
    variant: str,
    *,
    student_tag: str | None = None,
    lr: str | None = None,
    epochs: str = "1",
) -> List[EvalPoint]:
    """Load watermark + teacher eval (+ optional Stage 6) points for one exp_dir/variant."""
    metrics_root = exp_dir / "metrics"
    if not metrics_root.is_dir():
        return []

    gamma = read_gamma(exp_dir)
    method_root = "training_traces" if variant.endswith("_supervised") else "alternative_traces"
    points: List[EvalPoint] = []

    for run_dir in sorted(p for p in metrics_root.iterdir() if p.is_dir()):
        try:
            s_tag, method_label, lr_str, epoch_part = _parse_metrics_name(run_dir.name)
        except ValueError:
            continue
        if student_tag and s_tag != student_tag:
            continue
        if lr and lr_str != lr:
            continue
        if epochs and epoch_part != str(epochs):
            continue

        wm_file = run_dir / f"watermark_{variant}.json"
        teacher_eval_file = exp_dir / method_root / method_label / "teacher_eval.json"
        if not wm_file.is_file() or not teacher_eval_file.is_file():
            continue

        try:
            wm = _read_json(wm_file)
            teacher = _read_json(teacher_eval_file)
            t_metric, t_label = _teacher_metric(teacher)
        except (OSError, json.JSONDecodeError, KeyError, ValueError):
            continue

        mean = float(wm.get("mean", 0.5))
        n = int(wm.get("num_measurements", 0))
        pval = compute_pvalue(mean, n, gamma)
        log10_p = math.log10(max(pval, 1e-300))

        student_test_acc = None
        st_file = run_dir / "student_gsm8k_test.json"
        if st_file.is_file():
            try:
                st_data = _read_json(st_file)
                val = st_data.get("answer_forced_accuracy")
                if val is None:
                    val = st_data.get("raw_accuracy")
                if val is not None:
                    student_test_acc = float(val)
            except (OSError, json.JSONDecodeError, TypeError, ValueError):
                pass

        family, group = _method_family(method_label)
        points.append(
            EvalPoint(
                exp_name=exp_dir.name,
                run_dir=run_dir.name,
                student_tag=s_tag,
                method_label=method_label,
                method_group=group,
                family=family,
                lam=_extract_lambda(method_label),
                lr=lr_str,
                epochs=epoch_part,
                variant=variant,
                teacher_metric=t_metric,
                teacher_label=t_label,
                mean=mean,
                num_measurements=n,
                p_value=pval,
                log10_p=log10_p,
                student_test_acc=student_test_acc,
            )
        )
    return points


def _interpolate_ads_at_x(
    ads_pts: Sequence[EvalPoint], target_x: float
) -> Tuple[float, float, bool]:
    """Linearly interpolate ADS (mean, log10_p) at target teacher_metric.

    Returns:
        Tuple of (interp_mean, interp_log10_p, in_range).
    """
    sorted_pts = sorted(ads_pts, key=lambda p: p.teacher_metric)
    if len(sorted_pts) == 1:
        p0 = sorted_pts[0]
        return p0.mean, p0.log10_p, abs(target_x - p0.teacher_metric) < 1e-9

    if target_x < sorted_pts[0].teacher_metric:
        p0 = sorted_pts[0]
        return p0.mean, p0.log10_p, False
    if target_x > sorted_pts[-1].teacher_metric:
        p1 = sorted_pts[-1]
        return p1.mean, p1.log10_p, False

    for lo, hi in zip(sorted_pts[:-1], sorted_pts[1:]):
        if lo.teacher_metric <= target_x <= hi.teacher_metric:
            span = hi.teacher_metric - lo.teacher_metric
            if span <= 1e-12:
                return 0.5 * (lo.mean + hi.mean), 0.5 * (lo.log10_p + hi.log10_p), True
            t = (target_x - lo.teacher_metric) / span
            mean_i = (1.0 - t) * lo.mean + t * hi.mean
            logp_i = (1.0 - t) * lo.log10_p + t * hi.log10_p
            return mean_i, logp_i, True

    p_last = sorted_pts[-1]
    return p_last.mean, p_last.log10_p, True


def _plot_overlay(
    exp_dir: Path,
    student_tag: str,
    variant: str,
    epochs: str,
    pts: Sequence[EvalPoint],
) -> Path | None:
    """Save an overlay Pareto comparison plot for one (exp_dir, student, variant)."""
    if not pts:
        return None

    proxy_tag, dataset = parse_exp_meta(exp_dir)
    proxy_equal = proxy_tag is not None and proxy_tag == student_tag
    proxy_text = "Proxy = Student" if proxy_equal else "Proxy ≠ Student"
    mode_text = "Open-Weight" if variant.startswith("open") else "Closed-Weight"
    ds_text = dataset.upper() if dataset else exp_dir.name
    x_label = pts[0].teacher_label

    fig, ax = plt.subplots(figsize=(10, 6))
    styles = {
        "radioactive": {"color": "#4DBBD5", "marker": "o", "label": "Red-and-Green-List"},
        "ads": {"color": "#E64B35", "marker": "s", "label": "ADFP (1ep)"},
        "lora_ads": {"color": "#7E57C2", "marker": "^", "label": "LoRA-ADFP (1ep)"},
        "control": {"color": "#1E8449", "marker": "D", "label": "Unfingerprinted"},
    }

    for family in ("radioactive", "ads", "lora_ads", "control"):
        sub = [p for p in pts if p.family == family]
        if not sub:
            continue
        sub.sort(key=lambda p: p.teacher_metric)
        xs = [p.teacher_metric for p in sub]
        ys = [p.p_value for p in sub]
        st = styles[family]
        if family in ("ads", "lora_ads") and len(xs) >= 2:
            ax.plot(xs, ys, color=st["color"], linewidth=2.0, alpha=0.6)
        ax.scatter(
            xs,
            ys,
            c=st["color"],
            marker=st["marker"],
            s=140,
            alpha=0.88,
            label=st["label"],
            zorder=3,
        )
        if family in ("ads", "lora_ads"):
            for p in sub:
                if p.lam is not None:
                    ax.annotate(
                        f"λ={p.lam:g}",
                        (p.teacher_metric, p.p_value),
                        textcoords="offset points",
                        xytext=(4, 4),
                        fontsize=9,
                        color=st["color"],
                    )

    ax.set_xlabel(x_label, fontsize=15, fontweight="bold")
    ax.set_ylabel("Fingerprint p-value", fontsize=15, fontweight="bold")
    ax.set_title(f"{ds_text} | {student_tag} ({proxy_text}, {mode_text}, e{epochs})", fontsize=16, fontweight="bold")
    ax.set_yscale("log")
    ax.axhline(0.05, color="black", linestyle="--", linewidth=1.6, label="p = 0.05")
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()

    out_path = exp_dir / "figures" / f"compare_lora_ads_vs_ads_{variant}_{student_tag}_e{epochs}.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def compare_experiments(
    *,
    exp_root: Path,
    exp_dir: Path | None = None,
    student_tag: str | None = None,
    lr: str | None = None,
    epochs: str = "1",
    variants: Sequence[str] = ("open_unsupervised", "closed_unsupervised"),
    save_plots: bool = True,
    out_dir: Path | None = None,
) -> Tuple[List[Dict[str, Any]], List[Path]]:
    """Run matched-lambda and matched-quality Pareto comparison across experiments."""
    exp_dirs = _iter_exp_dirs(exp_root, exp_dir)
    all_rows: List[Dict[str, Any]] = []
    plot_paths: List[Path] = []

    for exp in exp_dirs:
        metrics_root = exp / "metrics"
        if not metrics_root.is_dir():
            continue
        students = sorted(
            {
                parsed[0]
                for d in metrics_root.iterdir()
                if d.is_dir() and (parsed := _parse_metrics_name(d.name)) is not None
                if (not student_tag or parsed[0] == student_tag)
                and (not lr or parsed[2] == lr)
                and (not epochs or parsed[3] == str(epochs))
            }
        )
        for s_tag in students:
            for variant in variants:
                pts = collect_points_for_comparison(
                    exp, variant, student_tag=s_tag, lr=lr, epochs=epochs
                )
                ads_pts = [p for p in pts if p.family == "ads"]
                lora_pts = [p for p in pts if p.family == "lora_ads"]
                if not lora_pts:
                    continue

                if save_plots:
                    p_img = _plot_overlay(exp, s_tag, variant, epochs, pts)
                    if p_img is not None:
                        plot_paths.append(p_img)

                ads_by_lam = {p.lam: p for p in ads_pts if p.lam is not None}
                lora_pts_sorted = sorted(
                    lora_pts, key=lambda p: (p.method_group, p.lam if p.lam is not None else -1.0)
                )

                print(f"\n=== {exp.name} | {s_tag} | {variant} | e{epochs} ===")
                hdr = (
                    f"{'Group':<24} {'lam':>6} {'T_metric':>9} {'LoRA_mean':>10} {'LoRA_logP':>10} "
                    f"{'ADS_sameL':>10} {'dLogP_sameL':>12} {'dMean_Pareto':>13} {'dLogP_Pareto':>13}"
                )
                print(hdr)
                print("-" * len(hdr))

                in_range_wins = 0
                in_range_total = 0

                for lp in lora_pts_sorted:
                    same_lam = ads_by_lam.get(lp.lam) if lp.lam is not None else None
                    same_lam_logp = same_lam.log10_p if same_lam else None
                    d_logp_same = (lp.log10_p - same_lam.log10_p) if same_lam else None

                    if ads_pts:
                        interp_mean, interp_logp, in_range = _interpolate_ads_at_x(
                            ads_pts, lp.teacher_metric
                        )
                        d_mean_pareto = lp.mean - interp_mean
                        d_logp_pareto = lp.log10_p - interp_logp
                        if in_range:
                            in_range_total += 1
                            if d_logp_pareto < 0:
                                in_range_wins += 1
                    else:
                        interp_mean, interp_logp, in_range = None, None, False
                        d_mean_pareto, d_logp_pareto = None, None

                    def _fmt(v: float | None, w: int = 10) -> str:
                        return f"{v:{w}.4f}" if v is not None else f"{'n/a':>{w}}"

                    lam_s = f"{lp.lam:g}" if lp.lam is not None else "n/a"
                    range_tag = "" if (in_range or not ads_pts) else "*"
                    print(
                        f"{lp.method_group:<24} {lam_s:>6} {lp.teacher_metric:>9.4f} "
                        f"{lp.mean:>10.4f} {lp.log10_p:>10.2f} "
                        f"{_fmt(same_lam_logp, 10)} {_fmt(d_logp_same, 12)} "
                        f"{_fmt(d_mean_pareto, 13)} {(_fmt(d_logp_pareto, 12) + range_tag):>13}"
                    )

                    all_rows.append(
                        {
                            "experiment": exp.name,
                            "student_tag": s_tag,
                            "variant": variant,
                            "epochs": epochs,
                            "method_group": lp.method_group,
                            "method_label": lp.method_label,
                            "lambda": lp.lam,
                            "teacher_metric": lp.teacher_metric,
                            "lora_mean": lp.mean,
                            "lora_p_value": lp.p_value,
                            "lora_log10_p": lp.log10_p,
                            "lora_student_test_acc": lp.student_test_acc,
                            "ads_same_lam_teacher_metric": same_lam.teacher_metric if same_lam else None,
                            "ads_same_lam_mean": same_lam.mean if same_lam else None,
                            "ads_same_lam_log10_p": same_lam_logp,
                            "ads_same_lam_student_test_acc": same_lam.student_test_acc if same_lam else None,
                            "delta_log10_p_same_lam": d_logp_same,
                            "ads_pareto_interp_mean": interp_mean,
                            "ads_pareto_interp_log10_p": interp_logp,
                            "delta_mean_pareto": d_mean_pareto,
                            "delta_log10_p_pareto": d_logp_pareto,
                            "pareto_in_range": in_range,
                        }
                    )

                if in_range_total > 0:
                    print(
                        f"Pareto wins (in-range, negative dLogP = stronger watermark): "
                        f"{in_range_wins}/{in_range_total} (* = outside ADS teacher metric range)"
                    )

    dest = out_dir if out_dir is not None else (exp_root / "final")
    if all_rows:
        dest.mkdir(parents=True, exist_ok=True)
        csv_path = dest / "lora_ads_vs_ads_comparison.csv"
        with csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(all_rows[0].keys()))
            writer.writeheader()
            writer.writerows(all_rows)

        json_path = dest / "lora_ads_vs_ads_comparison.json"
        with json_path.open("w", encoding="utf-8") as handle:
            json.dump({"rows": all_rows, "plots": [str(p) for p in plot_paths]}, handle, indent=2)
        print(f"\n[compare] Wrote {len(all_rows)} rows -> {csv_path}")
        if plot_paths:
            print(f"[compare] Saved {len(plot_paths)} comparison plot(s) under experiment figures/ dirs.")
    else:
        print("[compare] No matching lora-ads results found to compare yet.")

    return all_rows, plot_paths


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare LoRA-ADFP (lora-ads-*) vs existing 1-epoch ADFP (ads)."
    )
    parser.add_argument(
        "--exp-root",
        type=Path,
        default=Path(os.environ.get("EXP_ROOT", "experiments")),
    )
    parser.add_argument("--exp-dir", type=Path, default=None)
    parser.add_argument("--student-tag", type=str, default=None)
    parser.add_argument("--lr", type=str, default=None)
    parser.add_argument("--epochs", type=str, default="1")
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["open_unsupervised", "closed_unsupervised"],
    )
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    compare_experiments(
        exp_root=args.exp_root,
        exp_dir=args.exp_dir,
        student_tag=args.student_tag,
        lr=args.lr,
        epochs=args.epochs,
        variants=args.variants,
        save_plots=not args.no_plots,
        out_dir=args.out_dir,
    )


if __name__ == "__main__":
    main()
