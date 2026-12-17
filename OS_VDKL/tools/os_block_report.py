"""Compare OS-VDKL candidates (Base, Experts, Merged Avg/TIES, Phase-2 Final) against WASD paper tables.

Usage:
  python tools/os_block_report.py --protocol B --out <run>/report \
      --run "Base Student=<summary.txt>" \
      --run "Phase-1 Expert 0=<summary.txt>" \
      ... \
      --run "Phase-1 Merged (Avg)=<summary.txt>" \
      --run "Phase-1 Merged (TIES)=<summary.txt>" \
      --run "Phase-2 Final=<summary.txt>" \
      [--bridge-diagnostics <cache/bridge_diagnostics.json>] \
      [--analysis-out <run/analysis_metrics.json>]

Reference rows are copied from WASD (arXiv:2610.07706): Table 3 (main setting,
GPT-2 XL 1.5B -> GPT-2 Base 0.1B) for protocol B, Table 2 for protocol A.
"""

import argparse
import json
import os
import re

COLUMNS = ["Dolly", "SelfInst", "Vicuna", "S-NI", "UnNI"]
SUMMARY_KEYS = ["dolly-512", "self_inst-512", "vicuna-512", "sinst_11_-512", "uinst_11_-512"]

TEACHER = [26.93, 14.77, 16.43, 27.19, 31.43]

WASD_TABLE3 = {  # protocol B
    "GKD": [23.86, 11.21, 14.63, 19.43, 22.28],
    "TAID": [25.44, 12.55, 16.65, 24.45, 26.70],
    "DistiLLM (SKL)": [25.39, 12.42, 16.21, 25.13, 26.94],
    "DistiLLM (SRKL)": [25.10, 12.01, 17.40, 25.39, 26.40],
    "ABKD": [26.15, 12.56, 17.24, 27.07, 29.03],
    "CSD": [25.91, 12.97, 16.80, 26.90, 28.51],
    "AMiD": [26.39, 14.18, 16.81, 29.11, 30.78],
    "WASD": [27.07, 14.34, 17.25, 29.60, 31.86],
}

WASD_TABLE2 = {  # protocol A
    "KL": [23.33, 10.43, 15.34, 17.42, 19.34],
    "RKL": [24.62, 11.31, 15.97, 21.42, 23.82],
    "Sym-KL": [23.32, 10.81, 15.41, 20.12, 21.23],
    "Jeffrey": [22.84, 10.84, 15.30, 20.57, 22.66],
    "TV": [24.08, 10.83, 14.68, 25.57, 27.51],
    "GJS": [24.64, 11.64, 14.96, 24.31, 26.09],
    "SKL": [24.51, 12.00, 15.00, 20.26, 22.83],
    "SRKL": [24.68, 12.60, 15.15, 22.39, 24.26],
    "alpha-beta": [24.05, 10.88, 15.87, 19.31, 21.50],
    "CSD": [25.06, 12.75, 16.42, 25.86, 27.19],
    "WASD": [25.60, 12.88, 15.98, 28.63, 29.27],
}

LINE = re.compile(r"^\s*(\S+)\s*\|\s*([0-9.]+)\s*\(([0-9.]+)\)")


def read_summary(path):
    means, stds = {}, {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            match = LINE.match(line)
            if match:
                means[match.group(1)] = float(match.group(2))
                stds[match.group(1)] = float(match.group(3))
    missing = [k for k in SUMMARY_KEYS if k not in means]
    if missing:
        raise SystemExit(f"{path} lacks {missing}")
    return [means[k] for k in SUMMARY_KEYS], [stds[k] for k in SUMMARY_KEYS]


def avg(values):
    return sum(values) / len(values)


def _classify_run(label):
    low = label.lower()
    if "base" in low:
        return "base"
    if "expert" in low:
        return "expert"
    if "merged" in low and "avg" in low:
        return "merged_avg"
    if "merged" in low and "ties" in low:
        return "merged_ties"
    if "phase-2" in low or "phase 2" in low or "final" in low or "os-vdkl" in low:
        return "final"
    return "other"


def compute_gain_breakdown(ours):
    by_role = {"base": None, "experts": [], "merged_avg": None, "merged_ties": None, "final": None}
    for run in ours:
        role = _classify_run(run["label"])
        if role == "expert":
            by_role["experts"].append(run)
        elif role in by_role and by_role[role] is None:
            by_role[role] = run

    gains = {}
    base = by_role["base"]
    experts = by_role["experts"]
    m_avg = by_role["merged_avg"]
    m_ties = by_role["merged_ties"]
    final = by_role["final"]

    if experts:
        exp_avgs = [e["avg"] for e in experts]
        mean_exp = sum(exp_avgs) / len(exp_avgs)
        best_exp = max(experts, key=lambda e: e["avg"])
        gains["experts_mean_avg_rougeL"] = round(mean_exp, 4)
        gains["experts_best_label"] = best_exp["label"]
        gains["experts_best_avg_rougeL"] = round(best_exp["avg"], 4)
        gains["experts_spread_avg_rougeL"] = round(max(exp_avgs) - min(exp_avgs), 4)
        if base is not None:
            gains["delta_phase1_mean_vs_base"] = round(mean_exp - base["avg"], 4)
            gains["delta_phase1_best_vs_base"] = round(best_exp["avg"] - base["avg"], 4)
        if m_ties is not None:
            gains["delta_ties_vs_mean_expert"] = round(m_ties["avg"] - mean_exp, 4)
            gains["delta_ties_vs_best_expert"] = round(m_ties["avg"] - best_exp["avg"], 4)
    if m_ties is not None and m_avg is not None:
        gains["delta_ties_vs_avg_merge"] = round(m_ties["avg"] - m_avg["avg"], 4)
    if final is not None and m_ties is not None:
        gains["delta_phase2_refine_vs_ties"] = round(final["avg"] - m_ties["avg"], 4)
    if final is not None and base is not None:
        gains["delta_total_final_vs_base"] = round(final["avg"] - base["avg"], 4)
    return gains


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", choices=["A", "B"], default="B")
    parser.add_argument("--run", action="append", required=True, help="label=path/to/summary.txt")
    parser.add_argument("--out", required=True, help="output path without extension (.md and .json are written)")
    parser.add_argument("--bridge-diagnostics", default=None, help="optional path to cache/bridge_diagnostics.json")
    parser.add_argument("--analysis-out", default=None, help="optional path to write structured analysis_metrics.json")
    args = parser.parse_args()

    table = WASD_TABLE3 if args.protocol == "B" else WASD_TABLE2
    ref_name = "Table 3" if args.protocol == "B" else "Table 2"
    wasd = table["WASD"]

    ours = []
    for item in args.run:
        label, path = item.split("=", 1)
        means, stds = read_summary(path)
        ours.append({
            "label": label,
            "role": _classify_run(label),
            "summary": os.path.abspath(path),
            "mean": means,
            "std": stds,
            "avg": round(avg(means), 4),
        })

    bridge = None
    if args.bridge_diagnostics and os.path.isfile(args.bridge_diagnostics):
        with open(args.bridge_diagnostics, encoding="utf-8") as bf:
            bridge = json.load(bf)

    gains = compute_gain_breakdown(ours)

    lines = [
        f"# ROUGE-L vs WASD {ref_name} (GPT-2 XL 1.5B -> GPT-2 Base 0.1B, protocol {args.protocol})",
        "",
        "Mean ± std over evaluation seeds 10, 20, 30, 40, 50. Paper rows are copied from WASD (arXiv:2610.07706).",
        "",
        "| Method | " + " | ".join(COLUMNS) + " | Avg |",
        "|---|" + "---:|" * (len(COLUMNS) + 1),
        "| Teacher (paper) | " + " | ".join(f"{v:.2f}" for v in TEACHER) + f" | {avg(TEACHER):.2f} |",
    ]
    for name, values in table.items():
        lines.append(f"| {name} (paper) | " + " | ".join(f"{v:.2f}" for v in values) + f" | {avg(values):.2f} |")
    for run in ours:
        cells = [f"**{m:.2f}** ± {s:.2f}" for m, s in zip(run["mean"], run["std"])]
        lines.append(f"| **{run['label']}** | " + " | ".join(cells) + f" | **{run['avg']:.2f}** |")

    lines += ["", "## Difference from WASD (paper)", ""]
    lines.append("| Method | " + " | ".join(COLUMNS) + " | Avg |")
    lines.append("|---|" + "---:|" * (len(COLUMNS) + 1))
    for run in ours:
        deltas = [m - w for m, w in zip(run["mean"], wasd)]
        lines.append(
            f"| {run['label']} | " + " | ".join(f"{d:+.2f}" for d in deltas) + f" | {run['avg'] - avg(wasd):+.2f} |"
        )

    if gains:
        lines += ["", "## OS-VDKL Stage-by-Stage Gain Breakdown (Avg ROUGE-L)", ""]
        lines.append("| Metric | Value |")
        lines.append("|---|---:|")
        for k, v in gains.items():
            val_str = f"{v:+.2f}" if isinstance(v, float) and k.startswith("delta_") else (f"{v:.2f}" if isinstance(v, float) else str(v))
            lines.append(f"| `{k}` | {val_str} |")

    if bridge is not None:
        ts = bridge.get("ties_stats", {})
        lines += [
            "",
            "## Phase-1 Bridge & TIES Merge Diagnostics",
            "",
            f"- Mean pairwise expert cosine (global): `{bridge.get('mean_pairwise_cosine_global')}`",
            f"- Expert relative Frobenius norms `||dW_k||/||W_0||`: `{bridge.get('expert_rel_norms')}`",
            f"- Merged relative norms: `avg={bridge.get('merged_avg_rel_norm')}`, `ties={bridge.get('merged_ties_rel_norm')}` (ratio `ties/avg = {bridge.get('ties_to_avg_norm_ratio')}`)",
            f"- TIES sign conflict: `{100.0 * ts.get('sign_conflict_fraction_before_trim', 0.0):.1f}%` before trim, `{100.0 * ts.get('sign_conflict_fraction_after_trim_on_active', 0.0):.1f}%` on active entries after trim",
            f"- Cosine(TIES, experts): `{bridge.get('cos_ties_vs_experts')}` | Cosine(TIES, avg): `{bridge.get('cos_ties_vs_avg')}`",
        ]

    lines += [
        "",
        "Note: paper numbers come from the authors' hardware. Rerun WASD on the same machine "
        "(scripts/gpt2/wasd/) before drawing conclusions from differences under about 0.5 ROUGE-L.",
    ]
    text = "\n".join(lines) + "\n"
    with open(args.out + ".md", "w", encoding="utf-8") as handle:
        handle.write(text)

    payload = {
        "protocol": args.protocol,
        "reference": f"WASD {ref_name}",
        "paper": table,
        "teacher_paper": TEACHER,
        "runs": ours,
        "gain_breakdown": gains,
        "bridge_diagnostics": bridge,
    }
    with open(args.out + ".json", "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")

    if args.analysis_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.analysis_out)), exist_ok=True)
        with open(args.analysis_out, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
            handle.write("\n")

    print(text)


if __name__ == "__main__":
    main()
