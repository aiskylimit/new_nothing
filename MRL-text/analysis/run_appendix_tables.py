"""Export clean CSV, Markdown, and LaTeX tables for Main Results, Ablations, and Appendix (no plotting).

Reads real result.json files (preferring checkpoints/paper_runs/) with automatic
fallback to existing _run-*.log files.
"""

import argparse
from pathlib import Path
import sys
from typing import Dict, List, Optional

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analysis.constants import (
    METHOD_LABELS,
    MODEL_DISPLAY_PLAIN,
    MODEL_ORDER,
    TASK_GROUP_MAP,
    TASK_ORDER,
    TASK_SHORT_NAMES,
)
from analysis.results_io import RunResult, compute_avg_low3, load_all_results


def _fmt_num(val: Optional[float], bold: bool = False, signed: bool = False) -> str:
    if val is None:
        return "*tbd*"
    s = f"{val:+.2f}" if signed else f"{val:.2f}"
    return f"**{s}**" if bold else s


def export_tidy_csvs(
    main_results: Dict[str, Dict[str, RunResult]],
    ablation_results: Dict[str, RunResult],
    table_dir: Path,
) -> None:
    table_dir.mkdir(parents=True, exist_ok=True)

    # 1. Tidy main results (all models x methods x tasks/groups x dims)
    main_rows: List[Dict] = []
    for model_key in MODEL_ORDER:
        for method_key in ("mrl", "ese", "mipic", "spec_mrl", "flag_mrl"):
            res = main_results.get(model_key, {}).get(method_key)
            if res is None:
                continue
            note = res.extra.get("note", "")
            for gname in ("STS", "Retrieval", "Classification", "Overall"):
                if gname in res.groups:
                    for d, v in zip(res.dims, res.groups[gname]):
                        main_rows.append(
                            {
                                "model": model_key,
                                "method": method_key,
                                "level": "group",
                                "group": gname,
                                "task": gname,
                                "metric": "mean_x100",
                                "dim": int(d),
                                "score_x100": float(v),
                                "note": note,
                                "source": res.source,
                            }
                        )
            for task in TASK_ORDER:
                if task in res.tasks:
                    for d, v in zip(res.dims, res.tasks[task]):
                        main_rows.append(
                            {
                                "model": model_key,
                                "method": method_key,
                                "level": "task",
                                "group": TASK_GROUP_MAP[task],
                                "task": task,
                                "metric": res.metrics.get(task, ""),
                                "dim": int(d),
                                "score_x100": float(v),
                                "note": note,
                                "source": res.source,
                            }
                        )
    pd.DataFrame(main_rows).to_csv(table_dir / "main_results_all_models.csv", index=False)

    # 2. Tidy ablation results (BGE-M3: component, init, lambda_rsd sweep)
    abl_rows: List[Dict] = []
    for variant, res in ablation_results.items():
        if variant in ("flag_mrl_full", "comp_no_rsd", "comp_static_pca_rsd1", "comp_mrl_rsd1", "comp_static_pca_rsd0", "mrl"):
            ablation_group = "component"
        elif variant.startswith("init_"):
            ablation_group = "init"
        elif variant.startswith("lam_"):
            ablation_group = "lambda_rsd"
        elif variant.startswith("sweep_lru_"):
            ablation_group = "sweep_lr_u"
        elif variant.startswith("sweep_pca_"):
            ablation_group = "sweep_pca_n"
        else:
            ablation_group = "other"
        for gname in ("STS", "Retrieval", "Classification", "Overall"):
            if gname in res.groups:
                for d, v in zip(res.dims, res.groups[gname]):
                    abl_rows.append(
                        {
                            "ablation_group": ablation_group,
                            "variant": variant,
                            "level": "group",
                            "group": gname,
                            "task": gname,
                            "dim": int(d),
                            "score_x100": float(v),
                            "source": res.source,
                        }
                    )
        for task in TASK_ORDER:
            if task in res.tasks:
                for d, v in zip(res.dims, res.tasks[task]):
                    abl_rows.append(
                        {
                            "ablation_group": ablation_group,
                            "variant": variant,
                            "level": "task",
                            "group": TASK_GROUP_MAP[task],
                            "task": task,
                            "dim": int(d),
                            "score_x100": float(v),
                            "source": res.source,
                        }
                    )
    pd.DataFrame(abl_rows).to_csv(table_dir / "ablation_results_bgem3.csv", index=False)

    # 3. Per-task gains vs Vanilla MRL (ready to plot bar/lollipop charts)
    gain_rows: List[Dict] = []
    for model_key in MODEL_ORDER:
        m_res = main_results.get(model_key, {})
        flg = m_res.get("flag_mrl")
        mrl = m_res.get("mrl")
        if flg is None or mrl is None:
            continue
        note = flg.extra.get("note", "")
        for task in TASK_ORDER:
            if task not in flg.tasks or task not in mrl.tasks:
                continue
            f_avg, f_l3 = flg.task_avg_low3(task)
            m_avg, m_l3 = mrl.task_avg_low3(task)
            gain_rows.append(
                {
                    "model": model_key,
                    "group": TASK_GROUP_MAP[task],
                    "task": task,
                    "task_short": TASK_SHORT_NAMES[task],
                    "is_in_domain": task == "QuoraRetrieval",
                    "mrl_avg": m_avg,
                    "flag_avg": f_avg,
                    "delta_avg": f_avg - m_avg,
                    "mrl_low3": m_l3,
                    "flag_low3": f_l3,
                    "delta_low3": f_l3 - m_l3,
                    "note": note,
                }
            )
    pd.DataFrame(gain_rows).to_csv(table_dir / "per_task_gains_vs_mrl.csv", index=False)


def _display_source(source: str) -> str:
    prefix = str(REPO_ROOT) + "/"
    return source[len(prefix) :] if source.startswith(prefix) else source


def write_markdown_and_latex_tables(
    main_results: Dict[str, Dict[str, RunResult]],
    ablation_results: Dict[str, RunResult],
    table_dir: Path,
) -> tuple[str, str]:
    table_dir.mkdir(parents=True, exist_ok=True)
    md: List[str] = ["# Main & Ablation Summary Tables (scale ×100)", ""]
    tex: List[str] = ["% Auto-generated by analysis/run_appendix_tables.py", ""]

    # 1. Main Table Summary (3 models)
    for model_key in MODEL_ORDER:
        m_res = main_results.get(model_key, {})
        if not m_res:
            continue
        md.extend([
            f"## Main Table — {MODEL_DISPLAY_PLAIN[model_key]}",
            "",
            "| Method | STS | Ret. | Cls. | Low3 | Avg | Note |",
            "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
        ])
        tex.extend([
            f"% Main: {model_key}",
            r"\begin{table}[t]\centering\small",
            f"\\caption{{Main results on {MODEL_DISPLAY_PLAIN[model_key]} (scale $\\times 100$).}}",
            r"\begin{tabular}{lccccc}\toprule",
            r"Method & STS & Ret. & Cls. & \textbf{Low3} & \textbf{Avg} \\\midrule",
        ])
        rows_data = []
        for method_key in ("mrl", "ese", "mipic", "spec_mrl", "flag_mrl"):
            res = m_res.get(method_key)
            if res is None:
                continue
            rows_data.append((
                method_key,
                res.group_avg_low3("STS")[0],
                res.group_avg_low3("Retrieval")[0],
                res.group_avg_low3("Classification")[0],
                res.overall_avg_low3()[1],
                res.overall_avg_low3()[0],
                res.extra.get("note", ""),
            ))
        best = [max(r[i] for r in rows_data) for i in range(1, 6)]
        for mk, sts, ret, cls, l3, avg, note in rows_data:
            lbl = METHOD_LABELS[mk]["short_label"]
            lbl_md = f"**{lbl}**" if mk == "flag_mrl" else lbl
            lbl_tex = f"\\textbf{{{lbl}}}" if mk == "flag_mrl" else lbl
            val_cells_tex = []
            for v, b in zip((sts, ret, cls, l3, avg), best):
                val_cells_tex.append(f"\\textbf{{{v:.2f}}}" if v == b else f"{v:.2f}")
            md.append(
                f"| {lbl_md} | "
                f"{_fmt_num(sts, sts == best[0])} | {_fmt_num(ret, ret == best[1])} | "
                f"{_fmt_num(cls, cls == best[2])} | {_fmt_num(l3, l3 == best[3])} | "
                f"{_fmt_num(avg, avg == best[4])} | {note} |"
            )
            tex.append(f"{lbl_tex} & " + " & ".join(val_cells_tex) + r" \\")
        md.append("")
        tex.extend([r"\bottomrule\end{tabular}\end{table}", ""])

    # 2. Component Ablation (Leave-One-Out + Delta_Avg)
    comp_specs = [
        ("FlagMRL (Full)", "flag_mrl_full"),
        ("`w/o` RSD", "comp_no_rsd"),
        ("`w/o` Flag-RSGD *(Static PCA)*", "comp_static_pca_rsd1"),
        ("`w/o` Flag Basis *(MRL + RSD)*", "comp_mrl_rsd1"),
        ("`w/o` Flag-RSGD, RSD *(MRL + Static PCA)*", "comp_static_pca_rsd0"),
        ("Vanilla MRL", "mrl"),
    ]
    full_res = ablation_results.get("flag_mrl_full")
    full_avg = full_res.overall_avg_low3()[0] if full_res else None
    md.extend([
        "## Ablation (a) — Component Leave-One-Out (`BGE-M3`)",
        "",
        "| Variant | STS | Ret. | Cls. | Low3 | Avg | Δ Avg |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    tex.extend([
        r"\begin{table}[t]\centering\small",
        r"\caption{Component ablation (leave-one-out) on BGE-M3 ($\lambda_{\mathrm{rsd}}=1.0$).}",
        r"\begin{tabular}{lcccccc}\toprule",
        r"Variant & STS & Ret. & Cls. & \textbf{Low3} & \textbf{Avg} & $\Delta_{\mathrm{Avg}}$ \\\midrule",
    ])
    for label, vkey in comp_specs:
        res = ablation_results.get(vkey)
        plain_lbl = label.replace("`", "").replace("*", "")
        if res is None:
            md.append(f"| {label} | *tbd* | *tbd* | *tbd* | *tbd* | *tbd* | *tbd* |")
            tex.append(f"{plain_lbl} & -- & -- & -- & -- & -- & -- \\\\")
            continue
        sts = res.group_avg_low3("STS")[0]
        ret = res.group_avg_low3("Retrieval")[0]
        cls = res.group_avg_low3("Classification")[0]
        avg, l3 = res.overall_avg_low3()
        d_avg = None if (vkey == "flag_mrl_full" or full_avg is None) else (avg - full_avg)
        d_str = "—" if d_avg is None else f"`{d_avg:+.2f}`"
        d_tex = "--" if d_avg is None else f"{d_avg:+.2f}"
        md.append(f"| {label} | {sts:.2f} | {ret:.2f} | {cls:.2f} | {l3:.2f} | {avg:.2f} | {d_str} |")
        tex.append(f"{plain_lbl} & {sts:.2f} & {ret:.2f} & {cls:.2f} & {l3:.2f} & {avg:.2f} & {d_tex} \\\\")
    md.append("")
    tex.extend([r"\bottomrule\end{tabular}\end{table}", ""])

    # 3. Initialization Ablation (b)
    init_specs = [
        ("Identity ($I_d$)", "init_identity_rsd1"),
        ("Random (Haar)", "init_random_rsd1"),
        ("**PCA (4096)**", "init_pca_rsd1"),
    ]
    md.extend([
        "## Ablation (b) — Basis Initialization (`BGE-M3`, `lr_u=0.05`, `λ_rsd=1.0`)",
        "",
        "| Init | STS | Ret. | Cls. | Low3 | Avg |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for label, vkey in init_specs:
        res = ablation_results.get(vkey)
        if res is None:
            md.append(f"| {label} | *tbd* | *tbd* | *tbd* | *tbd* | *tbd* |")
        else:
            avg, l3 = res.overall_avg_low3()
            md.append(
                f"| {label} | {res.group_avg_low3('STS')[0]:.2f} | {res.group_avg_low3('Retrieval')[0]:.2f} | "
                f"{res.group_avg_low3('Classification')[0]:.2f} | {l3:.2f} | {avg:.2f} |"
            )
    md.append("")

    # 4. Lambda_rsd sweep (c) with Delta vs lambda=0.0
    md.extend([
        "## Ablation (c) — $\\lambda_{\\mathrm{rsd}}$ Sweep (`BGE-M3`, `u_init=pca`)",
        "",
        "| $\\lambda_{\\mathrm{rsd}}$ | STS | Ret. | Cls. | Low3 | Avg | Δ STS | Δ Ret. | Δ Cls. | Δ Avg |",
        "| :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    base_lam = ablation_results.get("lam_0.0")
    for lam in (0.0, 1.0, 2.0, 3.0, 4.0, 5.0):
        res = ablation_results.get(f"lam_{lam:.1f}")
        if res is None:
            continue
        sts = res.group_avg_low3("STS")[0]
        ret = res.group_avg_low3("Retrieval")[0]
        cls = res.group_avg_low3("Classification")[0]
        avg, l3 = res.overall_avg_low3()
        if base_lam is not None:
            d_sts = f"{sts - base_lam.group_avg_low3('STS')[0]:+.2f}"
            d_ret = f"{ret - base_lam.group_avg_low3('Retrieval')[0]:+.2f}"
            d_cls = f"{cls - base_lam.group_avg_low3('Classification')[0]:+.2f}"
            d_avg = f"{avg - base_lam.overall_avg_low3()[0]:+.2f}"
        else:
            d_sts = d_ret = d_cls = d_avg = "—"
        md.append(f"| `{lam:.1f}` | {sts:.2f} | {ret:.2f} | {cls:.2f} | {l3:.2f} | {avg:.2f} | {d_sts} | {d_ret} | {d_cls} | {d_avg} |")
    md.append("")

    # 4b. eta_U (lr_u) sweep (d)
    lru_specs = [
        ("0.0", "sweep_lru_0p0", False),
        ("0.01", "sweep_lru_0p01", False),
        ("0.05", "sweep_lru_0p05", True),
        ("0.1", "sweep_lru_0p1", False),
        ("0.2", "sweep_lru_0p2", False),
    ]
    md.extend([
        "## Ablation (d) — $\\eta_U$ Sweep (`BGE-M3`, `N=8192`, `λ=1.0`)",
        "",
        "| $\\eta_U$ | STS | Ret. | Cls. | Low3 | Full | Avg |",
        "| :---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    tex.extend([
        r"\begin{table}[t]\centering\small",
        r"\caption{Riemannian step-size ($\eta_U$) sweep on BGE-M3 ($N=8192$, $\lambda_{\mathrm{rsd}}=1.0$).}",
        r"\begin{tabular}{ccccccc}\toprule",
        r"$\eta_U$ & STS & Ret. & Cls. & \textbf{Low3} & \textbf{Full} & \textbf{Avg} \\\midrule",
    ])
    for lru_lbl, vkey, is_default in lru_specs:
        res = ablation_results.get(vkey)
        lbl_md = f"**`{lru_lbl}`** *(default)*" if is_default else f"`{lru_lbl}`"
        lbl_tex = f"\\textbf{{{lru_lbl}}}" if is_default else lru_lbl
        if res is None:
            md.append(f"| {lbl_md} | *tbd* | *tbd* | *tbd* | *tbd* | *tbd* | *tbd* |")
            tex.append(f"{lbl_tex} & -- & -- & -- & -- & -- & -- \\\\")
            continue
        sts = res.group_avg_low3("STS")[0]
        ret = res.group_avg_low3("Retrieval")[0]
        cls = res.group_avg_low3("Classification")[0]
        avg, l3 = res.overall_avg_low3()
        full = res.groups["Overall"][-1]
        md.append(f"| {lbl_md} | {sts:.2f} | {ret:.2f} | {cls:.2f} | {l3:.2f} | {full:.2f} | {avg:.2f} |")
        tex.append(f"{lbl_tex} & {sts:.2f} & {ret:.2f} & {cls:.2f} & {l3:.2f} & {full:.2f} & {avg:.2f} \\\\")
    md.append("")
    tex.extend([r"\bottomrule\end{tabular}\end{table}", ""])

    # 4c. Calibration size N sweep (e)
    pca_specs = []
    if "sweep_pca_n512" in ablation_results:
        pca_specs.append(("512", "sweep_pca_n512", False))
    pca_specs.extend([
        ("1024", "sweep_pca_n1024", False),
        ("2048", "sweep_pca_n2048", False),
        ("8192", "sweep_pca_n8192", True),
        ("16384", "sweep_pca_n16384", False),
    ])
    md.extend([
        "## Ablation (e) — Calibration Size $N$ Sweep (`BGE-M3`, `η_U=0.05`, `λ=1.0`)",
        "",
        "| $N$ (embeddings) | STS | Ret. | Cls. | Low3 | Full | Avg |",
        "| :---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    tex.extend([
        r"\begin{table}[t]\centering\small",
        r"\caption{PCA calibration size ($N$ embeddings) sweep on BGE-M3 ($\eta_U=0.05$, $\lambda_{\mathrm{rsd}}=1.0$).}",
        r"\begin{tabular}{ccccccc}\toprule",
        r"$N$ & STS & Ret. & Cls. & \textbf{Low3} & \textbf{Full} & \textbf{Avg} \\\midrule",
    ])
    for n_lbl, vkey, is_default in pca_specs:
        res = ablation_results.get(vkey)
        lbl_md = f"**`{n_lbl}`** *(default)*" if is_default else f"`{n_lbl}`"
        lbl_tex = f"\\textbf{{{n_lbl}}}" if is_default else n_lbl
        if res is None:
            md.append(f"| {lbl_md} | *tbd* | *tbd* | *tbd* | *tbd* | *tbd* | *tbd* |")
            tex.append(f"{lbl_tex} & -- & -- & -- & -- & -- & -- \\\\")
            continue
        sts = res.group_avg_low3("STS")[0]
        ret = res.group_avg_low3("Retrieval")[0]
        cls = res.group_avg_low3("Classification")[0]
        avg, l3 = res.overall_avg_low3()
        full = res.groups["Overall"][-1]
        md.append(f"| {lbl_md} | {sts:.2f} | {ret:.2f} | {cls:.2f} | {l3:.2f} | {full:.2f} | {avg:.2f} |")
        tex.append(f"{lbl_tex} & {sts:.2f} & {ret:.2f} & {cls:.2f} & {l3:.2f} & {full:.2f} & {avg:.2f} \\\\")
    md.append("")
    tex.extend([r"\bottomrule\end{tabular}\end{table}", ""])

    # 5. Per-task gains vs Vanilla MRL summary table
    md.extend([
        "## Per-Task Gain vs. Vanilla MRL (`FlagMRL − MRL`, scale ×100)",
        "",
        "| Task | Group | BERT Δ Low3 | BERT Δ Avg | BGE-M3 Δ Low3 | BGE-M3 Δ Avg | Qwen3 Δ Low3 | Qwen3 Δ Avg |",
        "| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for task in TASK_ORDER:
        cells = []
        for mk in MODEL_ORDER:
            flg = main_results.get(mk, {}).get("flag_mrl")
            mrl = main_results.get(mk, {}).get("mrl")
            if flg is None or mrl is None or task not in flg.tasks or task not in mrl.tasks:
                cells.extend(["—", "—"])
            else:
                fa, fl = flg.task_avg_low3(task)
                ma, ml = mrl.task_avg_low3(task)
                cells.extend([f"{fl - ml:+.2f}", f"{fa - ma:+.2f}"])
        md.append(f"| {TASK_SHORT_NAMES[task]} | {TASK_GROUP_MAP[task][:3] if TASK_GROUP_MAP[task] != 'Classification' else 'Cls'} | " + " | ".join(cells) + " |")
    md.append("")

    # 6. Resolved Checkpoints / Sources (for verifying pulled logs)
    md.extend([
        "## Resolved Checkpoints / Sources",
        "",
        "| Table | Model / Variant | Method | Source | Note |",
        "| --- | --- | --- | --- | --- |",
    ])
    for model_key in MODEL_ORDER:
        m_res = main_results.get(model_key, {})
        for method_key in ("mrl", "ese", "mipic", "spec_mrl", "flag_mrl"):
            res = m_res.get(method_key)
            if res is None:
                md.append(f"| Main | {model_key} | {method_key} | *missing* | |")
            else:
                md.append(f"| Main | {model_key} | {method_key} | `{_display_source(res.source)}` | {res.extra.get('note', '')} |")
    for variant, res in ablation_results.items():
        md.append(f"| Ablation | bgem3 | {variant} | `{_display_source(res.source)}` | {res.extra.get('note', '')} |")
    md.append("")

    (table_dir / "main_and_ablation_tables.md").write_text("\n".join(md), encoding="utf-8")
    (table_dir / "main_and_ablation_tables.tex").write_text("\n".join(tex), encoding="utf-8")

    # 6. Appendix Full 13-task x 7-dim tables
    full_md: List[str] = ["# Appendix — Full 13-Task × 7-Dim Results (scale ×100)", ""]
    for model_key in MODEL_ORDER:
        m_res = main_results.get(model_key, {})
        if not m_res:
            continue
        full_md.extend([f"## {MODEL_DISPLAY_PLAIN[model_key]}", ""])
        sample = next(iter(m_res.values()))
        d_hdr = " | ".join(str(d) for d in sample.dims)
        for task in TASK_ORDER:
            full_md.append(f"### {TASK_SHORT_NAMES[task]} (`{sample.metrics.get(task, '')}`)")
            full_md.append(f"| Method | {d_hdr} | Avg | Low3 |")
            full_md.append("| --- |" + " ---: |" * (len(sample.dims) + 2))
            for mk in ("mrl", "ese", "mipic", "spec_mrl", "flag_mrl"):
                res = m_res.get(mk)
                if res is None or task not in res.tasks:
                    continue
                vals = res.tasks[task]
                avg, l3 = compute_avg_low3(vals)
                full_md.append(
                    f"| {METHOD_LABELS[mk]['short_label']} | " + " | ".join(f"{v:.2f}" for v in vals) + f" | {avg:.2f} | {l3:.2f} |"
                )
            full_md.append("")
    full_md_text = "\n".join(full_md)
    (table_dir / "appendix_full_results.md").write_text(full_md_text, encoding="utf-8")
    return "\n".join(md), full_md_text


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output_dir", default="paper_analysis")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    out_root = Path(args.output_dir)
    if not out_root.is_absolute():
        out_root = REPO_ROOT / out_root
    table_dir = out_root / "tables"

    main_results, ablation_results = load_all_results(REPO_ROOT)
    export_tidy_csvs(main_results, ablation_results, table_dir)
    summary_md, full_md = write_markdown_and_latex_tables(main_results, ablation_results, table_dir)
    print(f"Saved CSV, Markdown, and LaTeX tables under: {table_dir}", flush=True)
    print("\n=== MAIN & ABLATION TABLES ===", flush=True)
    print(summary_md, flush=True)
    print("\n=== APPENDIX FULL RESULTS ===", flush=True)
    print(full_md, flush=True)


if __name__ == "__main__":
    main()
