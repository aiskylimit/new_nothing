"""Analysis: Top-K Candidate Overlap@K on MTEB Retrieval Tasks.

Measures per-query Top-K candidate overlap between full-dimensional cosine
retrieval and truncated-prefix cosine retrieval across the entire corpus:

    Overlap@K(m) = |Top-K(m) intersect Top-K(d)| / K

Defaults to ArguAna with K in {10, 50, 100} on BGE-M3 canonical checkpoints.
Also supports QuoraRetrieval, TRECCOVID, and other locally prepared MTEB
retrieval tasks, automatically masking identical query-corpus ID self-matches.

Outputs under <output_dir>/retrieval_overlap/:
  - <slug>_overlap_top<k>_<model_key>.{csv,md,tex}
  - <slug>_overlap_all_<model_key>.{csv,md,tex}
"""

import argparse
import gc
import math
from pathlib import Path
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analysis.constants import METHOD_LABELS, MODEL_DISPLAY_PLAIN, TRAINED_METHOD_ORDER
from analysis.results_io import resolve_checkpoint
from analysis.run_trec_kendall import (
    _describe_checkpoint,
    _encode_texts_full_and_ordered,
    _has_checkpoint_files,
    _load_retrieval_task,
    _task_display_title,
    _task_slug,
)


def _exact_topk_indices(
    Q: np.ndarray,
    C: np.ndarray,
    k_max: int,
    device,
    exclude_corpus_idx: Optional[Sequence[Optional[int]]] = None,
    q_chunk_size: int = 1024,
    c_chunk_size: int = 32768,
    eps: float = 1e-12,
) -> np.ndarray:
    """Compute exact 2D-chunked FP32 cosine Top-K_max corpus indices per query."""
    import torch
    import torch.nn.functional as F

    n_q = int(Q.shape[0])
    n_c = int(C.shape[0])
    any_excluded = exclude_corpus_idx is not None and any(x is not None for x in exclude_corpus_idx)
    q_bs = max(1, int(q_chunk_size))
    c_bs = max(1, int(c_chunk_size))
    top_idx = np.empty((n_q, k_max), dtype=np.int64)

    with torch.inference_mode(), torch.autocast(device_type=device.type, enabled=False):
        for q_start in range(0, n_q, q_bs):
            q_end = min(q_start + q_bs, n_q)
            q_slice = np.ascontiguousarray(Q[q_start:q_end], dtype=np.float32)
            q_t = F.normalize(
                torch.from_numpy(q_slice).to(device=device, dtype=torch.float32),
                p=2,
                dim=-1,
                eps=eps,
            )
            chunk_excl: List[Tuple[int, int]] = []
            if any_excluded and exclude_corpus_idx is not None:
                for local_q in range(q_end - q_start):
                    excl = exclude_corpus_idx[q_start + local_q]
                    if excl is not None:
                        chunk_excl.append((local_q, int(excl)))

            best_scores = None
            best_indices = None
            for c_start in range(0, n_c, c_bs):
                c_end = min(c_start + c_bs, n_c)
                c_slice = np.ascontiguousarray(C[c_start:c_end], dtype=np.float32)
                c_t = F.normalize(
                    torch.from_numpy(c_slice).to(device=device, dtype=torch.float32),
                    p=2,
                    dim=-1,
                    eps=eps,
                )
                sims = q_t @ c_t.T  # [q_chunk, c_chunk]
                for local_q, excl in chunk_excl:
                    if c_start <= excl < c_end:
                        sims[local_q, excl - c_start] = float("-inf")
                local_k = min(k_max, c_end - c_start)
                sc, idx = torch.topk(sims, k=local_k, dim=1, largest=True, sorted=True)
                idx = idx + c_start
                if best_scores is None:
                    best_scores = sc
                    best_indices = idx
                else:
                    cat_sc = torch.cat([best_scores, sc], dim=1)
                    cat_idx = torch.cat([best_indices, idx], dim=1)
                    merge_k = min(k_max, int(cat_sc.size(1)))
                    top_sc, top_pos = torch.topk(cat_sc, k=merge_k, dim=1, largest=True, sorted=True)
                    best_scores = top_sc
                    best_indices = torch.gather(cat_idx, 1, top_pos)
                del c_t, sims

            s_chunk = best_scores.cpu().numpy().astype(np.float32, copy=False)
            idx_chunk = best_indices.cpu().numpy().astype(np.int64, copy=False)
            if not np.isfinite(s_chunk).all():
                raise ValueError("Non-finite similarity encountered in Top-K selection after ID masking.")
            top_idx[q_start:q_end] = idx_chunk
            del q_t, best_scores, best_indices

    return top_idx


def _compute_top_ks_overlap(
    Q_full: np.ndarray,
    Q_ord: np.ndarray,
    C_full: np.ndarray,
    C_ord: np.ndarray,
    dims: Sequence[int],
    top_ks: Sequence[int],
    device,
    exclude_corpus_idx: Optional[Sequence[Optional[int]]] = None,
    q_chunk_size: int = 1024,
    c_chunk_size: int = 32768,
    eps: float = 1e-12,
) -> Dict[int, List[Dict]]:
    """Compute exact per-query Top-K candidate overlap for multiple K values."""
    n_q = int(Q_full.shape[0])
    n_c, d_full = int(C_full.shape[0]), int(C_full.shape[1])
    any_excluded = exclude_corpus_idx is not None and any(x is not None for x in exclude_corpus_idx)
    max_valid_c = n_c - (1 if any_excluded else 0)

    eff_top_ks = sorted(set(min(int(k), max_valid_c) for k in top_ks))
    if not eff_top_ks or eff_top_ks[0] < 1:
        raise ValueError(f"top_ks must yield at least 1 valid candidate, got eff_top_ks={eff_top_ks}.")
    k_max = eff_top_ks[-1]

    full_top_idx = _exact_topk_indices(
        Q_full,
        C_full,
        k_max,
        device,
        exclude_corpus_idx=exclude_corpus_idx,
        q_chunk_size=q_chunk_size,
        c_chunk_size=c_chunk_size,
        eps=eps,
    )

    out_by_k: Dict[int, List[Dict]] = {k: [] for k in eff_top_ks}
    for m in dims:
        m_int = int(m)
        if m_int == d_full:
            for k in eff_top_ks:
                out_by_k[k].append({
                    "dim": m_int,
                    "top_k": k,
                    "num_queries": n_q,
                    "overlap_mean": 1.0,
                    "overlap_std": 0.0,
                    "overlap_se": 0.0,
                    "overlap_median": 1.0,
                })
            continue

        m_top_idx = _exact_topk_indices(
            Q_ord[:, :m_int],
            C_ord[:, :m_int],
            k_max,
            device,
            exclude_corpus_idx=exclude_corpus_idx,
            q_chunk_size=q_chunk_size,
            c_chunk_size=c_chunk_size,
            eps=eps,
        )

        overlaps_by_k: Dict[int, np.ndarray] = {k: np.empty(n_q, dtype=np.float64) for k in eff_top_ks}
        for i in range(n_q):
            f_row = full_top_idx[i].tolist()
            m_row = m_top_idx[i].tolist()
            for k in eff_top_ks:
                inter = len(set(f_row[:k]) & set(m_row[:k]))
                overlaps_by_k[k][i] = float(inter) / float(k)

        for k in eff_top_ks:
            vals = overlaps_by_k[k]
            mean_v = float(np.mean(vals))
            std_v = float(np.std(vals, ddof=1)) if n_q > 1 else 0.0
            se_v = float(std_v / math.sqrt(float(n_q))) if n_q > 0 else 0.0
            med_v = float(np.median(vals))
            out_by_k[k].append({
                "dim": m_int,
                "top_k": k,
                "num_queries": n_q,
                "overlap_mean": mean_v,
                "overlap_std": std_v,
                "overlap_se": se_v,
                "overlap_median": med_v,
            })

    return out_by_k


def _rank_best_second(df: pd.DataFrame, dims: Sequence[int]) -> Tuple[Dict[int, Optional[float]], Dict[int, Optional[float]]]:
    d_full = dims[-1] if dims else None
    best_by_dim: Dict[int, Optional[float]] = {}
    second_by_dim: Dict[int, Optional[float]] = {}
    for d in dims:
        if d == d_full:
            best_by_dim[d] = None
            second_by_dim[d] = None
            continue
        vals = sorted(
            [float(v) for v in df[df["dim"] == d]["overlap_mean"].tolist()],
            reverse=True,
        )
        best_by_dim[d] = vals[0] if len(vals) >= 1 else None
        second_by_dim[d] = vals[1] if len(vals) >= 2 else None
    return best_by_dim, second_by_dim


def write_overlap_markdown(
    df: pd.DataFrame,
    model_key: str,
    top_k: int,
    md_path: Path,
    task_name: str = "ArguAna",
) -> str:
    dims = sorted(int(d) for d in df["dim"].unique().tolist())
    d_hdr = " | ".join(str(d) for d in dims)
    n_q = int(df["num_queries"].iloc[0])
    title = _task_display_title(task_name)
    present_methods = set(df["method"].unique().tolist())
    lines: List[str] = [
        f"# {title} Top-{top_k} Candidate Overlap@{top_k} — {MODEL_DISPLAY_PLAIN[model_key]}",
        "",
        f"Mean per-query Overlap@{top_k} (± SE) between full-dim and prefix Top-{top_k} retrieval sets ({n_q} queries).",
        "",
        f"| Method | {d_hdr} |",
        "| --- |" + " ---: |" * len(dims),
    ]
    for mk in TRAINED_METHOD_ORDER:
        if mk not in present_methods:
            continue
        sub = df[df["method"] == mk].sort_values("dim")
        if sub.empty:
            continue
        cells = [
            f"{float(r.overlap_mean):.4f} ± {float(r.overlap_se):.4f}"
            for r in sub.itertuples(index=False)
        ]
        lines.append(f"| {METHOD_LABELS[mk]['label']} | " + " | ".join(cells) + " |")
    lines.append("")

    lines.extend(["## Resolved Checkpoints", ""])
    src_df = df[["method", "ckpt_source"]].drop_duplicates()
    for mk in TRAINED_METHOD_ORDER:
        if mk not in present_methods:
            continue
        sub = src_df[src_df["method"] == mk]
        if not sub.empty:
            lines.append(f"- `{mk}`: `{sub['ckpt_source'].iloc[0]}`")
    lines.append("")

    text = "\n".join(lines)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(text, encoding="utf-8")
    return text


def write_overlap_latex(
    df: pd.DataFrame,
    model_key: str,
    top_k: int,
    tex_path: Path,
    task_name: str = "ArguAna",
) -> str:
    dims = sorted(int(d) for d in df["dim"].unique().tolist())
    title = _task_display_title(task_name)
    label_slug = _task_slug(task_name)
    present_methods = set(df["method"].unique().tolist())
    best_by_dim, second_by_dim = _rank_best_second(df, dims)

    col_spec = "l|" + "c" * len(dims)
    d_hdr = " & ".join(str(d) for d in dims)
    tex_lines: List[str] = [
        "% Auto-generated by analysis/run_retrieval_overlap.py",
        r"\begin{table}[t]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4.0pt}",
        r"\renewcommand{\arraystretch}{1.10}",
        f"\\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
        f"\\textbf{{Method}} & {d_hdr} \\\\",
        r"\midrule",
    ]
    for mk in TRAINED_METHOD_ORDER:
        if mk not in present_methods:
            continue
        sub = df[df["method"] == mk].sort_values("dim")
        if sub.empty:
            continue
        val_map = {int(r.dim): float(r.overlap_mean) for r in sub.itertuples(index=False)}
        cells: List[str] = []
        for d in dims:
            if d not in val_map:
                cells.append("--")
                continue
            v = val_map[d]
            s = f"{v:.4f}"
            b1 = best_by_dim[d]
            b2 = second_by_dim[d]
            if b1 is not None and abs(v - b1) < 1e-12:
                cells.append(f"\\textbf{{{s}}}")
            elif b2 is not None and abs(v - b2) < 1e-12:
                cells.append(f"\\underline{{{s}}}")
            else:
                cells.append(s)
        short_lbl = METHOD_LABELS[mk]["short_label"]
        row_lbl = f"\\textbf{{{short_lbl}}}" if mk == "flag_mrl" else short_lbl
        tex_lines.append(f"{row_lbl} & " + " & ".join(cells) + r" \\")
    tex_lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        f"\\caption{{Mean per-query Top-{top_k} Candidate Overlap@{top_k} on {title} ({MODEL_DISPLAY_PLAIN[model_key]}). \\textbf{{Bold}}: best; \\underline{{underline}}: second best.}}",
        f"\\label{{tab:{label_slug}_overlap_top{top_k}}}",
        r"\end{table}",
    ])
    tex_text = "\n".join(tex_lines) + "\n"
    tex_path.parent.mkdir(parents=True, exist_ok=True)
    tex_path.write_text(tex_text, encoding="utf-8")
    return tex_text


def write_combined_overlap_markdown(
    df_all: pd.DataFrame,
    model_key: str,
    md_path: Path,
    task_name: str = "ArguAna",
) -> str:
    ks = sorted(int(k) for k in df_all["top_k"].unique().tolist())
    dims = sorted(int(d) for d in df_all["dim"].unique().tolist())
    d_hdr = " | ".join(str(d) for d in dims)
    n_q = int(df_all["num_queries"].iloc[0])
    title = _task_display_title(task_name)
    present_methods = set(df_all["method"].unique().tolist())

    lines: List[str] = [
        f"# {title} Candidate Overlap@K — {MODEL_DISPLAY_PLAIN[model_key]}",
        "",
        f"Mean per-query $|\\text{{Top-}}K(m) \\cap \\text{{Top-}}K(d)| / K$ (± SE) across {n_q} queries.",
        "",
        f"| Method | {d_hdr} |",
        "| --- |" + " ---: |" * len(dims),
    ]
    for k in ks:
        sub_k = df_all[df_all["top_k"] == k]
        lines.append(f"| **Overlap@{k}** |" + " |" * len(dims))
        for mk in TRAINED_METHOD_ORDER:
            if mk not in present_methods:
                continue
            sub = sub_k[sub_k["method"] == mk].sort_values("dim")
            if sub.empty:
                continue
            cells = [
                f"{float(r.overlap_mean):.4f} ± {float(r.overlap_se):.4f}"
                for r in sub.itertuples(index=False)
            ]
            lines.append(f"| {METHOD_LABELS[mk]['label']} | " + " | ".join(cells) + " |")
    lines.append("")

    lines.extend(["## Resolved Checkpoints", ""])
    src_df = df_all[["method", "ckpt_source"]].drop_duplicates()
    for mk in TRAINED_METHOD_ORDER:
        if mk not in present_methods:
            continue
        sub = src_df[src_df["method"] == mk]
        if not sub.empty:
            lines.append(f"- `{mk}`: `{sub['ckpt_source'].iloc[0]}`")
    lines.append("")

    text = "\n".join(lines)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(text, encoding="utf-8")
    return text


def write_combined_overlap_latex(
    df_all: pd.DataFrame,
    model_key: str,
    tex_path: Path,
    task_name: str = "ArguAna",
) -> str:
    ks = sorted(int(k) for k in df_all["top_k"].unique().tolist())
    dims = sorted(int(d) for d in df_all["dim"].unique().tolist())
    title = _task_display_title(task_name)
    label_slug = _task_slug(task_name)
    present_methods = set(df_all["method"].unique().tolist())
    n_cols = 1 + len(dims)
    col_spec = "l|" + "c" * len(dims)
    d_hdr = " & ".join(str(d) for d in dims)

    tex_lines: List[str] = [
        "% Auto-generated by analysis/run_retrieval_overlap.py",
        r"\begin{table}[t]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4.0pt}",
        r"\renewcommand{\arraystretch}{1.08}",
        f"\\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
        f"\\textbf{{Method}} & {d_hdr} \\\\",
    ]
    for k in ks:
        sub_k = df_all[df_all["top_k"] == k]
        best_by_dim, second_by_dim = _rank_best_second(sub_k, dims)
        tex_lines.append(r"\midrule")
        tex_lines.append(f"\\multicolumn{{{n_cols}}}{{l}}{{\\textit{{Overlap@{k}}} ($\\uparrow$)}} \\\\")
        for mk in TRAINED_METHOD_ORDER:
            if mk not in present_methods:
                continue
            sub = sub_k[sub_k["method"] == mk].sort_values("dim")
            if sub.empty:
                continue
            val_map = {int(r.dim): float(r.overlap_mean) for r in sub.itertuples(index=False)}
            cells: List[str] = []
            for d in dims:
                if d not in val_map:
                    cells.append("--")
                    continue
                v = val_map[d]
                s = f"{v:.4f}"
                b1 = best_by_dim[d]
                b2 = second_by_dim[d]
                if b1 is not None and abs(v - b1) < 1e-12:
                    cells.append(f"\\textbf{{{s}}}")
                elif b2 is not None and abs(v - b2) < 1e-12:
                    cells.append(f"\\underline{{{s}}}")
                else:
                    cells.append(s)
            short_lbl = METHOD_LABELS[mk]["short_label"]
            row_lbl = f"\\textbf{{{short_lbl}}}" if mk == "flag_mrl" else short_lbl
            tex_lines.append(f"{row_lbl} & " + " & ".join(cells) + r" \\")

    ks_str = ", ".join(str(k) for k in ks)
    tex_lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        f"\\caption{{Mean per-query Top-$K$ candidate overlap ($K \\in \\{{{ks_str}\\}}$) on {title} ({MODEL_DISPLAY_PLAIN[model_key]}). \\textbf{{Bold}}: best; \\underline{{underline}}: second best.}}",
        f"\\label{{tab:{label_slug}_overlap_all}}",
        r"\end{table}",
    ])
    tex_text = "\n".join(tex_lines) + "\n"
    tex_path.parent.mkdir(parents=True, exist_ok=True)
    tex_path.write_text(tex_text, encoding="utf-8")
    return tex_text


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="ArguAna", help="Prepared MTEB retrieval task name (default: ArguAna)")
    parser.add_argument("--models", nargs="+", default=["bgem3"], choices=["bert", "bgem3", "qwen3"])
    parser.add_argument(
        "--methods",
        nargs="+",
        default=list(TRAINED_METHOD_ORDER),
        choices=list(TRAINED_METHOD_ORDER),
        help="Subset of methods to evaluate (default: all 5)",
    )
    parser.add_argument(
        "--ckpt_root",
        default=None,
        help="Optional root directory with <ckpt_root>/<method>/ checkpoints (overrides canonical resolver)",
    )
    parser.add_argument("--eval_data_dir", default=str(REPO_ROOT / "data" / "mteb"))
    parser.add_argument(
        "--top_ks",
        nargs="+",
        type=int,
        default=[10, 50, 100],
        help="One or more Top-K cutoffs (default: 10 50 100)",
    )
    parser.add_argument("--max_queries", type=int, default=0, help="Optional deterministic query subsample size (0 = all)")
    parser.add_argument("--q_chunk_size", type=int, default=1024, help="Query chunk size for GPU Top-K search")
    parser.add_argument("--c_chunk_size", type=int, default=32768, help="Corpus chunk size for GPU Top-K search")
    parser.add_argument("--eval_batch_size", type=int, default=512)
    parser.add_argument("--eval_max_length", type=int, default=256)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", default="paper_analysis")
    return parser.parse_args(argv)


def main(argv=None):
    import torch
    from transformers import AutoModel, AutoTokenizer

    args = parse_args(argv)
    top_ks = sorted(set(int(k) for k in args.top_ks))
    if not top_ks or any(k < 1 for k in top_ks):
        raise ValueError(f"All Top-K cutoffs must be >= 1, got {top_ks}.")
    selected_methods = [m for m in TRAINED_METHOD_ORDER if m in args.methods]

    out_root = Path(args.output_dir)
    if not out_root.is_absolute():
        out_root = REPO_ROOT / out_root
    out_dir = out_root / "retrieval_overlap"
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt_root: Optional[Path] = None
    if args.ckpt_root:
        ckpt_root = Path(args.ckpt_root).expanduser()
        if not ckpt_root.is_absolute():
            ckpt_root = (REPO_ROOT / ckpt_root).resolve()

    device = torch.device(args.device if (torch.cuda.is_available() or args.device == "cpu") else "cpu")
    query_texts, corpus_texts, exclude_corpus_idx = _load_retrieval_task(
        args.eval_data_dir,
        args.task,
        args.seed,
        max_queries=args.max_queries,
    )
    slug = _task_slug(args.task)
    title = _task_display_title(args.task)

    for model_key in args.models:
        rows_by_k: Dict[int, List[Dict]] = {}
        for method_key in selected_methods:
            if ckpt_root is not None:
                cand = ckpt_root / method_key
                ckpt = cand if _has_checkpoint_files(cand) else None
            else:
                ckpt = resolve_checkpoint(REPO_ROOT, model_key, method_key, require_complete=True)
            if ckpt is None:
                print(f"[WARN] Skipping {model_key}/{method_key}: checkpoint not found!", flush=True)
                continue

            meta_desc = _describe_checkpoint(ckpt, method_key)
            print(f"[OVERLAP] {args.task} | {model_key}/{method_key} <- {ckpt} ({meta_desc})", flush=True)

            U_mat = None
            if method_key == "flag_mrl" and (ckpt / "flagmrl3_config.json").is_file():
                from FlagMRL3.model import FlagMRL3TextModel

                model = FlagMRL3TextModel.from_pretrained(ckpt).to(device=device, dtype=torch.float32).eval()
                if hasattr(model.config, "use_cache"):
                    model.config.use_cache = False
                hidden = model.config.hidden_size
                U_mat = model.basis.U.detach().to(device=device, dtype=torch.float32)
                mode = "flag_mrl"
            elif method_key == "spec_mrl" and (ckpt / "spec_config.json").is_file():
                from SpecMRL.model import SpecTextModel

                model = SpecTextModel.from_pretrained(ckpt).to(device=device, dtype=torch.float32).eval()
                if hasattr(model.config, "use_cache"):
                    model.config.use_cache = False
                hidden = model.config.hidden_size
                mode = "spec_mrl"
            else:
                model = AutoModel.from_pretrained(
                    str(ckpt),
                    local_files_only=True,
                    trust_remote_code=True,
                    use_kernels=False,
                ).to(device=device, dtype=torch.float32).eval()
                if hasattr(model.config, "use_cache"):
                    model.config.use_cache = False
                hidden = model.config.hidden_size
                mode = "canonical"

            tokenizer = AutoTokenizer.from_pretrained(str(ckpt), local_files_only=True, trust_remote_code=True)
            if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
                tokenizer.pad_token = tokenizer.eos_token

            Q_full, Q_ord = _encode_texts_full_and_ordered(model, tokenizer, query_texts, mode, U_mat, device, args)
            C_full, C_ord = _encode_texts_full_and_ordered(model, tokenizer, corpus_texts, mode, U_mat, device, args)

            del model
            if U_mat is not None:
                del U_mat
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            dims = [d for d in (16, 32, 64, 128, 256, 512) if d < hidden] + [hidden]
            res_by_k = _compute_top_ks_overlap(
                Q_full,
                Q_ord,
                C_full,
                C_ord,
                dims,
                top_ks,
                device,
                exclude_corpus_idx=exclude_corpus_idx,
                q_chunk_size=args.q_chunk_size,
                c_chunk_size=args.c_chunk_size,
            )
            for k_val, method_rows in res_by_k.items():
                bucket = rows_by_k.setdefault(k_val, [])
                for r in method_rows:
                    bucket.append({
                        "task": args.task,
                        "model": model_key,
                        "method": method_key,
                        **r,
                        "ckpt_source": str(ckpt),
                    })

            del Q_full, Q_ord, C_full, C_ord
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if not rows_by_k:
            print(f"[WARN] No Overlap results generated for task={args.task}, model={model_key}.", flush=True)
            continue

        all_rows: List[Dict] = []
        for k_val in sorted(rows_by_k):
            all_rows.extend(rows_by_k[k_val])
            df_k = pd.DataFrame(rows_by_k[k_val])
            stem = f"{slug}_overlap_top{k_val}_{model_key}"
            df_k.to_csv(out_dir / f"{stem}.csv", index=False)
            write_overlap_markdown(df_k, model_key, k_val, out_dir / f"{stem}.md", task_name=args.task)
            write_overlap_latex(df_k, model_key, k_val, out_dir / f"{stem}.tex", task_name=args.task)

        df_all = pd.DataFrame(all_rows)
        all_stem = f"{slug}_overlap_all_{model_key}"
        all_csv = out_dir / f"{all_stem}.csv"
        all_md = out_dir / f"{all_stem}.md"
        all_tex = out_dir / f"{all_stem}.tex"
        df_all.to_csv(all_csv, index=False)
        md_text = write_combined_overlap_markdown(df_all, model_key, all_md, task_name=args.task)
        write_combined_overlap_latex(df_all, model_key, all_tex, task_name=args.task)
        print(f"Saved Overlap CSV: {all_csv}", flush=True)
        print(f"Saved Overlap MD:  {all_md}", flush=True)
        print(f"Saved Overlap TEX: {all_tex}", flush=True)
        print(f"\n=== {title.upper()} CANDIDATE OVERLAP@K ({model_key}) ===", flush=True)
        print(md_text, flush=True)


if __name__ == "__main__":
    main()
