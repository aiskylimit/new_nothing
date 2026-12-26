"""Analysis: Top-K Kendall's tau Ranking Preservation on TRECCOVID.

Measures per-query Kendall's tau_b rank correlation between full-dimensional
cosine similarities and truncated-prefix cosine similarities inside each
query's Top-K (default: 100) full-dimensional candidate documents on TRECCOVID.

Outputs under <output_dir>/trec_kendall/:
  - trec_kendall_top<top_k>_<model_key>.csv
  - trec_kendall_top<top_k>_<model_key>.md
  - trec_kendall_top<top_k>_<model_key>.tex
"""

import argparse
import gc
import json
import math
from pathlib import Path
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analysis.constants import METHOD_LABELS, MODEL_DISPLAY_PLAIN, TRAINED_METHOD_ORDER
from analysis.results_io import resolve_checkpoint


def _has_checkpoint_files(path: Path) -> bool:
    if not path.is_dir():
        return False
    return any(
        (path / marker).exists()
        for marker in ("config.json", "encoder", "flagmrl3_config.json", "spec_config.json")
    )


def _extract_treccovid_split(dataset) -> Dict:
    """Handle both flat task.dataset['test'] and subset-nested task.dataset[subset]['test']."""
    if isinstance(dataset, dict):
        if "test" in dataset and isinstance(dataset["test"], dict):
            if "queries" in dataset["test"] and "corpus" in dataset["test"]:
                return dataset["test"]
        for val in dataset.values():
            if isinstance(val, dict) and "test" in val and isinstance(val["test"], dict):
                if "queries" in val["test"] and "corpus" in val["test"]:
                    return val["test"]
    raise ValueError("Could not locate 'queries' and 'corpus' in TRECCOVID test split.")


def _extract_queries(queries) -> List[str]:
    texts: List[str] = []
    if hasattr(queries, "column_names"):
        cols = set(queries.column_names)
        if "text" not in cols:
            raise ValueError("TRECCOVID queries Dataset is missing 'text' column.")
        for t in queries["text"]:
            s = str(t).strip() if t is not None else ""
            if s:
                texts.append(s)
    elif isinstance(queries, dict):
        for val in queries.values():
            if isinstance(val, str):
                s = val.strip()
            elif isinstance(val, dict):
                s = str(val.get("text", "") or "").strip()
            else:
                s = ""
            if s:
                texts.append(s)
    else:
        raise TypeError(f"Unsupported queries container: {type(queries).__name__}")
    return texts


def _extract_corpus(corpus) -> List[str]:
    texts: List[str] = []
    if hasattr(corpus, "column_names"):
        cols = set(corpus.column_names)
        if "text" not in cols:
            raise ValueError("TRECCOVID corpus Dataset is missing 'text' column.")
        raw_texts = corpus["text"]
        raw_titles = corpus["title"] if "title" in cols else None
        if raw_titles is not None:
            for title, text in zip(raw_titles, raw_texts):
                h = str(title).strip() if title is not None else ""
                t = str(text).strip() if text is not None else ""
                combined = f"{h} {t}".strip() if h else t
                if combined:
                    texts.append(combined)
        else:
            for text in raw_texts:
                t = str(text).strip() if text is not None else ""
                if t:
                    texts.append(t)
    elif isinstance(corpus, dict):
        for val in corpus.values():
            if isinstance(val, str):
                combined = val.strip()
            elif isinstance(val, dict):
                h = str(val.get("title", "") or "").strip()
                t = str(val.get("text", "") or "").strip()
                combined = f"{h} {t}".strip() if h else t
            else:
                combined = ""
            if combined:
                texts.append(combined)
    else:
        raise TypeError(f"Unsupported corpus container: {type(corpus).__name__}")
    return texts


def _load_treccovid(eval_data_dir: str, seed: int) -> Tuple[List[str], List[str]]:
    from utils.mteb_data import load_task, offline_mode

    with offline_mode():
        task = load_task(eval_data_dir, "TRECCOVID", splits=["test"], languages=["eng"], seed=seed)
        try:
            split_data = _extract_treccovid_split(task.dataset)
            query_texts = _extract_queries(split_data["queries"])
            corpus_texts = _extract_corpus(split_data["corpus"])
        finally:
            task.unload_data()

    if not query_texts or not corpus_texts:
        raise ValueError("Loaded empty TRECCOVID queries or corpus.")
    print(f"[DATA] TRECCOVID: {len(query_texts)} queries | {len(corpus_texts)} corpus passages", flush=True)
    return query_texts, corpus_texts


def _describe_checkpoint(ckpt_dir: Path, method_key: str) -> str:
    if method_key == "flag_mrl":
        cfg_path = ckpt_dir / "flagmrl3_config.json"
        if cfg_path.is_file():
            try:
                meta = json.loads(cfg_path.read_text(encoding="utf-8"))
                return (
                    f"u_init={meta.get('u_init')}, "
                    f"lambda_rsd={meta.get('lambda_rsd')}, "
                    f"lr_u={meta.get('lr_u')}"
                )
            except Exception:
                return "flagmrl3_config.json (unreadable)"
    elif method_key == "spec_mrl":
        if (ckpt_dir / "spec_config.json").is_file():
            return "spec_config.json"
    tcfg_path = ckpt_dir / "training_config.json"
    if tcfg_path.is_file():
        try:
            meta = json.loads(tcfg_path.read_text(encoding="utf-8"))
            prec = meta.get("resolved_precision") or meta.get("precision")
            return f"precision={prec}"
        except Exception:
            pass
    return "standard"


def _encode_texts_full_and_ordered(
    model,
    tokenizer,
    texts: List[str],
    mode: str,
    U_mat,
    device,
    args,
) -> Tuple[np.ndarray, np.ndarray]:
    """Encode texts once in length-sorted batches, returning (E_full, E_ordered) in FP32."""
    import torch

    from utils.pooling import mean_pooling

    amp_enabled = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (amp_enabled and torch.cuda.is_bf16_supported()) else torch.float16
    non_blocking = device.type == "cuda"

    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    full_chunks: List[np.ndarray] = []
    ord_chunks: List[np.ndarray] = []

    with torch.inference_mode():
        for start in range(0, len(order), args.eval_batch_size):
            batch_texts = [texts[i] for i in order[start : start + args.eval_batch_size]]
            feats = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=args.eval_max_length,
                return_tensors="pt",
            )
            feats = {k: v.to(device, non_blocking=non_blocking) for k, v in feats.items()}
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                out = model(**feats, return_dict=True)
                pooled = mean_pooling(out.last_hidden_state, feats.get("attention_mask"))
            with torch.autocast(device_type=device.type, enabled=False):
                pooled_f32 = pooled.float()
                if mode == "flag_mrl":
                    full_b = pooled_f32
                    ord_b = pooled_f32 @ U_mat
                elif mode == "spec_mrl":
                    proj_b = model.project_sentence_embeddings(pooled_f32)
                    full_b = proj_b
                    ord_b = proj_b
                else:
                    full_b = pooled_f32
                    ord_b = pooled_f32
            full_chunks.append(full_b.cpu().numpy().astype(np.float32, copy=False))
            ord_chunks.append(ord_b.cpu().numpy().astype(np.float32, copy=False))

    inv = np.empty(len(order), dtype=np.int64)
    inv[np.asarray(order, dtype=np.int64)] = np.arange(len(order), dtype=np.int64)
    return np.concatenate(full_chunks, axis=0)[inv], np.concatenate(ord_chunks, axis=0)[inv]


def _kendall_stat(x: np.ndarray, y: np.ndarray) -> float:
    res = kendalltau(x, y)
    val = res.statistic if hasattr(res, "statistic") else res[0]
    val_f = float(val)
    return 0.0 if math.isnan(val_f) else val_f


def _compute_top_k_kendall_tau(
    Q_full: np.ndarray,
    Q_ord: np.ndarray,
    C_full: np.ndarray,
    C_ord: np.ndarray,
    dims: Sequence[int],
    top_k: int,
    device,
    chunk_size: int = 32768,
    eps: float = 1e-12,
) -> List[Dict]:
    """Compute per-query Kendall's tau_b inside each query's full-dim Top-K candidates."""
    import torch
    import torch.nn.functional as F

    n_q = Q_full.shape[0]
    n_c, d_full = C_full.shape
    k_eff = min(int(top_k), int(n_c))
    if k_eff < 2:
        raise ValueError(f"top_k must yield at least 2 candidates, got k_eff={k_eff}.")

    # Chunked exact full-dim cosine Top-K selection in FP32.
    best_scores = None
    best_indices = None
    with torch.inference_mode(), torch.autocast(device_type=device.type, enabled=False):
        q_t = F.normalize(torch.from_numpy(Q_full).to(device=device, dtype=torch.float32), p=2, dim=-1, eps=eps)
        for start in range(0, n_c, chunk_size):
            end = min(start + chunk_size, n_c)
            c_t = F.normalize(
                torch.from_numpy(C_full[start:end]).to(device=device, dtype=torch.float32),
                p=2,
                dim=-1,
                eps=eps,
            )
            sims = q_t @ c_t.T  # [n_q, chunk]
            local_k = min(k_eff, end - start)
            sc, idx = torch.topk(sims, k=local_k, dim=1, largest=True, sorted=True)
            idx = idx + start
            if best_scores is None:
                best_scores = sc
                best_indices = idx
            else:
                cat_sc = torch.cat([best_scores, sc], dim=1)
                cat_idx = torch.cat([best_indices, idx], dim=1)
                top_sc, top_pos = torch.topk(cat_sc, k=k_eff, dim=1, largest=True, sorted=True)
                best_scores = top_sc
                best_indices = torch.gather(cat_idx, 1, top_pos)
            del c_t, sims
        del q_t

    s_full_top = best_scores.cpu().numpy().astype(np.float32, copy=False)
    top_idx = best_indices.cpu().numpy().astype(np.int64, copy=False)

    out_rows: List[Dict] = []
    for m in dims:
        m_int = int(m)
        if m_int == d_full:
            taus = np.ones(n_q, dtype=np.float64)
        else:
            taus = np.empty(n_q, dtype=np.float64)
            for i in range(n_q):
                q_m = Q_ord[i, :m_int].astype(np.float32, copy=False)
                q_norm = max(float(np.linalg.norm(q_m)), eps)
                q_hat = q_m / q_norm
                c_m = C_ord[top_idx[i], :m_int].astype(np.float32, copy=False)
                c_norms = np.maximum(np.linalg.norm(c_m, axis=1, keepdims=True), eps)
                c_hat = c_m / c_norms
                s_m_top = c_hat @ q_hat
                taus[i] = _kendall_stat(s_full_top[i], s_m_top)

        mean_tau = float(np.mean(taus))
        std_tau = float(np.std(taus, ddof=1)) if n_q > 1 else 0.0
        se_tau = float(std_tau / math.sqrt(float(n_q))) if n_q > 0 else 0.0
        med_tau = float(np.median(taus))
        out_rows.append({
            "dim": m_int,
            "top_k": k_eff,
            "num_queries": n_q,
            "kendall_tau_mean": mean_tau,
            "kendall_tau_std": std_tau,
            "kendall_tau_se": se_tau,
            "kendall_tau_median": med_tau,
        })
    return out_rows


def write_kendall_markdown(df: pd.DataFrame, model_key: str, top_k: int, md_path: Path) -> str:
    dims = sorted(int(d) for d in df["dim"].unique().tolist())
    d_hdr = " | ".join(str(d) for d in dims)
    n_q = int(df["num_queries"].iloc[0])
    lines: List[str] = [
        f"# TREC-COVID Top-{top_k} Kendall's $\\tau_b$ — {MODEL_DISPLAY_PLAIN[model_key]}",
        "",
        f"Mean per-query Kendall's $\\tau_b$ (± SE) between full-dim and prefix cosine rankings inside each query's full-dim Top-{top_k} candidates ({n_q} queries).",
        "",
        f"| Method | {d_hdr} |",
        "| --- |" + " ---: |" * len(dims),
    ]
    for mk in TRAINED_METHOD_ORDER:
        sub = df[df["method"] == mk].sort_values("dim")
        if sub.empty:
            continue
        cells = [
            f"{float(r.kendall_tau_mean):.4f} ± {float(r.kendall_tau_se):.4f}"
            for r in sub.itertuples(index=False)
        ]
        lines.append(f"| {METHOD_LABELS[mk]['label']} | " + " | ".join(cells) + " |")
    lines.append("")

    lines.extend(["## Resolved Checkpoints", ""])
    src_df = df[["method", "ckpt_source"]].drop_duplicates()
    for mk in TRAINED_METHOD_ORDER:
        sub = src_df[src_df["method"] == mk]
        if not sub.empty:
            lines.append(f"- `{mk}`: `{sub['ckpt_source'].iloc[0]}`")
    lines.append("")

    text = "\n".join(lines)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(text, encoding="utf-8")
    return text


def write_kendall_latex(df: pd.DataFrame, model_key: str, top_k: int, tex_path: Path) -> str:
    dims = sorted(int(d) for d in df["dim"].unique().tolist())
    d_full = dims[-1] if dims else None

    best_by_dim: Dict[int, Optional[float]] = {}
    second_by_dim: Dict[int, Optional[float]] = {}
    for d in dims:
        if d == d_full:
            best_by_dim[d] = None
            second_by_dim[d] = None
            continue
        vals = sorted(
            [float(v) for v in df[df["dim"] == d]["kendall_tau_mean"].tolist()],
            reverse=True,
        )
        best_by_dim[d] = vals[0] if len(vals) >= 1 else None
        second_by_dim[d] = vals[1] if len(vals) >= 2 else None

    col_spec = "l|" + "c" * len(dims)
    d_hdr = " & ".join(str(d) for d in dims)
    tex_lines: List[str] = [
        "% Auto-generated by analysis/run_trec_kendall.py",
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
        sub = df[df["method"] == mk].sort_values("dim")
        if sub.empty:
            continue
        val_map = {int(r.dim): float(r.kendall_tau_mean) for r in sub.itertuples(index=False)}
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
        f"\\caption{{Mean per-query Top-{top_k} Kendall's $\\tau_b$ on TREC-COVID ({MODEL_DISPLAY_PLAIN[model_key]}). \\textbf{{Bold}}: best; \\underline{{underline}}: second best.}}",
        f"\\label{{tab:trec_kendall_top{top_k}}}",
        r"\end{table}",
    ])
    tex_text = "\n".join(tex_lines) + "\n"
    tex_path.parent.mkdir(parents=True, exist_ok=True)
    tex_path.write_text(tex_text, encoding="utf-8")
    return tex_text


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=["bgem3"], choices=["bert", "bgem3", "qwen3"])
    parser.add_argument(
        "--ckpt_root",
        default=None,
        help="Optional root directory with <ckpt_root>/<method>/ checkpoints (overrides canonical resolver)",
    )
    parser.add_argument("--eval_data_dir", default=str(REPO_ROOT / "data" / "mteb"))
    parser.add_argument("--top_k", type=int, default=100)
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
    out_root = Path(args.output_dir)
    if not out_root.is_absolute():
        out_root = REPO_ROOT / out_root
    out_dir = out_root / "trec_kendall"
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt_root: Optional[Path] = None
    if args.ckpt_root:
        ckpt_root = Path(args.ckpt_root).expanduser()
        if not ckpt_root.is_absolute():
            ckpt_root = (REPO_ROOT / ckpt_root).resolve()

    device = torch.device(args.device if (torch.cuda.is_available() or args.device == "cpu") else "cpu")
    query_texts, corpus_texts = _load_treccovid(args.eval_data_dir, args.seed)

    for model_key in args.models:
        rows: List[Dict] = []
        for method_key in TRAINED_METHOD_ORDER:
            if ckpt_root is not None:
                cand = ckpt_root / method_key
                ckpt = cand if _has_checkpoint_files(cand) else None
            else:
                ckpt = resolve_checkpoint(REPO_ROOT, model_key, method_key, require_complete=True)
            if ckpt is None:
                print(f"[WARN] Skipping {model_key}/{method_key}: checkpoint not found!", flush=True)
                continue

            meta_desc = _describe_checkpoint(ckpt, method_key)
            print(f"[KENDALL] {model_key}/{method_key} <- {ckpt} ({meta_desc})", flush=True)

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
            method_rows = _compute_top_k_kendall_tau(Q_full, Q_ord, C_full, C_ord, dims, args.top_k, device)
            for r in method_rows:
                rows.append({
                    "model": model_key,
                    "method": method_key,
                    **r,
                    "ckpt_source": str(ckpt),
                })

            del Q_full, Q_ord, C_full, C_ord
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if not rows:
            print(f"[WARN] No Kendall results generated for model={model_key}.", flush=True)
            continue

        df = pd.DataFrame(rows)
        stem = f"trec_kendall_top{args.top_k}_{model_key}"
        csv_path = out_dir / f"{stem}.csv"
        md_path = out_dir / f"{stem}.md"
        tex_path = out_dir / f"{stem}.tex"
        df.to_csv(csv_path, index=False)
        md_text = write_kendall_markdown(df, model_key, args.top_k, md_path)
        write_kendall_latex(df, model_key, args.top_k, tex_path)
        print(f"Saved Kendall CSV: {csv_path}", flush=True)
        print(f"Saved Kendall MD:  {md_path}", flush=True)
        print(f"Saved Kendall TEX: {tex_path}", flush=True)
        print(f"\n=== TREC-COVID TOP-{args.top_k} KENDALL'S TAU ({model_key}) ===", flush=True)
        print(md_text, flush=True)


if __name__ == "__main__":
    main()
