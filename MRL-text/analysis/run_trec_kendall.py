"""Analysis: Top-K Kendall's tau Ranking Preservation on MTEB Retrieval Tasks.

Measures per-query Kendall's tau_b rank correlation between full-dimensional
cosine similarities and truncated-prefix cosine similarities inside each
query's Top-K (e.g., Top-50 and Top-100) full-dimensional candidate documents.

Supports TRECCOVID (default, preserving legacy output paths) as well as
QuoraRetrieval, ArguAna, and other locally prepared MTEB retrieval tasks.

Outputs:
  - TRECCOVID: <output_dir>/trec_kendall/trec_kendall_top<k>_<model_key>.{csv,md,tex}
  - Others:    <output_dir>/retrieval_kendall/<slug>_kendall_top<k>_<model_key>.{csv,md,tex}
"""

import argparse
import gc
import json
import math
from pathlib import Path
import re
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


def _task_slug(task_name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", task_name.lower()).strip("_")


def _task_display_title(task_name: str) -> str:
    return "TREC-COVID" if task_name == "TRECCOVID" else task_name


def _task_output_spec(out_root: Path, task_name: str, top_k: int, model_key: str) -> Tuple[Path, str]:
    if task_name == "TRECCOVID":
        return out_root / "trec_kendall", f"trec_kendall_top{top_k}_{model_key}"
    slug = _task_slug(task_name)
    return out_root / "retrieval_kendall", f"{slug}_kendall_top{top_k}_{model_key}"


def _extract_retrieval_split(dataset, task_name: str) -> Dict:
    """Handle both flat task.dataset['test'] and subset-nested task.dataset[subset]['test']."""
    if isinstance(dataset, dict):
        if "test" in dataset and isinstance(dataset["test"], dict):
            if "queries" in dataset["test"] and "corpus" in dataset["test"]:
                return dataset["test"]
        for val in dataset.values():
            if isinstance(val, dict) and "test" in val and isinstance(val["test"], dict):
                if "queries" in val["test"] and "corpus" in val["test"]:
                    return val["test"]
    raise ValueError(f"Could not locate 'queries' and 'corpus' in {task_name} test split.")


def _extract_id_column(dataset_obj) -> Optional[Sequence]:
    cols = set(dataset_obj.column_names)
    if "id" in cols:
        return dataset_obj["id"]
    if "_id" in cols:
        return dataset_obj["_id"]
    return None


def _extract_queries_with_ids(queries, task_name: str) -> Tuple[List[Optional[str]], List[str]]:
    ids: List[Optional[str]] = []
    texts: List[str] = []
    if hasattr(queries, "column_names"):
        cols = set(queries.column_names)
        if "text" not in cols:
            raise ValueError(f"{task_name} queries Dataset is missing 'text' column.")
        raw_texts = queries["text"]
        raw_ids = _extract_id_column(queries)
        if raw_ids is not None:
            for qid, t in zip(raw_ids, raw_texts):
                s = str(t).strip() if t is not None else ""
                if s:
                    ids.append(str(qid) if qid is not None else None)
                    texts.append(s)
        else:
            for t in raw_texts:
                s = str(t).strip() if t is not None else ""
                if s:
                    ids.append(None)
                    texts.append(s)
    elif isinstance(queries, dict):
        for qid, val in queries.items():
            if isinstance(val, str):
                s = val.strip()
            elif isinstance(val, dict):
                s = str(val.get("text", "") or "").strip()
            else:
                s = ""
            if s:
                ids.append(str(qid) if qid is not None else None)
                texts.append(s)
    else:
        raise TypeError(f"Unsupported queries container: {type(queries).__name__}")
    return ids, texts


def _extract_corpus_with_ids(corpus, task_name: str) -> Tuple[List[Optional[str]], List[str]]:
    ids: List[Optional[str]] = []
    texts: List[str] = []
    if hasattr(corpus, "column_names"):
        cols = set(corpus.column_names)
        if "text" not in cols:
            raise ValueError(f"{task_name} corpus Dataset is missing 'text' column.")
        raw_texts = corpus["text"]
        raw_titles = corpus["title"] if "title" in cols else None
        raw_ids = _extract_id_column(corpus)
        n_rows = len(raw_texts)
        for idx in range(n_rows):
            title = raw_titles[idx] if raw_titles is not None else None
            text = raw_texts[idx]
            h = str(title).strip() if title is not None else ""
            t = str(text).strip() if text is not None else ""
            combined = f"{h} {t}".strip() if h else t
            if combined:
                cid = raw_ids[idx] if raw_ids is not None else None
                ids.append(str(cid) if cid is not None else None)
                texts.append(combined)
    elif isinstance(corpus, dict):
        for cid, val in corpus.items():
            if isinstance(val, str):
                combined = val.strip()
            elif isinstance(val, dict):
                h = str(val.get("title", "") or "").strip()
                t = str(val.get("text", "") or "").strip()
                combined = f"{h} {t}".strip() if h else t
            else:
                combined = ""
            if combined:
                ids.append(str(cid) if cid is not None else None)
                texts.append(combined)
    else:
        raise TypeError(f"Unsupported corpus container: {type(corpus).__name__}")
    return ids, texts


def _load_retrieval_task(
    eval_data_dir: str,
    task_name: str,
    seed: int,
    max_queries: int = 0,
) -> Tuple[List[str], List[str], List[Optional[int]]]:
    from utils.mteb_data import load_task, offline_mode

    with offline_mode():
        task = load_task(eval_data_dir, task_name, splits=["test"], languages=["eng"], seed=seed)
        try:
            split_data = _extract_retrieval_split(task.dataset, task_name)
            query_ids, query_texts = _extract_queries_with_ids(split_data["queries"], task_name)
            corpus_ids, corpus_texts = _extract_corpus_with_ids(split_data["corpus"], task_name)
        finally:
            task.unload_data()

    if not query_texts or not corpus_texts:
        raise ValueError(f"Loaded empty {task_name} queries or corpus.")

    total_queries = len(query_texts)
    if max_queries > 0 and total_queries > max_queries:
        rng = np.random.default_rng(seed)
        keep_idx = sorted(rng.choice(total_queries, size=max_queries, replace=False).tolist())
        query_ids = [query_ids[i] for i in keep_idx]
        query_texts = [query_texts[i] for i in keep_idx]

    corpus_id_to_idx: Dict[str, int] = {}
    for idx, cid in enumerate(corpus_ids):
        if cid is not None and cid not in corpus_id_to_idx:
            corpus_id_to_idx[cid] = idx

    exclude_corpus_idx: List[Optional[int]] = [
        corpus_id_to_idx.get(qid) if qid is not None else None
        for qid in query_ids
    ]
    n_excluded = sum(1 for x in exclude_corpus_idx if x is not None)

    q_info = f"{len(query_texts)}" if len(query_texts) == total_queries else f"{len(query_texts)}/{total_queries}"
    print(f"[DATA] {task_name}: {q_info} queries | {len(corpus_texts)} corpus passages", flush=True)
    if n_excluded > 0:
        print(
            f"[DATA] {task_name}: masking {n_excluded} identical query-corpus ID self-matches "
            "(ignore_identical_ids=True).",
            flush=True,
        )
    return query_texts, corpus_texts, exclude_corpus_idx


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
    """Encode texts once in length-sorted batches, returning (E_full, E_ordered) in FP32.

    For non-flag_mrl modes, E_full and E_ordered are identical and share one buffer
    to avoid duplicating large corpus matrices (e.g. 523k x 1024) in host RAM.
    """
    import torch

    from utils.pooling import mean_pooling

    amp_enabled = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (amp_enabled and torch.cuda.is_bf16_supported()) else torch.float16
    non_blocking = device.type == "cuda"

    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    need_separate_full = mode == "flag_mrl"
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
                    full_b = None
                    ord_b = proj_b
                else:
                    full_b = None
                    ord_b = pooled_f32
            if need_separate_full and full_b is not None:
                full_chunks.append(full_b.cpu().numpy().astype(np.float32, copy=False))
            ord_chunks.append(ord_b.cpu().numpy().astype(np.float32, copy=False))

    inv = np.empty(len(order), dtype=np.int64)
    inv[np.asarray(order, dtype=np.int64)] = np.arange(len(order), dtype=np.int64)
    ord_arr = np.concatenate(ord_chunks, axis=0)[inv]
    if need_separate_full:
        full_arr = np.concatenate(full_chunks, axis=0)[inv]
        return full_arr, ord_arr
    return ord_arr, ord_arr


def _kendall_stat(x: np.ndarray, y: np.ndarray) -> float:
    res = kendalltau(x, y)
    val = res.statistic if hasattr(res, "statistic") else res[0]
    val_f = float(val)
    return 0.0 if math.isnan(val_f) else val_f


def _compute_top_ks_kendall_tau(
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
    """Compute per-query Kendall's tau_b inside full-dim Top-K candidates for multiple K values.

    Uses 2D chunking over both queries and corpus passages in FP32 to stay within
    GPU memory limits even on large corpora (e.g. 10k queries x 523k QuoraRetrieval docs).
    """
    import torch
    import torch.nn.functional as F

    n_q = int(Q_full.shape[0])
    n_c, d_full = int(C_full.shape[0]), int(C_full.shape[1])
    any_excluded = exclude_corpus_idx is not None and any(x is not None for x in exclude_corpus_idx)
    max_valid_c = n_c - (1 if any_excluded else 0)

    eff_top_ks = sorted(set(min(int(k), max_valid_c) for k in top_ks))
    if not eff_top_ks or eff_top_ks[0] < 2:
        raise ValueError(f"top_ks must yield at least 2 valid candidates, got eff_top_ks={eff_top_ks}.")
    k_max = eff_top_ks[-1]

    q_bs = max(1, int(q_chunk_size))
    c_bs = max(1, int(c_chunk_size))

    s_full_top = np.empty((n_q, k_max), dtype=np.float32)
    top_idx = np.empty((n_q, k_max), dtype=np.int64)

    with torch.inference_mode(), torch.autocast(device_type=device.type, enabled=False):
        for q_start in range(0, n_q, q_bs):
            q_end = min(q_start + q_bs, n_q)
            q_t = F.normalize(
                torch.from_numpy(Q_full[q_start:q_end]).to(device=device, dtype=torch.float32),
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
                c_t = F.normalize(
                    torch.from_numpy(C_full[c_start:c_end]).to(device=device, dtype=torch.float32),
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
            s_full_top[q_start:q_end] = s_chunk
            top_idx[q_start:q_end] = idx_chunk
            del q_t, best_scores, best_indices

    out_by_k: Dict[int, List[Dict]] = {k: [] for k in eff_top_ks}
    for m in dims:
        m_int = int(m)
        if m_int == d_full:
            for k in eff_top_ks:
                out_by_k[k].append({
                    "dim": m_int,
                    "top_k": k,
                    "num_queries": n_q,
                    "kendall_tau_mean": 1.0,
                    "kendall_tau_std": 0.0,
                    "kendall_tau_se": 0.0,
                    "kendall_tau_median": 1.0,
                })
            continue

        taus_by_k: Dict[int, np.ndarray] = {k: np.empty(n_q, dtype=np.float64) for k in eff_top_ks}
        for i in range(n_q):
            q_m = Q_ord[i, :m_int].astype(np.float32, copy=False)
            q_norm = max(float(np.linalg.norm(q_m)), eps)
            q_hat = q_m / q_norm
            c_m = C_ord[top_idx[i], :m_int].astype(np.float32, copy=False)
            c_norms = np.maximum(np.linalg.norm(c_m, axis=1, keepdims=True), eps)
            c_hat = c_m / c_norms
            s_m_max = c_hat @ q_hat
            s_f_max = s_full_top[i]
            for k in eff_top_ks:
                taus_by_k[k][i] = _kendall_stat(s_f_max[:k], s_m_max[:k])

        for k in eff_top_ks:
            taus = taus_by_k[k]
            mean_tau = float(np.mean(taus))
            std_tau = float(np.std(taus, ddof=1)) if n_q > 1 else 0.0
            se_tau = float(std_tau / math.sqrt(float(n_q))) if n_q > 0 else 0.0
            med_tau = float(np.median(taus))
            out_by_k[k].append({
                "dim": m_int,
                "top_k": k,
                "num_queries": n_q,
                "kendall_tau_mean": mean_tau,
                "kendall_tau_std": std_tau,
                "kendall_tau_se": se_tau,
                "kendall_tau_median": med_tau,
            })

    return out_by_k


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
    """Single-K convenience wrapper preserving backward compatibility."""
    res = _compute_top_ks_kendall_tau(
        Q_full,
        Q_ord,
        C_full,
        C_ord,
        dims,
        [top_k],
        device,
        c_chunk_size=chunk_size,
        eps=eps,
    )
    k_only = next(iter(res))
    return res[k_only]


def write_kendall_markdown(
    df: pd.DataFrame,
    model_key: str,
    top_k: int,
    md_path: Path,
    task_name: str = "TRECCOVID",
) -> str:
    dims = sorted(int(d) for d in df["dim"].unique().tolist())
    d_hdr = " | ".join(str(d) for d in dims)
    n_q = int(df["num_queries"].iloc[0])
    title = _task_display_title(task_name)
    present_methods = set(df["method"].unique().tolist())
    lines: List[str] = [
        f"# {title} Top-{top_k} Kendall's $\\tau_b$ — {MODEL_DISPLAY_PLAIN[model_key]}",
        "",
        f"Mean per-query Kendall's $\\tau_b$ (± SE) between full-dim and prefix cosine rankings inside each query's full-dim Top-{top_k} candidates ({n_q} queries).",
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
            f"{float(r.kendall_tau_mean):.4f} ± {float(r.kendall_tau_se):.4f}"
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


def write_kendall_latex(
    df: pd.DataFrame,
    model_key: str,
    top_k: int,
    tex_path: Path,
    task_name: str = "TRECCOVID",
) -> str:
    dims = sorted(int(d) for d in df["dim"].unique().tolist())
    d_full = dims[-1] if dims else None
    title = _task_display_title(task_name)
    label_slug = "trec" if task_name == "TRECCOVID" else _task_slug(task_name)
    present_methods = set(df["method"].unique().tolist())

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
        if mk not in present_methods:
            continue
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
        f"\\caption{{Mean per-query Top-{top_k} Kendall's $\\tau_b$ on {title} ({MODEL_DISPLAY_PLAIN[model_key]}). \\textbf{{Bold}}: best; \\underline{{underline}}: second best.}}",
        f"\\label{{tab:{label_slug}_kendall_top{top_k}}}",
        r"\end{table}",
    ])
    tex_text = "\n".join(tex_lines) + "\n"
    tex_path.parent.mkdir(parents=True, exist_ok=True)
    tex_path.write_text(tex_text, encoding="utf-8")
    return tex_text


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="TRECCOVID", help="Prepared MTEB retrieval task name (e.g. TRECCOVID, QuoraRetrieval)")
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
    parser.add_argument("--top_k", type=int, default=100, help="Single Top-K cutoff (used when --top_ks is omitted)")
    parser.add_argument("--top_ks", nargs="+", type=int, default=None, help="One or more Top-K cutoffs (e.g. --top_ks 50 100)")
    parser.add_argument("--max_queries", type=int, default=0, help="Optional deterministic query subsample size (0 = all queries)")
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
    top_ks = sorted(set(int(k) for k in args.top_ks)) if args.top_ks else [int(args.top_k)]
    if not top_ks or any(k < 2 for k in top_ks):
        raise ValueError(f"All Top-K cutoffs must be >= 2, got {top_ks}.")
    selected_methods = [m for m in TRAINED_METHOD_ORDER if m in args.methods]

    out_root = Path(args.output_dir)
    if not out_root.is_absolute():
        out_root = REPO_ROOT / out_root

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
            print(f"[KENDALL] {args.task} | {model_key}/{method_key} <- {ckpt} ({meta_desc})", flush=True)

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
            res_by_k = _compute_top_ks_kendall_tau(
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
            print(f"[WARN] No Kendall results generated for task={args.task}, model={model_key}.", flush=True)
            continue

        for k_val in sorted(rows_by_k):
            df = pd.DataFrame(rows_by_k[k_val])
            out_dir, stem = _task_output_spec(out_root, args.task, k_val, model_key)
            out_dir.mkdir(parents=True, exist_ok=True)
            csv_path = out_dir / f"{stem}.csv"
            md_path = out_dir / f"{stem}.md"
            tex_path = out_dir / f"{stem}.tex"
            df.to_csv(csv_path, index=False)
            md_text = write_kendall_markdown(df, model_key, k_val, md_path, task_name=args.task)
            write_kendall_latex(df, model_key, k_val, tex_path, task_name=args.task)
            print(f"Saved Kendall CSV: {csv_path}", flush=True)
            print(f"Saved Kendall MD:  {md_path}", flush=True)
            print(f"Saved Kendall TEX: {tex_path}", flush=True)
            print(f"\n=== {title.upper()} TOP-{k_val} KENDALL'S TAU ({model_key}) ===", flush=True)
            print(md_text, flush=True)


if __name__ == "__main__":
    main()
