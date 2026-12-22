"""Analysis 1: Prefix-to-Full Similarity & Neighborhood Fidelity tables (no plotting).

Computes Row-wise Spearman rho(S^(d), S^(m)), Global Pairwise Spearman,
Top-10 Neighbor Recall@10, Cosine Truncation MAE, and Relational KL Divergence (T=0.1)
in IEEE FP32 across all 5 trained methods and exports CSV + Markdown tables.
"""

import argparse
import gc
from pathlib import Path
import sys
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd
from scipy.stats import rankdata

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analysis.constants import METHOD_LABELS, MODEL_DISPLAY_PLAIN, TRAINED_METHOD_ORDER
from analysis.results_io import resolve_checkpoint


def _load_unique_sts_sentences(eval_data_dir: str, num_sentences: int, seed: int) -> List[str]:
    from utils.mteb_data import load_task, offline_mode

    texts: List[str] = []
    seen = set()
    with offline_mode():
        task = load_task(eval_data_dir, "STSBenchmark", splits=["test"], languages=["eng"], seed=seed)
        try:
            ds = task.dataset["test"]
            for col in ("sentence1", "sentence2"):
                if col in ds.column_names:
                    for s in ds[col]:
                        if isinstance(s, str):
                            t = s.strip()
                            if t and t not in seen:
                                seen.add(t)
                                texts.append(t)
        finally:
            task.unload_data()
    rng = np.random.default_rng(seed)
    if len(texts) > num_sentences:
        idx = sorted(rng.choice(len(texts), size=num_sentences, replace=False).tolist())
        texts = [texts[i] for i in idx]
    return texts


def _compute_fidelity_metrics(E_ordered: np.ndarray, dims: Sequence[int], rsd_temp: float = 0.1) -> List[Dict]:
    n, d_full = E_ordered.shape
    mask = ~np.eye(n, dtype=bool)
    iu = np.triu_indices(n, k=1)

    def _norm_sim(X: np.ndarray) -> np.ndarray:
        Xf = X.astype(np.float32, copy=False)
        norms = np.maximum(np.linalg.norm(Xf, axis=1, keepdims=True), 1e-8)
        Xn = Xf / norms
        return Xn @ Xn.T

    def _softmax_rows(S: np.ndarray, temp: float) -> np.ndarray:
        scaled = np.where(mask, S / temp, -1e9)
        scaled = scaled - scaled.max(axis=1, keepdims=True)
        ex = np.where(mask, np.exp(scaled), 0.0)
        return ex / np.maximum(ex.sum(axis=1, keepdims=True), 1e-12)

    S_full = _norm_sim(E_ordered)
    full_off = np.where(mask, S_full, -np.inf)
    top10_full = np.argpartition(-full_off, kth=10, axis=1)[:, :10]
    pair_full_ranks = rankdata(S_full[iu])
    pair_full_centered = pair_full_ranks - pair_full_ranks.mean()
    pair_full_norm = float(np.linalg.norm(pair_full_centered))

    row_full_ranks = np.empty((n, n - 1), dtype=np.float64)
    for i in range(n):
        r = rankdata(S_full[i, mask[i]])
        r -= r.mean()
        row_full_ranks[i] = r / max(np.linalg.norm(r), 1e-12)

    p_full = _softmax_rows(S_full, rsd_temp)
    log_p_full = np.where(mask, np.log(np.maximum(p_full, 1e-12)), 0.0)

    out_rows: List[Dict] = []
    for m in dims:
        if m == d_full:
            out_rows.append(
                {
                    "dim": int(m),
                    "spearman_row": 1.0,
                    "spearman_pair": 1.0,
                    "recall_at_10": 1.0,
                    "cos_mae": 0.0,
                    "rel_kl": 0.0,
                }
            )
            continue
        S_m = _norm_sim(E_ordered[:, :m])

        row_corrs = []
        for i in range(n):
            rm = rankdata(S_m[i, mask[i]])
            rm -= rm.mean()
            row_corrs.append(float(np.dot(row_full_ranks[i], rm / max(np.linalg.norm(rm), 1e-12))))
        spearman_row = float(np.mean(row_corrs))

        pm = rankdata(S_m[iu])
        pm -= pm.mean()
        spearman_pair = float(np.dot(pair_full_centered, pm) / max(pair_full_norm * np.linalg.norm(pm), 1e-12))

        m_off = np.where(mask, S_m, -np.inf)
        top10_m = np.argpartition(-m_off, kth=10, axis=1)[:, :10]
        recall_at_10 = float(np.mean([len(set(top10_full[i]).intersection(top10_m[i])) / 10.0 for i in range(n)]))

        cos_mae = float(np.mean(np.abs(S_full[iu] - S_m[iu])))

        p_m = _softmax_rows(S_m, rsd_temp)
        log_p_m = np.where(mask, np.log(np.maximum(p_m, 1e-12)), 0.0)
        rel_kl = float(np.mean(np.sum(np.where(mask, p_full * (log_p_full - log_p_m), 0.0), axis=1)))

        out_rows.append(
            {
                "dim": int(m),
                "spearman_row": spearman_row,
                "spearman_pair": spearman_pair,
                "recall_at_10": recall_at_10,
                "cos_mae": cos_mae,
                "rel_kl": rel_kl,
            }
        )
    return out_rows


def _encode_checkpoint_ordered(ckpt_dir: Path, method_key: str, texts: List[str], args) -> tuple[np.ndarray, List[int]]:
    import torch
    from transformers import AutoModel, AutoTokenizer

    from utils.pooling import mean_pooling

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    amp_enabled = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (amp_enabled and torch.cuda.is_bf16_supported()) else torch.float16

    if method_key == "flag_mrl" and (ckpt_dir / "flagmrl3_config.json").is_file():
        from FlagMRL3.model import FlagMRL3TextModel

        model = FlagMRL3TextModel.from_pretrained(ckpt_dir).to(device).eval()
        hidden = model.config.hidden_size
        U = model.basis.U.detach().float()
        project_fn = lambda h: h.float() @ U
    elif method_key == "spec_mrl" and (ckpt_dir / "spec_config.json").is_file():
        from SpecMRL.model import SpecTextModel

        model = SpecTextModel.from_pretrained(ckpt_dir).to(device).eval()
        hidden = model.config.hidden_size
        project_fn = lambda h: model.project_sentence_embeddings(h)
    else:
        model = AutoModel.from_pretrained(
            str(ckpt_dir), local_files_only=True, trust_remote_code=True, use_kernels=False
        ).to(device).eval()
        hidden = model.config.hidden_size
        project_fn = lambda h: h.float()

    tokenizer = AutoTokenizer.from_pretrained(str(ckpt_dir), local_files_only=True, trust_remote_code=True)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token

    chunks = []
    with torch.inference_mode():
        for start in range(0, len(texts), args.eval_batch_size):
            batch_texts = texts[start : start + args.eval_batch_size]
            feats = tokenizer(
                batch_texts, padding=True, truncation=True, max_length=args.eval_max_length, return_tensors="pt"
            )
            feats = {k: v.to(device) for k, v in feats.items()}
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                out = model(**feats, return_dict=True)
                pooled = mean_pooling(out.last_hidden_state, feats.get("attention_mask"))
            chunks.append(project_fn(pooled).cpu().numpy())

    dims = [d for d in (16, 32, 64, 128, 256, 512) if d < hidden] + [hidden]
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return np.concatenate(chunks, axis=0), dims


def write_fidelity_markdown(df: pd.DataFrame, model_key: str, md_path: Path) -> str:
    dims = sorted(int(d) for d in df["dim"].unique().tolist())
    d_hdr = " | ".join(str(d) for d in dims)
    metric_specs = [
        ("spearman_row", "Row-wise Spearman rho(S^(d), S^(m)) [higher = better]"),
        ("spearman_pair", "Global Pairwise Spearman rho(S^(d), S^(m)) [higher = better]"),
        ("recall_at_10", "Top-10 Neighbor Recall@10 [higher = better]"),
        ("cos_mae", "All-Pairs Cosine Truncation MAE [lower = better]"),
        ("rel_kl", "Relational KL Divergence (T=0.1) [lower = better]"),
    ]
    lines: List[str] = [f"# Similarity & Neighborhood Fidelity — {MODEL_DISPLAY_PLAIN[model_key]}", ""]
    for col, title in metric_specs:
        if col not in df.columns:
            continue
        lines.append(f"## {title}")
        lines.append(f"| Method | {d_hdr} |")
        lines.append("| --- |" + " ---: |" * len(dims))
        for mk in TRAINED_METHOD_ORDER:
            sub = df[df["method"] == mk].sort_values("dim")
            if sub.empty:
                continue
            vals = [f"{float(v):.4f}" for v in sub[col].tolist()]
            lines.append(f"| {METHOD_LABELS[mk]['label']} | " + " | ".join(vals) + " |")
        lines.append("")
    text = "\n".join(lines)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(text, encoding="utf-8")
    return text


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=["bgem3"], choices=["bert", "bgem3", "qwen3"])
    parser.add_argument("--eval_data_dir", default=str(REPO_ROOT / "data" / "mteb"))
    parser.add_argument("--num_sentences", type=int, default=1024)
    parser.add_argument("--eval_batch_size", type=int, default=256)
    parser.add_argument("--eval_max_length", type=int, default=256)
    parser.add_argument("--rsd_temp", type=float, default=0.1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", default="paper_analysis")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    out_root = Path(args.output_dir)
    if not out_root.is_absolute():
        out_root = REPO_ROOT / out_root
    fid_dir = out_root / "similarity_fidelity"

    for model_key in args.models:
        texts = _load_unique_sts_sentences(args.eval_data_dir, args.num_sentences, args.seed)
        rows: List[Dict] = []
        for method_key in TRAINED_METHOD_ORDER:
            ckpt = resolve_checkpoint(REPO_ROOT, model_key, method_key)
            if ckpt is None:
                print(f"[SKIP] {model_key}/{method_key}: checkpoint not found")
                continue
            print(f"[FIDELITY] {model_key}/{method_key} <- {ckpt} (n={len(texts)})")
            E_ord, dims = _encode_checkpoint_ordered(ckpt, method_key, texts, args)
            for r in _compute_fidelity_metrics(E_ord, dims, rsd_temp=args.rsd_temp):
                rows.append({"model": model_key, "method": method_key, **r})
        fid_dir.mkdir(parents=True, exist_ok=True)
        df = pd.DataFrame(rows)
        csv_path = fid_dir / f"fidelity_{model_key}.csv"
        md_path = fid_dir / f"fidelity_{model_key}.md"
        df.to_csv(csv_path, index=False)
        md_text = write_fidelity_markdown(df, model_key, md_path)
        print(f"Saved fidelity CSV: {csv_path}", flush=True)
        print(f"Saved fidelity MD:  {md_path}", flush=True)
        print(f"\n=== SIMILARITY FIDELITY ({model_key}) ===", flush=True)
        print(md_text, flush=True)


if __name__ == "__main__":
    main()
