"""Analysis 1: Prefix-to-Full Spearman Fidelity across ALL 6 STS Tasks.

Computes ONLY pairwise Spearman rank correlation rho(s^(d), s^(m)) between
full-dimensional cosine similarities and truncated-prefix cosine similarities
over ALL test pairs of every STS task in STS_TASKS, using the exact canonical
evaluated checkpoints.

Outputs under <output_dir>/similarity_fidelity/:
  - fidelity_<model_key>.csv
  - fidelity_<model_key>.md
  - fidelity_<model_key>.tex
"""

import argparse
import gc
import json
from pathlib import Path
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analysis.constants import (
    METHOD_LABELS,
    MODEL_DISPLAY_PLAIN,
    STS_TASKS,
    TASK_SHORT_NAMES,
    TRAINED_METHOD_ORDER,
)
from analysis.results_io import resolve_checkpoint


def _extract_pairs_from_split(ds) -> List[Tuple[str, str]]:
    """Extract all valid (sentence1, sentence2) pairs from a HuggingFace Dataset split."""
    if not hasattr(ds, "column_names"):
        return []
    cols = set(ds.column_names)
    if "sentence1" not in cols or "sentence2" not in cols:
        return []
    pairs: List[Tuple[str, str]] = []
    for s1, s2 in zip(ds["sentence1"], ds["sentence2"]):
        if isinstance(s1, str) and isinstance(s2, str):
            t1 = s1.strip()
            t2 = s2.strip()
            if t1 and t2:
                pairs.append((t1, t2))
    return pairs


def _extract_sts_dataset_pairs(dataset) -> List[Tuple[str, str]]:
    """Handle both task.dataset['test'] and subset-nested task.dataset[subset]['test']."""
    if isinstance(dataset, dict) and "test" in dataset:
        pairs = _extract_pairs_from_split(dataset["test"])
        if pairs:
            return pairs
    all_pairs: List[Tuple[str, str]] = []
    if isinstance(dataset, dict):
        for val in dataset.values():
            if isinstance(val, dict) and "test" in val:
                all_pairs.extend(_extract_pairs_from_split(val["test"]))
    return all_pairs


def _load_all_sts_task_pairs(
    eval_data_dir: str,
    seed: int,
    tasks: Sequence[str] = STS_TASKS,
) -> Tuple[List[str], Dict[str, Tuple[np.ndarray, np.ndarray]]]:
    """Load ALL test pairs across all STS tasks and deduplicate unique sentences once."""
    from utils.mteb_data import load_task, offline_mode

    text_to_idx: Dict[str, int] = {}
    unique_texts: List[str] = []
    task_indices: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    def _intern(text: str) -> int:
        idx = text_to_idx.get(text)
        if idx is None:
            idx = len(unique_texts)
            text_to_idx[text] = idx
            unique_texts.append(text)
        return idx

    with offline_mode():
        for task_name in tasks:
            task = load_task(eval_data_dir, task_name, splits=["test"], languages=["eng"], seed=seed)
            try:
                pairs = _extract_sts_dataset_pairs(task.dataset)
                if not pairs:
                    raise ValueError(f"No valid (sentence1, sentence2) test pairs found for task '{task_name}'.")
                i1 = np.empty(len(pairs), dtype=np.int64)
                i2 = np.empty(len(pairs), dtype=np.int64)
                for p_idx, (t1, t2) in enumerate(pairs):
                    i1[p_idx] = _intern(t1)
                    i2[p_idx] = _intern(t2)
                task_indices[task_name] = (i1, i2)
                print(f"[DATA] {task_name}: {len(pairs)} test pairs", flush=True)
            finally:
                task.unload_data()

    print(f"[DATA] Total unique sentences across {len(task_indices)} STS tasks: {len(unique_texts)}", flush=True)
    return unique_texts, task_indices


def _spearman_stat(x: np.ndarray, y: np.ndarray) -> float:
    """Compute Spearman rank correlation compatible across SciPy versions."""
    res = spearmanr(x, y)
    val = res.statistic if hasattr(res, "statistic") else res[0]
    return float(val)


def _cosine_pairs(E: np.ndarray, idx1: np.ndarray, idx2: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Compute exact FP32 pairwise cosine similarities for index arrays (idx1, idx2)."""
    e1 = E[idx1].astype(np.float32, copy=False)
    e2 = E[idx2].astype(np.float32, copy=False)
    n1 = np.maximum(np.linalg.norm(e1, axis=1), eps)
    n2 = np.maximum(np.linalg.norm(e2, axis=1), eps)
    dots = np.sum(e1 * e2, axis=1, dtype=np.float32)
    return dots / (n1 * n2)


def _compute_spearman_for_task(
    E_full: np.ndarray,
    E_ordered: np.ndarray,
    idx1: np.ndarray,
    idx2: np.ndarray,
    dims: Sequence[int],
) -> List[Dict]:
    """Compute ONLY Spearman rho(s^(d), s^(m)) across dims for one STS task."""
    d_full = E_full.shape[1]
    s_full = _cosine_pairs(E_full, idx1, idx2)
    out: List[Dict] = []
    for m in dims:
        if m == d_full:
            rho = 1.0
        else:
            s_m = _cosine_pairs(E_ordered[:, :m], idx1, idx2)
            rho = _spearman_stat(s_full, s_m)
        out.append({"dim": int(m), "spearman": rho})
    return out


def _describe_checkpoint(ckpt_dir: Path, method_key: str) -> str:
    """Return a concise metadata string to confirm the exact canonical checkpoint."""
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
        cfg_path = ckpt_dir / "spec_config.json"
        if cfg_path.is_file():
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


def _encode_unique_texts(
    ckpt_dir: Path,
    method_key: str,
    texts: List[str],
    args,
) -> Tuple[np.ndarray, np.ndarray, List[int]]:
    """Encode unique sentences once in length-sorted batches (matching MatryoshkaEncoder).

    Returns (E_full, E_ordered, dims) in IEEE FP32.
    For FlagMRL (NOMAD), E_full is the raw pooled embedding (exact Pi_K = I_d invariance),
    and E_ordered is E_full @ U.
    For SpecMRL, both E_full and E_ordered use project_sentence_embeddings.
    For MRL/ESE/MIPIC, both E_full and E_ordered are the raw pooled embedding.
    """
    import torch
    from transformers import AutoModel, AutoTokenizer

    from utils.pooling import mean_pooling

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    amp_enabled = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (amp_enabled and torch.cuda.is_bf16_supported()) else torch.float16

    if method_key == "flag_mrl" and (ckpt_dir / "flagmrl3_config.json").is_file():
        from FlagMRL3.model import FlagMRL3TextModel

        model = FlagMRL3TextModel.from_pretrained(ckpt_dir).to(device=device, dtype=torch.float32).eval()
        if hasattr(model.config, "use_cache"):
            model.config.use_cache = False
        hidden = model.config.hidden_size
        U_mat = model.basis.U.detach().to(device=device, dtype=torch.float32)
        mode = "flag_mrl"
    elif method_key == "spec_mrl" and (ckpt_dir / "spec_config.json").is_file():
        from SpecMRL.model import SpecTextModel

        model = SpecTextModel.from_pretrained(ckpt_dir).to(device=device, dtype=torch.float32).eval()
        if hasattr(model.config, "use_cache"):
            model.config.use_cache = False
        hidden = model.config.hidden_size
        mode = "spec_mrl"
    else:
        model = AutoModel.from_pretrained(
            str(ckpt_dir),
            local_files_only=True,
            trust_remote_code=True,
            use_kernels=False,
        ).to(device=device, dtype=torch.float32).eval()
        if hasattr(model.config, "use_cache"):
            model.config.use_cache = False
        hidden = model.config.hidden_size
        mode = "canonical"

    tokenizer = AutoTokenizer.from_pretrained(str(ckpt_dir), local_files_only=True, trust_remote_code=True)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token

    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    raw_chunks: List[np.ndarray] = []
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
            feats = {k: v.to(device, non_blocking=(device.type == "cuda")) for k, v in feats.items()}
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
            raw_chunks.append(full_b.cpu().numpy())
            ord_chunks.append(ord_b.cpu().numpy())

    inv = np.empty(len(order), dtype=np.int64)
    inv[np.asarray(order, dtype=np.int64)] = np.arange(len(order), dtype=np.int64)

    E_full = np.concatenate(raw_chunks, axis=0)[inv]
    E_ordered = np.concatenate(ord_chunks, axis=0)[inv]
    dims = [d for d in (16, 32, 64, 128, 256, 512) if d < hidden] + [hidden]

    del model
    if mode == "flag_mrl":
        del U_mat
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return E_full, E_ordered, dims


def write_fidelity_markdown(df: pd.DataFrame, model_key: str, md_path: Path) -> str:
    dims = sorted(int(d) for d in df["dim"].unique().tolist())
    d_hdr = " | ".join(str(d) for d in dims)
    lines: List[str] = [
        f"# Truncation vs. Full-Dim Spearman Fidelity — {MODEL_DISPLAY_PLAIN[model_key]}",
        "",
        "Metric: Pairwise Spearman rank correlation $\\rho(s^{(d)}, s^{(m)})$ over ALL test pairs of each STS task.",
        "",
        "## Mean across All 6 STS Tasks",
        f"| Method | {d_hdr} |",
        "| --- |" + " ---: |" * len(dims),
    ]
    mean_df = df[df["task"] == "Mean"]
    for mk in TRAINED_METHOD_ORDER:
        sub = mean_df[mean_df["method"] == mk].sort_values("dim")
        if sub.empty:
            continue
        vals = [f"{float(v):.4f}" for v in sub["spearman"].tolist()]
        lines.append(f"| {METHOD_LABELS[mk]['label']} | " + " | ".join(vals) + " |")
    lines.append("")

    for task_name in STS_TASKS:
        tdf = df[df["task"] == task_name]
        if tdf.empty:
            continue
        num_pairs = int(tdf["num_pairs"].iloc[0])
        short = TASK_SHORT_NAMES.get(task_name, task_name)
        lines.extend([
            f"## {short} ({task_name}, {num_pairs} pairs)",
            f"| Method | {d_hdr} |",
            "| --- |" + " ---: |" * len(dims),
        ])
        for mk in TRAINED_METHOD_ORDER:
            sub = tdf[tdf["method"] == mk].sort_values("dim")
            if sub.empty:
                continue
            vals = [f"{float(v):.4f}" for v in sub["spearman"].tolist()]
            lines.append(f"| {METHOD_LABELS[mk]['label']} | " + " | ".join(vals) + " |")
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


def write_fidelity_latex(df: pd.DataFrame, model_key: str, tex_path: Path) -> str:
    dims = sorted(int(d) for d in df["dim"].unique().tolist())
    mean_df = df[df["task"] == "Mean"]
    d_full = dims[-1] if dims else None

    # Precompute best and second-best per compressed dimension
    best_by_dim: Dict[int, Optional[float]] = {}
    second_by_dim: Dict[int, Optional[float]] = {}
    for d in dims:
        if d == d_full:
            best_by_dim[d] = None
            second_by_dim[d] = None
            continue
        vals = sorted(
            [float(v) for v in mean_df[mean_df["dim"] == d]["spearman"].tolist()],
            reverse=True,
        )
        best_by_dim[d] = vals[0] if len(vals) >= 1 else None
        second_by_dim[d] = vals[1] if len(vals) >= 2 else None

    col_spec = "l|" + "c" * len(dims)
    d_hdr = " & ".join(str(d) for d in dims)
    tex_lines: List[str] = [
        "% Auto-generated by analysis/run_similarity_fidelity.py",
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
        sub = mean_df[mean_df["method"] == mk].sort_values("dim")
        if sub.empty:
            continue
        val_map = {int(r.dim): float(r.spearman) for r in sub.itertuples(index=False)}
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
        f"\\caption{{Mean pairwise Spearman $\\rho(s^{{(d)}}, s^{{(m)}})$ across all 6 STS tasks on {MODEL_DISPLAY_PLAIN[model_key]}. \\textbf{{Bold}}: best; \\underline{{underline}}: second best.}}",
        r"\label{tab:fidelity_sts_spearman}",
        r"\end{table}",
    ])
    tex_text = "\n".join(tex_lines) + "\n"
    tex_path.parent.mkdir(parents=True, exist_ok=True)
    tex_path.write_text(tex_text, encoding="utf-8")
    return tex_text


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=["bgem3"], choices=["bert", "bgem3", "qwen3"])
    parser.add_argument("--eval_data_dir", default=str(REPO_ROOT / "data" / "mteb"))
    parser.add_argument("--eval_batch_size", type=int, default=512)
    parser.add_argument("--eval_max_length", type=int, default=256)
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
    fid_dir.mkdir(parents=True, exist_ok=True)

    unique_texts, task_indices = _load_all_sts_task_pairs(args.eval_data_dir, args.seed, STS_TASKS)

    for model_key in args.models:
        rows: List[Dict] = []
        for method_key in TRAINED_METHOD_ORDER:
            ckpt = resolve_checkpoint(REPO_ROOT, model_key, method_key, require_complete=True)
            if ckpt is None:
                print(
                    f"[WARN] Skipping {model_key}/{method_key}: no complete evaluated checkpoint found!",
                    flush=True,
                )
                continue
            meta_desc = _describe_checkpoint(ckpt, method_key)
            print(f"[FIDELITY] {model_key}/{method_key} <- {ckpt} ({meta_desc})", flush=True)
            E_full, E_ord, dims = _encode_unique_texts(ckpt, method_key, unique_texts, args)

            per_dim_rhos: Dict[int, List[float]] = {int(d): [] for d in dims}
            total_pairs = 0
            for task_name in STS_TASKS:
                if task_name not in task_indices:
                    continue
                idx1, idx2 = task_indices[task_name]
                n_pairs = int(len(idx1))
                total_pairs += n_pairs
                task_rows = _compute_spearman_for_task(E_full, E_ord, idx1, idx2, dims)
                for r in task_rows:
                    per_dim_rhos[int(r["dim"])].append(float(r["spearman"]))
                    rows.append({
                        "model": model_key,
                        "method": method_key,
                        "task": task_name,
                        "num_pairs": n_pairs,
                        "dim": int(r["dim"]),
                        "spearman": float(r["spearman"]),
                        "ckpt_source": str(ckpt),
                    })

            for d in dims:
                vals = per_dim_rhos[int(d)]
                rows.append({
                    "model": model_key,
                    "method": method_key,
                    "task": "Mean",
                    "num_pairs": total_pairs,
                    "dim": int(d),
                    "spearman": float(np.mean(vals)) if vals else float("nan"),
                    "ckpt_source": str(ckpt),
                })

        if not rows:
            print(f"[WARN] No results generated for model={model_key}.", flush=True)
            continue

        df = pd.DataFrame(rows)
        csv_path = fid_dir / f"fidelity_{model_key}.csv"
        md_path = fid_dir / f"fidelity_{model_key}.md"
        tex_path = fid_dir / f"fidelity_{model_key}.tex"
        df.to_csv(csv_path, index=False)
        md_text = write_fidelity_markdown(df, model_key, md_path)
        write_fidelity_latex(df, model_key, tex_path)
        print(f"Saved fidelity CSV: {csv_path}", flush=True)
        print(f"Saved fidelity MD:  {md_path}", flush=True)
        print(f"Saved fidelity TEX: {tex_path}", flush=True)
        print(f"\n=== SIMILARITY FIDELITY ({model_key}) ===", flush=True)
        print(md_text, flush=True)


if __name__ == "__main__":
    main()
