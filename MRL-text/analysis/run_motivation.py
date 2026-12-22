"""Motivation / Observation data & tables across BERT-base, BGE-M3, and Qwen3-0.6B on 6 STS tasks.

By default (--base_pooling_mode native), each pretrained base variant (base, base_rand, base_pca)
uses its official native pooling both during 4,096-pair PCA calibration and 6-STS MTEB evaluation:
  - bert  (bert-base-uncased):    mean
  - bgem3 (bge-m3):               cls
  - qwen3 (Qwen3-Embedding-0.6B): last_token (with left padding)
Vanilla MRL keeps its trained pooling (mean). Exports tidy CSV + Markdown tables (and prints to stdout).
"""

import argparse
import gc
import logging
from pathlib import Path
import sys
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analysis.constants import (
    METHOD_LABELS,
    MODEL_DIR_NAMES,
    MODEL_DISPLAY_PLAIN,
    MOTIVATION_METHOD_ORDER,
    NATIVE_BASE_POOLING,
    STS_TASKS,
    TASK_SHORT_NAMES,
)
from analysis.results_io import compute_avg_low3, load_result_json, resolve_checkpoint


def _default_dims(model_key: str) -> List[int]:
    return [16, 32, 64, 128, 256, 512, 768] if model_key == "bert" else [16, 32, 64, 128, 256, 512, 1024]


def _resolve_base_pooling(model_key: str, mode: str) -> str:
    return NATIVE_BASE_POOLING[model_key] if mode == "native" else "mean"


def _evaluate_motivation_for_model(args, model_key: str, out_root: Path) -> List[Dict]:
    import torch
    from torch import nn
    from transformers import AutoTokenizer

    from FlagMRL3.flagmrl_3 import FlagMRL3Basis
    from FlagMRL3.model import load_pretrained_encoder
    from utils.data_preparation import batch_inputs, build_train_loader
    from utils.mteb_eval import evaluate_model
    from utils.pooling import last_token_pooling, mean_pooling

    class _BasisEncoderWrapper(nn.Module):
        """Thin wrapper compatible with MatryoshkaEncoder basis cache for any pooling mode."""

        def __init__(self, encoder: nn.Module, basis: FlagMRL3Basis, pooling: str) -> None:
            super().__init__()
            self.encoder = encoder
            self.basis = basis
            self.embedding_pooling = pooling

        @property
        def config(self):
            return self.encoder.config

        def forward(self, *f_args, **f_kwargs):
            f_kwargs["return_dict"] = True
            return self.encoder(*f_args, **f_kwargs)

        def project_embeddings(self, embeddings: torch.Tensor, target_dim=None) -> torch.Tensor:
            with torch.amp.autocast(device_type=embeddings.device.type, enabled=False):
                return self.basis.project(embeddings.float(), target_dim=target_dim)

    def _pool(hidden: torch.Tensor, attention_mask, pooling: str) -> torch.Tensor:
        if pooling == "cls":
            return hidden[:, 0, :].float()
        if pooling == "last_token":
            return last_token_pooling(hidden, attention_mask)
        return mean_pooling(hidden, attention_mask)

    @torch.no_grad()
    def _calibrate_pca_with_pooling(encoder, basis, loader, device, amp_dtype, amp_enabled, max_pairs, pooling, logger):
        encoder.eval()
        chunks = []
        collected = 0
        for batch in loader:
            q_inputs = batch_inputs(batch, 1, device)
            p_inputs = batch_inputs(batch, 2, device)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                e_q = _pool(encoder(**q_inputs, return_dict=True).last_hidden_state, q_inputs.get("attention_mask"), pooling)
                e_p = _pool(encoder(**p_inputs, return_dict=True).last_hidden_state, p_inputs.get("attention_mask"), pooling)
            chunks.append(e_q.float().cpu())
            chunks.append(e_p.float().cpu())
            collected += int(e_q.size(0))
            if collected >= max_pairs:
                break
        all_emb = torch.cat(chunks, dim=0)
        basis.init_from_embeddings(all_emb)
        logger.info("PCA basis initialized (%s pooling) from %d embeddings (%d pairs)", pooling, all_emb.size(0), collected)

    logger = logging.getLogger("motivation")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

    model_dir = Path(args.models_dir) / MODEL_DIR_NAMES[model_key]
    dims = _default_dims(model_key)
    base_pooling = _resolve_base_pooling(model_key, args.base_pooling_mode)
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    amp_enabled = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (amp_enabled and torch.cuda.is_bf16_supported()) else torch.float16

    base_eval_root = out_root / "motivation" / "eval" / model_key / base_pooling
    mrl_eval_root = out_root / "motivation" / "eval" / model_key / "mrl_mean"
    base_eval_root.mkdir(parents=True, exist_ok=True)
    rows: List[Dict] = []

    def _collect_from_result(method_key: str, res_path: Path, pooling_used: str) -> bool:
        loaded = load_result_json(res_path, model_key, method_key)
        if loaded is None or not all(t in loaded.tasks for t in STS_TASKS):
            return False
        for task in STS_TASKS:
            for d, v in zip(loaded.dims, loaded.tasks[task]):
                rows.append(
                    {
                        "model": model_key,
                        "method": method_key,
                        "pooling": pooling_used,
                        "task": task,
                        "dim": int(d),
                        "score_x100": float(v),
                    }
                )
        for idx, d in enumerate(loaded.dims):
            mean_sts = float(np.mean([loaded.tasks[t][idx] for t in STS_TASKS]))
            rows.append(
                {
                    "model": model_key,
                    "method": method_key,
                    "pooling": pooling_used,
                    "task": "STS_Mean",
                    "dim": int(d),
                    "score_x100": mean_sts,
                }
            )
        return True

    need_base = [
        m for m in ("base", "base_rand", "base_pca") if not _collect_from_result(m, base_eval_root / m / "result.json", base_pooling)
    ]
    if need_base:
        logger.info("[%s] Loading pretrained encoder from %s (pooling=%s) for %s", model_key, model_dir, base_pooling, need_base)
        encoder = load_pretrained_encoder(model_dir, fp32=True).to(device).eval()
        tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=True)
        if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
            tokenizer.pad_token = tokenizer.eos_token
        if base_pooling == "last_token":
            tokenizer.padding_side = "left"

        hidden_dim = encoder.config.hidden_size
        pca_basis_u = None
        if "base_pca" in need_base:
            loader, _ = build_train_loader(
                args.data_path,
                str(model_dir),
                args.eval_max_length,
                batch_size=64,
                num_workers=2,
                seed=args.seed,
                max_train_samples=150000,
            )
            if base_pooling == "last_token":
                loader.collate_fn.tokenizer.padding_side = "left"
            tmp_basis = FlagMRL3Basis(
                dim=hidden_dim, m_dims=dims, u_init="identity", lr_u=0.0, lambda_rsd=0.0, seed=args.seed
            ).to(device)
            _calibrate_pca_with_pooling(
                encoder, tmp_basis, loader, device, amp_dtype, amp_enabled, args.pca_samples, base_pooling, logger
            )
            pca_basis_u = tmp_basis.U.detach().clone()
            del loader

        for method_key in need_base:
            u_init = {"base": "identity", "base_rand": "random", "base_pca": "identity"}[method_key]
            basis = FlagMRL3Basis(
                dim=hidden_dim, m_dims=dims, u_init=u_init, lr_u=0.0, lambda_rsd=0.0, seed=args.seed
            ).to(device)
            if method_key == "base_pca" and pca_basis_u is not None:
                basis.U.copy_(pca_basis_u)
                basis.U_init.copy_(pca_basis_u)
            wrapped = _BasisEncoderWrapper(encoder, basis, pooling=base_pooling).to(device).eval()
            out_dir = base_eval_root / method_key
            evaluate_model(
                wrapped,
                tokenizer,
                dims,
                out_dir,
                eval_tasks=list(STS_TASKS),
                eval_splits=["test"],
                eval_languages=["eng"],
                batch_size=args.eval_batch_size,
                max_length=args.eval_max_length,
                pooling=base_pooling,
                seed=args.seed,
                eval_data_dir=args.eval_data_dir,
                eval_precision=args.eval_precision,
            )
            _collect_from_result(method_key, out_dir / "result.json", base_pooling)
            del wrapped, basis
        del encoder
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    mrl_ckpt = resolve_checkpoint(REPO_ROOT, model_key, "mrl", require_complete=True)
    mrl_cached = mrl_eval_root / "result.json"
    if mrl_ckpt is not None and _collect_from_result("mrl", mrl_ckpt / "result.json", "mean"):
        logger.info("[%s] Reused Vanilla MRL 6-STS scores (pooling=mean) from %s", model_key, mrl_ckpt / "result.json")
    elif _collect_from_result("mrl", mrl_cached, "mean"):
        logger.info("[%s] Reused cached Vanilla MRL 6-STS scores (pooling=mean) from %s", model_key, mrl_cached)
    elif mrl_ckpt is not None:
        from utils.mteb_eval import evaluate

        logger.info("[%s] Evaluating Vanilla MRL checkpoint (pooling=mean) on 6 STS tasks: %s", model_key, mrl_ckpt)
        evaluate(
            checkpoint_dir=str(mrl_ckpt),
            method="mrl",
            matryoshka_dims=dims,
            device=str(device),
            output_dir=str(mrl_eval_root),
            pooling="mean",
            eval_tasks=list(STS_TASKS),
            eval_splits=["test"],
            eval_languages=["eng"],
            eval_batch_size=args.eval_batch_size,
            eval_max_length=args.eval_max_length,
            seed=args.seed,
            eval_data_dir=args.eval_data_dir,
            eval_precision=args.eval_precision,
        )
        _collect_from_result("mrl", mrl_cached, "mean")
    else:
        logger.warning("[%s] Vanilla MRL checkpoint not found — skipping mrl row.", model_key)

    return rows


def write_motivation_markdown(df: pd.DataFrame, md_path: Path, models: Sequence[str]) -> str:
    lines: List[str] = ["# Motivation / Observation — 6 STS Tasks (scale ×100)", ""]
    for mk in [m for m in models if m in set(df["model"])]:
        sub_m = df[df["model"] == mk]
        dims = sorted(int(d) for d in sub_m["dim"].unique().tolist())
        d_hdr = " | ".join(str(d) for d in dims)
        base_pools = sorted(sub_m[sub_m["method"].isin(["base", "base_rand", "base_pca"])]["pooling"].unique().tolist()) if "pooling" in sub_m.columns else []
        pool_note = f" — Base pooling: `{','.join(base_pools)}`" if base_pools else ""
        lines.extend([f"## {MODEL_DISPLAY_PLAIN[mk]}{pool_note}", ""])
        for task in ("STS_Mean",) + tuple(STS_TASKS):
            st_df = sub_m[sub_m["task"] == task]
            if st_df.empty:
                continue
            title = "Mean 6-STS" if task == "STS_Mean" else TASK_SHORT_NAMES.get(task, task)
            lines.append(f"### {title}")
            lines.append(f"| Method | Pooling | {d_hdr} | Avg | Low3 |")
            lines.append("| --- | :---: |" + " ---: |" * (len(dims) + 2))
            for method_key in MOTIVATION_METHOD_ORDER:
                s = st_df[st_df["method"] == method_key].sort_values("dim")
                if s.empty:
                    continue
                pooling_str = str(s["pooling"].iloc[0]) if "pooling" in s.columns else "—"
                vals = [float(v) for v in s["score_x100"].tolist()]
                avg, l3 = compute_avg_low3(vals)
                lines.append(
                    f"| {METHOD_LABELS[method_key]['label']} | `{pooling_str}` | "
                    + " | ".join(f"{v:.2f}" for v in vals)
                    + f" | {avg:.2f} | {l3:.2f} |"
                )
            lines.append("")
    text = "\n".join(lines)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(text, encoding="utf-8")
    return text


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=["bert", "bgem3", "qwen3"], choices=["bert", "bgem3", "qwen3"])
    parser.add_argument("--base_pooling_mode", choices=["native", "mean"], default="native",
                        help="native uses bert=mean, bgem3=cls, qwen3=last_token (left-pad)")
    parser.add_argument("--models_dir", default=str(REPO_ROOT / "models"))
    parser.add_argument("--data_path", default=str(REPO_ROOT / "data" / "quora-duplicates-pair.csv"))
    parser.add_argument("--eval_data_dir", default=str(REPO_ROOT / "data" / "mteb"))
    parser.add_argument("--eval_batch_size", type=int, default=512)
    parser.add_argument("--eval_max_length", type=int, default=256)
    parser.add_argument("--eval_precision", choices=["auto", "fp32", "fp16", "bf16"], default="auto")
    parser.add_argument("--pca_samples", type=int, default=4096)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", default="paper_analysis")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    out_root = Path(args.output_dir)
    if not out_root.is_absolute():
        out_root = REPO_ROOT / out_root
    csv_path = out_root / "motivation" / "motivation_6sts.csv"
    md_path = out_root / "motivation" / "motivation_6sts.md"

    all_rows: List[Dict] = []
    for mk in args.models:
        all_rows.extend(_evaluate_motivation_for_model(args, mk, out_root))
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(all_rows)
    df.to_csv(csv_path, index=False)
    md_text = write_motivation_markdown(df, md_path, args.models)
    print(f"Saved motivation CSV: {csv_path}", flush=True)
    print(f"Saved motivation MD:  {md_path}", flush=True)
    print("\n=== MOTIVATION SUMMARY ===", flush=True)
    print(md_text, flush=True)


if __name__ == "__main__":
    main()
