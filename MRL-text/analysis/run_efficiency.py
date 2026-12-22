"""Analysis 3: Efficiency & Scaling Table (Train Time, Peak VRAM, Inference Latency)."""

import argparse
import gc
from pathlib import Path
import sys
from time import perf_counter
from typing import Dict, List, Optional

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analysis.constants import METHOD_LABELS, MODEL_DISPLAY_PLAIN, MODEL_ORDER, TRAINED_METHOD_ORDER
from analysis.results_io import parse_runtime_and_vram, resolve_checkpoint


def _benchmark_inference_latency(model_key: str, method_key: str, ckpt: Path, texts: List[str], args) -> Optional[float]:
    import torch
    from transformers import AutoModel, AutoTokenizer

    from utils.pooling import mean_pooling

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    amp_enabled = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (amp_enabled and torch.cuda.is_bf16_supported()) else torch.float16

    if method_key == "flag_mrl" and (ckpt / "flagmrl3_config.json").is_file():
        from FlagMRL3.model import FlagMRL3TextModel

        model = FlagMRL3TextModel.from_pretrained(ckpt).to(device).eval()
        U = model.basis.U[:, :64].detach().float()
        proj_fn = lambda h: torch.nn.functional.normalize(h.float() @ U, p=2, dim=-1)
    elif method_key == "spec_mrl" and (ckpt / "spec_config.json").is_file():
        from SpecMRL.model import SpecTextModel

        model = SpecTextModel.from_pretrained(ckpt).to(device).eval()
        model.projector.evaluation_basis()
        proj_fn = lambda h: torch.nn.functional.normalize(model.project_sentence_embeddings(h)[:, :64], p=2, dim=-1)
    else:
        model = AutoModel.from_pretrained(str(ckpt), local_files_only=True, trust_remote_code=True, use_kernels=False).to(device).eval()
        proj_fn = lambda h: torch.nn.functional.normalize(h.float()[:, :64], p=2, dim=-1)

    tokenizer = AutoTokenizer.from_pretrained(str(ckpt), local_files_only=True, trust_remote_code=True)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token

    batches = []
    for start in range(0, len(texts), args.inf_batch_size):
        feats = tokenizer(
            texts[start : start + args.inf_batch_size],
            padding=True,
            truncation=True,
            max_length=args.max_length,
            return_tensors="pt",
        )
        batches.append({k: v.to(device) for k, v in feats.items()})

    def _run_once():
        with torch.inference_mode():
            for feats in batches:
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                    out = model(**feats, return_dict=True)
                    pooled = mean_pooling(out.last_hidden_state, feats.get("attention_mask"))
                _ = proj_fn(pooled)

    for _ in range(args.warmup_runs):
        _run_once()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = perf_counter()
    for _ in range(args.timed_runs):
        _run_once()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed_ms = (perf_counter() - t0) * 1000.0 / float(args.timed_runs)
    ms_per_1k = elapsed_ms * (1000.0 / float(len(texts)))

    del model, batches
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return ms_per_1k


def _load_bench_texts(eval_data_dir: str, n: int, seed: int) -> List[str]:
    from utils.mteb_data import load_task, offline_mode

    texts: List[str] = []
    with offline_mode():
        task = load_task(eval_data_dir, "STSBenchmark", splits=["test"], languages=["eng"], seed=seed)
        try:
            ds = task.dataset["test"]
            for col in ("sentence1", "sentence2"):
                if col in ds.column_names:
                    texts.extend([s for s in ds[col] if isinstance(s, str) and s.strip()])
        finally:
            task.unload_data()
    return texts[:n]


def _write_markdown_and_latex(df: pd.DataFrame, out_dir: Path) -> str:
    md_lines = [
        "# Efficiency & Scaling Summary (Train Time, Peak VRAM, Inference Latency)",
        "",
        "| Model | Method | Precision | Train Time | Time vs MRL | Throughput (samp/s) | Peak VRAM (GB) | VRAM vs MRL | Eval Time | Skipped | Inf. ms/1k (64d) |",
        "| --- | --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    tex_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\caption{Training efficiency, peak VRAM, and inference latency (1k sentences, $m=64$) across backbones.}",
        r"\label{tab:efficiency}",
        r"\begin{tabular}{llccccrr}",
        r"\toprule",
        r"Model & Method & Prec. & Train (min) & Rel. & VRAM (GB) & Rel. & Inf. (ms/1k) \\",
        r"\midrule",
    ]
    for model_key in MODEL_ORDER:
        sub = df[df["model"] == model_key]
        if sub.empty:
            continue
        disp = MODEL_DISPLAY_PLAIN[model_key]
        for idx, row in enumerate(sub.itertuples(index=False)):
            t_min = f"{row.train_seconds / 60.0:.2f}m" if pd.notna(row.train_seconds) else "—"
            t_rel = f"{row.time_ratio:.2f}×" if pd.notna(row.time_ratio) else "—"
            thr = f"{row.throughput_sps:.1f}" if pd.notna(row.throughput_sps) else "—"
            vram = f"{row.vram_alloc_gb:.2f}" if pd.notna(row.vram_alloc_gb) else "—"
            v_rel = f"{row.vram_ratio:.2f}×" if pd.notna(row.vram_ratio) else "—"
            ev_min = f"{row.eval_seconds / 60.0:.2f}m" if pd.notna(row.eval_seconds) else "—"
            sk = f"{int(row.skipped_steps)}" if pd.notna(row.skipped_steps) else "—"
            inf = f"{row.inf_ms_per_1k:.1f}" if pd.notna(row.inf_ms_per_1k) else "—"
            mlabel = METHOD_LABELS[row.method]["short_label"]
            md_lines.append(
                f"| {disp if idx == 0 else ''} | {mlabel} | `{row.precision}` | {t_min} | {t_rel} | {thr} | {vram} | {v_rel} | {ev_min} | {sk} | {inf} |"
            )
            t_min_tex = f"{row.train_seconds / 60.0:.2f}" if pd.notna(row.train_seconds) else "--"
            t_rel_tex = f"{row.time_ratio:.2f}$\\times$" if pd.notna(row.time_ratio) else "--"
            v_rel_tex = f"{row.vram_ratio:.2f}$\\times$" if pd.notna(row.vram_ratio) else "--"
            inf_tex = f"{row.inf_ms_per_1k:.1f}" if pd.notna(row.inf_ms_per_1k) else "--"
            mlabel_tex = f"\\textbf{{{mlabel}}}" if row.method == "flag_mrl" else mlabel
            tex_lines.append(
                f"{MODEL_DISPLAY_PLAIN[model_key] if idx == 0 else ''} & {mlabel_tex} & {row.precision} & {t_min_tex} & {t_rel_tex} & {vram} & {v_rel_tex} & {inf_tex} \\\\"
            )
        tex_lines.append(r"\midrule")
    if tex_lines[-1] == r"\midrule":
        tex_lines[-1] = r"\bottomrule"
    tex_lines.extend([r"\end{tabular}", r"\end{table}"])

    md_text = "\n".join(md_lines) + "\n"
    (out_dir / "table_efficiency.md").write_text(md_text, encoding="utf-8")
    (out_dir / "table_efficiency.tex").write_text("\n".join(tex_lines) + "\n", encoding="utf-8")
    return md_text


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval_data_dir", default=str(REPO_ROOT / "data" / "mteb"))
    parser.add_argument("--num_sentences", type=int, default=1000)
    parser.add_argument("--inf_batch_size", type=int, default=128)
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--warmup_runs", type=int, default=3)
    parser.add_argument("--timed_runs", type=int, default=10)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", default="paper_analysis")
    parser.add_argument("--skip_inference_bench", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    out_root = Path(args.output_dir)
    if not out_root.is_absolute():
        out_root = REPO_ROOT / out_root
    eff_dir = out_root / "efficiency"
    eff_dir.mkdir(parents=True, exist_ok=True)

    runtime_map = parse_runtime_and_vram(REPO_ROOT)
    bench_texts: Optional[List[str]] = None
    if not args.skip_inference_bench:
        try:
            bench_texts = _load_bench_texts(args.eval_data_dir, args.num_sentences, args.seed)
        except Exception as exc:
            print(f"[WARN] Could not load inference bench texts ({exc}); skipping latency benchmark.")

    rows: List[Dict] = []
    for model_key in MODEL_ORDER:
        mrl_rec = runtime_map.get(model_key, {}).get("mrl", {})
        mrl_time = mrl_rec.get("train_seconds")
        mrl_vram = mrl_rec.get("vram_alloc_gb")
        for method_key in TRAINED_METHOD_ORDER:
            rec = runtime_map.get(model_key, {}).get(method_key)
            if not rec:
                continue
            inf_ms = None
            if bench_texts is not None:
                ckpt = resolve_checkpoint(REPO_ROOT, model_key, method_key)
                if ckpt is not None:
                    print(f"[LATENCY] {model_key}/{method_key} <- {ckpt}", flush=True)
                    inf_ms = _benchmark_inference_latency(model_key, method_key, ckpt, bench_texts, args)
            t_sec = rec.get("train_seconds")
            v_gb = rec.get("vram_alloc_gb")
            rows.append(
                {
                    "model": model_key,
                    "method": method_key,
                    "precision": rec.get("precision", "?"),
                    "train_seconds": t_sec,
                    "pure_seconds": rec.get("pure_seconds"),
                    "time_ratio": (t_sec / mrl_time) if (t_sec and mrl_time) else None,
                    "speed_its": rec.get("speed_its"),
                    "throughput_sps": rec.get("throughput_sps"),
                    "vram_alloc_gb": v_gb,
                    "vram_reserved_gb": rec.get("vram_reserved_gb"),
                    "vram_ratio": (v_gb / mrl_vram) if (v_gb and mrl_vram) else None,
                    "eval_seconds": rec.get("eval_seconds"),
                    "skipped_steps": rec.get("skipped_steps"),
                    "inf_ms_per_1k": inf_ms,
                    "source": rec.get("source", ""),
                }
            )

    df = pd.DataFrame(rows)
    csv_path = eff_dir / "table_efficiency.csv"
    df.to_csv(csv_path, index=False)
    md_text = _write_markdown_and_latex(df, eff_dir)
    print(f"Saved efficiency tables under: {eff_dir}", flush=True)
    print("\n=== EFFICIENCY & SCALING ===", flush=True)
    print(md_text, flush=True)


if __name__ == "__main__":
    main()
