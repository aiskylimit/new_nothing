"""Analysis 2: Unseen / Arbitrary Truncation Dimensions across ALL 13 MTEB tasks & ALL 5 methods.

Evaluates 5 unseen dims [24, 48, 96, 192, 384] per method (idempotent) under
paper_analysis/unseen_dims/<model_dir>/<method>/, merges with the 7 seen dims
from result.json or existing logs, and exports tidy CSV + wide Markdown tables (no plotting).
"""

import argparse
from pathlib import Path
import sys
from typing import Dict, List, Sequence

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analysis.constants import (
    METHOD_LABELS,
    MODEL_DIR_NAMES,
    MODEL_DISPLAY_PLAIN,
    TASK_GROUP_MAP,
    TASK_ORDER,
    TASK_SHORT_NAMES,
    TRAINED_METHOD_ORDER,
)
from analysis.results_io import load_all_results, load_result_json, resolve_checkpoint


def _default_seen_dims(model_key: str) -> List[int]:
    return [16, 32, 64, 128, 256, 512, 768] if model_key == "bert" else [16, 32, 64, 128, 256, 512, 1024]


def _method_eval_tag(method_key: str) -> str:
    return "flag_mrl_3" if method_key == "flag_mrl" else method_key


def _has_all_dims(res_path: Path, req_dims: Sequence[int], model_key: str, method_key: str) -> bool:
    loaded = load_result_json(res_path, model_key, method_key)
    if loaded is None:
        return False
    return all(int(d) in loaded.dims for d in req_dims) and len(loaded.tasks) == 13


def _merge_seen_and_unseen(model_key: str, unseen_dims: Sequence[int], unseen_root: Path) -> pd.DataFrame:
    main_results, _ = load_all_results(REPO_ROOT)
    rows: List[Dict] = []
    seen_dims_default = _default_seen_dims(model_key)

    for method_key in TRAINED_METHOD_ORDER:
        seen_res = main_results.get(model_key, {}).get(method_key)
        if seen_res is not None:
            for task in TASK_ORDER:
                if task in seen_res.tasks:
                    for d, v in zip(seen_res.dims, seen_res.tasks[task]):
                        rows.append(
                            {
                                "model": model_key,
                                "method": method_key,
                                "task": task,
                                "group": TASK_GROUP_MAP[task],
                                "dim": int(d),
                                "is_seen": True,
                                "score_x100": float(v),
                            }
                        )
            for gname in ("STS", "Retrieval", "Classification", "Overall"):
                if gname in seen_res.groups:
                    for d, v in zip(seen_res.dims, seen_res.groups[gname]):
                        rows.append(
                            {
                                "model": model_key,
                                "method": method_key,
                                "task": f"__GROUP_{gname}__",
                                "group": gname,
                                "dim": int(d),
                                "is_seen": True,
                                "score_x100": float(v),
                            }
                        )

        unseen_res = load_result_json(unseen_root / method_key / "result.json", model_key, method_key)
        if unseen_res is not None:
            seen_set = set(seen_res.dims if seen_res is not None else seen_dims_default)
            for task in TASK_ORDER:
                if task in unseen_res.tasks:
                    for d, v in zip(unseen_res.dims, unseen_res.tasks[task]):
                        if int(d) in unseen_dims:
                            rows.append(
                                {
                                    "model": model_key,
                                    "method": method_key,
                                    "task": task,
                                    "group": TASK_GROUP_MAP[task],
                                    "dim": int(d),
                                    "is_seen": int(d) in seen_set,
                                    "score_x100": float(v),
                                }
                            )
            for gname in ("STS", "Retrieval", "Classification", "Overall"):
                if gname in unseen_res.groups:
                    for d, v in zip(unseen_res.dims, unseen_res.groups[gname]):
                        if int(d) in unseen_dims:
                            rows.append(
                                {
                                    "model": model_key,
                                    "method": method_key,
                                    "task": f"__GROUP_{gname}__",
                                    "group": gname,
                                    "dim": int(d),
                                    "is_seen": int(d) in seen_set,
                                    "score_x100": float(v),
                                }
                            )
    return pd.DataFrame(rows)


def write_unseen_markdown(df: pd.DataFrame, model_key: str, md_path: Path) -> str:
    if df.empty:
        return ""
    seen_set = set(int(d) for d in df[df["is_seen"] == True]["dim"].unique().tolist())  # noqa: E712
    dims = sorted(int(d) for d in df["dim"].unique().tolist())
    d_hdr = " | ".join(f"{d}" if d in seen_set else f"{d}*" for d in dims)

    lines: List[str] = [
        f"# Arbitrary / Unseen Truncation Dimensions — {MODEL_DISPLAY_PLAIN[model_key]} (scale ×100)",
        "",
        "> Dims marked with `*` are **unseen (zero-shot)** during training.",
        "",
        "## Group & Overall Summary",
        "",
    ]
    for gname in ("Overall", "STS", "Retrieval", "Classification"):
        gdf = df[df["task"] == f"__GROUP_{gname}__"]
        if gdf.empty:
            continue
        lines.append(f"### {gname}")
        lines.append(f"| Method | {d_hdr} |")
        lines.append("| --- |" + " ---: |" * len(dims))
        for mk in TRAINED_METHOD_ORDER:
            sub = gdf[gdf["method"] == mk].sort_values("dim")
            if sub.empty:
                continue
            val_map = dict(zip(sub["dim"].astype(int), sub["score_x100"].astype(float)))
            cells = [f"{val_map[d]:.2f}" if d in val_map else "—" for d in dims]
            lines.append(f"| {METHOD_LABELS[mk]['label']} | " + " | ".join(cells) + " |")
        lines.append("")

    lines.extend(["## Per-Task Breakdown (13 Tasks)", ""])
    for task in TASK_ORDER:
        tdf = df[df["task"] == task]
        if tdf.empty:
            continue
        lines.append(f"### {TASK_SHORT_NAMES[task]} ({TASK_GROUP_MAP[task]})")
        lines.append(f"| Method | {d_hdr} |")
        lines.append("| --- |" + " ---: |" * len(dims))
        for mk in TRAINED_METHOD_ORDER:
            sub = tdf[tdf["method"] == mk].sort_values("dim")
            if sub.empty:
                continue
            val_map = dict(zip(sub["dim"].astype(int), sub["score_x100"].astype(float)))
            cells = [f"{val_map[d]:.2f}" if d in val_map else "—" for d in dims]
            lines.append(f"| {METHOD_LABELS[mk]['label']} | " + " | ".join(cells) + " |")
        lines.append("")

    text = "\n".join(lines)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(text, encoding="utf-8")
    return text


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="bgem3", choices=["bert", "bgem3", "qwen3"])
    parser.add_argument("--unseen_dims", nargs="+", type=int, default=[24, 48, 96, 192, 384])
    parser.add_argument("--eval_data_dir", default=str(REPO_ROOT / "data" / "mteb"))
    parser.add_argument("--eval_batch_size", type=int, default=512)
    parser.add_argument("--eval_max_length", type=int, default=256)
    parser.add_argument("--eval_precision", choices=["auto", "fp32", "fp16", "bf16"], default="auto")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", default="paper_analysis")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    from utils.mteb_eval import evaluate

    out_root = Path(args.output_dir)
    if not out_root.is_absolute():
        out_root = REPO_ROOT / out_root
    unseen_root = out_root / "unseen_dims" / MODEL_DIR_NAMES[args.model]
    csv_path = out_root / "unseen_dims" / f"unseen_dims_13tasks_{args.model}.csv"
    md_path = out_root / "unseen_dims" / f"unseen_dims_13tasks_{args.model}.md"

    for method_key in TRAINED_METHOD_ORDER:
        out_dir = unseen_root / method_key
        ckpt = resolve_checkpoint(REPO_ROOT, args.model, method_key)
        if ckpt is None:
            print(f">>> [SKIP] unseen/{args.model}/{method_key}: checkpoint not found", flush=True)
            continue
        source_marker = out_dir / "source_ckpt.txt"
        cached_ckpt = source_marker.read_text(encoding="utf-8").strip() if source_marker.is_file() else None
        if _has_all_dims(out_dir / "result.json", args.unseen_dims, args.model, method_key) and (
            cached_ckpt is None or cached_ckpt == str(ckpt)
        ):
            print(f">>> [SKIP] unseen/{args.model}/{method_key} (already complete | ckpt={ckpt})", flush=True)
            continue
        if cached_ckpt is not None and cached_ckpt != str(ckpt):
            print(
                f">>> [RE-EVAL UNSEEN] {args.model}/{method_key}: checkpoint changed ({cached_ckpt} -> {ckpt})",
                flush=True,
            )
        print(f">>> [EVAL UNSEEN] {args.model}/{method_key} | dims={args.unseen_dims} | ckpt={ckpt}", flush=True)
        evaluate(
            checkpoint_dir=str(ckpt),
            method=_method_eval_tag(method_key),
            matryoshka_dims=list(args.unseen_dims),
            device=args.device,
            output_dir=str(out_dir),
            pooling="mean",
            eval_tasks=list(TASK_ORDER),
            eval_splits=["test"],
            eval_languages=["eng"],
            eval_batch_size=args.eval_batch_size,
            eval_max_length=args.eval_max_length,
            seed=args.seed,
            eval_data_dir=args.eval_data_dir,
            eval_precision=args.eval_precision,
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        source_marker.write_text(f"{ckpt}\n", encoding="utf-8")

    df = _merge_seen_and_unseen(args.model, args.unseen_dims, unseen_root)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)
    md_text = write_unseen_markdown(df, args.model, md_path)
    print(f"Saved unseen-dims CSV: {csv_path}", flush=True)
    print(f"Saved unseen-dims MD:  {md_path}", flush=True)
    print(f"\n=== UNSEEN DIMS ({args.model}) ===", flush=True)
    print(md_text, flush=True)


if __name__ == "__main__":
    main()
