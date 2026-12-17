"""Verify offline Qwen2.5-Coder assets and split WizardCoder into train/valid JSONL.

Strictly offline: never accesses the network. All raw files must be downloaded
beforehand via OS_VDKL/download_qwen_coder.txt.

Usage:
  python tools/prepare_wizardcoder.py --base-dir /mnt/local/aiskylimit_new_nothing/os_vdkl_qwen_coder
"""

import argparse
import json
import os
import random
import sys


def required_files(base_dir):
    return [
        ("teacher model", os.path.join(base_dir, "models", "Qwen2.5-Coder-7B-Instruct", "config.json")),
        ("student model", os.path.join(base_dir, "models", "Qwen2.5-Coder-1.5B-Instruct", "config.json")),
        ("wizardcoder raw", os.path.join(base_dir, "data", "wizardcoder", "EvolInstruct-Code-80k.json")),
        ("humaneval parquet", os.path.join(base_dir, "data", "humaneval", "openai_humaneval", "test-00000-of-00001.parquet")),
        ("mbpp sanitized parquet", os.path.join(base_dir, "data", "mbpp", "sanitized", "test-00000-of-00001.parquet")),
        ("mbpp full parquet", os.path.join(base_dir, "data", "mbpp", "full", "test-00000-of-00001.parquet")),
    ]


def verify_assets(base_dir):
    missing = []
    for label, path in required_files(base_dir):
        if os.path.isfile(path) and os.path.getsize(path) > 0:
            print(f"[verify] OK      {label:<24} {path}", flush=True)
        else:
            print(f"[verify] MISSING {label:<24} {path}", flush=True)
            missing.append((label, path))
    if missing:
        lines = [
            f"ERROR: {len(missing)} required offline asset(s) missing under {base_dir}.",
            "Run the download job first using OS_VDKL/download_qwen_coder.txt (header '#d' in commands.sh):",
        ]
        for label, path in missing:
            lines.append(f"  - {label}: {path}")
        sys.exit("\n".join(lines))
    print("[verify] all offline Qwen2.5-Coder assets ready", flush=True)


def prepare_wizardcoder(raw_json, out_dir, dev_num=1000, seed=42):
    train_path = os.path.join(out_dir, "train.jsonl")
    valid_path = os.path.join(out_dir, "valid.jsonl")
    meta_path = os.path.join(out_dir, "meta.json")
    if os.path.isfile(train_path) and os.path.isfile(valid_path) and os.path.isfile(meta_path):
        meta = json.load(open(meta_path, encoding="utf-8"))
        if meta.get("dev_num") == dev_num and meta.get("seed") == seed:
            print(f"[prepare] cached WizardCoder split: train={meta['train_num']} valid={meta['valid_num']} in {out_dir}", flush=True)
            return

    os.makedirs(out_dir, exist_ok=True)
    with open(raw_json, "r", encoding="utf-8") as handle:
        raw_rows = json.load(handle)

    cleaned = []
    for row in raw_rows:
        prompt = (row.get("instruction") or row.get("prompt") or "").strip()
        output = (row.get("output") or row.get("response") or "").strip()
        if prompt and output:
            cleaned.append({"prompt": prompt, "output": output})

    rng = random.Random(seed)
    indices = list(range(len(cleaned)))
    rng.shuffle(indices)
    valid_count = min(int(dev_num), max(1, len(cleaned) // 10))
    valid_idx = set(indices[:valid_count])

    train_rows = [cleaned[i] for i in indices[valid_count:]]
    valid_rows = [cleaned[i] for i in indices[:valid_count]]

    with open(train_path, "w", encoding="utf-8") as f:
        for row in train_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with open(valid_path, "w", encoding="utf-8") as f:
        for row in valid_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    meta = {
        "source": os.path.abspath(raw_json),
        "total_valid_records": len(cleaned),
        "train_num": len(train_rows),
        "valid_num": len(valid_rows),
        "dev_num": dev_num,
        "seed": seed,
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
        f.write("\n")
    print(f"[prepare] wrote train={len(train_rows)} valid={len(valid_rows)} to {out_dir}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--base-dir",
        default=os.environ.get("BASE_DIR", "/mnt/local/aiskylimit_new_nothing/os_vdkl_qwen_coder"),
    )
    parser.add_argument("--dev-num", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    verify_assets(args.base_dir)
    raw_json = os.path.join(args.base_dir, "data", "wizardcoder", "EvolInstruct-Code-80k.json")
    out_dir = os.path.join(args.base_dir, "processed_data", "wizardcoder")
    prepare_wizardcoder(raw_json, out_dir, dev_num=args.dev_num, seed=args.seed)


if __name__ == "__main__":
    main()
