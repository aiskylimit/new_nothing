"""Verify all pre-downloaded OS-VDKL offline assets (never accesses the network).

Usage:
  python tools/os_block_prepare.py --protocol B --base-dir /mnt/local/aiskylimit_new_nothing/os_vdkl

All models and datasets must be provisioned beforehand via OS_VDKL/download.txt.
"""

import argparse
import os
import sys


def required_files(protocol, base_dir):
    items = [
        ("teacher model", os.path.join(base_dir, "models", "teacher-gpt2-1.5B", "config.json")),
        ("dolly train bin", os.path.join(base_dir, "processed_data", "dolly", "full", "gpt2", "train_0.bin")),
        ("dolly train idx", os.path.join(base_dir, "processed_data", "dolly", "full", "gpt2", "train_0.idx")),
        ("dolly valid bin", os.path.join(base_dir, "processed_data", "dolly", "full", "gpt2", "valid_0.bin")),
        ("dolly valid idx", os.path.join(base_dir, "processed_data", "dolly", "full", "gpt2", "valid_0.idx")),
        ("dolly valid jsonl", os.path.join(base_dir, "processed_data", "dolly", "full", "gpt2", "valid.jsonl")),
        ("eval dolly", os.path.join(base_dir, "data", "dolly", "valid.jsonl")),
        ("eval self-inst", os.path.join(base_dir, "data", "self-inst", "valid.jsonl")),
        ("eval vicuna", os.path.join(base_dir, "data", "vicuna", "valid.jsonl")),
        ("eval sinst", os.path.join(base_dir, "data", "sinst", "11_", "valid.jsonl")),
        ("eval uinst", os.path.join(base_dir, "data", "uinst", "11_", "valid.jsonl")),
    ]
    if protocol == "B":
        items += [
            ("init student model", os.path.join(base_dir, "models", "init-gpt2-120M", "config.json")),
            ("openwebtext train bin", os.path.join(base_dir, "processed_data", "openwebtext", "gpt2", "512", "10M", "train_0.bin")),
            ("openwebtext train idx", os.path.join(base_dir, "processed_data", "openwebtext", "gpt2", "512", "10M", "train_0.idx")),
        ]
    else:
        items += [
            ("raw student model", os.path.join(base_dir, "models", "gpt2-base", "config.json")),
        ]
    return items


def main():
    parser = argparse.ArgumentParser(description="Verify offline OS-VDKL models and datasets.")
    parser.add_argument("--protocol", choices=["A", "B"], default="B")
    parser.add_argument(
        "--base-dir",
        default=os.environ.get("BASE_DIR", "/mnt/local/aiskylimit_new_nothing/os_vdkl"),
        help="Root directory populated by OS_VDKL/download.txt",
    )
    args = parser.parse_args()

    missing = []
    for label, path in required_files(args.protocol, args.base_dir):
        if os.path.isfile(path) and os.path.getsize(path) > 0:
            print(f"[verify] OK      {label:<24} {path}", flush=True)
        else:
            print(f"[verify] MISSING {label:<24} {path}", flush=True)
            missing.append((label, path))

    if missing:
        lines = [
            f"ERROR: {len(missing)} required offline asset(s) missing under {args.base_dir}.",
            "Run the download job first using OS_VDKL/download.txt (header '#d' in commands.sh):",
        ]
        for label, path in missing:
            lines.append(f"  - {label}: {path}")
        sys.exit("\n".join(lines))

    print(f"[verify] all offline assets ready for protocol {args.protocol}", flush=True)


if __name__ == "__main__":
    main()
