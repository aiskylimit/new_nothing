#!/usr/bin/env bash
set -euo pipefail

BASE_PATH="${BASE_PATH:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$BASE_PATH"

MODEL_SUBPATH="${1:-Qwen/Qwen2.5-14B-Instruct/generated_train.jsonl}"
hf download VoCuc/UltraInteract-Infer \
    "$MODEL_SUBPATH" \
    --repo-type dataset --local-dir ./data/
