#!/usr/bin/env bash
set -euo pipefail

# Shared UltraInteract preprocessing wrapper used across RIVAD, AMiD, and CSD.
BASE_PATH="${BASE_PATH:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$BASE_PATH"
export PYTHONPATH="$BASE_PATH${PYTHONPATH:+:$PYTHONPATH}"
export TF_CPP_MIN_LOG_LEVEL=3

ASSET_ROOT="${ASSET_ROOT:-/mnt/local/aiskylimit_new_nothing/multi-mode-distill}"
MODEL_TYPE="${MODEL_TYPE:-qwen}"
DATA_SUBSET="${DATA_SUBSET:-both}"
PROCESSED_DATA_ROOT="${PROCESSED_DATA_ROOT:-$ASSET_ROOT/processed_data/ultraInteract}"

declare -A DEFAULT_CKPTS=(
    [qwen]="$ASSET_ROOT/models/Qwen/Qwen2.5-0.5B-Instruct"
    [gemma]="$ASSET_ROOT/models/google_gemma-2-2b-it"
)
declare -A DEFAULT_RAWS=(
    [qwen]="$ASSET_ROOT/data/raw/Qwen/Qwen2.5-14B-Instruct/generated_train.jsonl"
    [gemma]="$ASSET_ROOT/data/raw/google/gemma-2-9b-it/generated_train.jsonl"
)

CKPT="${CKPT:-${DEFAULT_CKPTS[$MODEL_TYPE]:?Set CKPT for MODEL_TYPE=$MODEL_TYPE}}"
RAW_DATA="${RAW_DATA:-${DEFAULT_RAWS[$MODEL_TYPE]:?Set RAW_DATA for MODEL_TYPE=$MODEL_TYPE}}"

CMD=(
    python tools/process_data_ultraInteract.py
    --base-path "$BASE_PATH"
    --data-dir "$RAW_DATA"
    --processed-data-dir "$PROCESSED_DATA_ROOT"
    --data-subset "$DATA_SUBSET"
    --model-path "$CKPT"
    --model-type "$MODEL_TYPE"
    --data-process-workers "${DATA_PROCESS_WORKERS:-8}"
    --max-length "${MAX_LENGTH:-1024}"
    --max-prompt-length "${MAX_PROMPT_LENGTH:-512}"
    --dev-num "${DEV_NUM:-512}"
    --seed "${PREPROCESS_SEED:-10}"
    "$@"
)

[[ "${DRY_RUN:-0}" == 1 ]] && { printf 'Command: '; printf '%q ' "${CMD[@]}"; printf '\n'; exit 0; }
"${CMD[@]}"
