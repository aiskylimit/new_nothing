#!/usr/bin/env bash
set -euo pipefail

BASE_PATH="${BASE_PATH:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$BASE_PATH"
export PYTHONPATH="$BASE_PATH${PYTHONPATH:+:$PYTHONPATH}"
export TF_CPP_MIN_LOG_LEVEL=3

ASSET_ROOT="${ASSET_ROOT:-/mnt/local/aiskylimit_new_nothing/multi-mode-distill}"
MODEL_TYPE="${MODEL_TYPE:-qwen}"
PROCESSED_DATA_ROOT="${PROCESSED_DATA_ROOT:-$ASSET_ROOT/processed_data/ultraInteract}"
SFT_DATA="${SFT_DATA:-$ASSET_ROOT/data/raw/openbmb_UltraInteract_sft}"

declare -A DEFAULT_TEACHERS=(
    [qwen]="$ASSET_ROOT/models/Qwen2.5_14B-Instruct"
    [gemma]="$ASSET_ROOT/models/google_gemma-2-9b-it"
    [gemma2]="$ASSET_ROOT/models/google_gemma-2-9b-it"
    [gemma3]="$ASSET_ROOT/models/google_gemma-3-4b-it"
)

TEACHER_CKPT="${TEACHER_CKPT:-${DEFAULT_TEACHERS[$MODEL_TYPE]:-}}"
if [[ "$MODEL_TYPE" == qwen ]]; then
    BOXED_BASENAME="generated_train_math_boxed.jsonl"
    VERIFIED_BASENAME="generated_train_math_boxed_verified.jsonl"
else
    TEACHER_TAG="$(basename -- "${TEACHER_CKPT:-$MODEL_TYPE}")"
    BOXED_BASENAME="generated_train_math_boxed_${TEACHER_TAG}.jsonl"
    VERIFIED_BASENAME="generated_train_math_boxed_verified_${TEACHER_TAG}.jsonl"
fi

BOXED_DIR="$PROCESSED_DATA_ROOT/ultrainteract-math-boxed"
INPUT_JSONL="${INPUT_JSONL:-$BOXED_DIR/$BOXED_BASENAME}"
OUTPUT_JSONL="${OUTPUT_JSONL:-$BOXED_DIR/$VERIFIED_BASENAME}"
MULTI_GOLD_POLICY="${MULTI_GOLD_POLICY:-consensus}"
VERIFY_WORKERS="${VERIFY_WORKERS:-8}"
VERIFY_TIMEOUT="${VERIFY_TIMEOUT:-3}"
FORCE_VERIFY="${FORCE_VERIFY:-0}"

CMD=(
    python tools/verify_teacher_ultrainteract.py
    --input-jsonl "$INPUT_JSONL"
    --output-jsonl "$OUTPUT_JSONL"
    --sft-source "$SFT_DATA"
    --multi-gold-policy "$MULTI_GOLD_POLICY"
    --num-workers "$VERIFY_WORKERS"
    --timeout "$VERIFY_TIMEOUT"
)
if [[ "$FORCE_VERIFY" == 1 ]]; then
    CMD+=(--force)
fi
CMD+=("$@")

printf 'Command: '
printf '%q ' "${CMD[@]}"
printf '\n'

if [[ "${DRY_RUN:-0}" == 1 ]]; then
    exit 0
fi
exec "${CMD[@]}"
