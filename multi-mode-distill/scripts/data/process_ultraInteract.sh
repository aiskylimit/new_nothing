#!/usr/bin/env bash
set -euo pipefail

# Shared UltraInteract preprocessing wrapper used across RIVAD, AMiD, and CSD.
BASE_PATH="${BASE_PATH:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$BASE_PATH"
export PYTHONPATH="$BASE_PATH${PYTHONPATH:+:$PYTHONPATH}"
export TF_CPP_MIN_LOG_LEVEL=3

ASSET_ROOT="${ASSET_ROOT:-/mnt/local/aiskylimit_new_nothing/multi-mode-distill}"
MODEL_TYPE="${MODEL_TYPE:-qwen}"
DATA_SUBSET="${DATA_SUBSET:-math_boxed}"
PROCESSED_DATA_ROOT="${PROCESSED_DATA_ROOT:-$ASSET_ROOT/processed_data/ultraInteract}"

declare -A DEFAULT_CKPTS=(
    [qwen]="$ASSET_ROOT/models/Qwen/Qwen2.5-0.5B-Instruct"
    [gemma]="$ASSET_ROOT/models/google_gemma-2-2b-it"
    [gemma2]="$ASSET_ROOT/models/google_gemma-2-2b-it"
    [gemma3]="$ASSET_ROOT/models/google_gemma-3-1b-it"
)
declare -A DEFAULT_RAWS=(
    [qwen]="$ASSET_ROOT/data/raw/Qwen/Qwen2.5-14B-Instruct/generated_train.jsonl"
    [gemma]="$ASSET_ROOT/data/raw/google/gemma-2-9b-it/generated_train.jsonl"
    [gemma2]="$ASSET_ROOT/data/raw/google/gemma-2-9b-it/generated_train.jsonl"
    [gemma3]="$ASSET_ROOT/data/raw/google/gemma-3-4b-it/generated_train.jsonl"
)
declare -A DEFAULT_TEACHERS=(
    [qwen]="$ASSET_ROOT/models/Qwen2.5_14B-Instruct"
    [gemma]="$ASSET_ROOT/models/google_gemma-2-9b-it"
    [gemma2]="$ASSET_ROOT/models/google_gemma-2-9b-it"
    [gemma3]="$ASSET_ROOT/models/google_gemma-3-4b-it"
)

CKPT="${CKPT:-${DEFAULT_CKPTS[$MODEL_TYPE]:?Set CKPT for MODEL_TYPE=$MODEL_TYPE}}"
RAW_DATA="${RAW_DATA:-${DEFAULT_RAWS[$MODEL_TYPE]:?Set RAW_DATA for MODEL_TYPE=$MODEL_TYPE}}"
TEACHER_CKPT="${TEACHER_CKPT:-${DEFAULT_TEACHERS[$MODEL_TYPE]:-}}"
ENSURE_MATH_BOXED="${ENSURE_MATH_BOXED:-1}"
if [[ "$MODEL_TYPE" == qwen ]]; then
    BOXED_BASENAME="generated_train_math_boxed.jsonl"
else
    TEACHER_TAG="$(basename -- "${TEACHER_CKPT:-$MODEL_TYPE}")"
    BOXED_BASENAME="generated_train_math_boxed_${TEACHER_TAG}.jsonl"
fi
if [[ "$DATA_SUBSET" == math_boxed ]]; then
    DEFAULT_BOXED_JSONL="$PROCESSED_DATA_ROOT/ultrainteract-math-boxed/$BOXED_BASENAME"
else
    DEFAULT_BOXED_JSONL="$PROCESSED_DATA_ROOT/ultrainteract-math/$BOXED_BASENAME"
fi
BOXED_OUTPUT_JSONL="${BOXED_OUTPUT_JSONL:-$DEFAULT_BOXED_JSONL}"
BOXED_TP_SIZE="${BOXED_TP_SIZE:-1}"
BOXED_GPU_MEMORY_UTILIZATION="${BOXED_GPU_MEMORY_UTILIZATION:-0.85}"
BOXED_MAX_MODEL_LEN="${BOXED_MAX_MODEL_LEN:-4096}"
BOXED_MAX_NEW_TOKENS="${BOXED_MAX_NEW_TOKENS:-64}"
BOXED_ON_FAIL="${BOXED_ON_FAIL:-keep}"
FORCE_BOXED="${FORCE_BOXED:-0}"
VERIFY_WITH_SFT="${VERIFY_WITH_SFT:-1}"
ATTACH_SFT_ORIGINAL_RESPONSE="${ATTACH_SFT_ORIGINAL_RESPONSE:-1}"
FORCE_ATTACH_SFT="${FORCE_ATTACH_SFT:-0}"
SFT_DATA="${SFT_DATA:-$ASSET_ROOT/data/raw/openbmb_UltraInteract_sft}"
SFT_SPLIT="${SFT_SPLIT:-train}"
VERIFIED_OUTPUT_JSONL="${VERIFIED_OUTPUT_JSONL:-${BOXED_OUTPUT_JSONL%.jsonl}_verified.jsonl}"
VERIFY_MULTI_GOLD_POLICY="${VERIFY_MULTI_GOLD_POLICY:-consensus}"
VERIFY_WORKERS="${VERIFY_WORKERS:-8}"
VERIFY_TIMEOUT="${VERIFY_TIMEOUT:-3}"
FORCE_VERIFY="${FORCE_VERIFY:-0}"

NEED_BOXED_PREP=0
if [[ "$ENSURE_MATH_BOXED" == 1 || "$DATA_SUBSET" == math_boxed ]]; then
    if [[ ! -f "$BOXED_OUTPUT_JSONL" || "$FORCE_BOXED" == 1 ]]; then
        NEED_BOXED_PREP=1
    fi
fi

NEED_ATTACH_PREP=0
if [[ "$ATTACH_SFT_ORIGINAL_RESPONSE" == 1 && ( "$ENSURE_MATH_BOXED" == 1 || "$DATA_SUBSET" == math_boxed ) ]]; then
    if [[ "$NEED_BOXED_PREP" == 1 || "$FORCE_ATTACH_SFT" == 1 || "$FORCE_BOXED" == 1 || ! -f "$BOXED_OUTPUT_JSONL" ]]; then
        NEED_ATTACH_PREP=1
    elif ! python3 -c 'import sys; from tools.attach_sft_original_response import file_has_original_response; sys.exit(0 if file_has_original_response(sys.argv[1]) else 1)' "$BOXED_OUTPUT_JSONL"; then
        NEED_ATTACH_PREP=1
    fi
fi

NEED_VERIFY_PREP=0
if [[ "$VERIFY_WITH_SFT" == 1 && ( "$ENSURE_MATH_BOXED" == 1 || "$DATA_SUBSET" == math_boxed ) ]]; then
    if [[ ! -f "$VERIFIED_OUTPUT_JSONL" || "$FORCE_VERIFY" == 1 || "$FORCE_BOXED" == 1 || "$NEED_ATTACH_PREP" == 1 ]]; then
        NEED_VERIFY_PREP=1
    elif [[ "$ATTACH_SFT_ORIGINAL_RESPONSE" == 1 ]] && ! python3 -c 'import sys; from tools.attach_sft_original_response import file_has_original_response; sys.exit(0 if file_has_original_response(sys.argv[1]) else 1)' "$VERIFIED_OUTPUT_JSONL"; then
        NEED_VERIFY_PREP=1
    fi
fi

BOXED_CMD=()
if [[ "$NEED_BOXED_PREP" == 1 ]]; then
    BOXED_CMD=(
        python tools/ensure_math_boxed.py
        --input-jsonl "$RAW_DATA"
        --output-jsonl "$BOXED_OUTPUT_JSONL"
        --teacher-model-path "$TEACHER_CKPT"
        --tp-size "$BOXED_TP_SIZE"
        --gpu-memory-utilization "$BOXED_GPU_MEMORY_UTILIZATION"
        --max-model-len "$BOXED_MAX_MODEL_LEN"
        --max-new-tokens "$BOXED_MAX_NEW_TOKENS"
        --on-fail "$BOXED_ON_FAIL"
    )
    if [[ "$FORCE_BOXED" == 1 ]]; then
        BOXED_CMD+=(--force)
    fi
fi

ATTACH_CMD=()
if [[ "$NEED_ATTACH_PREP" == 1 ]]; then
    ATTACH_CMD=(
        python tools/attach_sft_original_response.py
        --input-jsonl "$BOXED_OUTPUT_JSONL"
        --output-jsonl "$BOXED_OUTPUT_JSONL"
        --sft-source "$SFT_DATA"
        --sft-split "$SFT_SPLIT"
    )
    if [[ "$FORCE_ATTACH_SFT" == 1 || "$FORCE_BOXED" == 1 ]]; then
        ATTACH_CMD+=(--force)
    fi
fi

VERIFY_CMD=()
if [[ "$NEED_VERIFY_PREP" == 1 ]]; then
    VERIFY_CMD=(
        python tools/verify_teacher_ultrainteract.py
        --input-jsonl "$BOXED_OUTPUT_JSONL"
        --output-jsonl "$VERIFIED_OUTPUT_JSONL"
        --sft-source "$SFT_DATA"
        --sft-split "$SFT_SPLIT"
        --multi-gold-policy "$VERIFY_MULTI_GOLD_POLICY"
        --num-workers "$VERIFY_WORKERS"
        --timeout "$VERIFY_TIMEOUT"
    )
    if [[ "$FORCE_VERIFY" == 1 || "$FORCE_BOXED" == 1 || "$NEED_ATTACH_PREP" == 1 || "$ATTACH_SFT_ORIGINAL_RESPONSE" == 1 ]]; then
        VERIFY_CMD+=(--force)
    fi
fi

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
)
if [[ "$ENSURE_MATH_BOXED" == 1 || "$DATA_SUBSET" == math_boxed ]]; then
    CMD+=(
        --ensure-math-boxed
        --teacher-model-path "$TEACHER_CKPT"
        --boxed-output-jsonl "$BOXED_OUTPUT_JSONL"
        --boxed-tp-size "$BOXED_TP_SIZE"
        --boxed-gpu-memory-utilization "$BOXED_GPU_MEMORY_UTILIZATION"
        --boxed-max-model-len "$BOXED_MAX_MODEL_LEN"
        --boxed-max-new-tokens "$BOXED_MAX_NEW_TOKENS"
        --boxed-on-fail "$BOXED_ON_FAIL"
    )
    if [[ "$ATTACH_SFT_ORIGINAL_RESPONSE" == 1 || "$VERIFY_WITH_SFT" == 1 ]]; then
        CMD+=(
            --sft-source "$SFT_DATA"
            --sft-split "$SFT_SPLIT"
        )
    fi
    if [[ "$ATTACH_SFT_ORIGINAL_RESPONSE" == 1 ]]; then
        CMD+=(--attach-sft-original-response)
    fi
    if [[ "$VERIFY_WITH_SFT" == 1 ]]; then
        CMD+=(
            --verify-with-sft
            --verified-output-jsonl "$VERIFIED_OUTPUT_JSONL"
            --verify-multi-gold-policy "$VERIFY_MULTI_GOLD_POLICY"
            --verify-workers "$VERIFY_WORKERS"
            --verify-timeout "$VERIFY_TIMEOUT"
        )
    fi
fi
CMD+=("$@")

if [[ "${DRY_RUN:-0}" == 1 ]]; then
    if [[ "$NEED_BOXED_PREP" == 1 ]]; then
        printf 'Command: '; printf '%q ' "${BOXED_CMD[@]}"; printf '\n'
    fi
    if [[ "$NEED_ATTACH_PREP" == 1 ]]; then
        printf 'Command: '; printf '%q ' "${ATTACH_CMD[@]}"; printf '\n'
    fi
    if [[ "$NEED_VERIFY_PREP" == 1 ]]; then
        printf 'Command: '; printf '%q ' "${VERIFY_CMD[@]}"; printf '\n'
    fi
    printf 'Command: '; printf '%q ' "${CMD[@]}"; printf '\n'
    exit 0
fi
if [[ "$NEED_BOXED_PREP" == 1 ]]; then
    "${BOXED_CMD[@]}"
fi
if [[ "$NEED_ATTACH_PREP" == 1 ]]; then
    "${ATTACH_CMD[@]}"
fi
if [[ "$NEED_VERIFY_PREP" == 1 ]]; then
    "${VERIFY_CMD[@]}"
fi
"${CMD[@]}"
