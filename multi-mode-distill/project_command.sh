#!/usr/bin/env bash
set -euo pipefail

BASE_PATH="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$BASE_PATH"

[[ "${DRY_RUN:-0}" == 1 ]] || source "${VENV_PATH:-/mnt/local/uvenvs/multi-mode-distill}/bin/activate"

export ASSET_ROOT="${ASSET_ROOT:-/mnt/local/aiskylimit_new_nothing/multi-mode-distill}"
export CKPT="${CKPT:-$ASSET_ROOT/models/Qwen/Qwen2.5-0.5B-Instruct}"
export TEACHER_CKPT="${TEACHER_CKPT:-$ASSET_ROOT/models/Qwen2.5_14B-Instruct}"
export PROCESSED_DATA_ROOT="${PROCESSED_DATA_ROOT:-$ASSET_ROOT/processed_data/ultraInteract}"
export DATA_SUBSET="${DATA_SUBSET:-math}"
export EVAL_TASK="${EVAL_TASK:-math}"
export CUDA_DEVICES="${CUDA_DEVICES:-4,5}"
export SEED="${SEED:-42}"

export PYTHONPATH="$BASE_PATH${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="$CUDA_DEVICES"
export TOKENIZERS_PARALLELISM=false
export DATA_DIR="${DATA_DIR:-$(python3 -c 'import sys; from tools.process_data_ultraInteract import resolve_processed_data_dir; print(resolve_processed_data_dir(*sys.argv[1:]))' \
    "$PROCESSED_DATA_ROOT" "$CKPT" "$BASE_PATH" "$DATA_SUBSET")}"

# printf '\n=== [1/4] Process data (ultrainteract + ultrainteract-math) ===\n'
# MODEL_TYPE=qwen DATA_SUBSET=both bash "$BASE_PATH/scripts/data/process_ultraInteract.sh"

CHECKPOINT_FILE="$(mktemp)"
trap 'rm -f -- "$CHECKPOINT_FILE"' EXIT

run_method() {
    local label="$1" train_script="$2" save_path="$3"
    shift 3
    : > "$CHECKPOINT_FILE"

    printf '\n=== [%s] Train (subset=%s, seed=%s) ===\n' "$label" "$DATA_SUBSET" "$SEED"
    SAVE_PATH="$save_path" FINAL_CHECKPOINT_FILE="$CHECKPOINT_FILE" \
        bash "$train_script" "$@"

    local lora_path="$save_path/<final_step>"
    if [[ "${DRY_RUN:-0}" != 1 ]]; then
        lora_path="$(cat "$CHECKPOINT_FILE")"
    fi

    printf '\n=== [%s] Eval (%s) ===\n' "$label" "$EVAL_TASK"
    LORA_PATH="$lora_path" MODEL_PATH="$CKPT" SAVE_PATH="$save_path" \
        EVAL_OUTPUT_DIR="$lora_path/evaluation" \
        EVAL_MAX_LORA_RANK="${EVAL_MAX_LORA_RANK:-${LORA_R:-16}}" \
        bash "$BASE_PATH/scripts/eval/eval.sh" "$EVAL_TASK"
}

# run_method "2/4 AMiD" "$BASE_PATH/scripts/amid/qwen/train_qwen2.5_14b_to_0.5b.sh" \
#     "$BASE_PATH/results/amid/qwen2.5-0.5B-Instruct/seed${SEED}" "$@"

AMID_LORA_PATH="/mnt/local/aiskylimit_new_nothing/multi-mode-distill/results/amid/qwen2.5-0.5B-Instruct/seed42/1398"
printf '\n=== [2/4 AMiD] Eval (%s) ===\n' "$EVAL_TASK"
LORA_PATH="$AMID_LORA_PATH" MODEL_PATH="$CKPT" \
    SAVE_PATH="$(dirname -- "$AMID_LORA_PATH")" \
    EVAL_OUTPUT_DIR="$AMID_LORA_PATH/evaluation" \
    EVAL_MAX_LORA_RANK="${EVAL_MAX_LORA_RANK:-${LORA_R:-16}}" \
    bash "$BASE_PATH/scripts/eval/eval.sh" "$EVAL_TASK"

run_method "3/4 CSD" "$BASE_PATH/scripts/csd/qwen/train_qwen2.5_14b_to_0.5b.sh" \
    "$BASE_PATH/results/csd/qwen2.5-0.5B-Instruct/seed${SEED}" "$@"

printf '\n=== [4/4] Eval Base Model (%s) ===\n' "$EVAL_TASK"
BASE_SAVE_PATH="${BASE_SAVE_PATH:-$BASE_PATH/results/base/qwen2.5-0.5B-Instruct}"
NO_LORA=1 MODEL_PATH="$CKPT" SAVE_PATH="$BASE_SAVE_PATH" \
    EVAL_OUTPUT_DIR="$BASE_SAVE_PATH/evaluation" \
    bash "$BASE_PATH/scripts/eval/eval.sh" "$EVAL_TASK"
