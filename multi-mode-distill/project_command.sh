#!/usr/bin/env bash
set -euo pipefail

BASE_PATH="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$BASE_PATH"

[[ "${DRY_RUN:-0}" == 1 ]] || source "${VENV_PATH:-/mnt/local/uvenvs/multi-mode-distill}/bin/activate"

export ASSET_ROOT="${ASSET_ROOT:-/mnt/local/aiskylimit_new_nothing/multi-mode-distill}"
export CKPT="${CKPT:-$ASSET_ROOT/models/Qwen/Qwen2.5-0.5B-Instruct}"
export TEACHER_CKPT="${TEACHER_CKPT:-$ASSET_ROOT/models/Qwen2.5_14B-Instruct}"
export PROCESSED_DATA_ROOT="${PROCESSED_DATA_ROOT:-$ASSET_ROOT/processed_data/ultraInteract}"
export DATA_SUBSET="${DATA_SUBSET:-math_boxed}"
export CUDA_DEVICES="${CUDA_DEVICES:-4,5}"
export SEED="${SEED:-42}"

# Shared training configuration matching AMiD and CSD.
export BATCH_SIZE="${BATCH_SIZE:-8}"
export GRAD_ACC="${GRAD_ACC:-4}"
export EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-16}"
export LR="${LR:-2e-5}"
export EPOCHS="${EPOCHS:-2}"
export LR_DECAY_STYLE="${LR_DECAY_STYLE:-cosine}"
export WARMUP_ITERS="${WARMUP_ITERS:-0}"
export MAX_LENGTH="${MAX_LENGTH:-1024}"
export MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-512}"
export DEV_NUM="${DEV_NUM:-512}"
export LORA_R="${LORA_R:-16}"
export LORA_ALPHA="${LORA_ALPHA:-128}"
export LORA_DROPOUT="${LORA_DROPOUT:-0.05}"
export SAVE_INTERVAL="${SAVE_INTERVAL:-0}"

# Eval settings: 5 math tasks (math500, aime24, gsm8k, gsm_plus, minerva_math) + automatic summary table.
export EVAL_TASK="${EVAL_TASK:-${RIVAD_EVAL_TASK:-math_all}}"
export MATH_TASKS="${MATH_TASKS:-math500,aime24}"
export MATH_EVAL_K="${MATH_EVAL_K:-8}"

export PYTHONPATH="$BASE_PATH${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="$CUDA_DEVICES"
export TOKENIZERS_PARALLELISM=false
export DATA_DIR="${DATA_DIR:-$(python3 -c 'import sys; from tools.process_data_ultraInteract import resolve_processed_data_dir; print(resolve_processed_data_dir(*sys.argv[1:]))' \
    "$PROCESSED_DATA_ROOT" "$CKPT" "$BASE_PATH" "$DATA_SUBSET")}"

# Step 0: Process data (skipped by default; set SKIP_PROCESS_DATA=0 to run).
if [[ "${SKIP_PROCESS_DATA:-1}" != 1 ]]; then
    printf '\n=== [0/2] Process data (subset=%s -> %s) ===\n' "$DATA_SUBSET" "$DATA_DIR"
    MODEL_TYPE=qwen DATA_SUBSET="$DATA_SUBSET" bash "$BASE_PATH/scripts/data/process_ultraInteract.sh"
fi

CHECKPOINT_FILE="$(mktemp)"
trap 'rm -f -- "$CHECKPOINT_FILE"' EXIT

run_method() {
    local label="$1" train_script="$2" save_path="$3" eval_task="$4"
    shift 4
    : > "$CHECKPOINT_FILE"

    printf '\n=== [%s] Train (subset=%s, seed=%s) ===\n' "$label" "$DATA_SUBSET" "$SEED"
    SAVE_PATH="$save_path" FINAL_CHECKPOINT_FILE="$CHECKPOINT_FILE" \
        bash "$train_script" "$@"

    local lora_path="$save_path/<final_step>"
    if [[ "${DRY_RUN:-0}" != 1 ]]; then
        lora_path="$(cat "$CHECKPOINT_FILE")"
    fi

    printf '\n=== [%s] Eval (%s) ===\n' "$label" "$eval_task"
    LORA_PATH="$lora_path" MODEL_PATH="$CKPT" SAVE_PATH="$save_path" \
        EVAL_OUTPUT_DIR="$lora_path/evaluation" \
        EVAL_MAX_LORA_RANK="${EVAL_MAX_LORA_RANK:-${LORA_R:-16}}" \
        bash "$BASE_PATH/scripts/eval/eval.sh" "$eval_task"
}

# 1/2: AMiD baseline on math_boxed
AMID_SAVE_PATH="${AMID_SAVE_PATH:-$BASE_PATH/results/amid/qwen2.5-0.5B-Instruct/${DATA_SUBSET}_seed${SEED}}"
run_method "1/2 AMiD" \
    "$BASE_PATH/scripts/amid/qwen/train_qwen2.5_14b_to_0.5b.sh" \
    "$AMID_SAVE_PATH" "$EVAL_TASK" "$@"

# 2/2: CSD baseline on math_boxed
CSD_SAVE_PATH="${CSD_SAVE_PATH:-$BASE_PATH/results/csd/qwen2.5-0.5B-Instruct/${DATA_SUBSET}_seed${SEED}}"
run_method "2/2 CSD" \
    "$BASE_PATH/scripts/csd/qwen/train_qwen2.5_14b_to_0.5b.sh" \
    "$CSD_SAVE_PATH" "$EVAL_TASK" "$@"
