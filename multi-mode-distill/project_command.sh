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

# Eval settings: RIVAD on 5 math + 2 GPQA; AMiD/CSD/Base CPU re-grade pass@1,3,5 on math500 + aime24.
export RIVAD_EVAL_TASK="${RIVAD_EVAL_TASK:-math_all}"
export MATH_TASKS="${MATH_TASKS:-math500,aime24}"
export MATH_EVAL_K="${MATH_EVAL_K:-8}"
EVAL_PYTHON="${EVAL_PYTHON:-${VENV_PATH:-/mnt/local/uvenvs/multi-mode-distill}/bin/python}"

export PYTHONPATH="$BASE_PATH${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="$CUDA_DEVICES"
export TOKENIZERS_PARALLELISM=false
export DATA_DIR="${DATA_DIR:-$(python3 -c 'import sys; from tools.process_data_ultraInteract import resolve_processed_data_dir; print(resolve_processed_data_dir(*sys.argv[1:]))' \
    "$PROCESSED_DATA_ROOT" "$CKPT" "$BASE_PATH" "$DATA_SUBSET")}"

# printf '\n=== Process data (ultrainteract + ultrainteract-math) ===\n'
# MODEL_TYPE=qwen DATA_SUBSET=both bash "$BASE_PATH/scripts/data/process_ultraInteract.sh"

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

grade_math() {
    local output_dir="$1"
    local cmd=("$EVAL_PYTHON" "$BASE_PATH/scripts/eval/eval_math.py" grade --output-dir "$output_dir" --tasks "$MATH_TASKS")
    if [[ "${DRY_RUN:-0}" == 1 ]]; then
        printf 'Command: '; printf '%q ' "${cmd[@]}"; printf '\n'
    else
        "${cmd[@]}"
    fi
}

run_method "1/5 RIVAD" "$BASE_PATH/scripts/rivad/qwen/train_qwen2.5_14b_to_0.5b.sh" \
    "$BASE_PATH/results/rivad/qwen2.5-0.5B-Instruct/seed${SEED}" "$RIVAD_EVAL_TASK" \
    --track-experiment --experiment-log-interval 100 "$@"

# run_method "AMiD" "$BASE_PATH/scripts/amid/qwen/train_qwen2.5_14b_to_0.5b.sh" \
#     "$BASE_PATH/results/amid/qwen2.5-0.5B-Instruct/seed${SEED}" "$RIVAD_EVAL_TASK" "$@"

AMID_LORA_PATH="${AMID_LORA_PATH:-$BASE_PATH/results/amid/qwen2.5-0.5B-Instruct/seed${SEED}/1398}"
printf '\n=== [2/5 AMiD] Grade (%s pass@1,3,5) + Eval (gpqa) ===\n' "$MATH_TASKS"
grade_math "$AMID_LORA_PATH/evaluation/math"
LORA_PATH="$AMID_LORA_PATH" MODEL_PATH="$CKPT" \
    SAVE_PATH="$(dirname -- "$AMID_LORA_PATH")" \
    EVAL_OUTPUT_DIR="$AMID_LORA_PATH/evaluation" \
    EVAL_MAX_LORA_RANK="${EVAL_MAX_LORA_RANK:-${LORA_R:-16}}" \
    bash "$BASE_PATH/scripts/eval/eval.sh" gpqa

# run_method "CSD" "$BASE_PATH/scripts/csd/qwen/train_qwen2.5_14b_to_0.5b.sh" \
#     "$BASE_PATH/results/csd/qwen2.5-0.5B-Instruct/seed${SEED}" "$RIVAD_EVAL_TASK" "$@"

CSD_LORA_PATH="${CSD_LORA_PATH:-$BASE_PATH/results/csd/qwen2.5-0.5B-Instruct/seed${SEED}/1398}"
printf '\n=== [3/5 CSD] Grade (%s pass@1,3,5) + Eval (gpqa) ===\n' "$MATH_TASKS"
grade_math "$CSD_LORA_PATH/evaluation/math"
LORA_PATH="$CSD_LORA_PATH" MODEL_PATH="$CKPT" \
    SAVE_PATH="$(dirname -- "$CSD_LORA_PATH")" \
    EVAL_OUTPUT_DIR="$CSD_LORA_PATH/evaluation" \
    EVAL_MAX_LORA_RANK="${EVAL_MAX_LORA_RANK:-${LORA_R:-16}}" \
    bash "$BASE_PATH/scripts/eval/eval.sh" gpqa

printf '\n=== [4/5 Base Student] Grade (%s pass@1,3,5) + Eval (gpqa) ===\n' "$MATH_TASKS"
BASE_SAVE_PATH="${BASE_SAVE_PATH:-$BASE_PATH/results/base/qwen2.5-0.5B-Instruct}"
grade_math "$BASE_SAVE_PATH/evaluation/math"
NO_LORA=1 MODEL_PATH="$CKPT" SAVE_PATH="$BASE_SAVE_PATH" \
    EVAL_OUTPUT_DIR="$BASE_SAVE_PATH/evaluation" \
    bash "$BASE_PATH/scripts/eval/eval.sh" gpqa

printf '\n=== [5/5 Teacher] Eval (gpqa) ===\n'
TEACHER_SAVE_PATH="${TEACHER_SAVE_PATH:-$BASE_PATH/results/teacher/qwen2.5-14B-Instruct}"
NO_LORA=1 MODEL_PATH="$TEACHER_CKPT" SAVE_PATH="$TEACHER_SAVE_PATH" \
    EVAL_OUTPUT_DIR="$TEACHER_SAVE_PATH/evaluation" \
    bash "$BASE_PATH/scripts/eval/eval.sh" gpqa
