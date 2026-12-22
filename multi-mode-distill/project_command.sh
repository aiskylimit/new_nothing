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

# Step 0: Process data (automatically reuses saved generated_train_math_boxed.jsonl if present).
if [[ "${SKIP_PROCESS_DATA:-0}" != 1 ]]; then
    printf '\n=== [0/4] Process data (subset=%s -> %s) ===\n' "$DATA_SUBSET" "$DATA_DIR"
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

# Shared RIVAD settings (teacher_anchored + lazy eval starting from off_policy = 1.0).
ADAPTIVE_SCHEDULER_TYPE="${ADAPTIVE_SCHEDULER_TYPE:-teacher_anchored}"
ADAPTIVE_MODE_SET="${ADAPTIVE_MODE_SET:-all}"
KD_RATIO="${KD_RATIO:-1.0}"
SELF_DISTILL_MASK_KEPT_STEPS="${SELF_DISTILL_MASK_KEPT_STEPS:-1}"
SELF_DISTILL_CONTEXT_DROP_RATIO="${SELF_DISTILL_CONTEXT_DROP_RATIO:-0.5}"
RHO_SELF_INIT="${RHO_SELF_INIT:-0.0}"
RHO_ON_INIT="${RHO_ON_INIT:-0.0}"
RHO_SELF_MAX="${RHO_SELF_MAX:-0.15}"
RHO_ON_MAX="${RHO_ON_MAX:-0.15}"
RHO_SELF_INCREMENT="${RHO_SELF_INCREMENT:-0.05}"
RHO_ON_INCREMENT="${RHO_ON_INCREMENT:-0.025}"
ADAPTIVE_THRESHOLD="${ADAPTIVE_THRESHOLD:-0.02}"
GEN_TEMPERATURE="${GEN_TEMPERATURE:-0.7}"
GEN_TOP_P="${GEN_TOP_P:-0.95}"
USE_VLLM="${USE_VLLM:-1}"
VLLM_ENABLE_SLEEP_MODE="${VLLM_ENABLE_SLEEP_MODE:-0}"
ON_POLICY_POOL_SIZE="${ON_POLICY_POOL_SIZE:-128}"
ON_POLICY_POOL_MAX_AGE="${ON_POLICY_POOL_MAX_AGE:-50}"
ON_POLICY_START_EPOCH="${ON_POLICY_START_EPOCH:-0}"
EPOCH_BUFFER_RATIO="${EPOCH_BUFFER_RATIO:-0.25}"
EPOCH_BUFFER_START_EPOCH="${EPOCH_BUFFER_START_EPOCH:-1}"
EPOCH_BUFFER_MAX_SAMPLES="${EPOCH_BUFFER_MAX_SAMPLES:-0}"

run_rivad_setting() {
    local label="$1" entrypoint="$2" loss_type="$3" replay_flag="$4" save_tag="$5"
    shift 5
    local save_path="$BASE_PATH/results/rivad/qwen2.5-0.5B-Instruct/${save_tag}_${ADAPTIVE_SCHEDULER_TYPE}_${DATA_SUBSET}_seed${SEED}"

    RIVAD_ENTRYPOINT="$entrypoint" \
    ADAPTIVE_SCHEDULER_TYPE="$ADAPTIVE_SCHEDULER_TYPE" \
    ADAPTIVE_MODE_SET="$ADAPTIVE_MODE_SET" \
    DISTILL_LOSS_TYPE="$loss_type" \
    KD_RATIO="$KD_RATIO" \
    SELF_DISTILL_MASK_KEPT_STEPS="$SELF_DISTILL_MASK_KEPT_STEPS" \
    SELF_DISTILL_CONTEXT_DROP_RATIO="$SELF_DISTILL_CONTEXT_DROP_RATIO" \
    RHO_SELF_INIT="$RHO_SELF_INIT" \
    RHO_ON_INIT="$RHO_ON_INIT" \
    RHO_SELF_MAX="$RHO_SELF_MAX" \
    RHO_ON_MAX="$RHO_ON_MAX" \
    RHO_SELF_INCREMENT="$RHO_SELF_INCREMENT" \
    RHO_ON_INCREMENT="$RHO_ON_INCREMENT" \
    ADAPTIVE_THRESHOLD="$ADAPTIVE_THRESHOLD" \
    GEN_TEMPERATURE="$GEN_TEMPERATURE" \
    GEN_TOP_P="$GEN_TOP_P" \
    USE_VLLM="$USE_VLLM" \
    VLLM_ENABLE_SLEEP_MODE="$VLLM_ENABLE_SLEEP_MODE" \
    ON_POLICY_REPLAY="$replay_flag" \
    ON_POLICY_POOL_SIZE="$ON_POLICY_POOL_SIZE" \
    ON_POLICY_POOL_MAX_AGE="$ON_POLICY_POOL_MAX_AGE" \
    ON_POLICY_START_EPOCH="$ON_POLICY_START_EPOCH" \
    EPOCH_BUFFER_RATIO="$EPOCH_BUFFER_RATIO" \
    EPOCH_BUFFER_START_EPOCH="$EPOCH_BUFFER_START_EPOCH" \
    EPOCH_BUFFER_MAX_SAMPLES="$EPOCH_BUFFER_MAX_SAMPLES" \
        run_method "$label" \
        "$BASE_PATH/scripts/rivad/qwen/train_qwen2.5_14b_to_0.5b.sh" \
        "$save_path" "$EVAL_TASK" \
        --track-experiment --experiment-log-interval 100 "$@"
}

# 1/4: finetune.py + teacher_anchored (lazy, rho_self_init=0, rho_on_init=0) + AMiD
run_rivad_setting "1/4 RIVAD v1 (amid/${ADAPTIVE_SCHEDULER_TYPE})" \
    "finetune.py" "amid" 1 "v1_amid" "$@"

# 2/4: finetune.py + teacher_anchored (lazy, rho_self_init=0, rho_on_init=0) + CSD
run_rivad_setting "2/4 RIVAD v1 (csd/${ADAPTIVE_SCHEDULER_TYPE})" \
    "finetune.py" "csd" 1 "v1_csd" "$@"

# 3/4: finetune_v2.py (epoch-start verified buffer from Epoch 2) + teacher_anchored + AMiD
run_rivad_setting "3/4 RIVAD v2 (amid/${ADAPTIVE_SCHEDULER_TYPE})" \
    "finetune_v2.py" "amid" 0 "v2_amid" "$@"

# 4/4: finetune_v2.py (epoch-start verified buffer from Epoch 2) + teacher_anchored + CSD
run_rivad_setting "4/4 RIVAD v2 (csd/${ADAPTIVE_SCHEDULER_TYPE})" \
    "finetune_v2.py" "csd" 0 "v2_csd" "$@"
