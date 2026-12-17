#!/bin/bash
set -euo pipefail

# ----------------------------------------------------------------------------
# Stage 6 – Evaluate final student LoRA checkpoints on GSM8K train and test
# ----------------------------------------------------------------------------

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}${ROOT_DIR}"
export PYTORCH_ALLOC_CONF="expandable_segments:True"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"
export HF_HUB_DISABLE_TELEMETRY="${HF_HUB_DISABLE_TELEMETRY:-1}"
export DO_NOT_TRACK="${DO_NOT_TRACK:-1}"
export VLLM_WORKER_MULTIPROC_METHOD="${VLLM_WORKER_MULTIPROC_METHOD:-spawn}"

GPU_IDS="${GPU_IDS:-0}"
IFS=',' read -r -a gpu_arr <<< "$GPU_IDS"
NUM_GPUS="${#gpu_arr[@]}"
if [[ "$NUM_GPUS" -eq 0 ]]; then
    echo "GPU_IDS must not be empty" >&2
    exit 1
fi
export VLLM_ENABLE_V1_MULTIPROCESSING=0

EXP_ROOT="${EXP_ROOT:-${ROOT_DIR}/experiments}"
EXP_DIR="${EXP_DIR:-}"
EXP_FILTER="${EXP_FILTER:-gsm8k}"
GSM8K_PATH="${GSM8K_PATH:-datasets/gsm8k}"
TEACHER_MODEL="${TEACHER_MODEL:-models/DeepSeek-R1-Distill-Qwen-7B}"
MODELS_DIR="${MODELS_DIR:-models}"
SPLITS="${SPLITS:-train test}"
STUDENT_TAG="${STUDENT_TAG:-}"
EPOCHS_FILTER="${EPOCHS_FILTER:-}"
LR_FILTER="${LR_FILTER:-}"
METHOD_FILTER="${METHOD_FILTER:-}"
STAGE6_BACKEND="${STAGE6_BACKEND:-auto}"
EVAL_BATCH="${EVAL_BATCH:-128}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-512}"
MAX_ANSWER_TOKENS="${MAX_ANSWER_TOKENS:-32}"
TEMPERATURE="${TEMPERATURE:-0.0}"
TOP_P="${TOP_P:-1.0}"
SEED="${SEED:-42}"
VLLM_MAX_MODEL_LEN="${VLLM_MAX_MODEL_LEN:-4096}"
VLLM_GPU_MEM_UTIL="${VLLM_GPU_MEM_UTIL:-0.85}"
VLLM_CHUNK_SIZE="${VLLM_CHUNK_SIZE:-0}"
VLLM_ENFORCE_EAGER="${VLLM_ENFORCE_EAGER:-1}"
FORCE_STAGE6="${FORCE_STAGE6:-0}"
RUN_COLLECT="${RUN_COLLECT:-1}"

read -r -a split_arr <<< "$SPLITS"

stage6_args=(
    --exp-root "$EXP_ROOT"
    --exp-filter "$EXP_FILTER"
    --splits "${split_arr[@]}"
    --backend "$STAGE6_BACKEND"
    --batch-size "$EVAL_BATCH"
    --max-new-tokens "$MAX_NEW_TOKENS"
    --max-answer-tokens "$MAX_ANSWER_TOKENS"
    --temperature "$TEMPERATURE"
    --top-p "$TOP_P"
    --seed "$SEED"
    --vllm-max-model-len "$VLLM_MAX_MODEL_LEN"
    --vllm-gpu-memory-utilization "$VLLM_GPU_MEM_UTIL"
    --vllm-chunk-size "$VLLM_CHUNK_SIZE"
)

if [[ -n "$EXP_DIR" ]]; then
    stage6_args+=(--exp-dir "$EXP_DIR")
fi
if [[ -n "$GSM8K_PATH" ]]; then
    stage6_args+=(--dataset-path "$GSM8K_PATH")
fi
if [[ -n "$TEACHER_MODEL" ]]; then
    stage6_args+=(--teacher-model "$TEACHER_MODEL")
fi
if [[ -n "$MODELS_DIR" ]]; then
    stage6_args+=(--models-dir "$MODELS_DIR")
fi
if [[ -n "$STUDENT_TAG" ]]; then
    stage6_args+=(--student-tag "$STUDENT_TAG")
fi
if [[ -n "$EPOCHS_FILTER" ]]; then
    stage6_args+=(--epochs "$EPOCHS_FILTER")
fi
if [[ -n "$LR_FILTER" ]]; then
    stage6_args+=(--lr "$LR_FILTER")
fi
if [[ -n "$METHOD_FILTER" ]]; then
    stage6_args+=(--method-filter "$METHOD_FILTER")
fi
if [[ "$VLLM_ENFORCE_EAGER" == "1" ]]; then
    stage6_args+=(--vllm-enforce-eager)
else
    stage6_args+=(--no-vllm-enforce-eager)
fi
if [[ "$FORCE_STAGE6" == "1" ]]; then
    stage6_args+=(--force)
fi

if [[ "$NUM_GPUS" -eq 1 ]]; then
    CUDA_VISIBLE_DEVICES="${gpu_arr[0]// /}" python "${ROOT_DIR}/stages/stage6_student_gsm8k_eval.py" \
        "${stage6_args[@]}" \
        "$@"
else
    pids=()
    for idx in "${!gpu_arr[@]}"; do
        gpu_id="${gpu_arr[$idx]// /}"
        CUDA_VISIBLE_DEVICES="$gpu_id" python "${ROOT_DIR}/stages/stage6_student_gsm8k_eval.py" \
            "${stage6_args[@]}" \
            --shard-index "$idx" \
            --num-shards "$NUM_GPUS" \
            "$@" &
        pids+=("$!")
    done

    status=0
    for pid in "${pids[@]}"; do
        if ! wait "$pid"; then
            status=1
        fi
    done
    if [[ "$status" -ne 0 ]]; then
        echo "[Stage 6] One or more GPU shard workers failed." >&2
        exit "$status"
    fi
fi

if [[ "$RUN_COLLECT" == "1" ]]; then
    python "${ROOT_DIR}/collect_eval_results.py" --exp-root "$EXP_ROOT"
fi
