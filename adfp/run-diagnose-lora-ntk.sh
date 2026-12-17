#!/bin/bash
set -euo pipefail

# ----------------------------------------------------------------------------
# Step 0 Diagnostic: 4-GPU parallel exact LoRA NTK alignment check
#   GPU 0: Qwen2.5-3B (Proxy == Student, init LoRA) on GSM8K
#   GPU 1: Qwen2.5-3B (Proxy == Student, trained/warmup LoRA) on GSM8K
#   GPU 2: Qwen2.5-3B (Proxy == Student, trained/warmup LoRA) on OASST1
#   GPU 3: Llama-3.2-3B (Proxy != Student, trained/warmup LoRA) on GSM8K
# ----------------------------------------------------------------------------

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}${ROOT_DIR}"
export PYTORCH_ALLOC_CONF="expandable_segments:True"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"
export HF_HUB_DISABLE_TELEMETRY="${HF_HUB_DISABLE_TELEMETRY:-1}"
export DO_NOT_TRACK="${DO_NOT_TRACK:-1}"

GPU_IDS="${GPU_IDS:-0,1,2,3}"
IFS=',' read -r -a gpu_arr <<< "$GPU_IDS"
NUM_GPUS="${#gpu_arr[@]}"
if [[ "$NUM_GPUS" -eq 0 ]]; then
    echo "GPU_IDS must not be empty" >&2
    exit 1
fi

EXP_ROOT="${EXP_ROOT:-${ROOT_DIR}/experiments}"
OUT_DIR="${OUT_DIR:-${ROOT_DIR}/diagnostics/results}"
TEACHER_MODEL="${TEACHER_MODEL:-models/DeepSeek-R1-Distill-Qwen-7B}"
PROXY_MODEL="${PROXY_MODEL:-models/Qwen2.5-3B}"
QWEN_STUDENT="${QWEN_STUDENT:-models/Qwen2.5-3B}"
LLAMA_STUDENT="${LLAMA_STUDENT:-models/Llama-3.2-3B}"
GSM8K_PATH="${GSM8K_PATH:-datasets/gsm8k}"
OASST1_RAW_PATH="${OASST1_RAW_PATH:-datasets/oasst1}"
NUM_TRACES="${NUM_TRACES:-32}"
NUM_POSITIONS="${NUM_POSITIONS:-128}"
WARMUP_STEPS="${WARMUP_STEPS:-5}"
TOPK="${TOPK:-64}"

mkdir -p "$OUT_DIR"

gpu_for() {
    local idx=$1
    local mapped=$(( idx % NUM_GPUS ))
    echo "${gpu_arr[$mapped]// /}"
}

COMMON_ARGS=(
    --exp-root "$EXP_ROOT"
    --teacher-model "$TEACHER_MODEL"
    --proxy-model "$PROXY_MODEL"
    --num-traces "$NUM_TRACES"
    --num-positions "$NUM_POSITIONS"
    --warmup-steps "$WARMUP_STEPS"
    --topk "$TOPK"
)

pids=()

CUDA_VISIBLE_DEVICES="$(gpu_for 0)" python "${ROOT_DIR}/diagnostics/diagnose_lora_ntk.py" \
    "${COMMON_ARGS[@]}" \
    --dataset gsm8k \
    --dataset-path "$GSM8K_PATH" \
    --student-model "$QWEN_STUDENT" \
    --lora-mode init \
    --output "${OUT_DIR}/qwen_gsm8k_init.json" \
    "$@" &
pids+=("$!")

CUDA_VISIBLE_DEVICES="$(gpu_for 1)" python "${ROOT_DIR}/diagnostics/diagnose_lora_ntk.py" \
    "${COMMON_ARGS[@]}" \
    --dataset gsm8k \
    --dataset-path "$GSM8K_PATH" \
    --student-model "$QWEN_STUDENT" \
    --lora-mode checkpoint \
    --output "${OUT_DIR}/qwen_gsm8k_trained.json" \
    "$@" &
pids+=("$!")

CUDA_VISIBLE_DEVICES="$(gpu_for 2)" python "${ROOT_DIR}/diagnostics/diagnose_lora_ntk.py" \
    "${COMMON_ARGS[@]}" \
    --dataset oasst1 \
    --dataset-path "$OASST1_RAW_PATH" \
    --student-model "$QWEN_STUDENT" \
    --lora-mode checkpoint \
    --output "${OUT_DIR}/qwen_oasst1_trained.json" \
    "$@" &
pids+=("$!")

CUDA_VISIBLE_DEVICES="$(gpu_for 3)" python "${ROOT_DIR}/diagnostics/diagnose_lora_ntk.py" \
    "${COMMON_ARGS[@]}" \
    --dataset gsm8k \
    --dataset-path "$GSM8K_PATH" \
    --student-model "$LLAMA_STUDENT" \
    --lora-mode checkpoint \
    --output "${OUT_DIR}/llama_gsm8k_trained.json" \
    "$@" &
pids+=("$!")

status=0
for pid in "${pids[@]}"; do
    if ! wait "$pid"; then
        status=1
    fi
done

if [[ "$status" -ne 0 ]]; then
    echo "[Step 0] One or more diagnostic workers failed." >&2
    exit "$status"
fi

python "${ROOT_DIR}/diagnostics/diagnose_lora_ntk.py" --summarize-dir "$OUT_DIR"
