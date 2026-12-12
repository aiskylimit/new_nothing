#!/bin/bash
set -euo pipefail

# ----------------------------------------------------------------------------
# Gate 1 + Gate 2 Diagnostic Runner on GPUs 5 and 7 (2 GPUs in parallel):
#   GPU 5 (GSM8K):
#     1) Llama-3.2-3B + --oracle-proxy-lora (Gate 1 + Gate 2 Cross-Family Oracle)
#     2) Qwen2.5-3B (Gate 1 zero-cost teacher baselines & bin counts)
#   GPU 7 (OASST1):
#     1) Llama-3.2-3B + --oracle-proxy-lora (Gate 1 + Gate 2 Cross-Family Oracle)
#     2) Qwen2.5-3B (Gate 1 zero-cost teacher baselines & bin counts)
# ----------------------------------------------------------------------------

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}${ROOT_DIR}"
export PYTORCH_ALLOC_CONF="expandable_segments:True"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"
export HF_HUB_DISABLE_TELEMETRY="${HF_HUB_DISABLE_TELEMETRY:-1}"
export DO_NOT_TRACK="${DO_NOT_TRACK:-1}"

GPU_IDS="${GPU_IDS:-5,7}"
IFS=',' read -r -a gpu_arr <<< "$GPU_IDS"
NUM_GPUS="${#gpu_arr[@]}"
if [[ "$NUM_GPUS" -eq 0 ]]; then
    echo "GPU_IDS must not be empty" >&2
    exit 1
fi

GPU_A="${gpu_arr[0]// /}"
if [[ "$NUM_GPUS" -ge 2 ]]; then
    GPU_B="${gpu_arr[1]// /}"
else
    GPU_B="$GPU_A"
fi

EXP_ROOT="${EXP_ROOT:-${ROOT_DIR}/experiments}"
OUT_DIR="${OUT_DIR:-${ROOT_DIR}/diagnostics/results_gates}"
TEACHER_MODEL="${TEACHER_MODEL:-models/DeepSeek-R1-Distill-Qwen-7B}"
PROXY_MODEL="${PROXY_MODEL:-models/Qwen2.5-3B}"
QWEN_STUDENT="${QWEN_STUDENT:-models/Qwen2.5-3B}"
LLAMA_STUDENT="${LLAMA_STUDENT:-models/Llama-3.2-3B}"
GSM8K_PATH="${GSM8K_PATH:-datasets/gsm8k}"
OASST1_RAW_PATH="${OASST1_RAW_PATH:-datasets/oasst1}"
NUM_TRACES="${NUM_TRACES:-64}"
NUM_POSITIONS="${NUM_POSITIONS:-256}"
WARMUP_STEPS="${WARMUP_STEPS:-5}"
TOPK="${TOPK:-64}"

mkdir -p "$OUT_DIR"

COMMON_ARGS=(
    --exp-root "$EXP_ROOT"
    --teacher-model "$TEACHER_MODEL"
    --proxy-model "$PROXY_MODEL"
    --num-traces "$NUM_TRACES"
    --num-positions "$NUM_POSITIONS"
    --warmup-steps "$WARMUP_STEPS"
    --topk "$TOPK"
)

run_gsm8k_worker() {
    local gpu="$1"
    echo "[Gate Worker GPU=${gpu}] Starting GSM8K (Llama Oracle + Qwen Gate 1)..."
    CUDA_VISIBLE_DEVICES="$gpu" python "${ROOT_DIR}/diagnostics/diagnose_lora_ntk.py" \
        "${COMMON_ARGS[@]}" \
        --dataset gsm8k \
        --dataset-path "$GSM8K_PATH" \
        --student-model "$LLAMA_STUDENT" \
        --lora-mode checkpoint \
        --oracle-proxy-lora \
        --proxy-lora-mode checkpoint \
        --output "${OUT_DIR}/gate12_llama_gsm8k_oracle.json"

    CUDA_VISIBLE_DEVICES="$gpu" python "${ROOT_DIR}/diagnostics/diagnose_lora_ntk.py" \
        "${COMMON_ARGS[@]}" \
        --dataset gsm8k \
        --dataset-path "$GSM8K_PATH" \
        --student-model "$QWEN_STUDENT" \
        --lora-mode checkpoint \
        --output "${OUT_DIR}/gate1_qwen_gsm8k.json"
}

run_oasst1_worker() {
    local gpu="$1"
    echo "[Gate Worker GPU=${gpu}] Starting OASST1 (Llama Oracle + Qwen Gate 1)..."
    CUDA_VISIBLE_DEVICES="$gpu" python "${ROOT_DIR}/diagnostics/diagnose_lora_ntk.py" \
        "${COMMON_ARGS[@]}" \
        --dataset oasst1 \
        --dataset-path "$OASST1_RAW_PATH" \
        --student-model "$LLAMA_STUDENT" \
        --lora-mode checkpoint \
        --oracle-proxy-lora \
        --proxy-lora-mode checkpoint \
        --output "${OUT_DIR}/gate12_llama_oasst1_oracle.json"

    CUDA_VISIBLE_DEVICES="$gpu" python "${ROOT_DIR}/diagnostics/diagnose_lora_ntk.py" \
        "${COMMON_ARGS[@]}" \
        --dataset oasst1 \
        --dataset-path "$OASST1_RAW_PATH" \
        --student-model "$QWEN_STUDENT" \
        --lora-mode checkpoint \
        --output "${OUT_DIR}/gate1_qwen_oasst1.json"
}

pids=()
if [[ "$GPU_A" == "$GPU_B" ]]; then
    run_gsm8k_worker "$GPU_A"
    run_oasst1_worker "$GPU_A"
else
    run_gsm8k_worker "$GPU_A" &
    pids+=("$!")
    run_oasst1_worker "$GPU_B" &
    pids+=("$!")

    status=0
    for pid in "${pids[@]}"; do
        if ! wait "$pid"; then
            status=1
        fi
    done
    if [[ "$status" -ne 0 ]]; then
        echo "[Gate 1+2] One or more diagnostic workers failed." >&2
        exit "$status"
    fi
fi

python "${ROOT_DIR}/diagnostics/diagnose_lora_ntk.py" --summarize-dir "$OUT_DIR"
