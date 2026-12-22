#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES="${CUDA_DEVICES:-${CUDA_VISIBLE_DEVICES:-${GPU_IDS:-0,1}}}"
IFS=, read -r -a GPUS <<< "$CUDA_VISIBLE_DEVICES"

GPUS_PER_NODE=${#GPUS[@]}
NNODES="${NNODES:-1}"
DISTRIBUTED_ARGS=(
    --standalone
    --nproc_per_node "$GPUS_PER_NODE"
)

BASE_PATH="${BASE_PATH:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)}"
cd "$BASE_PATH"
BASE_PATH="$PWD"
ASSET_ROOT="${ASSET_ROOT:-/mnt/local/aiskylimit_new_nothing/multi-mode-distill}"
CKPT_NAME="qwen2.5-0.5B-Instruct"
TEACHER_CKPT_NAME="qwen2.5-14B-Instruct"
CKPT="${CKPT:-$ASSET_ROOT/models/Qwen/Qwen2.5-0.5B-Instruct}"
TEACHER_CKPT="${TEACHER_CKPT:-$ASSET_ROOT/models/Qwen2.5_14B-Instruct}"
PROCESSED_DATA_ROOT="${PROCESSED_DATA_ROOT:-$ASSET_ROOT/processed_data/ultraInteract}"
DATA_SUBSET="${DATA_SUBSET:-math_boxed}"
RESOLVED_DATA_DIR="$(PYTHONPATH="$BASE_PATH${PYTHONPATH:+:$PYTHONPATH}" python3 -c \
    'import sys; from tools.process_data_ultraInteract import resolve_processed_data_dir; print(resolve_processed_data_dir(*sys.argv[1:]))' \
    "$PROCESSED_DATA_ROOT" "$CKPT" "$BASE_PATH" "$DATA_SUBSET")"
DATA_DIR="${DATA_DIR:-$RESOLVED_DATA_DIR}"
DS_CONFIG="${DS_CONFIG:-$BASE_PATH/configs/deepspeed/ds_config_bf16.json}"

BATCH_SIZE="${BATCH_SIZE:-8}"
GRAD_ACC="${GRAD_ACC:-4}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-16}"
LR="${LR:-2e-5}"
EPOCHS="${EPOCHS:-2}"
LR_DECAY_STYLE="${LR_DECAY_STYLE:-wrmup_cosine}"
WARMUP_ITERS="${WARMUP_ITERS:-0}"
WARMUP_RATIO="${WARMUP_RATIO:-0.1}"
MAX_LENGTH="${MAX_LENGTH:-1024}"
MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-512}"
CONTEXT_MAX_NEW_TOKENS="${CONTEXT_MAX_NEW_TOKENS:-${SELF_DISTILL_CONTEXT_MAX_TOKENS:-1024}}"
T_MAX_PROMPT_LENGTH="${T_MAX_PROMPT_LENGTH:-1536}"
T_MAX_LENGTH="${T_MAX_LENGTH:-2560}"
EVAL_INTERVAL="${EVAL_INTERVAL:-100}"
NUM_WORKERS="${NUM_WORKERS:-4}"
DEV_NUM="${DEV_NUM:-512}"
SEED="${SEED:-10}"

ADAPTIVE_MODE_SET="${ADAPTIVE_MODE_SET:-all}"
ADAPTIVE_SCHEDULER_TYPE="${ADAPTIVE_SCHEDULER_TYPE:-legacy}"
case "$ADAPTIVE_MODE_SET" in
    all|on_self|off_self) ;;
    *) printf 'ADAPTIVE_MODE_SET must be all, on_self, or off_self\n' >&2; exit 2 ;;
esac
KD_RATIO="${KD_RATIO:-0.5}"
DISTILL_TOP_K="${DISTILL_TOP_K:-50}"
DISTILL_TEMPERATURE="${DISTILL_TEMPERATURE:-2.0}"
DISTILL_LOSS_TYPE="${DISTILL_LOSS_TYPE:-topk_fkl}"
SELF_DISTILL_LOSS_TYPE="${SELF_DISTILL_LOSS_TYPE:-}"
SELF_DISTILL_CONTEXT_DROP_RATIO="${SELF_DISTILL_CONTEXT_DROP_RATIO:-${SELF_DISTILL_CONTEXT_DROP_MAX:-0.5}}"
SELF_DISTILL_MASK_KEPT_STEPS="${SELF_DISTILL_MASK_KEPT_STEPS:-1}"
STEP_SEPARATOR="${STEP_SEPARATOR:-$'\n'}"
LORA_R="${LORA_R:-16}"
LORA_ALPHA="${LORA_ALPHA:-128}"
LORA_DROPOUT="${LORA_DROPOUT:-0.05}"
USE_VLLM="${USE_VLLM:-1}"
VLLM_GPU_MEMORY_UTILIZATION="${VLLM_GPU_MEMORY_UTILIZATION:-0.20}"
VLLM_ENABLE_SLEEP_MODE="${VLLM_ENABLE_SLEEP_MODE:-0}"
ON_POLICY_REPLAY="${ON_POLICY_REPLAY:-0}"
ON_POLICY_POOL_SIZE="${ON_POLICY_POOL_SIZE:-128}"
ON_POLICY_POOL_MAX_AGE="${ON_POLICY_POOL_MAX_AGE:-50}"
ON_POLICY_START_EPOCH="${ON_POLICY_START_EPOCH:-0}"
RIVAD_ENTRYPOINT="${RIVAD_ENTRYPOINT:-finetune.py}"
EPOCH_BUFFER_RATIO="${EPOCH_BUFFER_RATIO:-0.25}"
EPOCH_BUFFER_START_EPOCH="${EPOCH_BUFFER_START_EPOCH:-1}"
EPOCH_BUFFER_MAX_SAMPLES="${EPOCH_BUFFER_MAX_SAMPLES:-0}"
GEN_TEMPERATURE="${GEN_TEMPERATURE:-${TEMPERATURE:-0.7}}"
GEN_TOP_P="${GEN_TOP_P:-${TOP_P:-0.95}}"
GEN_TOP_K="${GEN_TOP_K:-${TOP_K:-0}}"

ADAPTIVE_MODE_SUFFIX=""
if [[ "$ADAPTIVE_MODE_SET" != all ]]; then
    ADAPTIVE_MODE_SUFFIX="_${ADAPTIVE_MODE_SET}"
fi
SAVE_PATH="${SAVE_PATH:-$BASE_PATH/results/rivad/${CKPT_NAME}/adaptive${ADAPTIVE_MODE_SUFFIX}_fkl_k${DISTILL_TOP_K}_bs${BATCH_SIZE}_ga${GRAD_ACC}_lr${LR}_seed${SEED}}"

OPTS=(
    --base-path "$BASE_PATH"
    --model-path "$CKPT" --model-type qwen --ckpt-name "$CKPT_NAME"
    --teacher-model-path "$TEACHER_CKPT" --teacher-model-type qwen --teacher-ckpt-name "$TEACHER_CKPT_NAME"
    --n-gpu "$GPUS_PER_NODE" --n-nodes "$NNODES" --bf16
    --data-dir "$DATA_DIR" --json-data --num-workers "$NUM_WORKERS" --dev-num "$DEV_NUM"
    --lr "$LR" --batch-size "$BATCH_SIZE" --eval-batch-size "$EVAL_BATCH_SIZE"
    --gradient-accumulation-steps "$GRAD_ACC" --gradient-checkpointing
    --lr-decay-style "$LR_DECAY_STYLE" --warmup-iters "$WARMUP_ITERS" --warmup-ratio "$WARMUP_RATIO"
    --weight-decay 1e-2 --clip-grad 1.0 --epochs "$EPOCHS"
    --max-length "$MAX_LENGTH" --max-prompt-length "$MAX_PROMPT_LENGTH"
    --t-max-length "$T_MAX_LENGTH" --t-max-prompt-length "$T_MAX_PROMPT_LENGTH"
    --type kd --do-sample
)

case "${EXPOSURE_SCHEDULE:-adaptive}" in
    adaptive)
        OPTS+=(--dual-adaptive-exposure --adaptive-mode-set "$ADAPTIVE_MODE_SET" --adaptive-scheduler-type "$ADAPTIVE_SCHEDULER_TYPE")
        ;;
    predetermined)
        OPTS+=(
            --predetermined-schedule
            --predetermined-off-init "${PREDETERMINED_OFF_INIT:-0.80}"
            --predetermined-self-init "${PREDETERMINED_SELF_INIT:-0.10}"
            --predetermined-on-init "${PREDETERMINED_ON_INIT:-0.10}"
            --predetermined-self-increment "${PREDETERMINED_SELF_INCREMENT:-0.02}"
            --predetermined-on-increment "${PREDETERMINED_ON_INCREMENT:-0.02}"
            --predetermined-self-max "${PREDETERMINED_SELF_MAX:-0.25}"
            --predetermined-on-max "${PREDETERMINED_ON_MAX:-0.25}"
            --predetermined-update-interval "${PREDETERMINED_UPDATE_INTERVAL:-1}"
        )
        ;;
    *) printf 'EXPOSURE_SCHEDULE must be adaptive or predetermined\n' >&2; exit 2 ;;
esac

OPTS+=(
    --rho-self-init "${RHO_SELF_INIT:-0.1}" --rho-on-init "${RHO_ON_INIT:-0.05}"
    --rho-self-max "${RHO_SELF_MAX:-0.25}" --rho-on-max "${RHO_ON_MAX:-0.25}"
    --rho-self-increment "${RHO_SELF_INCREMENT:-0.05}" --rho-on-increment "${RHO_ON_INCREMENT:-0.025}"
    --adaptive-threshold "${ADAPTIVE_THRESHOLD:-${ADAPTIVE_IMPROVEMENT_THRESHOLD:-${ADAPTIVE_DETERIORATION_THRESHOLD:-0.05}}}"
    --self-distill-eval-seed "${SELF_DISTILL_EVAL_SEED:-1234}"
    --self-distill-context-drop-ratio "$SELF_DISTILL_CONTEXT_DROP_RATIO"
    --self-distill-context-max-tokens "$CONTEXT_MAX_NEW_TOKENS"
    --kd-ratio "$KD_RATIO"
    --distill-top-k "$DISTILL_TOP_K" --distill-temperature "$DISTILL_TEMPERATURE"
    --distill-loss-type "$DISTILL_LOSS_TYPE"
    --step-separator "$STEP_SEPARATOR"
    --peft lora --peft-lora-r "$LORA_R" --peft-lora-alpha "$LORA_ALPHA" --peft-lora-dropout "$LORA_DROPOUT"
    --do-train --do-valid
    --save-interval "${SAVE_INTERVAL:--1}" --eval-interval "$EVAL_INTERVAL" --log-interval 10 --mid-log-num 0
    --save "$SAVE_PATH" --seed "$SEED" --seed-data "$SEED" --seed-lm "$SEED"
    --top-k "$GEN_TOP_K" --top-p "$GEN_TOP_P" --temperature "$GEN_TEMPERATURE" --repetition-penalty 1.0 --num-beams 1
    --deepspeed --deepspeed_config "$DS_CONFIG"
)
if [[ "$USE_VLLM" == 1 ]]; then
    OPTS+=(--use-vllm --vllm-gpu-memory-utilization "$VLLM_GPU_MEMORY_UTILIZATION")
fi
if [[ "$VLLM_ENABLE_SLEEP_MODE" == 1 ]]; then
    OPTS+=(--vllm-enable-sleep-mode)
fi
if [[ "$ON_POLICY_REPLAY" == 1 ]]; then
    OPTS+=(
        --on-policy-replay
        --on-policy-pool-size "$ON_POLICY_POOL_SIZE"
        --on-policy-pool-max-age "$ON_POLICY_POOL_MAX_AGE"
    )
fi
if [[ "$ON_POLICY_START_EPOCH" -gt 0 ]]; then
    OPTS+=(--on-policy-start-epoch "$ON_POLICY_START_EPOCH")
fi
if [[ "$RIVAD_ENTRYPOINT" == "finetune_v2.py" ]]; then
    OPTS+=(
        --epoch-buffer-ratio "$EPOCH_BUFFER_RATIO"
        --epoch-buffer-start-epoch "$EPOCH_BUFFER_START_EPOCH"
    )
    if [[ "$EPOCH_BUFFER_MAX_SAMPLES" -gt 0 ]]; then
        OPTS+=(--epoch-buffer-max-samples "$EPOCH_BUFFER_MAX_SAMPLES")
    fi
fi
if [[ "$SELF_DISTILL_MASK_KEPT_STEPS" == 1 ]]; then
    OPTS+=(--self-distill-mask-kept-steps)
else
    OPTS+=(--no-self-distill-mask-kept-steps)
fi
if [[ -n "$SELF_DISTILL_LOSS_TYPE" ]]; then
    OPTS+=(--self-distill-loss-type "$SELF_DISTILL_LOSS_TYPE")
fi
if [[ "$DISTILL_LOSS_TYPE" == amid || "$SELF_DISTILL_LOSS_TYPE" == amid ]]; then
    OPTS+=(
        --amid-div-name "${AMID_DIV_NAME:-ab}"
        --amid-div-order "${AMID_DIV_ORDER:-pr}"
        --amid-alpha "${AMID_ALPHA:--5.0}"
        --amid-lam "${AMID_LAM:-0.1}"
        --amid-ab-alpha "${AMID_AB_ALPHA:-0.2}"
        --amid-ab-beta "${AMID_AB_BETA:-0.7}"
    )
fi
if [[ "$DISTILL_LOSS_TYPE" == csd || "$SELF_DISTILL_LOSS_TYPE" == csd ]]; then
    OPTS+=(--csd-mode "${CSD_MODE:-TS}")
fi
if [[ "$DISTILL_LOSS_TYPE" == jsd || "$SELF_DISTILL_LOSS_TYPE" == jsd ]]; then
    OPTS+=(--jsd-lam "${JSD_LAM:-0.5}")
fi

export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export WANDB_DISABLED=True
export TF_CPP_MIN_LOG_LEVEL=3
if [[ "$VLLM_ENABLE_SLEEP_MODE" != 1 ]]; then
    export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
fi
export VLLM_ENABLE_V1_MULTIPROCESSING="${VLLM_ENABLE_V1_MULTIPROCESSING:-0}"
export PYTHONPATH="$BASE_PATH${PYTHONPATH:+:$PYTHONPATH}"
export CODE_BASE=HF

CMD=(torchrun "${DISTRIBUTED_ARGS[@]}" "$BASE_PATH/methods/rivad/$RIVAD_ENTRYPOINT" "${OPTS[@]}" "$@")
printf 'CUDA_VISIBLE_DEVICES=%s\nCommand: ' "$CUDA_VISIBLE_DEVICES"
printf '%q ' "${CMD[@]}"
printf '\n'

if [[ "${DRY_RUN:-0}" == 1 ]]; then exit 0; fi
mkdir -p -- "$SAVE_PATH"
exec "${CMD[@]}"
