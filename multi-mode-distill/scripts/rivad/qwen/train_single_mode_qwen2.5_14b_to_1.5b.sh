#!/usr/bin/env bash
set -euo pipefail

MODE="${1:-}"
case "$MODE" in
    off_policy|on_policy|self_distill) shift ;;
    *) printf 'Usage: %s {off_policy|on_policy|self_distill} [finetune arguments...]\n' "$0" >&2; exit 2 ;;
esac

export CUDA_VISIBLE_DEVICES="${CUDA_DEVICES:-${CUDA_VISIBLE_DEVICES:-${GPU_IDS:-0,1}}}"
IFS=, read -r -a GPUS <<< "$CUDA_VISIBLE_DEVICES"
GPUS_PER_NODE=${#GPUS[@]}
NNODES="${NNODES:-1}"
DISTRIBUTED_ARGS=(
    --nproc_per_node "$GPUS_PER_NODE"
    --nnodes "$NNODES"
    --node_rank "${NODE_RANK:-0}"
    --master_addr "${MASTER_ADDR:-localhost}"
    --master_port "${MASTER_PORT:-$((29500 + RANDOM % 1000))}"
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
DATA_SUBSET="${DATA_SUBSET:-math}"
RESOLVED_DATA_DIR="$(PYTHONPATH="$BASE_PATH${PYTHONPATH:+:$PYTHONPATH}" python3 -c \
    'import sys; from tools.process_data_ultraInteract import resolve_processed_data_dir; print(resolve_processed_data_dir(*sys.argv[1:]))' \
    "$PROCESSED_DATA_ROOT" "$CKPT" "$BASE_PATH" "$DATA_SUBSET")"
DATA_DIR="${DATA_DIR:-$RESOLVED_DATA_DIR}"
DS_CONFIG="${DS_CONFIG:-$BASE_PATH/configs/deepspeed/ds_config_bf16.json}"

BATCH_SIZE="${BATCH_SIZE:-8}"
GRAD_ACC="${GRAD_ACC:-4}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-16}"
LR="${LR:-1e-4}"
EPOCHS="${EPOCHS:-2}"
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

if [[ "$MODE" == off_policy || "$MODE" == self_distill ]]; then
    KD_RATIO="${KD_RATIO:-0.5}"
else
    KD_RATIO="${KD_RATIO:-1.0}"
fi
DISTILL_TOP_K="${DISTILL_TOP_K:-50}"
DISTILL_TEMPERATURE="${DISTILL_TEMPERATURE:-2.0}"
DISTILL_LOSS_TYPE="${DISTILL_LOSS_TYPE:-topk_fkl}"
SELF_DISTILL_LOSS_TYPE="${SELF_DISTILL_LOSS_TYPE:-}"
SELF_DISTILL_CONTEXT_DROP_RATIO="${SELF_DISTILL_CONTEXT_DROP_RATIO:-${SELF_DISTILL_CONTEXT_DROP_MAX:-0.5}}"
SELF_DISTILL_MASK_KEPT_STEPS="${SELF_DISTILL_MASK_KEPT_STEPS:-1}"
SELF_DISTILL_CONTEXT_FIXED_DROP_RATIO="${SELF_DISTILL_CONTEXT_FIXED_DROP_RATIO:-}"
STEP_SEPARATOR="${STEP_SEPARATOR:-$'\n'}"
LORA_R="${LORA_R:-16}"
LORA_ALPHA="${LORA_ALPHA:-128}"
LORA_DROPOUT="${LORA_DROPOUT:-0.05}"
USE_VLLM="${USE_VLLM:-1}"
VLLM_GPU_MEMORY_UTILIZATION="${VLLM_GPU_MEMORY_UTILIZATION:-0.20}"

SAVE_PATH="${SAVE_PATH:-$BASE_PATH/results/rivad/${CKPT_NAME}-${MODE}/fkl_k${DISTILL_TOP_K}_bs${BATCH_SIZE}_ga${GRAD_ACC}_lr${LR}_seed${SEED}}"

OPTS=(
    --base-path "$BASE_PATH"
    --model-path "$CKPT" --model-type qwen --ckpt-name "$CKPT_NAME"
    --n-gpu "$GPUS_PER_NODE" --n-nodes "$NNODES" --bf16
    --data-dir "$DATA_DIR" --json-data --num-workers "$NUM_WORKERS" --dev-num "$DEV_NUM"
    --lr "$LR" --batch-size "$BATCH_SIZE" --eval-batch-size "$EVAL_BATCH_SIZE"
    --gradient-accumulation-steps "$GRAD_ACC" --gradient-checkpointing
    --lr-decay-style wrmup_cosine --warmup-ratio "$WARMUP_RATIO"
    --weight-decay 1e-2 --clip-grad 1.0 --epochs "$EPOCHS"
    --max-length "$MAX_LENGTH" --max-prompt-length "$MAX_PROMPT_LENGTH"
    --t-max-length "$T_MAX_LENGTH" --t-max-prompt-length "$T_MAX_PROMPT_LENGTH"
    --type kd --distill-mode "$MODE" --kd-ratio "$KD_RATIO"
    --distill-top-k "$DISTILL_TOP_K" --distill-temperature "$DISTILL_TEMPERATURE"
    --distill-loss-type "$DISTILL_LOSS_TYPE"
    --step-separator "$STEP_SEPARATOR"
    --peft lora --peft-lora-r "$LORA_R" --peft-lora-alpha "$LORA_ALPHA" --peft-lora-dropout "$LORA_DROPOUT"
    --do-train --do-valid
    --save-interval -1 --eval-interval "$EVAL_INTERVAL" --log-interval 10 --mid-log-num 0
    --save "$SAVE_PATH" --seed "$SEED" --seed-data "$SEED" --seed-lm "$SEED"
    --top-k 0 --top-p 1.0 --temperature 1.0 --repetition-penalty 1.0 --num-beams 1
    --deepspeed --deepspeed_config "$DS_CONFIG"
)

if [[ "$MODE" != self_distill ]]; then
    OPTS+=(--teacher-model-path "$TEACHER_CKPT" --teacher-model-type qwen --teacher-ckpt-name "$TEACHER_CKPT_NAME")
fi
if [[ "$MODE" == on_policy ]]; then
    OPTS+=(--do-sample)
    if [[ "$USE_VLLM" == 1 ]]; then
        OPTS+=(--use-vllm --vllm-gpu-memory-utilization "$VLLM_GPU_MEMORY_UTILIZATION")
    fi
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
if [[ "$MODE" == self_distill ]]; then
    OPTS+=(--self-distill-context-drop-ratio "$SELF_DISTILL_CONTEXT_DROP_RATIO"
           --self-distill-context-max-tokens "$CONTEXT_MAX_NEW_TOKENS")
    if [[ -n "$SELF_DISTILL_CONTEXT_FIXED_DROP_RATIO" ]]; then
        OPTS+=(--self-distill-context-fixed-drop-ratio "$SELF_DISTILL_CONTEXT_FIXED_DROP_RATIO")
    fi
    if [[ "$SELF_DISTILL_MASK_KEPT_STEPS" == 1 ]]; then
        OPTS+=(--self-distill-mask-kept-steps)
    else
        OPTS+=(--no-self-distill-mask-kept-steps)
    fi
fi

export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export WANDB_DISABLED=True
export TF_CPP_MIN_LOG_LEVEL=3
export VLLM_ENABLE_V1_MULTIPROCESSING="${VLLM_ENABLE_V1_MULTIPROCESSING:-0}"
export PYTHONPATH="$BASE_PATH${PYTHONPATH:+:$PYTHONPATH}"
export CODE_BASE=HF

CMD=(torchrun "${DISTRIBUTED_ARGS[@]}" "$BASE_PATH/methods/rivad/finetune.py" "${OPTS[@]}" "$@")
printf 'CUDA_VISIBLE_DEVICES=%s\nCommand: ' "$CUDA_VISIBLE_DEVICES"
printf '%q ' "${CMD[@]}"
printf '\n'

if [[ "${DRY_RUN:-0}" == 1 ]]; then exit 0; fi
mkdir -p -- "$SAVE_PATH"
exec "${CMD[@]}"
