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
CKPT_NAME="${CKPT_NAME:-qwen2.5-0.5B-Instruct}"
TEACHER_CKPT_NAME="${TEACHER_CKPT_NAME:-qwen2.5-14B-Instruct}"
CKPT="${CKPT:-$ASSET_ROOT/models/Qwen/Qwen2.5-0.5B-Instruct}"
TEACHER_CKPT="${TEACHER_CKPT:-$ASSET_ROOT/models/Qwen2.5_14B-Instruct}"
PROCESSED_DATA_ROOT="${PROCESSED_DATA_ROOT:-$ASSET_ROOT/processed_data/ultraInteract}"
DATA_SUBSET="${DATA_SUBSET:-math}"
RESOLVED_DATA_DIR="$(PYTHONPATH="$BASE_PATH${PYTHONPATH:+:$PYTHONPATH}" python3 -c \
    'import sys; from tools.process_data_ultraInteract import resolve_processed_data_dir; print(resolve_processed_data_dir(*sys.argv[1:]))' \
    "$PROCESSED_DATA_ROOT" "$CKPT" "$BASE_PATH" "$DATA_SUBSET")"
DATA_DIR="${DATA_DIR:-$RESOLVED_DATA_DIR}"
DS_CONFIG="${DS_CONFIG:-$BASE_PATH/configs/deepspeed/ds_config_bf16.json}"

# Effective batch size 128 on 2 GPUs (8 * 8 * 2), matching RIVAD budget.
BATCH_SIZE="${BATCH_SIZE:-8}"
GRAD_ACC="${GRAD_ACC:-4}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-16}"
LR="${LR:-2e-5}"
EPOCHS="${EPOCHS:-2}"
LR_DECAY_STYLE="${LR_DECAY_STYLE:-cosine}"
WARMUP_ITERS="${WARMUP_ITERS:-0}"
MAX_LENGTH="${MAX_LENGTH:-1024}"
MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-512}"
EVAL_INTERVAL="${EVAL_INTERVAL:--1}"
NUM_WORKERS="${NUM_WORKERS:-4}"
DEV_NUM="${DEV_NUM:-512}"
SEED="${SEED:-42}"

KD_RATIO="${KD_RATIO:-1.0}"
STUDENT_GEN="${STUDENT_GEN:-1}"
INIT_THRESHOLD="${INIT_THRESHOLD:-0.0}"
LOSS_EPS="${LOSS_EPS:-0.1}"
CAPACITY="${CAPACITY:-1000}"
REPLAY_RATIO="${REPLAY_RATIO:-decreasing}"


AMID_DIV_NAME="${AMID_DIV_NAME:-ab}"
AMID_DIV_ORDER="${AMID_DIV_ORDER:-pr}"
AMID_ALPHA="${AMID_ALPHA:--5.0}"
AMID_LAM="${AMID_LAM:-0.1}"
AMID_AB_ALPHA="${AMID_AB_ALPHA:-0.2}"
AMID_AB_BETA="${AMID_AB_BETA:-0.7}"

LORA_R="${LORA_R:-16}"
LORA_ALPHA="${LORA_ALPHA:-128}"
LORA_DROPOUT="${LORA_DROPOUT:-0.05}"
USE_VLLM="${USE_VLLM:-1}"
VLLM_GPU_MEMORY_UTILIZATION="${VLLM_GPU_MEMORY_UTILIZATION:-0.20}"

SAVE_PATH="${SAVE_PATH:-$BASE_PATH/results/amid/${CKPT_NAME}/${AMID_DIV_NAME}_${AMID_DIV_ORDER}_a${AMID_ALPHA}_l${AMID_LAM}_bs${BATCH_SIZE}_ga${GRAD_ACC}_lr${LR}_seed${SEED}}"

OPTS=(
    --base-path "$BASE_PATH"
    --model-path "$CKPT" --model-type qwen --ckpt-name "$CKPT_NAME"
    --teacher-model-path "$TEACHER_CKPT" --teacher-model-type qwen --teacher-ckpt-name "$TEACHER_CKPT_NAME"
    --teacher-model-fp16 --n-gpu "$GPUS_PER_NODE" --n-nodes "$NNODES" --bf16
    --data-dir "$DATA_DIR" --json-data --num-workers "$NUM_WORKERS" --dev-num "$DEV_NUM"
    --lr "$LR" --batch-size "$BATCH_SIZE" --eval-batch-size "$EVAL_BATCH_SIZE"
    --gradient-accumulation-steps "$GRAD_ACC" --gradient-checkpointing
    --lr-decay-style "$LR_DECAY_STYLE" --warmup-iters "$WARMUP_ITERS"
    --weight-decay 1e-2 --clip-grad 1.0 --epochs "$EPOCHS" --kd-ratio "$KD_RATIO"
    --max-length "$MAX_LENGTH" --max-prompt-length "$MAX_PROMPT_LENGTH"
    --do-sample --top-k 0 --top-p 1.0 --temperature 1.0 --repetition-penalty 1.0 --num-beams 1
    --gen-num-beams 1 --gen-top-p 1.0
    --init-threshold "$INIT_THRESHOLD" --loss-eps "$LOSS_EPS" --capacity "$CAPACITY" --replay-ratio "$REPLAY_RATIO"
    --amid-div-name "$AMID_DIV_NAME" --amid-div-order "$AMID_DIV_ORDER"
    --amid-alpha "$AMID_ALPHA" --amid-lam "$AMID_LAM"
    --amid-ab-alpha "$AMID_AB_ALPHA" --amid-ab-beta "$AMID_AB_BETA"
    --peft lora --peft-lora-r "$LORA_R" --peft-lora-alpha "$LORA_ALPHA" --peft-lora-dropout "$LORA_DROPOUT"
    --do-train --do-valid
    --save-interval "${SAVE_INTERVAL:-0}" --eval-interval "$EVAL_INTERVAL" --log-interval 10 --mid-log-num 0
    --save "$SAVE_PATH" --seed "$SEED" --seed-data "$SEED" --seed-lm "$SEED"
    --deepspeed --deepspeed_config "$DS_CONFIG"
)
if [[ "$STUDENT_GEN" == 1 ]]; then
    OPTS+=(--student-gen)
    if [[ "$USE_VLLM" == 1 ]]; then
        OPTS+=(--use-vllm --vllm-gpu-memory-utilization "$VLLM_GPU_MEMORY_UTILIZATION")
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

CMD=(torchrun "${DISTRIBUTED_ARGS[@]}" "$BASE_PATH/methods/amid/finetune.py" "${OPTS[@]}" "$@")
printf 'CUDA_VISIBLE_DEVICES=%s\nCommand: ' "$CUDA_VISIBLE_DEVICES"
printf '%q ' "${CMD[@]}"
printf '\n'

if [[ "${DRY_RUN:-0}" == 1 ]]; then exit 0; fi
mkdir -p -- "$SAVE_PATH"
exec "${CMD[@]}"
