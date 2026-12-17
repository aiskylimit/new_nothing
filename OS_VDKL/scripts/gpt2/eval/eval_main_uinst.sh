#!/usr/bin/env bash
set -euo pipefail

# Standalone torchrun (no fixed master_port, avoids port collisions on shared servers).
# Usage: bash eval_main_<bench>.sh <BASE_PATH> [UNUSED_PORT] <GPUS> <CKPT_NAME> [EXTRA_ARGS...]
BASE_PATH=${1-"."}
GPUS_PER_NODE=${3-1}
CKPT_NAME=${4-"gpt2-base"}
TRAIN_ROOT=${TRAIN_ROOT:-"${BASE_PATH}/results/gpt2/train"}
CKPT=${MODEL_PATH_OVERRIDE:-"${TRAIN_ROOT}/${CKPT_NAME}/"}

# data
DATA_ROOT=${DATA_ROOT:-"${BASE_PATH}/data"}
SPLIT="11_"
DATA_NAMES="uinst_${SPLIT}"
DATA_DIR="${DATA_ROOT}/uinst/${SPLIT}"

# hp (B200-friendly default; override via EVAL_BATCH_SIZE or --eval-batch-size)
EVAL_BATCH_SIZE=${EVAL_BATCH_SIZE:-128}

# runtime
SAVE_PATH=${EVAL_SAVE_ROOT:-"${BASE_PATH}/results/gpt2/eval_main"}
TYPE="eval_main"

OPTS=""
OPTS+=" --base-path ${BASE_PATH}"
OPTS+=" --model-path ${CKPT}"
OPTS+=" --ckpt-name ${CKPT_NAME}"
OPTS+=" --n-gpu ${GPUS_PER_NODE}"
OPTS+=" --model-type gpt2"
OPTS+=" --data-dir ${DATA_DIR}"
OPTS+=" --data-names ${DATA_NAMES}"
OPTS+=" --num-workers 0"
OPTS+=" --dev-num -1"
OPTS+=" --data-process-workers -1"
OPTS+=" --json-data"
OPTS+=" --eval-batch-size ${EVAL_BATCH_SIZE}"
OPTS+=" --max-length 512"
OPTS+=" --max-prompt-length 256"
OPTS+=" --do-eval"
OPTS+=" --save ${SAVE_PATH}"
OPTS+=" --seed 10"
OPTS+=" --deepspeed"
OPTS+=" --deepspeed_config ${BASE_PATH}/configs/deepspeed/ds_config.json"
OPTS+=" --type ${TYPE}"
OPTS+=" --do-sample"
OPTS+=" --top-k 0"
OPTS+=" --top-p 1.0"
OPTS+=" --temperature 1.0"

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
export DO_NOT_TRACK=1
export WANDB_DISABLED=True
export WANDB_MODE=disabled
export OS_VDKL_NO_PUSH=1
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export TOKENIZERS_PARALLELISM=false
export PYTHONIOENCODING=utf-8
export PYTHONPATH="${BASE_PATH}"

EXTRA_ARGS=("${@:5}")
mkdir -p "${SAVE_PATH}"
echo "torchrun --standalone --nproc_per_node ${GPUS_PER_NODE} ${BASE_PATH}/evaluate.py ${OPTS} ${EXTRA_ARGS[*]:-}"
torchrun --standalone --nproc_per_node "${GPUS_PER_NODE}" "${BASE_PATH}/evaluate.py" ${OPTS} ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
