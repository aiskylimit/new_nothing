#!/usr/bin/env bash
set -euo pipefail
if [[ -f /mnt/local/uvenvs/mrl-text/bin/activate ]]; then
    source /mnt/local/uvenvs/mrl-text/bin/activate
elif [[ -f "$HOME/.venvs/ml-global/bin/activate" ]]; then
    source "$HOME/.venvs/ml-global/bin/activate"
fi
cd "$(dirname "${BASH_SOURCE[0]}")/.."

MODEL_NAME="${MODEL_NAME:-${MRL_MODELS_DIR:-$PWD/models}/bert-base-uncased}"
EVAL_DATA_DIR="${EVAL_DATA_DIR:-$PWD/data/mteb}"
CUDA_DEVICE="${CUDA_DEVICE:-6}"
EPOCHS="${EPOCHS:-1}"
BATCH_SIZE="${BATCH_SIZE:-64}"
LR="${LR:-2e-5}"
TEMPERATURE="${TEMPERATURE:-0.05}"
SEED="${SEED:-42}"
WARMUP_RATIO="${WARMUP_RATIO:-0.1}"
POOLING="${POOLING:-mean}"
RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)"

declare -A TRAIN_DIRS=(
    [flag_mrl_3]=FlagMRL3 [spec_mrl]=SpecMRL
)

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$CUDA_DEVICE"

for METHOD in spec_mrl; do
    OUTPUT_DIR="checkpoints/$METHOD/${MODEL_NAME##*/}/bs${BATCH_SIZE}_lr${LR}_t${TEMPERATURE}_ep${EPOCHS}_s${SEED}_pool${POOLING}_wr${WARMUP_RATIO}_cosine_${RUN_ID}"
    echo "Running $METHOD -> $OUTPUT_DIR"
    "${PYTHON_BIN:-python}" -u "${TRAIN_DIRS[$METHOD]}/train.py" \
        --model_name "$MODEL_NAME" --output_dir "$OUTPUT_DIR" \
        --device cuda:0 \
        --epochs "$EPOCHS" --batch_size "$BATCH_SIZE" --lr "$LR" \
        --seed "$SEED" --temperature "$TEMPERATURE" \
        --pooling "$POOLING" \
        --warmup_ratio "$WARMUP_RATIO" \
        --eval_data_dir "$EVAL_DATA_DIR" \
        --eval_batch_size 512
done
