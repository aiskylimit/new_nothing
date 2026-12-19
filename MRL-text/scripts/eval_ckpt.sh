#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
if [[ -f /mnt/local/uvenvs/mrl-text/bin/activate ]]; then
    source /mnt/local/uvenvs/mrl-text/bin/activate
elif [[ -f "$HOME/.venvs/ml-global/bin/activate" ]]; then
    source "$HOME/.venvs/ml-global/bin/activate"
fi

CKPT_PATH="${CKPT_PATH:?Set CKPT_PATH to the checkpoint directory}"
CUDA_DEVICE="${CUDA_DEVICE:-6}"
DEVICE="${DEVICE:-cuda}"
PYTHON_BIN="${PYTHON_BIN:-python}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-512}"
EVAL_MAX_LENGTH="${EVAL_MAX_LENGTH:-256}"
SEED="${SEED:-42}"
EVAL_DATA_DIR="${EVAL_DATA_DIR:-$PWD/data/mteb}"
OUTPUT_DIR="${OUTPUT_DIR:-$CKPT_PATH/eval}"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$CUDA_DEVICE"

"$PYTHON_BIN" -u FlagMRL3/eval.py \
    --checkpoint_dir "$CKPT_PATH" \
    --device "$DEVICE" \
    --eval_batch_size "$EVAL_BATCH_SIZE" \
    --eval_max_length "$EVAL_MAX_LENGTH" \
    --seed "$SEED" \
    --eval_data_dir "$EVAL_DATA_DIR" \
    --eval_splits test \
    --eval_languages eng \
    --output_dir "$OUTPUT_DIR"
