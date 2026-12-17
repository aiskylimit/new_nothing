#!/usr/bin/env bash
set -euo pipefail

export BASE_PATH="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../.." && pwd)"
cd "$BASE_PATH"
export ASSET_ROOT="${ASSET_ROOT:-/mnt/local/aiskylimit_new_nothing/multi-mode-distill}"
export CKPT="${CKPT:-$ASSET_ROOT/models/Qwen/Qwen2.5-0.5B-Instruct}"
export TEACHER_CKPT="${TEACHER_CKPT:-$ASSET_ROOT/models/Qwen2.5_14B-Instruct}"
PROCESSED_DATA_ROOT="${PROCESSED_DATA_ROOT:-$ASSET_ROOT/processed_data/ultraInteract}"
export DATA_SUBSET="${DATA_SUBSET:-math}"
RESOLVED_DATA_DIR="$(PYTHONPATH="$BASE_PATH${PYTHONPATH:+:$PYTHONPATH}" python3 -c \
    'import sys; from tools.process_data_ultraInteract import resolve_processed_data_dir; print(resolve_processed_data_dir(*sys.argv[1:]))' \
    "$PROCESSED_DATA_ROOT" "$CKPT" "$BASE_PATH" "$DATA_SUBSET")"
export DATA_DIR="${DATA_DIR:-$RESOLVED_DATA_DIR}"
export CUDA_DEVICES="${CUDA_DEVICES:-0,1}"
export PYTHONPATH="$BASE_PATH${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false

CONTEXT_TRUNCATE_RATIOS=(0.00 0.25)
RESULTS_ROOT="${RESULTS_ROOT:-$BASE_PATH/results/rivad/qwen2.5-0.5B-Instruct/context_truncate_ablation}"

if [[ "${DRY_RUN:-0}" != 1 ]]; then
    VENV_PATH="${VENV_PATH:-/mnt/local/uvenvs/multi-mode-distill}"
    source "$VENV_PATH/bin/activate"
fi

CHECKPOINT_FILE="$(mktemp)"
trap 'rm -f -- "$CHECKPOINT_FILE"' EXIT

for RATIO in "${CONTEXT_TRUNCATE_RATIOS[@]}"; do
    RATIO_TAG="${RATIO//./p}"
    RUN_SAVE_PATH="$RESULTS_ROOT/drop_${RATIO_TAG}"
    : > "$CHECKPOINT_FILE"
    ADAPTIVE_MODE_SET=all SAVE_PATH="$RUN_SAVE_PATH" FINAL_CHECKPOINT_FILE="$CHECKPOINT_FILE" \
        bash "$BASE_PATH/scripts/rivad/qwen/train_qwen2.5_14b_to_1.5b.sh" \
        "$@" --self-distill-context-fixed-drop-ratio "$RATIO"

    if [[ "${DRY_RUN:-0}" == 1 || "${RUN_EVAL:-1}" == 0 ]]; then continue; fi
    LORA_PATH="$(cat "$CHECKPOINT_FILE")"
    LORA_PATH="$LORA_PATH" MODEL_PATH="$CKPT" SAVE_PATH="$(dirname -- "$LORA_PATH")" \
        EVAL_MAX_LORA_RANK="${EVAL_MAX_LORA_RANK:-${LORA_R:-16}}" \
        bash "$BASE_PATH/scripts/eval/eval.sh" run
done
