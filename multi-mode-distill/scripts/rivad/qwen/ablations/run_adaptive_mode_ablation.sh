#!/usr/bin/env bash
set -euo pipefail

export BASE_PATH="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../.." && pwd)"
cd "$BASE_PATH"
export ASSET_ROOT="${ASSET_ROOT:-/mnt/local/aiskylimit_new_nothing/multi-mode-distill}"
if [[ "${DRY_RUN:-0}" != 1 ]]; then
    VENV_PATH="${VENV_PATH:-/mnt/local/uvenvs/multi-mode-distill}"
    source "$VENV_PATH/bin/activate"
fi
export PYTHONPATH="$BASE_PATH${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false

export CKPT="${CKPT:-$ASSET_ROOT/models/Qwen/Qwen2.5-0.5B-Instruct}"
export TEACHER_CKPT="${TEACHER_CKPT:-$ASSET_ROOT/models/Qwen2.5_14B-Instruct}"
PROCESSED_DATA_ROOT="${PROCESSED_DATA_ROOT:-$ASSET_ROOT/processed_data/ultraInteract}"
export DATA_SUBSET="${DATA_SUBSET:-math}"
RESOLVED_DATA_DIR="$(PYTHONPATH="$BASE_PATH${PYTHONPATH:+:$PYTHONPATH}" python3 -c \
    'import sys; from tools.process_data_ultraInteract import resolve_processed_data_dir; print(resolve_processed_data_dir(*sys.argv[1:]))' \
    "$PROCESSED_DATA_ROOT" "$CKPT" "$BASE_PATH" "$DATA_SUBSET")"
export DATA_DIR="${DATA_DIR:-$RESOLVED_DATA_DIR}"

export RHO_SELF_INIT=0.10 RHO_ON_INIT=0.05 RHO_SELF_MAX=0.25 RHO_ON_MAX=0.25
export RHO_SELF_INCREMENT=0.025 RHO_ON_INCREMENT=0.025

MODE_CHECKPOINT_FILE="$(mktemp)"
trap 'rm -f -- "$MODE_CHECKPOINT_FILE"' EXIT
RESULTS_ROOT="${RESULTS_ROOT:-$BASE_PATH/results/rivad/qwen2.5-0.5B-Instruct/adaptive_mode_ablation}"
read -r -a ADAPTIVE_ABLATIONS <<< "${ADAPTIVE_ABLATIONS:-on_self off_self}"

for ADAPTIVE_MODE_SET in "${ADAPTIVE_ABLATIONS[@]}"; do
    printf '\n[%s 1/2] Train adaptive RIVAD (Qwen) with modes: %s\n' "$ADAPTIVE_MODE_SET" "$ADAPTIVE_MODE_SET"
    : > "$MODE_CHECKPOINT_FILE"
    CUDA_DEVICES="${CUDA_DEVICES:-0,1,2,3}" DATA_DIR="$DATA_DIR" ADAPTIVE_MODE_SET="$ADAPTIVE_MODE_SET" \
        GEOMETRY=0 CKA=0 SAVE_PATH="$RESULTS_ROOT/$ADAPTIVE_MODE_SET" \
        FINAL_CHECKPOINT_FILE="$MODE_CHECKPOINT_FILE" \
        bash "$BASE_PATH/scripts/rivad/qwen/train_qwen2.5_14b_to_1.5b.sh" "$@"

    if [[ "${DRY_RUN:-0}" == 1 || "${RUN_EVAL:-1}" == 0 ]]; then continue; fi
    MODE_LORA_PATH="$(cat "$MODE_CHECKPOINT_FILE")"
    CUDA_DEVICES="${CUDA_DEVICES:-0,1,2,3}" LORA_PATH="$MODE_LORA_PATH" MODEL_PATH="$CKPT" \
        SAVE_PATH="$(dirname -- "$MODE_LORA_PATH")" \
        EVAL_MAX_LORA_RANK="${EVAL_MAX_LORA_RANK:-${LORA_R:-16}}" \
        bash "$BASE_PATH/scripts/eval/eval.sh" run
done
