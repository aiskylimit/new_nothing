#!/usr/bin/env bash
set -euo pipefail

export BASE_PATH="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../.." && pwd)"
cd "$BASE_PATH"
export ASSET_ROOT="${ASSET_ROOT:-/mnt/local/aiskylimit_new_nothing/multi-mode-distill}"
export CKPT="${CKPT:-$ASSET_ROOT/models/Qwen/Qwen2.5-0.5B-Instruct}"
PROCESSED_DATA_ROOT="${PROCESSED_DATA_ROOT:-$ASSET_ROOT/processed_data/ultraInteract}"
export DATA_SUBSET="${DATA_SUBSET:-math}"
RESOLVED_DATA_DIR="$(PYTHONPATH="$BASE_PATH${PYTHONPATH:+:$PYTHONPATH}" python3 -c \
    'import sys; from tools.process_data_ultraInteract import resolve_processed_data_dir; print(resolve_processed_data_dir(*sys.argv[1:]))' \
    "$PROCESSED_DATA_ROOT" "$CKPT" "$BASE_PATH" "$DATA_SUBSET")"
export DATA_DIR="${DATA_DIR:-$RESOLVED_DATA_DIR}"
export CUDA_DEVICES="${CUDA_DEVICES:-0,1,2,3}"
export BATCH_SIZE="${BATCH_SIZE:-8}" GRAD_ACC="${GRAD_ACC:-4}" EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-2}"
export LR="${LR:-5e-6}" LORA_R="${LORA_R:-64}"
export EVAL_MAX_LORA_RANK="${EVAL_MAX_LORA_RANK:-$LORA_R}"

export KD_LOSS=fkl KD_RATIO=1.0 GEOMETRY=0 DISTILL_TEMPERATURE=1.0
export MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-512}" MAX_LENGTH="${MAX_LENGTH:-1536}"
export T_MAX_PROMPT_LENGTH="${T_MAX_PROMPT_LENGTH:-4096}"
export T_MAX_LENGTH="${T_MAX_LENGTH:-$((T_MAX_PROMPT_LENGTH + MAX_LENGTH - MAX_PROMPT_LENGTH))}"
export OPSD_TOKEN_CLIP="${OPSD_TOKEN_CLIP:-0.05}" EVAL_INTERVAL="${EVAL_INTERVAL:-20}"
export SAVE_PATH="${SAVE_PATH:-$BASE_PATH/results/rivad/qwen2.5-0.5B-Instruct-opsd/fkl_clip${OPSD_TOKEN_CLIP}_lr${LR}_r${LORA_R}_seed${SEED:-10}}"

if [[ "${DRY_RUN:-0}" != 1 ]]; then
    VENV_PATH="${VENV_PATH:-/mnt/local/uvenvs/multi-mode-distill}"
    source "$VENV_PATH/bin/activate"
fi

CHECKPOINT_FILE="$(mktemp)"
trap 'rm -f -- "$CHECKPOINT_FILE"' EXIT
FINAL_CHECKPOINT_FILE="$CHECKPOINT_FILE" \
    bash "$BASE_PATH/scripts/rivad/qwen/train_single_mode_qwen2.5_14b_to_1.5b.sh" opsd \
    --total-iters "${OPSD_TOTAL_ITERS:-100}" \
    --top-k "${OPSD_TOP_K:-20}" --top-p "${OPSD_TOP_P:-0.95}" --temperature "${OPSD_TEMPERATURE:-1.1}" \
    --weight-decay "${OPSD_WEIGHT_DECAY:-0.0}" --clip-grad "${OPSD_CLIP_GRAD:-0.1}" \
    --save-interval "${OPSD_SAVE_INTERVAL:-20}" "$@"

if [[ "${DRY_RUN:-0}" == 1 || "${RUN_EVAL:-1}" == 0 ]]; then exit 0; fi
LORA_PATH="$(cat "$CHECKPOINT_FILE")"
LORA_PATH="$LORA_PATH" MODEL_PATH="$CKPT" SAVE_PATH="$(dirname -- "$LORA_PATH")" \
    bash "$BASE_PATH/scripts/eval/eval.sh" run
