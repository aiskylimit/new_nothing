#!/usr/bin/env bash
set -euo pipefail

BASE_PATH="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$BASE_PATH"

export ASSET_ROOT="${ASSET_ROOT:-/mnt/local/aiskylimit_new_nothing/multi-mode-distill}"
export CKPT="${CKPT:-$ASSET_ROOT/models/Qwen/Qwen2.5-0.5B-Instruct}"
export TEACHER_CKPT="${TEACHER_CKPT:-$ASSET_ROOT/models/Qwen2.5_14B-Instruct}"
export PROCESSED_DATA_ROOT="${PROCESSED_DATA_ROOT:-$ASSET_ROOT/processed_data/ultraInteract}"
export DATA_SUBSET="${DATA_SUBSET:-math}"
export CUDA_DEVICES="${CUDA_DEVICES:-0,1,2,3}"
export SEED="${SEED:-10}"
export SAVE_PATH="${SAVE_PATH:-$BASE_PATH/results/rivad/qwen2.5-0.5B-Instruct/predetermined_seed${SEED}}"

RAW_DATA="${RAW_DATA:-$ASSET_ROOT/data/raw/Qwen/Qwen2.5-14B-Instruct/generated_train.jsonl}"
export PYTHONPATH="$BASE_PATH${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="$CUDA_DEVICES"
export TOKENIZERS_PARALLELISM=false

[[ "${DRY_RUN:-0}" == 1 ]] || source "${VENV_PATH:-/mnt/local/uvenvs/multi-mode-distill}/bin/activate"

export DATA_DIR="${DATA_DIR:-$(python3 -c 'import sys; from tools.process_data_ultraInteract import resolve_processed_data_dir; print(resolve_processed_data_dir(*sys.argv[1:]))' \
    "$PROCESSED_DATA_ROOT" "$CKPT" "$BASE_PATH" "$DATA_SUBSET")}"

MODEL_TYPE=qwen DATA_SUBSET=both RAW_DATA="$RAW_DATA" bash "$BASE_PATH/scripts/data/process_ultraInteract.sh"

CHECKPOINT_FILE="$(mktemp)"
trap 'rm -f -- "$CHECKPOINT_FILE"' EXIT
TIMING_FILE="$SAVE_PATH/timing.log"
TOTAL_START=$SECONDS

printf '\n[train] RIVAD Predetermined (Qwen), subset=%s, seed=%s, output=%s\n' "$DATA_SUBSET" "$SEED" "$SAVE_PATH"
TRAIN_START=$SECONDS
EXPOSURE_SCHEDULE=predetermined \
    PREDETERMINED_OFF_INIT="${PREDETERMINED_OFF_INIT:-0.8}" \
    PREDETERMINED_SELF_INIT="${PREDETERMINED_SELF_INIT:-0.10}" \
    PREDETERMINED_ON_INIT="${PREDETERMINED_ON_INIT:-0.10}" \
    PREDETERMINED_SELF_INCREMENT="${PREDETERMINED_SELF_INCREMENT:-0.02}" \
    PREDETERMINED_ON_INCREMENT="${PREDETERMINED_ON_INCREMENT:-0.02}" \
    PREDETERMINED_SELF_MAX="${PREDETERMINED_SELF_MAX:-0.40}" \
    PREDETERMINED_ON_MAX="${PREDETERMINED_ON_MAX:-0.40}" \
    PREDETERMINED_UPDATE_INTERVAL="${PREDETERMINED_UPDATE_INTERVAL:-50}" \
    GEOMETRY="${GEOMETRY:-0}" CKA="${CKA:-0}" ADAPTIVE_MODE_SET="${ADAPTIVE_MODE_SET:-all}" \
    MAG_WEIGHT="${MAG_WEIGHT:-2.0}" GRAM_WEIGHT="${GRAM_WEIGHT:-2.0}" \
    KD_RATIO="${KD_RATIO:-0.5}" EVAL_INTERVAL="${EVAL_INTERVAL:-100}" \
    FINAL_CHECKPOINT_FILE="$CHECKPOINT_FILE" \
    bash "$BASE_PATH/scripts/rivad/qwen/train_qwen2.5_14b_to_1.5b.sh" \
    --save-interval 0 --save-fractions 0.25 0.5 0.75 1.0 \
    --track-experiment --experiment-log-interval 100 "$@"

[[ "${DRY_RUN:-0}" == 1 ]] && exit 0
printf '[train] Finished in %ss\n' "$((SECONDS - TRAIN_START))" | tee "$TIMING_FILE"
[[ "${RUN_EVAL:-1}" == 0 ]] && exit 0

FINAL_CHECKPOINT="$(cat "$CHECKPOINT_FILE")"
RUN_DIR="$(dirname -- "$FINAL_CHECKPOINT")" FINAL_STEP="$(basename -- "$FINAL_CHECKPOINT")" \
    EVAL_MAX_LORA_RANK="${EVAL_MAX_LORA_RANK:-${LORA_R:-16}}" TIMING_FILE="$TIMING_FILE" \
    bash "$BASE_PATH/scripts/eval/eval_checkpoints.sh"

printf '\n[done] Total time: %ss\n' "$((SECONDS - TOTAL_START))" | tee -a "$TIMING_FILE"
