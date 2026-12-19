#!/usr/bin/env bash
set -euo pipefail

if [[ $# -gt 0 ]]; then
    echo "Usage: $0. Configure MODEL_KEY, MODEL_NAME, DATA_PATH, OUTPUT_DIR, ... via environment variables." >&2
    exit 2
fi

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

MODEL_ARGS=(--model_key "${MODEL_KEY:-bert}")
if [[ -n "${MODEL_NAME:-}" ]]; then MODEL_ARGS=(--model_name "$MODEL_NAME"); fi
DATA_ARGS=(--max_train_samples "${MAX_TRAIN_SAMPLES:-150000}")
if [[ -n "${DATA_PATH:-}" ]]; then DATA_ARGS+=(--data_path "$DATA_PATH"); fi
EVAL_ARGS=(--eval_batch_size "${EVAL_BATCH_SIZE:-512}" --eval_max_length "${EVAL_MAX_LENGTH:-256}"
           --eval_splits test --eval_languages eng)
read -r -a MTEB_TASKS <<< "${EVAL_TASKS:-}"
if (( ${#MTEB_TASKS[@]} )); then EVAL_ARGS+=(--eval_tasks "${MTEB_TASKS[@]}"); fi
EXTRA_ARGS=()
if [[ "${GRADIENT_CHECKPOINTING:-0}" == "1" ]]; then EXTRA_ARGS+=(--gradient_checkpointing); fi
if [[ -n "${WARMUP_STEPS:-}" ]]; then EXTRA_ARGS+=(--warmup_steps "$WARMUP_STEPS"); fi

"${PYTHON_BIN:-python}" -u SpecMRL/train.py \
    "${MODEL_ARGS[@]}" "${DATA_ARGS[@]}" \
    --output_dir "${OUTPUT_DIR:-$PROJECT_DIR/checkpoints/spec_mrl/${MODEL_KEY:-bert}/poolmean}" \
    --device "${DEVICE:-cuda}" --precision "${PRECISION:-auto}" \
    --epochs "${EPOCHS:-2}" --batch_size "${BATCH_SIZE:-64}" --lr "${LR:-2e-5}" \
    --temperature "${TEMPERATURE:-0.05}" --seed "${SEED:-42}" --pooling mean \
    --weight_decay "${WEIGHT_DECAY:-0.01}" --max_length "${MAX_LENGTH:-256}" \
    --max_grad_norm "${MAX_GRAD_NORM:-1.0}" --warmup_ratio "${WARMUP_RATIO:-0.01}" \
    --num_workers "${NUM_WORKERS:-2}" --log_every "${LOG_EVERY:-10}" \
    --run_eval "${RUN_EVAL:-1}" "${EVAL_ARGS[@]}" "${EXTRA_ARGS[@]}"
