#!/usr/bin/env bash
set -euo pipefail

# Shared checkpoint evaluator for RIVAD, AMiD, and CSD runs.
# Evaluates milestone percentages (default: 25 50 75 100; pass MILESTONES="100" for final only).
BASE_PATH="${BASE_PATH:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$BASE_PATH"

ASSET_ROOT="${ASSET_ROOT:-/mnt/local/aiskylimit_new_nothing/multi-mode-distill}"
CKPT="${CKPT:-${MODEL_PATH:-$ASSET_ROOT/models/Qwen/Qwen2.5-0.5B-Instruct}}"
RUN_DIR="${RUN_DIR:-${SAVE_PATH:?Set RUN_DIR or SAVE_PATH to the run directory containing args.json}}"
EVAL_PYTHON="${EVAL_PYTHON:-${EVAL_VENV_PATH:-/mnt/local/uvenvs/multi-mode-distill}/bin/python}"
FINAL_STEP="${FINAL_STEP:-$("$EVAL_PYTHON" -c 'import json, sys; print(json.load(open(sys.argv[1]))["total_iters"])' "$RUN_DIR/args.json")}"
TIMING_FILE="${TIMING_FILE:-$RUN_DIR/timing.log}"

read -r -a PERCENTS <<< "${MILESTONES:-25 50 75 100}"
for PERCENT in "${PERCENTS[@]}"; do
    STEP=$(((FINAL_STEP * PERCENT + 99) / 100))
    LORA_PATH="$RUN_DIR/$STEP"
    printf '\n[eval %s%%] step=%s, checkpoint=%s\n' "$PERCENT" "$STEP" "$LORA_PATH"
    EVAL_START=$SECONDS
    LORA_PATH="$LORA_PATH" MODEL_PATH="$CKPT" SAVE_PATH="$RUN_DIR" \
        EVAL_OUTPUT_DIR="$LORA_PATH/evaluation" \
        bash "$BASE_PATH/scripts/eval/eval.sh" "${EVAL_TASK:-math_all}"
    printf '[eval %s%%] Finished in %ss\n' "$PERCENT" "$((SECONDS - EVAL_START))" | tee -a "$TIMING_FILE"
done
