#!/usr/bin/env bash
set -euo pipefail

BASE_PATH="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$BASE_PATH"

[[ "${DRY_RUN:-0}" == 1 ]] || source "${VENV_PATH:-/mnt/local/uvenvs/multi-mode-distill}/bin/activate"

export ASSET_ROOT="${ASSET_ROOT:-/mnt/local/aiskylimit_new_nothing/multi-mode-distill}"
export CKPT_NAME="${CKPT_NAME:-qwen2.5-1.5B-Instruct}"
export CKPT="${CKPT:-$ASSET_ROOT/models/Qwen2.5_1.5B-Instruct}"
export TEACHER_CKPT="${TEACHER_CKPT:-$ASSET_ROOT/models/Qwen2.5_14B-Instruct}"
export PROCESSED_DATA_ROOT="${PROCESSED_DATA_ROOT:-$ASSET_ROOT/processed_data/ultraInteract}"
export DATA_SUBSET="${DATA_SUBSET:-math_boxed}"
export VERIFY_WITH_SFT="${VERIFY_WITH_SFT:-0}"
export ATTACH_SFT_ORIGINAL_RESPONSE="${ATTACH_SFT_ORIGINAL_RESPONSE:-1}"
export SELF_DISTILL_CONTEXT_SOURCE="${SELF_DISTILL_CONTEXT_SOURCE:-original_response}"
export SEED="${SEED:-42}"

# GPU / execution mode:
#   BASELINE=all|1|off_self_on|2|off_on_off|3|random
#   RUN_PARALLEL=0 (default): sequential on CUDA_DEVICES (default 4,5,6,7)
#   RUN_PARALLEL=1 (BASELINE=all): B1 on GPUS_B1 (0,1,2,3) and B2 on GPUS_B2 (4,5,6,7) in parallel, then B3 on GPUS_B3 (4,5,6,7)
export BASELINE="${BASELINE:-all}"
export RUN_PARALLEL="${RUN_PARALLEL:-0}"
export CUDA_DEVICES="${CUDA_DEVICES:-4,5,6,7}"
export GPUS_B1="${GPUS_B1:-0,1,2,3}"
export GPUS_B2="${GPUS_B2:-4,5,6,7}"
export GPUS_B3="${GPUS_B3:-4,5,6,7}"

# Shared training configuration matching project_command.sh (global batch size = 4 * 4 * 4 = 64).
export BATCH_SIZE="${BATCH_SIZE:-4}"
export GRAD_ACC="${GRAD_ACC:-4}"
export EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-16}"
export LR="${LR:-2e-5}"
export EPOCHS="${EPOCHS:-2}"
export LR_DECAY_STYLE="${LR_DECAY_STYLE:-cosine}"
export WARMUP_ITERS="${WARMUP_ITERS:-0}"
export MAX_LENGTH="${MAX_LENGTH:-1024}"
export MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-512}"
export DEV_NUM="${DEV_NUM:-512}"
export LORA_R="${LORA_R:-16}"
export LORA_ALPHA="${LORA_ALPHA:-128}"
export LORA_DROPOUT="${LORA_DROPOUT:-0.05}"
export SAVE_INTERVAL="${SAVE_INTERVAL:-0}"

export BLOCK_SIZE="${BLOCK_SIZE:-50}"
export SELF_DISTILL_CONTEXT_DROP_RATIO="${SELF_DISTILL_CONTEXT_DROP_RATIO:-0.4}"
export DISTILL_LOSS_TYPE="${DISTILL_LOSS_TYPE:-srkl}"
export SELF_DISTILL_LOSS_TYPE="${SELF_DISTILL_LOSS_TYPE:-fkl}"
export SKEW_ALPHA="${SKEW_ALPHA:-0.1}"
export USE_VLLM="${USE_VLLM:-1}"
export VLLM_GPU_MEMORY_UTILIZATION="${VLLM_GPU_MEMORY_UTILIZATION:-0.20}"

# Eval settings matching project_command.sh.
export EVAL_TASK="${EVAL_TASK:-${RIVAD_EVAL_TASK:-math_all}}"
export MATH_TASKS="${MATH_TASKS:-math500,aime24}"
export MATH_EVAL_K="${MATH_EVAL_K:-8}"

export PYTHONPATH="$BASE_PATH${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
export DATA_DIR="${DATA_DIR:-$(python3 -c 'import sys; from tools.process_data_ultraInteract import resolve_processed_data_dir; print(resolve_processed_data_dir(*sys.argv[1:]))' \
    "$PROCESSED_DATA_ROOT" "$CKPT" "$BASE_PATH" "$DATA_SUBSET")}"

# Process data automatically if missing (or missing original_response when enabled).
NEED_PROCESS_DATA=0
if [[ -n "${SKIP_PROCESS_DATA:-}" ]]; then
    [[ "$SKIP_PROCESS_DATA" != 1 ]] && NEED_PROCESS_DATA=1
elif [[ ! -f "$DATA_DIR/train.jsonl" || ! -f "$DATA_DIR/valid.jsonl" ]]; then
    NEED_PROCESS_DATA=1
elif [[ "$ATTACH_SFT_ORIGINAL_RESPONSE" == 1 ]]; then
    if ! python3 -c 'import sys; from tools.attach_sft_original_response import file_has_original_response; sys.exit(0 if all(file_has_original_response(p) for p in sys.argv[1:]) else 1)' \
        "$DATA_DIR/train.jsonl" "$DATA_DIR/valid.jsonl"; then
        NEED_PROCESS_DATA=1
    fi
fi
if [[ "$NEED_PROCESS_DATA" == 1 ]]; then
    printf '\n=== [0/2] Process data (subset=%s, verify_with_sft=%s, attach_sft=%s -> %s) ===\n' \
        "$DATA_SUBSET" "$VERIFY_WITH_SFT" "$ATTACH_SFT_ORIGINAL_RESPONSE" "$DATA_DIR"
    MODEL_TYPE=qwen DATA_SUBSET="$DATA_SUBSET" VERIFY_WITH_SFT="$VERIFY_WITH_SFT" \
        ATTACH_SFT_ORIGINAL_RESPONSE="$ATTACH_SFT_ORIGINAL_RESPONSE" \
        bash "$BASE_PATH/scripts/data/process_ultraInteract.sh"
fi

TRAIN_SCRIPT="$BASE_PATH/scripts/rivad-2/qwen/train_qwen2.5_14b_to_1.5b.sh"

run_baseline() {
    local label="$1" schedule="$2" save_path="$3" gpus="$4"
    shift 4
    local checkpoint_file
    checkpoint_file="$(mktemp)"
    trap 'rm -f -- "$checkpoint_file"' RETURN

    printf '\n=== [%s] Train (gpus=%s, schedule=%s, subset=%s, seed=%s) ===\n' \
        "$label" "$gpus" "$schedule" "$DATA_SUBSET" "$SEED"
    if [[ "$schedule" == "random" ]]; then
        CUDA_DEVICES="$gpus" CUDA_VISIBLE_DEVICES="$gpus" \
            FIXED_MODE="" MODE_SCHEDULE="" RANDOM_MODE=1 \
            SAVE_PATH="$save_path" FINAL_CHECKPOINT_FILE="$checkpoint_file" \
            bash "$TRAIN_SCRIPT" "$@"
    else
        CUDA_DEVICES="$gpus" CUDA_VISIBLE_DEVICES="$gpus" \
            FIXED_MODE="" MODE_SCHEDULE="$schedule" RANDOM_MODE=0 \
            SAVE_PATH="$save_path" FINAL_CHECKPOINT_FILE="$checkpoint_file" \
            bash "$TRAIN_SCRIPT" "$@"
    fi

    local lora_path="$save_path/<final_step>"
    if [[ "${DRY_RUN:-0}" != 1 ]]; then
        lora_path="$(cat "$checkpoint_file")"
    fi

    if [[ "${RUN_EVAL:-1}" == 0 ]]; then
        return 0
    fi

    printf '\n=== [%s] Eval (gpus=%s, task=%s) ===\n' \
        "$label" "$gpus" "$EVAL_TASK"
    CUDA_DEVICES="$gpus" CUDA_VISIBLE_DEVICES="$gpus" \
        LORA_PATH="$lora_path" MODEL_PATH="$CKPT" SAVE_PATH="$save_path" \
        EVAL_OUTPUT_DIR="$lora_path/evaluation" \
        EVAL_MAX_LORA_RANK="${EVAL_MAX_LORA_RANK:-${LORA_R:-16}}" \
        bash "$BASE_PATH/scripts/eval/eval.sh" "$EVAL_TASK"
}

B1_SCHEDULE="off_policy,self_distill,on_policy"
B1_SAVE_PATH="${B1_SAVE_PATH:-$BASE_PATH/results/rivad-2/${CKPT_NAME}/stage_off_self_on_b${BLOCK_SIZE}_${DISTILL_LOSS_TYPE}_self_${SELF_DISTILL_LOSS_TYPE}_${DATA_SUBSET}_seed${SEED}}"

B2_SCHEDULE="off_policy,on_policy,off_policy"
B2_SAVE_PATH="${B2_SAVE_PATH:-$BASE_PATH/results/rivad-2/${CKPT_NAME}/stage_off_on_off_b${BLOCK_SIZE}_${DISTILL_LOSS_TYPE}_${DATA_SUBSET}_seed${SEED}}"

B3_SAVE_PATH="${B3_SAVE_PATH:-$BASE_PATH/results/rivad-2/${CKPT_NAME}/random_b${BLOCK_SIZE}_${DISTILL_LOSS_TYPE}_self_${SELF_DISTILL_LOSS_TYPE}_${DATA_SUBSET}_seed${SEED}}"

case "$BASELINE" in
    all)
        if [[ "$RUN_PARALLEL" == 1 ]]; then
            [[ "${DRY_RUN:-0}" == 1 ]] || mkdir -p -- "$B1_SAVE_PATH" "$B2_SAVE_PATH" "$B3_SAVE_PATH"
            if [[ "${DRY_RUN:-0}" == 1 ]]; then
                run_baseline "1/3 Baseline off->self->on" "$B1_SCHEDULE" "$B1_SAVE_PATH" "$GPUS_B1" "$@"
                run_baseline "2/3 Baseline off->on->off" "$B2_SCHEDULE" "$B2_SAVE_PATH" "$GPUS_B2" "$@"
                run_baseline "3/3 Baseline random (1/3,1/3,1/3)" "random" "$B3_SAVE_PATH" "$GPUS_B3" "$@"
            else
                printf '\n[parallel] B1 (gpus=%s) -> %s/run.log\n' "$GPUS_B1" "$B1_SAVE_PATH"
                printf '[parallel] B2 (gpus=%s) -> %s/run.log\n' "$GPUS_B2" "$B2_SAVE_PATH"
                run_baseline "1/3 Baseline off->self->on" "$B1_SCHEDULE" "$B1_SAVE_PATH" "$GPUS_B1" "$@" >"$B1_SAVE_PATH/run.log" 2>&1 &
                PID_B1=$!
                run_baseline "2/3 Baseline off->on->off" "$B2_SCHEDULE" "$B2_SAVE_PATH" "$GPUS_B2" "$@" >"$B2_SAVE_PATH/run.log" 2>&1 &
                PID_B2=$!
                STATUS=0
                wait "$PID_B1" || STATUS=$?
                wait "$PID_B2" || STATUS=$?
                if [[ "$STATUS" -ne 0 ]]; then
                    exit "$STATUS"
                fi
                run_baseline "3/3 Baseline random (1/3,1/3,1/3)" "random" "$B3_SAVE_PATH" "$GPUS_B3" "$@"
            fi
        else
            run_baseline "1/3 Baseline off->self->on" "$B1_SCHEDULE" "$B1_SAVE_PATH" "$CUDA_DEVICES" "$@"
            run_baseline "2/3 Baseline off->on->off" "$B2_SCHEDULE" "$B2_SAVE_PATH" "$CUDA_DEVICES" "$@"
            run_baseline "3/3 Baseline random (1/3,1/3,1/3)" "random" "$B3_SAVE_PATH" "$CUDA_DEVICES" "$@"
        fi
        ;;
    1|off_self_on)
        run_baseline "1/1 Baseline off->self->on" "$B1_SCHEDULE" "$B1_SAVE_PATH" "$CUDA_DEVICES" "$@"
        ;;
    2|off_on_off)
        run_baseline "1/1 Baseline off->on->off" "$B2_SCHEDULE" "$B2_SAVE_PATH" "$CUDA_DEVICES" "$@"
        ;;
    3|random)
        run_baseline "1/1 Baseline random (1/3,1/3,1/3)" "random" "$B3_SAVE_PATH" "$CUDA_DEVICES" "$@"
        ;;
    *)
        echo "Invalid BASELINE=$BASELINE (expected: all, 1, off_self_on, 2, off_on_off, 3, random)" >&2
        exit 1
        ;;
esac
