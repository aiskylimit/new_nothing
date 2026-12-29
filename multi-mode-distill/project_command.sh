#!/usr/bin/env bash
set -euo pipefail

BASE_PATH="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$BASE_PATH"

[[ "${DRY_RUN:-0}" == 1 ]] || source "${VENV_PATH:-/mnt/local/uvenvs/multi-mode-distill}/bin/activate"

export ASSET_ROOT="${ASSET_ROOT:-/mnt/local/aiskylimit_new_nothing/multi-mode-distill}"
export TEACHER_CKPT="${TEACHER_CKPT:-$ASSET_ROOT/models/Qwen2.5_14B-Instruct}"
export PROCESSED_DATA_ROOT="${PROCESSED_DATA_ROOT:-$ASSET_ROOT/processed_data/ultraInteract}"
export DATA_SUBSET="${DATA_SUBSET:-math_boxed}"
export VERIFY_WITH_SFT="${VERIFY_WITH_SFT:-0}"
export ATTACH_SFT_ORIGINAL_RESPONSE="${ATTACH_SFT_ORIGINAL_RESPONSE:-1}"
export SELF_DISTILL_CONTEXT_SOURCE="${SELF_DISTILL_CONTEXT_SOURCE:-original_response}"
export CUDA_DEVICES="${CUDA_DEVICES:-0,1,2,3,4,5,6,7}"
export SEED="${SEED:-42}"

# Shared training configuration matching AMiD, CSD, and RIVAD-2 (global batch size = 8 * 8 * 1 = 64).
export BATCH_SIZE="${BATCH_SIZE:-8}"
export GRAD_ACC="${GRAD_ACC:-1}"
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

# Eval settings: 5 math tasks (math500, aime24, gsm8k, gsm_plus, minerva_math) + automatic summary table.
export EVAL_TASK="${EVAL_TASK:-${RIVAD_EVAL_TASK:-math_all}}"
export MATH_TASKS="${MATH_TASKS:-math500,aime24}"
export MATH_EVAL_K="${MATH_EVAL_K:-8}"

export PYTHONPATH="$BASE_PATH${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="$CUDA_DEVICES"
export TOKENIZERS_PARALLELISM=false

# Per-student model & data paths (do NOT export a single global CKPT/CKPT_NAME/DATA_DIR).
CKPT_NAME_1_5B="${CKPT_NAME_1_5B:-qwen2.5-1.5B-Instruct}"
CKPT_1_5B="${CKPT_1_5B:-$ASSET_ROOT/models/Qwen2.5_1.5B-Instruct}"
TRAIN_SCRIPT_1_5B="$BASE_PATH/scripts/rivad-3/qwen/train_qwen2.5_14b_to_1.5b.sh"

CKPT_NAME_0_5B="${CKPT_NAME_0_5B:-qwen2.5-0.5B-Instruct}"
CKPT_0_5B="${CKPT_0_5B:-$ASSET_ROOT/models/Qwen/Qwen2.5-0.5B-Instruct}"
TRAIN_SCRIPT_0_5B="$BASE_PATH/scripts/rivad-3/qwen/train_qwen2.5_14b_to_0.5b.sh"

DATA_DIR_1_5B="${DATA_DIR_1_5B:-${DATA_DIR:-$(python3 -c 'import sys; from tools.process_data_ultraInteract import resolve_processed_data_dir; print(resolve_processed_data_dir(*sys.argv[1:]))' \
    "$PROCESSED_DATA_ROOT" "$CKPT_1_5B" "$BASE_PATH" "$DATA_SUBSET")}}"
DATA_DIR_0_5B="${DATA_DIR_0_5B:-${DATA_DIR:-$(python3 -c 'import sys; from tools.process_data_ultraInteract import resolve_processed_data_dir; print(resolve_processed_data_dir(*sys.argv[1:]))' \
    "$PROCESSED_DATA_ROOT" "$CKPT_0_5B" "$BASE_PATH" "$DATA_SUBSET")}}"

ensure_processed_data() {
    local ckpt="$1" data_dir="$2"
    local need_process=0
    if [[ -n "${SKIP_PROCESS_DATA:-}" ]]; then
        [[ "$SKIP_PROCESS_DATA" != 1 ]] && need_process=1
    elif [[ ! -f "$data_dir/train.jsonl" || ! -f "$data_dir/valid.jsonl" ]]; then
        need_process=1
    elif [[ "$ATTACH_SFT_ORIGINAL_RESPONSE" == 1 ]]; then
        if ! python3 -c 'import sys; from tools.attach_sft_original_response import file_has_original_response; sys.exit(0 if all(file_has_original_response(p) for p in sys.argv[1:]) else 1)' \
            "$data_dir/train.jsonl" "$data_dir/valid.jsonl"; then
            need_process=1
        fi
    fi
    if [[ "$need_process" == 1 ]]; then
        printf '\n=== [0] Process data (ckpt=%s, subset=%s, verify_with_sft=%s, attach_sft=%s -> %s) ===\n' \
            "$ckpt" "$DATA_SUBSET" "$VERIFY_WITH_SFT" "$ATTACH_SFT_ORIGINAL_RESPONSE" "$data_dir"
        CKPT="$ckpt" MODEL_TYPE=qwen DATA_SUBSET="$DATA_SUBSET" VERIFY_WITH_SFT="$VERIFY_WITH_SFT" \
            ATTACH_SFT_ORIGINAL_RESPONSE="$ATTACH_SFT_ORIGINAL_RESPONSE" \
            bash "$BASE_PATH/scripts/data/process_ultraInteract.sh"
    fi
}

ensure_processed_data "$CKPT_1_5B" "$DATA_DIR_1_5B"
ensure_processed_data "$CKPT_0_5B" "$DATA_DIR_0_5B"

run_method() {
    local label="$1" ckpt_name="$2" ckpt="$3" data_dir="$4" train_script="$5" save_path="$6" eval_task="$7"
    shift 7
    local checkpoint_file
    checkpoint_file="$(mktemp)"
    trap 'rm -f -- "$checkpoint_file"' RETURN

    printf '\n=== [%s] Train (ckpt=%s, gpus=%s, subset=%s, seed=%s) ===\n' \
        "$label" "$ckpt_name" "${CUDA_DEVICES:-${CUDA_VISIBLE_DEVICES:-}}" "$DATA_SUBSET" "$SEED"
    CKPT_NAME="$ckpt_name" CKPT="$ckpt" DATA_DIR="$data_dir" \
        SAVE_PATH="$save_path" FINAL_CHECKPOINT_FILE="$checkpoint_file" \
        bash "$train_script" "$@"

    local lora_path="$save_path/<final_step>"
    if [[ "${DRY_RUN:-0}" != 1 ]]; then
        lora_path="$(cat "$checkpoint_file")"
    fi

    printf '\n=== [%s] Eval (ckpt=%s, gpus=%s, task=%s) ===\n' \
        "$label" "$ckpt_name" "${CUDA_DEVICES:-${CUDA_VISIBLE_DEVICES:-}}" "$eval_task"
    LORA_PATH="$lora_path" MODEL_PATH="$ckpt" SAVE_PATH="$save_path" \
        EVAL_OUTPUT_DIR="$lora_path/evaluation" \
        EVAL_MAX_LORA_RANK="${EVAL_MAX_LORA_RANK:-${LORA_R:-16}}" \
        bash "$BASE_PATH/scripts/eval/eval.sh" "$eval_task"
}

eval_existing_method() {
    local label="$1" ckpt="$2" save_path="$3" eval_task="$4"
    local lora_path="${LORA_PATH:-}"

    if [[ -z "$lora_path" ]]; then
        local args_json=""
        if [[ -f "$save_path/args.json" ]]; then
            args_json="$save_path/args.json"
        elif [[ -d "$save_path" ]]; then
            args_json="$(python3 -c '
import sys
from pathlib import Path
root = Path(sys.argv[1])
matches = [
    p for p in root.rglob("args.json")
    if len(p.relative_to(root).parts) <= 3
]
if matches:
    matches.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    print(matches[0])
' "$save_path")"
        fi

        if [[ -n "$args_json" ]]; then
            local total_iters
            total_iters="$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["total_iters"])' "$args_json")"
            lora_path="$(dirname -- "$args_json")/$total_iters"
        elif [[ "${DRY_RUN:-0}" == 1 ]]; then
            lora_path="$save_path/<final_step>"
        else
            printf 'ERROR: Could not find args.json under %s\n' "$save_path" >&2
            exit 1
        fi
    fi

    if [[ "${DRY_RUN:-0}" != 1 && ! -d "$lora_path" ]]; then
        printf 'ERROR: Checkpoint directory not found: %s\n' "$lora_path" >&2
        exit 1
    fi

    printf '\n=== [%s] Eval (gpus=%s, task=%s) ===\n' \
        "$label" "${CUDA_DEVICES:-${CUDA_VISIBLE_DEVICES:-}}" "$eval_task"
    LORA_PATH="$lora_path" MODEL_PATH="$ckpt" SAVE_PATH="$save_path" \
        EVAL_OUTPUT_DIR="$lora_path/evaluation" \
        EVAL_MAX_LORA_RANK="${EVAL_MAX_LORA_RANK:-${LORA_R:-16}}" \
        bash "$BASE_PATH/scripts/eval/eval.sh" "$eval_task"
}

# RIVAD-3 (symmetric oracle bridge + soft mode mixing + random-drop EMA self_distill) settings.
export BLOCK_SIZE="${BLOCK_SIZE:-50}"
export WARMUP_BLOCKS="${WARMUP_BLOCKS:-2}"
export OFF_POLICY_WARMUP_RATIO="${OFF_POLICY_WARMUP_RATIO:-}"
export BRIDGE_DEV_SIZE="${BRIDGE_DEV_SIZE:-128}"
export BRIDGE_EVAL_BATCH_SIZE="${BRIDGE_EVAL_BATCH_SIZE:-0}"
export BRIDGE_EVAL_CHUNK_TOKENS="${BRIDGE_EVAL_CHUNK_TOKENS:-512}"
export BRIDGE_EMA="${BRIDGE_EMA:-0.6}"
export BRIDGE_GAMMA="${BRIDGE_GAMMA:-1.0}"
export BRIDGE_EPS="${BRIDGE_EPS:-1e-8}"
export SELF_DISTILL_CONTEXT_DROP_RATIO="${SELF_DISTILL_CONTEXT_DROP_RATIO:-0.4}"
export SELF_DISTILL_EMA_TAU="${SELF_DISTILL_EMA_TAU:-0.1}"
export SELF_DISTILL_KEEP_FINAL_STEP="${SELF_DISTILL_KEEP_FINAL_STEP:-0}"
export DISTILL_LOSS_TYPE="${DISTILL_LOSS_TYPE:-srkl}"
export SELF_DISTILL_LOSS_TYPE="${SELF_DISTILL_LOSS_TYPE:-srkl}"
export SKEW_ALPHA="${SKEW_ALPHA:-0.1}"
export USE_VLLM="${USE_VLLM:-1}"
export VLLM_GPU_MEMORY_UTILIZATION="${VLLM_GPU_MEMORY_UTILIZATION:-0.20}"

# ---------------------------------------------------------------------------
# Qwen2.5 14B -> 1.5B (updated self_distill: random drop + EMA + srkl)
# ---------------------------------------------------------------------------

# 1/5: [14B->1.5B] Self-only
SELF_1_5B_SAVE="${SELF_1_5B_SAVE:-$BASE_PATH/results/rivad-3/${CKPT_NAME_1_5B}/ablation_self_only_b${BLOCK_SIZE}_self_${SELF_DISTILL_LOSS_TYPE}_ema${SELF_DISTILL_EMA_TAU}_randctx_${DATA_SUBSET}_seed${SEED}}"
FIXED_MODE="self_distill" MODE_SCHEDULE="" RANDOM_MODE=0 UNIFORM_MIX=0 HARD_SWITCH=0 DISABLE_BRIDGE_GATE=0 \
    run_method "1/5 [14B->1.5B] Self-only" "$CKPT_NAME_1_5B" "$CKPT_1_5B" "$DATA_DIR_1_5B" \
    "$TRAIN_SCRIPT_1_5B" "$SELF_1_5B_SAVE" "$EVAL_TASK" "$@"

# 2/5: [14B->1.5B] RIVAD-3 (Oracle Bridge + Soft Mode Mixing)
RIVAD3_1_5B_SAVE="${RIVAD3_1_5B_SAVE:-$BASE_PATH/results/rivad-3/${CKPT_NAME_1_5B}/bridge_oracle_b${BLOCK_SIZE}_wb${WARMUP_BLOCKS}_dev${BRIDGE_DEV_SIZE}_ema${BRIDGE_EMA}_g${BRIDGE_GAMMA}_${DISTILL_LOSS_TYPE}_self_${SELF_DISTILL_LOSS_TYPE}_tau${SELF_DISTILL_EMA_TAU}_randctx_${DATA_SUBSET}_seed${SEED}}"
FIXED_MODE="" MODE_SCHEDULE="" RANDOM_MODE=0 UNIFORM_MIX=0 HARD_SWITCH=0 DISABLE_BRIDGE_GATE=0 \
    run_method "2/5 [14B->1.5B] RIVAD-3" "$CKPT_NAME_1_5B" "$CKPT_1_5B" "$DATA_DIR_1_5B" \
    "$TRAIN_SCRIPT_1_5B" "$RIVAD3_1_5B_SAVE" "$EVAL_TASK" "$@"

# ---------------------------------------------------------------------------
# Qwen2.5 14B -> 0.5B
# ---------------------------------------------------------------------------

# 3/5: [14B->0.5B] On-only
ON_0_5B_SAVE="${ON_0_5B_SAVE:-$BASE_PATH/results/rivad-3/${CKPT_NAME_0_5B}/ablation_on_only_b${BLOCK_SIZE}_${DISTILL_LOSS_TYPE}_${DATA_SUBSET}_seed${SEED}}"
FIXED_MODE="on_policy" MODE_SCHEDULE="" RANDOM_MODE=0 UNIFORM_MIX=0 HARD_SWITCH=0 DISABLE_BRIDGE_GATE=0 \
    run_method "3/5 [14B->0.5B] On-only" "$CKPT_NAME_0_5B" "$CKPT_0_5B" "$DATA_DIR_0_5B" \
    "$TRAIN_SCRIPT_0_5B" "$ON_0_5B_SAVE" "$EVAL_TASK" "$@"

# 4/5: [14B->0.5B] Self-only
SELF_0_5B_SAVE="${SELF_0_5B_SAVE:-$BASE_PATH/results/rivad-3/${CKPT_NAME_0_5B}/ablation_self_only_b${BLOCK_SIZE}_self_${SELF_DISTILL_LOSS_TYPE}_ema${SELF_DISTILL_EMA_TAU}_randctx_${DATA_SUBSET}_seed${SEED}}"
FIXED_MODE="self_distill" MODE_SCHEDULE="" RANDOM_MODE=0 UNIFORM_MIX=0 HARD_SWITCH=0 DISABLE_BRIDGE_GATE=0 \
    run_method "4/5 [14B->0.5B] Self-only" "$CKPT_NAME_0_5B" "$CKPT_0_5B" "$DATA_DIR_0_5B" \
    "$TRAIN_SCRIPT_0_5B" "$SELF_0_5B_SAVE" "$EVAL_TASK" "$@"

# 5/5: [14B->0.5B] RIVAD-3 (Oracle Bridge + Soft Mode Mixing)
RIVAD3_0_5B_SAVE="${RIVAD3_0_5B_SAVE:-$BASE_PATH/results/rivad-3/${CKPT_NAME_0_5B}/bridge_oracle_b${BLOCK_SIZE}_wb${WARMUP_BLOCKS}_dev${BRIDGE_DEV_SIZE}_ema${BRIDGE_EMA}_g${BRIDGE_GAMMA}_${DISTILL_LOSS_TYPE}_self_${SELF_DISTILL_LOSS_TYPE}_tau${SELF_DISTILL_EMA_TAU}_randctx_${DATA_SUBSET}_seed${SEED}}"
FIXED_MODE="" MODE_SCHEDULE="" RANDOM_MODE=0 UNIFORM_MIX=0 HARD_SWITCH=0 DISABLE_BRIDGE_GATE=0 \
    run_method "5/5 [14B->0.5B] RIVAD-3" "$CKPT_NAME_0_5B" "$CKPT_0_5B" "$DATA_DIR_0_5B" \
    "$TRAIN_SCRIPT_0_5B" "$RIVAD3_0_5B_SAVE" "$EVAL_TASK" "$@"
