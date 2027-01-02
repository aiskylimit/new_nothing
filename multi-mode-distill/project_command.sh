#!/usr/bin/env bash
set -euo pipefail

BASE_PATH="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$BASE_PATH"

[[ "${DRY_RUN:-0}" == 1 ]] || source "${VENV_PATH:-/mnt/local/uvenvs/multi-mode-distill}/bin/activate"

export ASSET_ROOT="${ASSET_ROOT:-/mnt/local/aiskylimit_new_nothing/multi-mode-distill}"
export PROCESSED_DATA_ROOT="${PROCESSED_DATA_ROOT:-$ASSET_ROOT/processed_data/ultraInteract}"
export DATA_SUBSET="${DATA_SUBSET:-math_boxed}"
export VERIFY_WITH_SFT="${VERIFY_WITH_SFT:-0}"
export ATTACH_SFT_ORIGINAL_RESPONSE="${ATTACH_SFT_ORIGINAL_RESPONSE:-1}"
export SELF_DISTILL_CONTEXT_SOURCE="${SELF_DISTILL_CONTEXT_SOURCE:-original_response}"
export CUDA_DEVICES="${CUDA_DEVICES:-0,1,2,3,4,5,6,7}"
export SEED="${SEED:-42}"

# Mode: train (default: 11 runs @ 3 epochs, 8 GPUs — Hướng B Asymmetric PAD-OPD + b10 On-only baseline across 4 pairs, + 3 ablations on 1.5b_base; Group 4 uses Gemma3-1B-it), eval_7task, or eval_base.
export RUN_MODE="${RUN_MODE:-train}"
# Optional comma-separated group filter: all | 1.5b_instruct | 1.5b_base | 0.5b | gemma3
export STAGE_FILTER="${STAGE_FILTER:-all}"
# Set INCLUDE_ABLATIONS=0 to skip the 3 ablations on 1.5b_base; INCLUDE_BASELINES=0 to skip b10 On-only baselines.
export INCLUDE_ABLATIONS="${INCLUDE_ABLATIONS:-1}"
export INCLUDE_BASELINES="${INCLUDE_BASELINES:-1}"
export EVAL_DIR_NAME="${EVAL_DIR_NAME:-evaluation_7task_k5}"

# Shared training configuration (global batch size = 8 * 4 * 2 = 64, VRAM-safe for Gemma3).
export BATCH_SIZE="${BATCH_SIZE:-4}"
export GRAD_ACC="${GRAD_ACC:-2}"
export EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-16}"
export LR="${LR:-2e-5}"
export EPOCHS="${EPOCHS:-3}"
export LR_DECAY_STYLE="${LR_DECAY_STYLE:-cosine}"
export WARMUP_ITERS="${WARMUP_ITERS:-0}"
export MAX_LENGTH="${MAX_LENGTH:-1536}"
export MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-512}"
export T_MAX_LENGTH="${T_MAX_LENGTH:-3072}"
export T_MAX_PROMPT_LENGTH="${T_MAX_PROMPT_LENGTH:-1536}"
export DEV_NUM="${DEV_NUM:-512}"
export LORA_R="${LORA_R:-16}"
export LORA_ALPHA="${LORA_ALPHA:-128}"
export LORA_DROPOUT="${LORA_DROPOUT:-0.05}"
export SAVE_INTERVAL="${SAVE_INTERVAL:-0}"

# Deterministic 15k longest-problem subset (drops short/trivial examples cleanly across ALL modes).
export TRAIN_LONGEST_K="${TRAIN_LONGEST_K:-15000}"

# Hướng B: Outcome-Gated Asymmetric PAD-OPD (3 epochs, b10 rollouts, 1 rollout/prompt, 0% Off-policy, 0% Priv_SFT).
export ROUTING_STRATEGY="${ROUTING_STRATEGY:-instance_3regime}"
export BLOCK_SIZE="${BLOCK_SIZE:-10}"
export EVAL_INTERVAL="${EVAL_INTERVAL:-50}"
export WARMUP_BLOCKS="${WARMUP_BLOCKS:-0}"
export OFF_POLICY_WARMUP_RATIO="${OFF_POLICY_WARMUP_RATIO:-}"
export INSTANCE_STUDENT_CRITERION="${INSTANCE_STUDENT_CRITERION:-pure_on_gated}"
export INSTANCE_TEACHER_WRONG_POLICY="${INSTANCE_TEACHER_WRONG_POLICY:-priv_all}"
export INSTANCE_TRUST_KAPPA="${INSTANCE_TRUST_KAPPA:-2.0}"
export PAD_PREFIX_MARGIN="${PAD_PREFIX_MARGIN:-1.5}"
export PAD_PREFIX_BETA="${PAD_PREFIX_BETA:-10.0}"
export PAD_PREFIX_MIN_WEIGHT="${PAD_PREFIX_MIN_WEIGHT:-0.05}"
export PAD_PIVOTAL_ETA="${PAD_PIVOTAL_ETA:-1.0}"
export PAD_ENTROPY_GATE="${PAD_ENTROPY_GATE:-onesided}"
export PAD_ENTROPY_QUANTILE="${PAD_ENTROPY_QUANTILE:-0.80}"
export PAD_ENTROPY_TEMP="${PAD_ENTROPY_TEMP:-0.5}"
export PAD_LOSS_CHUNK_TOKENS="${PAD_LOSS_CHUNK_TOKENS:-512}"
export PAD_DISABLE_PREFIX_TRUST="${PAD_DISABLE_PREFIX_TRUST:-0}"
export PAD_PREFIX_WRONG_ONLY="${PAD_PREFIX_WRONG_ONLY:-1}"
export PAD_DISABLE_PIVOTAL="${PAD_DISABLE_PIVOTAL:-1}"
export PAD_DISABLE_SEQ_NORM="${PAD_DISABLE_SEQ_NORM:-1}"
export PAD_DISABLE_ADAPTIVE_DIV="${PAD_DISABLE_ADAPTIVE_DIV:-0}"
export INSTANCE_PRIV_CONTEXT_MODE="${INSTANCE_PRIV_CONTEXT_MODE:-answer_hint}"
export INSTANCE_NO_REQUIRE_BOXED="${INSTANCE_NO_REQUIRE_BOXED:-0}"
export INSTANCE_TEACHER_VERIFY_WORKERS="${INSTANCE_TEACHER_VERIFY_WORKERS:-8}"
export INSTANCE_VERIFY_TIMEOUT="${INSTANCE_VERIFY_TIMEOUT:-2}"
export BRIDGE_DEV_SIZE="${BRIDGE_DEV_SIZE:-128}"
export BRIDGE_EVAL_BATCH_SIZE="${BRIDGE_EVAL_BATCH_SIZE:-0}"
export BRIDGE_EVAL_CHUNK_TOKENS="${BRIDGE_EVAL_CHUNK_TOKENS:-512}"
export BRIDGE_EMA="${BRIDGE_EMA:-0.6}"
export BRIDGE_GAMMA="${BRIDGE_GAMMA:-3.0}"
export BRIDGE_EPS="${BRIDGE_EPS:-1e-8}"
export PRIVILEGED_SOURCE="${PRIVILEGED_SOURCE:-teacher}"
export SELF_DISTILL_CONTEXT_DROP_RATIO="${SELF_DISTILL_CONTEXT_DROP_RATIO:-0.4}"
export SELF_DISTILL_EMA_TAU="${SELF_DISTILL_EMA_TAU:-0.1}"
export SELF_DISTILL_KEEP_FINAL_STEP="${SELF_DISTILL_KEEP_FINAL_STEP:-0}"
export DISTILL_LOSS_TYPE="${DISTILL_LOSS_TYPE:-srkl}"
export SELF_DISTILL_LOSS_TYPE="${SELF_DISTILL_LOSS_TYPE:-srkl}"
export SKEW_ALPHA="${SKEW_ALPHA:-0.1}"
export USE_VLLM="${USE_VLLM:-1}"
export VLLM_GPU_MEMORY_UTILIZATION="${VLLM_GPU_MEMORY_UTILIZATION:-0.20}"

# Eval settings: 7 benchmarks with unbiased pass@1 and pass@5.
export EVAL_TASK="${EVAL_TASK:-${RIVAD_EVAL_TASK:-math}}"
export MATH_TASKS="${MATH_TASKS:-gsm_plus,math500,theoremqa,svamp,asdiv,amc23,mmlu_pro_math}"
export MATH_EVAL_K="${MATH_EVAL_K:-5}"
export MATH_PASS_KS="${MATH_PASS_KS:-1,5}"
export MATH_GRADE_WORKERS="${MATH_GRADE_WORKERS:-16}"

export PYTHONPATH="$BASE_PATH${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="$CUDA_DEVICES"
export TOKENIZERS_PARALLELISM=false

# IMPORTANT: Do NOT export a global TEACHER_CKPT/CKPT/CKPT_NAME/DATA_DIR so Qwen and Gemma stay strictly isolated.
unset TEACHER_CKPT TEACHER_CKPT_NAME CKPT CKPT_NAME DATA_DIR || true

TEACHER_QWEN_NAME="qwen2.5-14B-Instruct"
TEACHER_QWEN="${TEACHER_QWEN:-$ASSET_ROOT/models/Qwen2.5_14B-Instruct}"

TEACHER_GEMMA3_NAME="gemma-3-4b-it"
TEACHER_GEMMA3="${TEACHER_GEMMA3:-$ASSET_ROOT/models/google_gemma-3-4b-it}"

# Students & launch scripts
CKPT_NAME_1_5B_INST="${CKPT_NAME_1_5B_INST:-qwen2.5-1.5B-Instruct}"
CKPT_1_5B_INST="${CKPT_1_5B_INST:-$ASSET_ROOT/models/Qwen2.5_1.5B-Instruct}"
SCRIPT_1_5B="$BASE_PATH/scripts/rivad-3/qwen/train_qwen2.5_14b_to_1.5b.sh"

CKPT_NAME_1_5B_BASE="${CKPT_NAME_1_5B_BASE:-qwen2.5-1.5B}"
CKPT_1_5B_BASE="${CKPT_1_5B_BASE:-$ASSET_ROOT/models/Qwen2.5_1.5B}"

CKPT_NAME_0_5B="${CKPT_NAME_0_5B:-qwen2.5-0.5B-Instruct}"
CKPT_0_5B="${CKPT_0_5B:-$ASSET_ROOT/models/Qwen/Qwen2.5-0.5B-Instruct}"
SCRIPT_0_5B="$BASE_PATH/scripts/rivad-3/qwen/train_qwen2.5_14b_to_0.5b.sh"

CKPT_NAME_GEMMA3_1B="${CKPT_NAME_GEMMA3_1B:-gemma-3-1b-it}"
CKPT_GEMMA3_1B="${CKPT_GEMMA3_1B:-$ASSET_ROOT/models/google_gemma-3-1b-it}"
SCRIPT_GEMMA3="$BASE_PATH/scripts/rivad-3/gemma/train_gemma3_4b_to_1b.sh"

resolve_data_dir() {
    local ckpt="$1"
    python3 -c 'import sys; from tools.process_data_ultraInteract import resolve_processed_data_dir; print(resolve_processed_data_dir(*sys.argv[1:]))' \
        "$PROCESSED_DATA_ROOT" "$ckpt" "$BASE_PATH" "$DATA_SUBSET"
}

DATA_DIR_1_5B_INST="${DATA_DIR_1_5B_INST:-$(resolve_data_dir "$CKPT_1_5B_INST")}"
DATA_DIR_1_5B_BASE="${DATA_DIR_1_5B_BASE:-$(resolve_data_dir "$CKPT_1_5B_BASE")}"
DATA_DIR_0_5B="${DATA_DIR_0_5B:-$(resolve_data_dir "$CKPT_0_5B")}"
DATA_DIR_GEMMA3_1B="${DATA_DIR_GEMMA3_1B:-$(resolve_data_dir "$CKPT_GEMMA3_1B")}"

should_run_stage() {
    local stage="$1"
    [[ "$STAGE_FILTER" == all || ",$STAGE_FILTER," == *",$stage,"* ]]
}

ensure_processed_data() {
    local model_type="$1" teacher_ckpt="$2" ckpt="$3" data_dir="$4"
    local need_process=0
    if [[ -n "${SKIP_PROCESS_DATA:-}" ]]; then
        [[ "$SKIP_PROCESS_DATA" != 1 ]] && need_process=1
    elif [[ ! -f "$data_dir/train.jsonl" || ! -f "$data_dir/valid.jsonl" ]]; then
        need_process=1
    elif [[ "$model_type" == gemma3 ]]; then
        if ! python3 -c 'import json, sys
for p in sys.argv[1:]:
    with open(p, "r", encoding="utf-8") as f:
        line = f.readline()
    if not line or "<start_of_turn>" not in json.loads(line).get("prompt", ""):
        sys.exit(1)
sys.exit(0)' "$data_dir/train.jsonl" "$data_dir/valid.jsonl"; then
            printf '\n=== [0] Detected plain-text gemma3 cache without <start_of_turn>; re-tokenizing with teacher chat_template ===\n'
            need_process=1
        fi
    fi
    if [[ "$need_process" == 0 && -z "${SKIP_PROCESS_DATA:-}" && "$ATTACH_SFT_ORIGINAL_RESPONSE" == 1 ]]; then
        if ! python3 -c 'import sys; from tools.attach_sft_original_response import file_has_original_response; sys.exit(0 if all(file_has_original_response(p) for p in sys.argv[1:]) else 1)' \
            "$data_dir/train.jsonl" "$data_dir/valid.jsonl"; then
            need_process=1
        fi
    fi
    if [[ "$need_process" == 1 ]]; then
        printf '\n=== [0] Process data (type=%s, teacher=%s, ckpt=%s, subset=%s -> %s) ===\n' \
            "$model_type" "$teacher_ckpt" "$ckpt" "$DATA_SUBSET" "$data_dir"
        MODEL_TYPE="$model_type" TEACHER_CKPT="$teacher_ckpt" CKPT="$ckpt" \
            DATA_SUBSET="$DATA_SUBSET" VERIFY_WITH_SFT="$VERIFY_WITH_SFT" \
            ATTACH_SFT_ORIGINAL_RESPONSE="$ATTACH_SFT_ORIGINAL_RESPONSE" \
            bash "$BASE_PATH/scripts/data/process_ultraInteract.sh"
    fi
}

run_method() {
    local label="$1" teacher_ckpt_name="$2" teacher_ckpt="$3" ckpt_name="$4" ckpt="$5" data_dir="$6" train_script="$7" save_path="$8" eval_task="$9"
    shift 9
    local checkpoint_file
    checkpoint_file="$(mktemp)"
    trap 'rm -f -- "$checkpoint_file"' RETURN

    printf '\n=== [%s] Train (teacher=%s, ckpt=%s, gpus=%s, k=%s, len=%s, seed=%s) ===\n' \
        "$label" "$teacher_ckpt_name" "$ckpt_name" "${CUDA_DEVICES:-${CUDA_VISIBLE_DEVICES:-}}" "$TRAIN_LONGEST_K" "$MAX_LENGTH" "$SEED"
    TEACHER_CKPT_NAME="$teacher_ckpt_name" TEACHER_CKPT="$teacher_ckpt" \
        CKPT_NAME="$ckpt_name" CKPT="$ckpt" DATA_DIR="$data_dir" \
        SAVE_PATH="$save_path" FINAL_CHECKPOINT_FILE="$checkpoint_file" \
        bash "$train_script" "$@"

    local lora_path="$save_path/<final_step>"
    if [[ "${DRY_RUN:-0}" != 1 ]]; then
        lora_path="$(cat "$checkpoint_file")"
    fi

    printf '\n=== [%s] Eval (ckpt=%s, gpus=%s, task=%s, out=%s) ===\n' \
        "$label" "$ckpt_name" "${CUDA_DEVICES:-${CUDA_VISIBLE_DEVICES:-}}" "$eval_task" "$EVAL_DIR_NAME"
    LORA_PATH="$lora_path" MODEL_PATH="$ckpt" SAVE_PATH="$save_path" \
        EVAL_OUTPUT_DIR="$lora_path/${EVAL_DIR_NAME:-evaluation}" \
        EVAL_MAX_LORA_RANK="${EVAL_MAX_LORA_RANK:-${LORA_R:-16}}" \
        EVAL_CHAT_TEMPLATE_MODEL_PATH="$teacher_ckpt" \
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

    printf '\n=== [%s] Eval (gpus=%s, task=%s, out=%s) ===\n' \
        "$label" "${CUDA_DEVICES:-${CUDA_VISIBLE_DEVICES:-}}" "$eval_task" "$EVAL_DIR_NAME"
    LORA_PATH="$lora_path" MODEL_PATH="$ckpt" SAVE_PATH="$save_path" \
        EVAL_OUTPUT_DIR="$lora_path/${EVAL_DIR_NAME:-evaluation}" \
        EVAL_MAX_LORA_RANK="${EVAL_MAX_LORA_RANK:-${LORA_R:-16}}" \
        EVAL_CHAT_TEMPLATE_MODEL_PATH="$teacher_ckpt" \
        bash "$BASE_PATH/scripts/eval/eval.sh" "$eval_task"
}

if [[ "$RUN_MODE" == eval_7task ]]; then
    if [[ "${DRY_RUN:-0}" != 1 ]]; then
        printf '\n=== [check] Validating 7-task eval datasets (%s) ===\n' "$MATH_TASKS"
        bash "$BASE_PATH/scripts/eval/eval.sh" check math
    fi

    maybe_eval_existing() {
        local label="$1" ckpt="$2" save_path="$3"
        if [[ "${DRY_RUN:-0}" == 1 || -d "$save_path" ]]; then
            eval_existing_method "$label" "$ckpt" "$save_path" "$EVAL_TASK"
        else
            printf '\n=== [%s] SKIP (missing %s) ===\n' "$label" "$save_path"
        fi
    }

    maybe_eval_existing "1/9 [14B->1.5B-Inst] On-only" "$CKPT_1_5B_INST" \
        "$BASE_PATH/results/rivad-3/${CKPT_NAME_1_5B_INST}/ablation_on_only_b${BLOCK_SIZE}_${DISTILL_LOSS_TYPE}_${DATA_SUBSET}_seed${SEED}"
    maybe_eval_existing "2/9 [14B->1.5B-Inst] Off-only" "$CKPT_1_5B_INST" \
        "$BASE_PATH/results/rivad-3/${CKPT_NAME_1_5B_INST}/ablation_off_only_b${BLOCK_SIZE}_${DISTILL_LOSS_TYPE}_${DATA_SUBSET}_seed${SEED}"
    maybe_eval_existing "3/9 [14B->1.5B-Inst] Priv-Teacher-only" "$CKPT_1_5B_INST" \
        "$BASE_PATH/results/rivad-3/${CKPT_NAME_1_5B_INST}/ablation_priv_teacher_only_b${BLOCK_SIZE}_${SELF_DISTILL_LOSS_TYPE}_randctx_${DATA_SUBSET}_seed${SEED}"
    maybe_eval_existing "4/9 [14B->1.5B-Inst] 3-Regime Instance" "$CKPT_1_5B_INST" \
        "$BASE_PATH/results/rivad-3/${CKPT_NAME_1_5B_INST}/inst3r_b${BLOCK_SIZE}_valid_format_${INSTANCE_PRIV_CONTEXT_MODE}_${DISTILL_LOSS_TYPE}_${DATA_SUBSET}_seed${SEED}"
    maybe_eval_existing "5/9 [14B->1.5B-Inst] 2-Regime Instance (no Priv)" "$CKPT_1_5B_INST" \
        "$BASE_PATH/results/rivad-3/${CKPT_NAME_1_5B_INST}/inst2r_b${BLOCK_SIZE}_valid_format_nopriv_${DISTILL_LOSS_TYPE}_${DATA_SUBSET}_seed${SEED}"

    maybe_eval_existing "6/9 [14B->0.5B-Inst] On-only" "$CKPT_0_5B" \
        "$BASE_PATH/results/rivad-3/${CKPT_NAME_0_5B}/ablation_on_only_b${BLOCK_SIZE}_${DISTILL_LOSS_TYPE}_${DATA_SUBSET}_seed${SEED}"
    maybe_eval_existing "7/9 [14B->0.5B-Inst] Priv-Teacher-only" "$CKPT_0_5B" \
        "$BASE_PATH/results/rivad-3/${CKPT_NAME_0_5B}/ablation_priv_teacher_only_b${BLOCK_SIZE}_${SELF_DISTILL_LOSS_TYPE}_randctx_${DATA_SUBSET}_seed${SEED}"
    maybe_eval_existing "8/9 [14B->0.5B-Inst] 3-Regime Instance" "$CKPT_0_5B" \
        "$BASE_PATH/results/rivad-3/${CKPT_NAME_0_5B}/inst3r_b${BLOCK_SIZE}_valid_format_${INSTANCE_PRIV_CONTEXT_MODE}_${DISTILL_LOSS_TYPE}_${DATA_SUBSET}_seed${SEED}"
    maybe_eval_existing "9/9 [14B->0.5B-Inst] 2-Regime Instance (no Priv)" "$CKPT_0_5B" \
        "$BASE_PATH/results/rivad-3/${CKPT_NAME_0_5B}/inst2r_b${BLOCK_SIZE}_valid_format_nopriv_${DISTILL_LOSS_TYPE}_${DATA_SUBSET}_seed${SEED}"
    exit 0
fi

eval_base_model() {
    local label="$1" ckpt_name="$2" ckpt="$3" eval_task="$4" chat_template_ckpt="${5:-}"
    local save_path="$BASE_PATH/results/rivad-3/${ckpt_name}/base_model"
    local out_dir="$save_path/0/${EVAL_DIR_NAME:-evaluation}"

    if [[ "${DRY_RUN:-0}" != 1 && ! -d "$ckpt" ]]; then
        printf '\n=== [%s] SKIP (missing %s) ===\n' "$label" "$ckpt"
        return 0
    fi

    printf '\n=== [%s] Eval (ckpt=%s, gpus=%s, task=%s, out=%s) ===\n' \
        "$label" "$ckpt_name" "${CUDA_DEVICES:-${CUDA_VISIBLE_DEVICES:-}}" "$eval_task" "$EVAL_DIR_NAME"
    NO_LORA=1 LORA_PATH="" MODEL_PATH="$ckpt" SAVE_PATH="$save_path" \
        EVAL_OUTPUT_DIR="$out_dir" \
        EVAL_CHAT_TEMPLATE_MODEL_PATH="$chat_template_ckpt" \
        bash "$BASE_PATH/scripts/eval/eval.sh" "$eval_task"
}

if [[ "$RUN_MODE" == eval_base ]]; then
    if [[ "${DRY_RUN:-0}" != 1 ]]; then
        printf '\n=== [check] Validating 7-task eval datasets (%s) ===\n' "$MATH_TASKS"
        bash "$BASE_PATH/scripts/eval/eval.sh" check math
    fi

    if should_run_stage "1.5b_instruct"; then
        eval_base_model "1/4 [Base] Qwen2.5-1.5B-Instruct" "$CKPT_NAME_1_5B_INST" "$CKPT_1_5B_INST" "$EVAL_TASK"
    fi
    if should_run_stage "1.5b_base"; then
        eval_base_model "2/4 [Base] Qwen2.5-1.5B" "$CKPT_NAME_1_5B_BASE" "$CKPT_1_5B_BASE" "$EVAL_TASK"
    fi
    if should_run_stage "0.5b"; then
        eval_base_model "3/4 [Base] Qwen2.5-0.5B-Instruct" "$CKPT_NAME_0_5B" "$CKPT_0_5B" "$EVAL_TASK"
    fi
    if should_run_stage "gemma3"; then
        eval_base_model "4/4 [Base] Gemma3-1B-it" "$CKPT_NAME_GEMMA3_1B" "$CKPT_GEMMA3_1B" "$EVAL_TASK" "$TEACHER_GEMMA3"
    fi
    exit 0
fi

# ---------------------------------------------------------------------------
# RUN_MODE=train: 3 epochs, 15k longest data, MAX_LENGTH=1536, T_MAX_LENGTH=3072,
# Hướng B: Outcome-Gated Asymmetric PAD-OPD (b10 rollouts, Prefix-Trust wrong-only,
# global norm, one-sided entropy gate) + apples-to-apples b10 On-only baseline
# ---------------------------------------------------------------------------
RUN_TAG="e${EPOCHS}_k${TRAIN_LONGEST_K}_len${MAX_LENGTH}_${DATA_SUBSET}_seed${SEED}"

if [[ "${DRY_RUN:-0}" != 1 ]]; then
    printf '\n=== [check] Validating 7-task eval datasets (%s) ===\n' "$MATH_TASKS"
    bash "$BASE_PATH/scripts/eval/eval.sh" check math
fi

# Group 1: Qwen2.5-14B-Instruct -> Qwen2.5-1.5B-Instruct (Main + b10 On-only baseline)
if should_run_stage "1.5b_instruct"; then
    ensure_processed_data "qwen" "$TEACHER_QWEN" "$CKPT_1_5B_INST" "$DATA_DIR_1_5B_INST"

    # 1/11: Main Asym PAD-OPD + PrivAll (b10)
    FIXED_MODE="" MODE_SCHEDULE="" RANDOM_MODE=0 UNIFORM_MIX=0 HARD_SWITCH=0 DISABLE_BRIDGE_GATE=0 \
        INSTANCE_DISABLE_PRIVILEGED=0 INSTANCE_KEEP_STUDENT_ROLLOUT=0 INSTANCE_ALLOW_PRIV_SFT_FALLBACK=0 \
        INSTANCE_STUDENT_CRITERION="pure_on_gated" INSTANCE_TEACHER_WRONG_POLICY="priv_all" \
        DISTILL_LOSS_TYPE="pad_opd" SELF_DISTILL_LOSS_TYPE="pad_opd" \
        BLOCK_SIZE="${BLOCK_SIZE}" EVAL_INTERVAL="${EVAL_INTERVAL}" \
        PAD_DISABLE_PREFIX_TRUST=0 PAD_PREFIX_WRONG_ONLY=1 PAD_DISABLE_PIVOTAL=1 PAD_DISABLE_SEQ_NORM=1 PAD_DISABLE_ADAPTIVE_DIV=0 \
        PAD_ENTROPY_GATE="onesided" PAD_ENTROPY_QUANTILE="${PAD_ENTROPY_QUANTILE}" PAD_ENTROPY_TEMP="${PAD_ENTROPY_TEMP}" \
        run_method "1/11 [1.5B-Instruct] Asym PAD-OPD + PrivAll (b${BLOCK_SIZE})" \
        "$TEACHER_QWEN_NAME" "$TEACHER_QWEN" "$CKPT_NAME_1_5B_INST" "$CKPT_1_5B_INST" "$DATA_DIR_1_5B_INST" \
        "$SCRIPT_1_5B" "$BASE_PATH/results/rivad-3/${CKPT_NAME_1_5B_INST}/asym_pad_opd_priv_all_b${BLOCK_SIZE}_${RUN_TAG}" "$EVAL_TASK" "$@"

    if [[ "$INCLUDE_BASELINES" == 1 ]]; then
        # 2/11: Apples-to-apples On-only baseline (SRKL, b10)
        FIXED_MODE="on_policy" MODE_SCHEDULE="" RANDOM_MODE=0 UNIFORM_MIX=0 HARD_SWITCH=0 DISABLE_BRIDGE_GATE=0 \
            INSTANCE_DISABLE_PRIVILEGED=0 INSTANCE_KEEP_STUDENT_ROLLOUT=0 INSTANCE_ALLOW_PRIV_SFT_FALLBACK=0 \
            DISTILL_LOSS_TYPE="srkl" SELF_DISTILL_LOSS_TYPE="srkl" \
            BLOCK_SIZE="${BLOCK_SIZE}" EVAL_INTERVAL="${EVAL_INTERVAL}" \
            run_method "2/11 [1.5B-Instruct] Baseline: On-only (SRKL, b${BLOCK_SIZE})" \
            "$TEACHER_QWEN_NAME" "$TEACHER_QWEN" "$CKPT_NAME_1_5B_INST" "$CKPT_1_5B_INST" "$DATA_DIR_1_5B_INST" \
            "$SCRIPT_1_5B" "$BASE_PATH/results/rivad-3/${CKPT_NAME_1_5B_INST}/ablation_on_only_b${BLOCK_SIZE}_${RUN_TAG}" "$EVAL_TASK" "$@"
    fi
fi

# Group 2: Qwen2.5-14B-Instruct -> Qwen2.5-1.5B (Base) (Main + b10 On-only + 3 Ablations)
if should_run_stage "1.5b_base"; then
    if [[ "${DRY_RUN:-0}" == 1 || -d "$CKPT_1_5B_BASE" ]]; then
        ensure_processed_data "qwen" "$TEACHER_QWEN" "$CKPT_1_5B_BASE" "$DATA_DIR_1_5B_BASE"

        # 3/11: Main Asym PAD-OPD + PrivAll (b10)
        FIXED_MODE="" MODE_SCHEDULE="" RANDOM_MODE=0 UNIFORM_MIX=0 HARD_SWITCH=0 DISABLE_BRIDGE_GATE=0 \
            INSTANCE_DISABLE_PRIVILEGED=0 INSTANCE_KEEP_STUDENT_ROLLOUT=0 INSTANCE_ALLOW_PRIV_SFT_FALLBACK=0 \
            INSTANCE_STUDENT_CRITERION="pure_on_gated" INSTANCE_TEACHER_WRONG_POLICY="priv_all" \
            DISTILL_LOSS_TYPE="pad_opd" SELF_DISTILL_LOSS_TYPE="pad_opd" \
            BLOCK_SIZE="${BLOCK_SIZE}" EVAL_INTERVAL="${EVAL_INTERVAL}" \
            PAD_DISABLE_PREFIX_TRUST=0 PAD_PREFIX_WRONG_ONLY=1 PAD_DISABLE_PIVOTAL=1 PAD_DISABLE_SEQ_NORM=1 PAD_DISABLE_ADAPTIVE_DIV=0 \
            PAD_ENTROPY_GATE="onesided" PAD_ENTROPY_QUANTILE="${PAD_ENTROPY_QUANTILE}" PAD_ENTROPY_TEMP="${PAD_ENTROPY_TEMP}" \
            run_method "3/11 [1.5B-Base] Asym PAD-OPD + PrivAll (b${BLOCK_SIZE})" \
            "$TEACHER_QWEN_NAME" "$TEACHER_QWEN" "$CKPT_NAME_1_5B_BASE" "$CKPT_1_5B_BASE" "$DATA_DIR_1_5B_BASE" \
            "$SCRIPT_1_5B" "$BASE_PATH/results/rivad-3/${CKPT_NAME_1_5B_BASE}/asym_pad_opd_priv_all_b${BLOCK_SIZE}_${RUN_TAG}" "$EVAL_TASK" "$@"

        if [[ "$INCLUDE_BASELINES" == 1 ]]; then
            # 4/11: Apples-to-apples On-only baseline (SRKL, b10)
            FIXED_MODE="on_policy" MODE_SCHEDULE="" RANDOM_MODE=0 UNIFORM_MIX=0 HARD_SWITCH=0 DISABLE_BRIDGE_GATE=0 \
                INSTANCE_DISABLE_PRIVILEGED=0 INSTANCE_KEEP_STUDENT_ROLLOUT=0 INSTANCE_ALLOW_PRIV_SFT_FALLBACK=0 \
                DISTILL_LOSS_TYPE="srkl" SELF_DISTILL_LOSS_TYPE="srkl" \
                BLOCK_SIZE="${BLOCK_SIZE}" EVAL_INTERVAL="${EVAL_INTERVAL}" \
                run_method "4/11 [1.5B-Base] Baseline: On-only (SRKL, b${BLOCK_SIZE})" \
                "$TEACHER_QWEN_NAME" "$TEACHER_QWEN" "$CKPT_NAME_1_5B_BASE" "$CKPT_1_5B_BASE" "$DATA_DIR_1_5B_BASE" \
                "$SCRIPT_1_5B" "$BASE_PATH/results/rivad-3/${CKPT_NAME_1_5B_BASE}/ablation_on_only_b${BLOCK_SIZE}_${RUN_TAG}" "$EVAL_TASK" "$@"
        fi

        if [[ "$INCLUDE_ABLATIONS" == 1 ]]; then
            # 5/11: Ablation Asym PAD-OPD + Skip-DF (b10)
            FIXED_MODE="" MODE_SCHEDULE="" RANDOM_MODE=0 UNIFORM_MIX=0 HARD_SWITCH=0 DISABLE_BRIDGE_GATE=0 \
                INSTANCE_DISABLE_PRIVILEGED=0 INSTANCE_KEEP_STUDENT_ROLLOUT=0 INSTANCE_ALLOW_PRIV_SFT_FALLBACK=0 \
                INSTANCE_STUDENT_CRITERION="pure_on_gated" INSTANCE_TEACHER_WRONG_POLICY="skip_double_fail" \
                DISTILL_LOSS_TYPE="pad_opd" SELF_DISTILL_LOSS_TYPE="pad_opd" \
                BLOCK_SIZE="${BLOCK_SIZE}" EVAL_INTERVAL="${EVAL_INTERVAL}" \
                PAD_DISABLE_PREFIX_TRUST=0 PAD_PREFIX_WRONG_ONLY=1 PAD_DISABLE_PIVOTAL=1 PAD_DISABLE_SEQ_NORM=1 PAD_DISABLE_ADAPTIVE_DIV=0 \
                PAD_ENTROPY_GATE="onesided" PAD_ENTROPY_QUANTILE="${PAD_ENTROPY_QUANTILE}" PAD_ENTROPY_TEMP="${PAD_ENTROPY_TEMP}" \
                run_method "5/11 [1.5B-Base] Ablation: Asym PAD-OPD + Skip-DF (b${BLOCK_SIZE})" \
                "$TEACHER_QWEN_NAME" "$TEACHER_QWEN" "$CKPT_NAME_1_5B_BASE" "$CKPT_1_5B_BASE" "$DATA_DIR_1_5B_BASE" \
                "$SCRIPT_1_5B" "$BASE_PATH/results/rivad-3/${CKPT_NAME_1_5B_BASE}/ablation_asym_pad_opd_skip_df_b${BLOCK_SIZE}_${RUN_TAG}" "$EVAL_TASK" "$@"

            # 6/11: Ablation Asym PAD-OPD w/o Priv (On-only with student_correct grading, 0% Priv)
            FIXED_MODE="" MODE_SCHEDULE="" RANDOM_MODE=0 UNIFORM_MIX=0 HARD_SWITCH=0 DISABLE_BRIDGE_GATE=0 \
                INSTANCE_DISABLE_PRIVILEGED=1 INSTANCE_KEEP_STUDENT_ROLLOUT=0 INSTANCE_ALLOW_PRIV_SFT_FALLBACK=0 \
                INSTANCE_STUDENT_CRITERION="pure_on_gated" INSTANCE_TEACHER_WRONG_POLICY="priv_all" \
                DISTILL_LOSS_TYPE="pad_opd" SELF_DISTILL_LOSS_TYPE="pad_opd" \
                BLOCK_SIZE="${BLOCK_SIZE}" EVAL_INTERVAL="${EVAL_INTERVAL}" \
                PAD_DISABLE_PREFIX_TRUST=0 PAD_PREFIX_WRONG_ONLY=1 PAD_DISABLE_PIVOTAL=1 PAD_DISABLE_SEQ_NORM=1 PAD_DISABLE_ADAPTIVE_DIV=0 \
                PAD_ENTROPY_GATE="onesided" PAD_ENTROPY_QUANTILE="${PAD_ENTROPY_QUANTILE}" PAD_ENTROPY_TEMP="${PAD_ENTROPY_TEMP}" \
                run_method "6/11 [1.5B-Base] Ablation: Asym PAD-OPD w/o Priv (On-only, b${BLOCK_SIZE})" \
                "$TEACHER_QWEN_NAME" "$TEACHER_QWEN" "$CKPT_NAME_1_5B_BASE" "$CKPT_1_5B_BASE" "$DATA_DIR_1_5B_BASE" \
                "$SCRIPT_1_5B" "$BASE_PATH/results/rivad-3/${CKPT_NAME_1_5B_BASE}/ablation_asym_pad_opd_nopriv_b${BLOCK_SIZE}_${RUN_TAG}" "$EVAL_TASK" "$@"

            # 7/11: Ablation Asym PAD-OPD All-Seq Prefix (disables wrong-only gate)
            FIXED_MODE="" MODE_SCHEDULE="" RANDOM_MODE=0 UNIFORM_MIX=0 HARD_SWITCH=0 DISABLE_BRIDGE_GATE=0 \
                INSTANCE_DISABLE_PRIVILEGED=0 INSTANCE_KEEP_STUDENT_ROLLOUT=0 INSTANCE_ALLOW_PRIV_SFT_FALLBACK=0 \
                INSTANCE_STUDENT_CRITERION="pure_on_gated" INSTANCE_TEACHER_WRONG_POLICY="priv_all" \
                DISTILL_LOSS_TYPE="pad_opd" SELF_DISTILL_LOSS_TYPE="pad_opd" \
                BLOCK_SIZE="${BLOCK_SIZE}" EVAL_INTERVAL="${EVAL_INTERVAL}" \
                PAD_DISABLE_PREFIX_TRUST=0 PAD_PREFIX_WRONG_ONLY=0 PAD_DISABLE_PIVOTAL=1 PAD_DISABLE_SEQ_NORM=1 PAD_DISABLE_ADAPTIVE_DIV=0 \
                PAD_ENTROPY_GATE="onesided" PAD_ENTROPY_QUANTILE="${PAD_ENTROPY_QUANTILE}" PAD_ENTROPY_TEMP="${PAD_ENTROPY_TEMP}" \
                run_method "7/11 [1.5B-Base] Ablation: Asym PAD-OPD All-Seq Prefix (b${BLOCK_SIZE})" \
                "$TEACHER_QWEN_NAME" "$TEACHER_QWEN" "$CKPT_NAME_1_5B_BASE" "$CKPT_1_5B_BASE" "$DATA_DIR_1_5B_BASE" \
                "$SCRIPT_1_5B" "$BASE_PATH/results/rivad-3/${CKPT_NAME_1_5B_BASE}/ablation_asym_pad_opd_allseq_b${BLOCK_SIZE}_${RUN_TAG}" "$EVAL_TASK" "$@"
        fi
    else
        printf '\n=== [SKIP 1.5b_base] Missing %s (download Qwen/Qwen2.5-1.5B via download.txt) ===\n' "$CKPT_1_5B_BASE"
    fi
fi

# Group 3: Qwen2.5-14B-Instruct -> Qwen2.5-0.5B-Instruct (Main + b10 On-only baseline)
if should_run_stage "0.5b"; then
    ensure_processed_data "qwen" "$TEACHER_QWEN" "$CKPT_0_5B" "$DATA_DIR_0_5B"

    # 8/11: Main Asym PAD-OPD + PrivAll (b10)
    FIXED_MODE="" MODE_SCHEDULE="" RANDOM_MODE=0 UNIFORM_MIX=0 HARD_SWITCH=0 DISABLE_BRIDGE_GATE=0 \
        INSTANCE_DISABLE_PRIVILEGED=0 INSTANCE_KEEP_STUDENT_ROLLOUT=0 INSTANCE_ALLOW_PRIV_SFT_FALLBACK=0 \
        INSTANCE_STUDENT_CRITERION="pure_on_gated" INSTANCE_TEACHER_WRONG_POLICY="priv_all" \
        DISTILL_LOSS_TYPE="pad_opd" SELF_DISTILL_LOSS_TYPE="pad_opd" \
        BLOCK_SIZE="${BLOCK_SIZE}" EVAL_INTERVAL="${EVAL_INTERVAL}" \
        PAD_DISABLE_PREFIX_TRUST=0 PAD_PREFIX_WRONG_ONLY=1 PAD_DISABLE_PIVOTAL=1 PAD_DISABLE_SEQ_NORM=1 PAD_DISABLE_ADAPTIVE_DIV=0 \
        PAD_ENTROPY_GATE="onesided" PAD_ENTROPY_QUANTILE="${PAD_ENTROPY_QUANTILE}" PAD_ENTROPY_TEMP="${PAD_ENTROPY_TEMP}" \
        run_method "8/11 [0.5B-Instruct] Asym PAD-OPD + PrivAll (b${BLOCK_SIZE})" \
        "$TEACHER_QWEN_NAME" "$TEACHER_QWEN" "$CKPT_NAME_0_5B" "$CKPT_0_5B" "$DATA_DIR_0_5B" \
        "$SCRIPT_0_5B" "$BASE_PATH/results/rivad-3/${CKPT_NAME_0_5B}/asym_pad_opd_priv_all_b${BLOCK_SIZE}_${RUN_TAG}" "$EVAL_TASK" "$@"

    if [[ "$INCLUDE_BASELINES" == 1 ]]; then
        # 9/11: Apples-to-apples On-only baseline (SRKL, b10)
        FIXED_MODE="on_policy" MODE_SCHEDULE="" RANDOM_MODE=0 UNIFORM_MIX=0 HARD_SWITCH=0 DISABLE_BRIDGE_GATE=0 \
            INSTANCE_DISABLE_PRIVILEGED=0 INSTANCE_KEEP_STUDENT_ROLLOUT=0 INSTANCE_ALLOW_PRIV_SFT_FALLBACK=0 \
            DISTILL_LOSS_TYPE="srkl" SELF_DISTILL_LOSS_TYPE="srkl" \
            BLOCK_SIZE="${BLOCK_SIZE}" EVAL_INTERVAL="${EVAL_INTERVAL}" \
            run_method "9/11 [0.5B-Instruct] Baseline: On-only (SRKL, b${BLOCK_SIZE})" \
            "$TEACHER_QWEN_NAME" "$TEACHER_QWEN" "$CKPT_NAME_0_5B" "$CKPT_0_5B" "$DATA_DIR_0_5B" \
            "$SCRIPT_0_5B" "$BASE_PATH/results/rivad-3/${CKPT_NAME_0_5B}/ablation_on_only_b${BLOCK_SIZE}_${RUN_TAG}" "$EVAL_TASK" "$@"
    fi
fi

# Group 4: Gemma3-4B-it -> Gemma3-1B-it (Main + b10 On-only baseline)
if should_run_stage "gemma3"; then
    if [[ "${DRY_RUN:-0}" == 1 || -d "$CKPT_GEMMA3_1B" ]]; then
        ensure_processed_data "gemma3" "$TEACHER_GEMMA3" "$CKPT_GEMMA3_1B" "$DATA_DIR_GEMMA3_1B"

        # 10/11: Main Asym PAD-OPD + PrivAll (b10)
        FIXED_MODE="" MODE_SCHEDULE="" RANDOM_MODE=0 UNIFORM_MIX=0 HARD_SWITCH=0 DISABLE_BRIDGE_GATE=0 \
            INSTANCE_DISABLE_PRIVILEGED=0 INSTANCE_KEEP_STUDENT_ROLLOUT=0 INSTANCE_ALLOW_PRIV_SFT_FALLBACK=0 \
            INSTANCE_STUDENT_CRITERION="pure_on_gated" INSTANCE_TEACHER_WRONG_POLICY="priv_all" \
            DISTILL_LOSS_TYPE="pad_opd" SELF_DISTILL_LOSS_TYPE="pad_opd" \
            BLOCK_SIZE="${BLOCK_SIZE}" EVAL_INTERVAL="${EVAL_INTERVAL}" \
            PAD_DISABLE_PREFIX_TRUST=0 PAD_PREFIX_WRONG_ONLY=1 PAD_DISABLE_PIVOTAL=1 PAD_DISABLE_SEQ_NORM=1 PAD_DISABLE_ADAPTIVE_DIV=0 \
            PAD_ENTROPY_GATE="onesided" PAD_ENTROPY_QUANTILE="${PAD_ENTROPY_QUANTILE}" PAD_ENTROPY_TEMP="${PAD_ENTROPY_TEMP}" \
            run_method "10/11 [Gemma3-1B-it] Asym PAD-OPD + PrivAll (b${BLOCK_SIZE})" \
            "$TEACHER_GEMMA3_NAME" "$TEACHER_GEMMA3" "$CKPT_NAME_GEMMA3_1B" "$CKPT_GEMMA3_1B" "$DATA_DIR_GEMMA3_1B" \
            "$SCRIPT_GEMMA3" "$BASE_PATH/results/rivad-3/${CKPT_NAME_GEMMA3_1B}/asym_pad_opd_priv_all_b${BLOCK_SIZE}_${RUN_TAG}" "$EVAL_TASK" "$@"

        if [[ "$INCLUDE_BASELINES" == 1 ]]; then
            # 11/11: Apples-to-apples On-only baseline (SRKL, b10)
            FIXED_MODE="on_policy" MODE_SCHEDULE="" RANDOM_MODE=0 UNIFORM_MIX=0 HARD_SWITCH=0 DISABLE_BRIDGE_GATE=0 \
                INSTANCE_DISABLE_PRIVILEGED=0 INSTANCE_KEEP_STUDENT_ROLLOUT=0 INSTANCE_ALLOW_PRIV_SFT_FALLBACK=0 \
                DISTILL_LOSS_TYPE="srkl" SELF_DISTILL_LOSS_TYPE="srkl" \
                BLOCK_SIZE="${BLOCK_SIZE}" EVAL_INTERVAL="${EVAL_INTERVAL}" \
                run_method "11/11 [Gemma3-1B-it] Baseline: On-only (SRKL, b${BLOCK_SIZE})" \
                "$TEACHER_GEMMA3_NAME" "$TEACHER_GEMMA3" "$CKPT_NAME_GEMMA3_1B" "$CKPT_GEMMA3_1B" "$DATA_DIR_GEMMA3_1B" \
                "$SCRIPT_GEMMA3" "$BASE_PATH/results/rivad-3/${CKPT_NAME_GEMMA3_1B}/ablation_on_only_b${BLOCK_SIZE}_${RUN_TAG}" "$EVAL_TASK" "$@"
        fi
    else
        printf '\n=== [SKIP gemma3] Missing %s (download google/gemma-3-1b-it via download.txt) ===\n' "$CKPT_GEMMA3_1B"
    fi
fi
