#!/bin/bash
set -euo pipefail

# ----------------------------------------------------------------------------
# Independent pipeline orchestrator for Shrinkage Non-Isotropic LoRA-ADFP
# Leaves pipeline.sh untouched; shares EXP_DIR/hash_seed/data with 1-epoch ADS
# while isolating all outputs under lora-ads-* method labels and flock locks.
# ----------------------------------------------------------------------------

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}${ROOT_DIR}"
export PYTORCH_ALLOC_CONF="expandable_segments:True"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"
export HF_HUB_DISABLE_TELEMETRY="${HF_HUB_DISABLE_TELEMETRY:-1}"
export DO_NOT_TRACK="${DO_NOT_TRACK:-1}"

GPU_IDS="${GPU_IDS:-0}"
ACC_NUM_PROCS=$(awk -F, '{print NF}' <<< "$GPU_IDS")
if [[ "$ACC_NUM_PROCS" -eq 1 ]]; then
    ACC_CONFIG="${ROOT_DIR}/accelerate_config_single.yaml"
else
    ACC_CONFIG="${ROOT_DIR}/accelerate_config.yaml"
fi

YELLOW='\033[0;33m'
CYAN='\033[0;36m'
GREEN='\033[0;32m'
RESET='\033[0m'

abbrev_model() {
    local name="$1"
    while [[ "$name" == */ && "$name" != "/" ]]; do
        name="${name%/}"
    done
    name="${name##*/}"
    local lowered="$(echo "$name" | tr '[:upper:]' '[:lower:]')"
    if [[ "$lowered" == *"deepseek-r1-distill"* ]]; then
        name="r1-distill-7b"
    fi
    name="$(echo "$name" | tr '[:upper:]' '[:lower:]' | tr -cd '[:alnum:].-')"
    [[ -z "$name" ]] && name="model"
    echo "$name"
}

run_stage() {
    # Locked stage runner: safe for multi-GPU concurrent sweeps sharing EXP_DIR.
    local label="$1"; shift
    local sentinel="$1"; shift
    local force="$1"; shift
    local -a cmd=("$@")
    if [[ -f "$sentinel" && "$force" != "1" ]]; then
        echo -e "${YELLOW}⏭️  Skipping ${label}: sentinel present.${RESET}"
        return 0
    fi
    mkdir -p "$(dirname "$sentinel")"
    local lock_file="${sentinel}.lock"
    (
        if command -v flock >/dev/null 2>&1; then
            flock -x 9
        fi
        if [[ -f "$sentinel" && "$force" != "1" ]]; then
            echo -e "${YELLOW}⏭️  Skipping ${label}: sentinel present after lock.${RESET}"
            exit 0
        fi
        echo -e "${CYAN}▶ ${label}${RESET}"
        "${cmd[@]}"
        touch "$sentinel"
        echo -e "${GREEN}✅ ${label} completed.${RESET}"
    ) 9>"$lock_file"
}

# ----------------------------------------------------------------------------
# Configuration (environment overrides available)
# ----------------------------------------------------------------------------
EXP_ROOT="${EXP_ROOT:-${ROOT_DIR}/experiments}"
DATASET="${DATASET:-gsm8k}"
SPLIT="${SPLIT:-train}"
METHOD="lora_ads"
LAMBDA="${LAMBDA:-64}"
GAMMA="${GAMMA:-0.5}"
HASH_SEED="${HASH_SEED:-}"
TRAIN_SEED="${TRAIN_SEED:-42}"
ALT_SEED="${ALT_SEED:-43}"
NUM_EXAMPLES="${NUM_EXAMPLES:-}"
if [[ -z "$NUM_EXAMPLES" ]]; then
    if [[ "$DATASET" == "oasst1" ]]; then
        NUM_EXAMPLES=8192
    else
        NUM_EXAMPLES=7473
    fi
fi
EPOCHS="${EPOCHS:-1}"

LORA_ADS_TOPK="${LORA_ADS_TOPK:-64}"
LORA_ADS_ALPHA="${LORA_ADS_ALPHA:-0.8}"
LORA_ADS_NORMALIZE="${LORA_ADS_NORMALIZE:-1}"
LORA_ADS_WEIGHT_SOURCE="${LORA_ADS_WEIGHT_SOURCE:-proxy}"
LORA_ADS_TOPK_MODE="${LORA_ADS_TOPK_MODE:-split}"

TEACHER_MODEL="${TEACHER_MODEL:-models/DeepSeek-R1-Distill-Qwen-7B}"
TEACHER_DTYPE="${TEACHER_DTYPE:-bfloat16}"
TEACHER_PAD="${TEACHER_PAD:-}"
PROXY_MODEL="${PROXY_MODEL:-models/Qwen2.5-3B}"
PROXY_DTYPE="${PROXY_DTYPE:-bfloat16}"
PROXY_PAD="${PROXY_PAD:-}"
STUDENT_MODEL="${STUDENT_MODEL:-models/Qwen2.5-3B}"
STUDENT_DTYPE="${STUDENT_DTYPE:-bfloat16}"
STUDENT_PAD="${STUDENT_PAD:-}"

MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-512}"
TEMPERATURE="${TEMPERATURE:-0.7}"
TOP_P="${TOP_P:-0.95}"
REPETITION_PENALTY="${REPETITION_PENALTY:-1.0}"
STAGE1_BATCH="${STAGE1_BATCH:-512}"
EVAL_BATCH="${EVAL_BATCH:-}"
if [[ -z "$EVAL_BATCH" ]]; then
    if [[ "$DATASET" == "oasst1" ]]; then
        EVAL_BATCH=192
    else
        EVAL_BATCH=256
    fi
fi
MAX_ANSWER_TOKENS="${MAX_ANSWER_TOKENS:-32}"
EFFECTIVE_FT_BATCH="${EFFECTIVE_FT_BATCH:-16}"
GRAD_ACCUM="${GRAD_ACCUM:-1}"
LEARNING_RATE="${LEARNING_RATE:-1e-4}"
LORA_RANK="${LORA_RANK:-128}"
LORA_ALPHA="${LORA_ALPHA:-128}"
LORA_DROPOUT="${LORA_DROPOUT:-0.05}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-4096}"
PLOT_LABELS="${PLOT_LABELS:-0}"
SKIP_STAGE5="${SKIP_STAGE5:-0}"
VLLM_MAX_MODEL_LEN="${VLLM_MAX_MODEL_LEN:-4096}"
VLLM_CHUNK_SIZE="${VLLM_CHUNK_SIZE:-0}"
VLLM_ENFORCE_EAGER="${VLLM_ENFORCE_EAGER:-1}"
VLLM_GPU_MEM_UTIL="${VLLM_GPU_MEM_UTIL:-0.85}"

OASST1_LANG="${OASST1_LANG:-en}"
OASST1_MIN_REVIEW="${OASST1_MIN_REVIEW:-1}"
OASST1_MIN_CHARS="${OASST1_MIN_CHARS:-16}"
OASST1_MAX_PROMPT_CHARS="${OASST1_MAX_PROMPT_CHARS:-2000}"
OASST1_DROP_METADATA="${OASST1_DROP_METADATA:-0}"
OASST1_LIMIT="${OASST1_LIMIT:-}"
GSM8K_PATH="${GSM8K_PATH:-datasets/gsm8k}"
OASST1_RAW_PATH="${OASST1_RAW_PATH:-datasets/oasst1}"
OASST1_PATH="${OASST1_PATH:-}"
export GSM8K_PATH

FT_BATCH=$(( EFFECTIVE_FT_BATCH / ACC_NUM_PROCS ))
if [[ $FT_BATCH -lt 1 ]]; then
    FT_BATCH=1
fi

teacher_tag=$(abbrev_model "$TEACHER_MODEL")
proxy_tag=$(abbrev_model "$PROXY_MODEL")
student_tag=$(abbrev_model "$STUDENT_MODEL")

alpha_tag=$(LORA_ADS_ALPHA="$LORA_ADS_ALPHA" python3 - <<'PY'
import os
v = float(os.environ.get("LORA_ADS_ALPHA", "0.8"))
print(f"{v:g}".replace(".", "p"))
PY
)
norm_tag=$([[ "$LORA_ADS_NORMALIZE" == "1" ]] && echo "norm" || echo "raw")
extra_tags=""
if [[ "$LORA_ADS_WEIGHT_SOURCE" != "proxy" ]]; then
    extra_tags="${extra_tags}-${LORA_ADS_WEIGHT_SOURCE}"
fi
if [[ "$LORA_ADS_TOPK_MODE" != "split" ]]; then
    extra_tags="${extra_tags}-${LORA_ADS_TOPK_MODE}"
fi
if [[ "$LORA_ADS_TOPK" != "64" ]]; then
    extra_tags="${extra_tags}-k${LORA_ADS_TOPK}"
fi
method_label="lora-ads-a${alpha_tag}-${norm_tag}${extra_tags}-lambda${LAMBDA//./_}"

EXP_DIR="${EXP_ROOT%/}/${teacher_tag}_${proxy_tag}_${DATASET}_n${NUM_EXAMPLES}"
HASH_DIR="${EXP_DIR}/hash_seed"
HASH_CFG="${HASH_DIR}/hash_config.json"

LR_TAG=$(LEARNING_RATE="$LEARNING_RATE" python3 - <<'PY'
import os
rate = os.environ.get("LEARNING_RATE", "")
try:
    val = float(rate)
    print(f"{val:g}")
except Exception:
    print(rate)
PY
)

TRAIN_TRACES_DIR="${EXP_DIR}/training_traces/${method_label}"
ALT_TRACES_DIR="${EXP_DIR}/alternative_traces/${method_label}"
TRAIN_TRACES_JSONL="${TRAIN_TRACES_DIR}/traces.jsonl"
ALT_TRACES_JSONL="${ALT_TRACES_DIR}/traces.jsonl"
TRAIN_TRACES_META="${TRAIN_TRACES_DIR}/metadata.json"
ALT_TRACES_META="${ALT_TRACES_DIR}/metadata.json"
TRAIN_TEACHER_EVAL="${TRAIN_TRACES_DIR}/teacher_eval.json"
ALT_TEACHER_EVAL="${ALT_TRACES_DIR}/teacher_eval.json"

MODEL_DIR="${EXP_DIR}/models/${student_tag}_${method_label}_lr${LR_TAG}_e${EPOCHS}"
LORA_DIR="${MODEL_DIR}/student_lora"

METRICS_DIR="${EXP_DIR}/metrics/${student_tag}_${method_label}_lr${LR_TAG}_e${EPOCHS}"
METRIC_OPEN_UNSUP="${METRICS_DIR}/watermark_open_unsupervised.json"
METRIC_CLOSED_UNSUP="${METRICS_DIR}/watermark_closed_unsupervised.json"
OASST1_DATA_DIR="${EXP_DIR}/data"
OASST1_JSONL="${OASST1_DATA_DIR}/oasst1_${SPLIT}.jsonl"

mkdir -p "$TRAIN_TRACES_DIR" "$ALT_TRACES_DIR" "$MODEL_DIR" "$METRICS_DIR"
FIG_DIR="${EXP_DIR}/figures"
mkdir -p "$FIG_DIR"
SENTINELS_DIR="${EXP_DIR}/.sentinels"
mkdir -p "$SENTINELS_DIR"

PY_CMD=(python)
ACC_CMD=(accelerate launch --config_file "$ACC_CONFIG" --gpu_ids "$GPU_IDS")

plot_label_flag=()
if [[ "${PLOT_LABELS}" == "1" ]]; then
    plot_label_flag=(--show-labels)
fi

vllm_flags=(
    --vllm-max-model-len "$VLLM_MAX_MODEL_LEN"
    --vllm-chunk-size "$VLLM_CHUNK_SIZE"
    --vllm-gpu-memory-utilization "$VLLM_GPU_MEM_UTIL"
)
if [[ "${VLLM_ENFORCE_EAGER}" == "1" ]]; then
    vllm_flags+=(--vllm-enforce-eager)
else
    vllm_flags+=(--no-vllm-enforce-eager)
fi

lora_ads_flags=(
    --lora-ads-topk "$LORA_ADS_TOPK"
    --lora-ads-alpha "$LORA_ADS_ALPHA"
    --lora-ads-weight-source "$LORA_ADS_WEIGHT_SOURCE"
    --lora-ads-topk-mode "$LORA_ADS_TOPK_MODE"
)
if [[ "$LORA_ADS_NORMALIZE" == "1" ]]; then
    lora_ads_flags+=(--lora-ads-normalize)
else
    lora_ads_flags+=(--no-lora-ads-normalize)
fi

# ----------------------------------------------------------------------------
# Dataset preparation (OASST1)
# ----------------------------------------------------------------------------
if [[ "$DATASET" == "oasst1" ]]; then
    if [[ -n "$OASST1_PATH" && -f "$OASST1_PATH" ]]; then
        export OASST1_PATH
        echo -e "${YELLOW}⏭️  Using prebuilt OASST1_PATH=${OASST1_PATH}; skipping conversion.${RESET}"
    else
        mkdir -p "$OASST1_DATA_DIR"
        export OASST1_PATH="$OASST1_JSONL"
        oasst_limit="$OASST1_LIMIT"
        if [[ -z "$oasst_limit" ]]; then
            oasst_limit=$(( NUM_EXAMPLES * 2 ))
        fi
        drop_flag=()
        if [[ "${OASST1_DROP_METADATA:-0}" == "1" ]]; then
            drop_flag=(--drop-metadata)
        fi
        input_path_flag=()
        if [[ -n "$OASST1_RAW_PATH" ]]; then
            input_path_flag=(--input-path "$OASST1_RAW_PATH")
        fi
        run_stage "Dataset prep – OASST1" "$SENTINELS_DIR/oasst1_prep_${SPLIT}.done" "${FORCE_OASST1_PREP:-0}" \
            "${PY_CMD[@]}" data/oasst1.py \
            --split "$SPLIT" \
            --lang "$OASST1_LANG" \
            --min-review-count "$OASST1_MIN_REVIEW" \
            --min-chars "$OASST1_MIN_CHARS" \
            --max-prompt-chars "$OASST1_MAX_PROMPT_CHARS" \
            --limit "$oasst_limit" \
            "${drop_flag[@]}" \
            "${input_path_flag[@]}" \
            --output "$OASST1_JSONL"
    fi
fi

# ----------------------------------------------------------------------------
# Stage 0 – shared hash (reuses existing hash_config.json if present)
# ----------------------------------------------------------------------------
run_stage "Stage 0 – Hash" "$SENTINELS_DIR/stage0_hash.done" "${FORCE_STAGE0:-0}" \
    "${PY_CMD[@]}" stages/stage0_hash.py \
    --exp-dir "$HASH_DIR" \
    --gamma "$GAMMA" \
    ${HASH_SEED:+--seed "$HASH_SEED"} \
    --output "$HASH_CFG"

# ----------------------------------------------------------------------------
# Stage 1 – teacher generation (train + alt traces)
# ----------------------------------------------------------------------------
stage1_common=(
    --dataset "$DATASET"
    --split "$SPLIT"
    --max-examples "$NUM_EXAMPLES"
    --teacher-model "$TEACHER_MODEL"
    --teacher-dtype "$TEACHER_DTYPE"
    --teacher-pad-token "$TEACHER_PAD"
    --proxy-model "$PROXY_MODEL"
    --proxy-dtype "$PROXY_DTYPE"
    --proxy-pad-token "$PROXY_PAD"
    --method "$METHOD"
    --lam "$LAMBDA"
    --hash-config "$HASH_CFG"
    --batch-size "$STAGE1_BATCH"
    --max-new-tokens "$MAX_NEW_TOKENS"
    --temperature "$TEMPERATURE"
    --top-p "$TOP_P"
    --repetition-penalty "$REPETITION_PENALTY"
    --backend hf
    "${lora_ads_flags[@]}"
    "${vllm_flags[@]}"
)
if [[ "$DATASET" == "gsm8k" && -n "$GSM8K_PATH" ]]; then
    stage1_common+=(--dataset-path "$GSM8K_PATH")
fi

run_stage "Stage 1 (LoRA-ADS) – Train traces (${method_label})" \
    "$SENTINELS_DIR/stage1_train_${method_label}_seed${TRAIN_SEED}.done" \
    "${FORCE_STAGE1_TRAIN:-0}" \
    "${ACC_CMD[@]}" --num_processes "${ACC_NUM_PROCS}" stages/stage1_generate.py \
    "${stage1_common[@]}" \
    --output "$TRAIN_TRACES_JSONL" \
    --metadata "$TRAIN_TRACES_META" \
    --seed "$TRAIN_SEED"

run_stage "Stage 1 (LoRA-ADS) – Alt traces (${method_label})" \
    "$SENTINELS_DIR/stage1_alt_${method_label}_seed${ALT_SEED}.done" \
    "${FORCE_STAGE1_ALT:-0}" \
    "${ACC_CMD[@]}" --num_processes "${ACC_NUM_PROCS}" stages/stage1_generate.py \
    "${stage1_common[@]}" \
    --output "$ALT_TRACES_JSONL" \
    --metadata "$ALT_TRACES_META" \
    --seed "$ALT_SEED"

# ----------------------------------------------------------------------------
# Stage 2 – teacher eval (train + alt traces)
# ----------------------------------------------------------------------------
run_stage "Stage 2 (LoRA-ADS) – Teacher Eval (train ${method_label})" \
    "$SENTINELS_DIR/stage2_train_${method_label}_seed${TRAIN_SEED}.done" \
    "${FORCE_STAGE2_TRAIN:-0}" \
    "${ACC_CMD[@]}" --num_processes "${ACC_NUM_PROCS}" stages/stage2_teacher_eval.py \
    --traces "$TRAIN_TRACES_JSONL" \
    --teacher-model "$TEACHER_MODEL" \
    --teacher-dtype "$TEACHER_DTYPE" \
    --teacher-pad-token "$TEACHER_PAD" \
    --batch-size "$EVAL_BATCH" \
    --max-answer-tokens "$MAX_ANSWER_TOKENS" \
    --seed "$TRAIN_SEED" \
    --output "$TRAIN_TEACHER_EVAL" \
    --dataset "$DATASET" \
    "${vllm_flags[@]}"

run_stage "Stage 2 (LoRA-ADS) – Teacher Eval (alt ${method_label})" \
    "$SENTINELS_DIR/stage2_alt_${method_label}_seed${ALT_SEED}.done" \
    "${FORCE_STAGE2_ALT:-0}" \
    "${ACC_CMD[@]}" --num_processes "${ACC_NUM_PROCS}" stages/stage2_teacher_eval.py \
    --traces "$ALT_TRACES_JSONL" \
    --teacher-model "$TEACHER_MODEL" \
    --teacher-dtype "$TEACHER_DTYPE" \
    --teacher-pad-token "$TEACHER_PAD" \
    --batch-size "$EVAL_BATCH" \
    --max-answer-tokens "$MAX_ANSWER_TOKENS" \
    --seed "$ALT_SEED" \
    --output "$ALT_TEACHER_EVAL" \
    --dataset "$DATASET" \
    "${vllm_flags[@]}"

# ----------------------------------------------------------------------------
# Stage 3 – Student finetune
# ----------------------------------------------------------------------------
run_stage "Stage 3 (LoRA-ADS) – Student Finetune (${student_tag}, ${method_label})" \
    "$SENTINELS_DIR/stage3_${student_tag}_${method_label}_lr${LR_TAG}_e${EPOCHS}.done" \
    "${FORCE_STAGE3:-0}" \
    "${ACC_CMD[@]}" --num_processes "${ACC_NUM_PROCS}" stages/stage3_finetune.py \
    --traces "$TRAIN_TRACES_JSONL" \
    --student-model "$STUDENT_MODEL" \
    --student-dtype "$STUDENT_DTYPE" \
    --student-pad-token "$STUDENT_PAD" \
    --output-dir "$LORA_DIR" \
    --epochs "$EPOCHS" \
    --batch-size "$FT_BATCH" \
    --grad-accum "$GRAD_ACCUM" \
    --learning-rate "$LEARNING_RATE" \
    --rank "$LORA_RANK" \
    --alpha "$LORA_ALPHA" \
    --dropout "$LORA_DROPOUT" \
    --seed "$TRAIN_SEED" \
    --max-seq-length "$MAX_SEQ_LEN" \
    --dataset "$DATASET"

# ----------------------------------------------------------------------------
# Stage 4 – Watermark evals (unsupervised)
# ----------------------------------------------------------------------------
run_stage "Stage 4 (LoRA-ADS) – Watermark Eval (open, unsup)" \
    "$SENTINELS_DIR/stage4_open_unsup_${student_tag}_${method_label}_lr${LR_TAG}_e${EPOCHS}.done" \
    "${FORCE_STAGE4_OPEN_UNSUP:-0}" \
    "${ACC_CMD[@]}" --num_processes "${ACC_NUM_PROCS}" stages/stage4_watermark_eval.py \
    --traces "$ALT_TRACES_JSONL" \
    --hash-config "$HASH_CFG" \
    --teacher-model "$TEACHER_MODEL" \
    --teacher-dtype "$TEACHER_DTYPE" \
    --teacher-pad-token "$TEACHER_PAD" \
    --student-model "$STUDENT_MODEL" \
    --student-dtype "$STUDENT_DTYPE" \
    --student-pad-token "$STUDENT_PAD" \
    --lora-dir "$LORA_DIR" \
    --mode "open" \
    --supervision "unsupervised" \
    --output "$METRIC_OPEN_UNSUP" \
    --batch-size "$EVAL_BATCH" \
    --seed "$ALT_SEED" \
    --dataset "$DATASET"

run_stage "Stage 4 (LoRA-ADS) – Watermark Eval (closed, unsup)" \
    "$SENTINELS_DIR/stage4_closed_unsup_${student_tag}_${method_label}_lr${LR_TAG}_e${EPOCHS}.done" \
    "${FORCE_STAGE4_CLOSED_UNSUP:-0}" \
    "${ACC_CMD[@]}" --num_processes "${ACC_NUM_PROCS}" stages/stage4_watermark_eval.py \
    --traces "$ALT_TRACES_JSONL" \
    --hash-config "$HASH_CFG" \
    --teacher-model "$TEACHER_MODEL" \
    --teacher-dtype "$TEACHER_DTYPE" \
    --teacher-pad-token "$TEACHER_PAD" \
    --student-model "$STUDENT_MODEL" \
    --student-dtype "$STUDENT_DTYPE" \
    --student-pad-token "$STUDENT_PAD" \
    --lora-dir "$LORA_DIR" \
    --mode "closed" \
    --supervision "unsupervised" \
    --output "$METRIC_CLOSED_UNSUP" \
    --batch-size "$EVAL_BATCH" \
    --seed "$ALT_SEED" \
    --dataset "$DATASET"

# ----------------------------------------------------------------------------
# Stage 5 – plotting (optional; skip during parallel 4-GPU sweep)
# ----------------------------------------------------------------------------
if [[ "$SKIP_STAGE5" != "1" ]]; then
    run_stage "Stage 5 – Plotting (${student_tag})" \
        "$SENTINELS_DIR/stage5_${student_tag}_${method_label}_lr${LR_TAG}_e${EPOCHS}.done" \
        "${FORCE_STAGE5:-0}" \
        "${PY_CMD[@]}" stages/stage5_plotting.py \
        --exp-dir "$EXP_DIR" \
        --fig-dir "$FIG_DIR" \
        --student-tag "$student_tag" \
        --lr "$LR_TAG" \
        --epochs "$EPOCHS" \
        "${plot_label_flag[@]}" \
        --variants open_unsupervised closed_unsupervised
fi

echo -e "${GREEN}LoRA-ADFP pipeline complete for ${student_tag} (${method_label}). Results under ${EXP_DIR}.${RESET}"
