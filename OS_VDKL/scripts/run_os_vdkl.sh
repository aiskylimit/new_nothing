#!/usr/bin/env bash
# Unified Offline OS-VDKL v2 End-to-End Pipeline (GPT-2, Qwen2.5-Coder, and future LLM families).
#
# Usage:
#   bash scripts/run_os_vdkl.sh --preset gpt2_0.1b
#   bash scripts/run_os_vdkl.sh --preset qwen25_coder_1.5b
#
# Stages (all resumable, strictly offline, torchrun --standalone with zero fixed ports):
#   0. Verify offline assets (+ optional offline Teacher response generation for Qwen2.5-Coder)
#   1. Phase 1: Frozen-backbone multi-layer K LoRA experts (--os-freeze-base, LR_P1, warmup cosine)
#   2. Bridge: Fold expert0..K-1, merged_avg, merged_ties + bridge_diagnostics.json
#   3. Validate all candidates on dev split -> select RKL target & Phase-2 init (merged_ties)
#   4. Phase 2: Full-parameter refinement from merged_ties (LR_P2, warmup cosine) + export best ckpt
#   5. Fair high-batch evaluation of Base, Experts 0..K-1, Merged Avg, Merged TIES, and Phase-2 Final
#   6. Unified comparison report + analysis_metrics.json + sync lightweight logs/results
#
# Strictly offline: nothing is uploaded or pushed externally.

set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "${ROOT}"

PRESET="${PRESET:-}"
while [ $# -gt 0 ]; do
    case "$1" in
        --preset)
            PRESET="$2"
            shift 2
            ;;
        *)
            echo "Unknown argument: $1 (expected --preset <name>)" >&2
            exit 1
            ;;
    esac
done

if [ -z "${PRESET}" ]; then
    echo "ERROR: pass --preset <gpt2_0.1b|qwen25_coder_1.5b|/path/to/preset.env>" >&2
    exit 1
fi

PROJECT_NAME="${PROJECT_NAME:-aiskylimit_new_nothing}"
GPUS="${GPUS:-1}"
TOTAL_ITERS="${TOTAL_ITERS:-}"

if [ -f "${PRESET}" ]; then
    PRESET_FILE="${PRESET}"
elif [ -f "${ROOT}/configs/presets/${PRESET}.env" ]; then
    PRESET_FILE="${ROOT}/configs/presets/${PRESET}.env"
else
    echo "ERROR: preset not found: ${PRESET}" >&2
    exit 1
fi

# shellcheck disable=SC1090
source "${PRESET_FILE}"

# Backward-compatible override if caller passed legacy LR
LR_P1="${LR_P1:-${LR:-1e-4}}"
LR_P2="${LR_P2:-${LR:-5e-5}}"

compute_grad_acc() {
    local target_batch=$1 gpus=$2 micro_hint=$3 explicit_acc=$4
    if [ -n "${explicit_acc}" ]; then
        if [ $((target_batch % (gpus * explicit_acc))) -ne 0 ]; then
            echo "ERROR: BATCH=${target_batch} not divisible by GPUS*GRAD_ACC=$((gpus * explicit_acc))" >&2
            exit 1
        fi
        echo "${explicit_acc} $((target_batch / gpus / explicit_acc))"
        return
    fi
    local m="${micro_hint}"
    while [ "${m}" -ge 1 ]; do
        if [ $((target_batch % (gpus * m))) -eq 0 ]; then
            echo "$((target_batch / (gpus * m))) ${m}"
            return
        fi
        m=$((m / 2))
    done
    echo "ERROR: BATCH=${target_batch} not divisible by GPUS=${gpus}" >&2
    exit 1
}

read -r GRAD_ACC_P1 MICRO_BS_P1 <<< "$(compute_grad_acc "${BATCH}" "${GPUS}" "${MICRO_BS_P1}" "${GRAD_ACC_P1:-${GRAD_ACC:-}}")"
read -r GRAD_ACC_P2 MICRO_BS_P2 <<< "$(compute_grad_acc "${BATCH}" "${GPUS}" "${MICRO_BS_P2}" "${GRAD_ACC_P2:-${GRAD_ACC:-}}")"

# ---- Strict offline enforcement: nothing leaves this machine
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
export DO_NOT_TRACK=1
export OS_VDKL_NO_PUSH=1
export WANDB_DISABLED=True
export WANDB_MODE=disabled
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export TF_CPP_MIN_LOG_LEVEL=3
export PYTHONPATH="${ROOT}"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
export CODE_BASE=HF
export HF_HOME="${HF_HOME:-${BASE_DIR}/.cache/huggingface}"
export TMPDIR="${TMPDIR:-${BASE_DIR}/tmp}"

MODELS_DIR="${BASE_DIR}/models"
DATA_ROOT="${BASE_DIR}/data"
DS_CONFIG="${ROOT}/configs/deepspeed/ds_config_zero1_bf16.json"
PROTOCOL_OPTS=()

if [ "${FAMILY}" = "gpt2" ]; then
    PROCESSED_DATA_ROOT="${BASE_DIR}/processed_data"
    TRAIN_ROOT="${BASE_DIR}/results/gpt2/train"
    EVAL_SAVE_ROOT="${RESULTS_ROOT}/gpt2/eval_main"
    export DATA_ROOT TRAIN_ROOT EVAL_SAVE_ROOT

    TEACHER="${TEACHER_PATH:-${MODELS_DIR}/teacher-gpt2-1.5B}"
    DATA_DIR="${PROCESSED_DATA_ROOT}/dolly/full/gpt2"
    LM_DATA_DIR="${LM_DATA_DIR:-${PROCESSED_DATA_ROOT}/openwebtext/gpt2/512/10M}"
    REL="0.1B_1.5B#os_block/${PROTOCOL}_${RUN_NAME}"
    RUN_TAG="${PROTOCOL}_${RUN_NAME}"

    if [ "${PROTOCOL}" = "B" ]; then
        STUDENT_INIT="${STUDENT_INIT_PATH:-${MODELS_DIR}/init-gpt2-120M}"
        P1_TYPE="adaptive-os-block"
        P2_TYPE="adaptive-os-p2"
        PROTOCOL_OPTS=(--lm-data-dir "${LM_DATA_DIR}" --student-gen --gen-num-beams 1 --gen-top-p 1.0
                       --init-threshold 0.0 --loss-eps 0.1 --capacity 1000)
    elif [ "${PROTOCOL}" = "A" ]; then
        STUDENT_INIT="${STUDENT_INIT_PATH:-${MODELS_DIR}/gpt2-base}"
        P1_TYPE="os-block"
        P2_TYPE="os-p2"
    else
        echo "ERROR: GPT-2 PROTOCOL must be A or B (got: ${PROTOCOL})" >&2
        exit 1
    fi
elif [ "${FAMILY}" = "qwen_coder" ]; then
    TRAIN_ROOT="${BASE_DIR}/results/qwen_coder/train"
    TEACHER="${TEACHER_PATH:-${MODELS_DIR}/Qwen2.5-Coder-7B-Instruct}"
    STUDENT_INIT="${STUDENT_INIT_PATH:-${MODELS_DIR}/Qwen2.5-Coder-1.5B-Instruct}"
    RAW_SPLIT_DIR="${BASE_DIR}/processed_data/wizardcoder"
    TEACHER_DATA_DIR="${BASE_DIR}/processed_data/wizardcoder_teacher7b"
    if [ "${USE_TEACHER_GEN}" = "1" ]; then
        DATA_DIR="${TEACHER_DATA_DIR}"
    else
        DATA_DIR="${RAW_SPLIT_DIR}"
    fi
    P1_TYPE="os-block"
    P2_TYPE="os-p2"
    REL="1.5B_7B#os_block/${RUN_NAME}"
    RUN_TAG="${RUN_NAME}"
else
    echo "ERROR: unsupported FAMILY=${FAMILY}" >&2
    exit 1
fi

RUN_DIR="${TRAIN_ROOT}/${REL}"
P1_DIR="${RUN_DIR}/phase1"
CACHE="${RUN_DIR}/cache"
P2_DIR="${RUN_DIR}/phase2"
SAVED_MODEL_DIR="${BASE_DIR}/saved_models/${RUN_TAG}"
RUN_RESULTS_DIR="${RESULTS_ROOT}/${RUN_TAG}"
LOG_DIR="${RUN_RESULTS_DIR}/logs"
mkdir -p "${P1_DIR}" "${CACHE}" "${P2_DIR}" "${SAVED_MODEL_DIR}" "${LOG_DIR}" "${TMPDIR}"

T0=$(date +%s)
stage() { echo; echo "==================== [$(date '+%F %T') | +$(( $(date +%s) - T0 ))s] $* ===================="; }

sync_small_results() {
    mkdir -p "${RUN_RESULTS_DIR}/phase1" "${RUN_RESULTS_DIR}/cache" "${RUN_RESULTS_DIR}/phase2"
    for f in log.txt train_metrics.jsonl val_metrics.jsonl val_scores.json time_estimate.json args.json; do
        [ -f "${P1_DIR}/${f}" ] && cp -f "${P1_DIR}/${f}" "${RUN_RESULTS_DIR}/phase1/${f}" || true
        [ -f "${P2_DIR}/${f}" ] && cp -f "${P2_DIR}/${f}" "${RUN_RESULTS_DIR}/phase2/${f}" || true
    done
    for f in manifest.json bridge_diagnostics.json selection.json phase1_step.txt; do
        [ -f "${CACHE}/${f}" ] && cp -f "${CACHE}/${f}" "${RUN_RESULTS_DIR}/cache/${f}" || true
    done
    if [ "${FAMILY}" = "qwen_coder" ] && [ -f "${TEACHER_DATA_DIR}/teacher_gen_meta.json" ]; then
        cp -f "${TEACHER_DATA_DIR}/teacher_gen_meta.json" "${RUN_RESULTS_DIR}/teacher_gen_meta.json" || true
    fi
    if [ -d "${CACHE}/val" ]; then
        for d in "${CACHE}"/val/*; do
            [ -d "${d}" ] || continue
            local cname
            cname=$(basename "${d}")
            mkdir -p "${RUN_RESULTS_DIR}/cache/val/${cname}"
            for vf in log.txt val_metrics.jsonl; do
                [ -f "${d}/${vf}" ] && cp -f "${d}/${vf}" "${RUN_RESULTS_DIR}/cache/val/${cname}/${vf}" || true
            done
        done
    fi
}

on_exit() {
    local code=$?
    sync_small_results || true
    echo
    if [ "${code}" != "0" ]; then
        echo "=== FAILED/STOPPED (exit ${code}) after $(( $(date +%s) - T0 ))s ==="
        echo "Logs & partial results: ${RUN_RESULTS_DIR}"
        echo "Checkpoints (resumable): ${RUN_DIR}"
    fi
}
trap on_exit EXIT
trap 'exit 143' TERM INT

launch_finetune() {  # launch_finetune <log> finetune_args...
    local log=$1
    shift 1
    torchrun --standalone --nproc_per_node "${GPUS}" \
        "${ROOT}/finetune.py" "$@" 2>&1 | tee -a "${log}"
}

build_common_args() {
    local lr=$1 micro_bs=$2 grad_acc=$3 warmup_ratio=$4
    COMMON_ARGS=(
        --base-path "${ROOT}"
        --teacher-model-path "${TEACHER}"
        --ckpt-name "${CKPT_NAME}"
        --teacher-ckpt-name "${TEACHER_CKPT_NAME}"
        --n-gpu "${GPUS}"
        --model-type "${MODEL_TYPE}"
        --data-dir "${DATA_DIR}"
        --num-workers 4
        --dev-num "${DEV_NUM}"
        --train-num "${TRAIN_NUM}"
        --lr "${lr}"
        --batch-size "${micro_bs}"
        --gradient-accumulation-steps "${grad_acc}"
        --warmup-iters 0
        --warmup-ratio "${warmup_ratio}"
        --lr-decay-style cosine
        --weight-decay 1e-2
        --clip-grad 1.0
        --kd-ratio 1.0
        --max-length "${MAX_LENGTH}"
        --max-prompt-length "${MAX_PROMPT_LENGTH}"
        --do-train
        --do-valid
        --save-interval -1
        --eval-interval -1
        --log-interval "${LOG_INTERVAL}"
        --mid-log-num -1
        --seed "${SEED}"
        --deepspeed
        --deepspeed_config "${DS_CONFIG}"
        --student-temp "${STUDENT_TEMP}"
        --resume
        --tqdm
    )
    if [ "${TEACHER_FP16}" = "1" ]; then
        COMMON_ARGS+=(--teacher-model-fp16)
    fi
    if [ "${USE_CHAT_JSONL}" = "1" ]; then
        COMMON_ARGS+=(--json-data)
    fi
    if [ "${USE_GRAD_CKPT}" = "1" ]; then
        COMMON_ARGS+=(--gradient-checkpointing)
    fi
    if [ "${EVAL_GEN_DURING_TRAIN}" = "1" ]; then
        COMMON_ARGS+=(--eval-gen --do-sample --top-k 0 --top-p 1.0 --temperature 1.0)
    fi
    if [ -n "${TOTAL_ITERS}" ]; then
        COMMON_ARGS+=(--total-iters "${TOTAL_ITERS}")
    fi
    if [ ${#PROTOCOL_OPTS[@]} -gt 0 ]; then
        COMMON_ARGS+=("${PROTOCOL_OPTS[@]}")
    fi
}

echo "OS-VDKL v2 Unified Pipeline | preset=${PRESET_FILE##*/} | family=${FAMILY} | run=${REL}"
echo "BASE_DIR=${BASE_DIR} | RESULTS_ROOT=${RESULTS_ROOT}"
echo "P1: freeze_base=${P1_FREEZE_BASE} | K=${K} r=${RANK} alpha=${ALPHA} layers=${LAYERS} targets=${TARGETS}"
echo "    batch=${BATCH} (${GPUS}x${MICRO_BS_P1}x${GRAD_ACC_P1}) | lr=${LR_P1} | warmup=${WARMUP_RATIO_P1} | epochs=${P1_EPOCHS}"
echo "Bridge: TIES density=${TIES_DENSITY} lambda=${TIES_LAMBDA} | save_dtype=${SAVE_DTYPE} | init=${P2_INIT} | pool=${RKL_POOL}"
echo "P2: full-param | batch=${BATCH} (${GPUS}x${MICRO_BS_P2}x${GRAD_ACC_P2}) | lr=${LR_P2} | warmup=${WARMUP_RATIO_P2} | epochs=${P2_EPOCHS} | beta=${RKL_BETA} (${RKL_SCHEDULE}) | temp=${STUDENT_TEMP}"
echo "Eval: suite=${EVAL_SUITE} | val_bs=${EVAL_BS} (p1=${P1_EVAL_BS}) | final_eval_bs=${FINAL_EVAL_BS} | all_candidates=${EVAL_ALL_CANDIDATES}"

# ------------------------------------------------------------------ 0. verify & prepare data
stage "0/6 verify offline assets & prepare data (${FAMILY})"
if [ "${FAMILY}" = "gpt2" ]; then
    python tools/os_block_prepare.py --protocol "${PROTOCOL}" --base-dir "${BASE_DIR}" \
        2>&1 | tee -a "${LOG_DIR}/0_prepare.log"
elif [ "${FAMILY}" = "qwen_coder" ]; then
    python tools/prepare_wizardcoder.py --base-dir "${BASE_DIR}" --dev-num "${DEV_NUM}" --seed "${SEED}" \
        2>&1 | tee -a "${LOG_DIR}/0_prepare.log"
    if [ "${USE_TEACHER_GEN}" = "1" ]; then
        stage "0b/6 offline Teacher-7B response generation (DistiLLM-2 / WASD Table 8 data protocol, resumable)"
        torchrun --standalone --nproc_per_node "${GPUS}" "${ROOT}/tools/generate_teacher_data.py" \
            --teacher-model "${TEACHER}" \
            --in-dir "${RAW_SPLIT_DIR}" \
            --out-dir "${TEACHER_DATA_DIR}" \
            --batch-size "${TEACHER_GEN_BS}" \
            --max-prompt-length "${MAX_PROMPT_LENGTH}" \
            --max-new-tokens "${TEACHER_GEN_MAX_NEW}" \
            --temperature "${TEACHER_GEN_TEMP}" \
            --top-p "${TEACHER_GEN_TOP_P}" \
            --seed "${SEED}" \
            --max-samples "${TEACHER_GEN_MAX_SAMPLES}" \
            2>&1 | tee -a "${LOG_DIR}/0b_teacher_gen.log"
    fi
fi

# ------------------------------------------------------------------ 1. phase 1 (LoRA-only when P1_FREEZE_BASE=1)
if [ ! -f "${P1_DIR}/.done" ]; then
    stage "1/6 phase 1: K=${K} LoRA experts (freeze_base=${P1_FREEZE_BASE}, ${P1_EPOCHS} ep, lr=${LR_P1})"
    build_common_args "${LR_P1}" "${MICRO_BS_P1}" "${GRAD_ACC_P1}" "${WARMUP_RATIO_P1}"
    P1_EXTRA=()
    if [ "${P1_FREEZE_BASE}" = "1" ]; then
        P1_EXTRA+=(--os-freeze-base)
    fi
    launch_finetune "${LOG_DIR}/1_phase1.log" "${COMMON_ARGS[@]}" \
        --model-path "${STUDENT_INIT}" --save "${P1_DIR}" --epochs "${P1_EPOCHS}" \
        --eval-batch-size "${P1_EVAL_BS}" --type "${P1_TYPE}" \
        --os-block "${P1_EXTRA[@]}" \
        --os-num-branches "${K}" --os-lora-rank "${RANK}" --os-lora-alpha "${ALPHA}" \
        --os-lora-dropout "${LORA_DROPOUT}" --os-init-scale "${INIT_SCALE}" \
        --os-block-layers "${LAYERS}" --os-block-targets "${TARGETS}" \
        --os-top-m "${TOP_M}" --os-sinkhorn-eps "${SINK_EPS}" --os-sinkhorn-iters "${SINK_ITERS}" \
        --os-lambda-local "${LAMBDA_LOCAL}" --os-mu-ortho "${MU_ORTHO}" --os-eta-sem "${ETA_SEM}" \
        --os-chunk-tokens "${CHUNK_TOKENS}" --os-teacher-temp 1.0
    test -f "${P1_DIR}/final/os_block_lora.pt"
    touch "${P1_DIR}/.done"
else
    stage "1/6 phase 1 already finished"
fi
sync_small_results

# ------------------------------------------------------------------ 2. bridge fold + merge + diagnostics
if [ ! -f "${CACHE}/.merged" ]; then
    stage "2/6 bridge: fold expert0..$((K - 1)), merged_avg, merged_ties + diagnostics"
    P1_BEST=$(python tools/find_best_ckpt.py "${P1_DIR}" --metric "${VAL_METRIC}")
    echo "phase-1 best checkpoint (${VAL_METRIC}): step ${P1_BEST}"
    python tools/os_block_merge.py \
        --phase1-ckpt "${P1_DIR}/${P1_BEST}" \
        --out "${CACHE}" \
        --ties-density "${TIES_DENSITY}" \
        --ties-lambda "${TIES_LAMBDA}" \
        --save-dtype "${SAVE_DTYPE}" \
        2>&1 | tee -a "${LOG_DIR}/2_merge.log"
    echo "${P1_BEST}" > "${CACHE}/phase1_step.txt"
    touch "${CACHE}/.merged"
else
    stage "2/6 merged checkpoints already cached"
fi
sync_small_results

# ------------------------------------------------------------------ 3. candidate validation & selection
stage "3/6 validate all Phase-1 candidates (${VAL_METRIC}, ${DEV_NUM} examples, bs=${EVAL_BS})"
CANDIDATES=$(python -c "import json;m=json.load(open('${CACHE}/manifest.json'));cs=list(m['experts']);cs+=['merged_avg'] if 'merged_avg' in m else [];cs+=['merged_ties'];print(' '.join(cs))")
for name in ${CANDIDATES}; do
    out="${CACHE}/val/${name}"
    if [ -f "${out}/log.txt" ] && grep -q "test |" "${out}/log.txt"; then
        echo "${name}: cached"
        continue
    fi
    mkdir -p "${out}"
    VAL_OPTS=(
        --base-path "${ROOT}" --model-path "${CACHE}/${name}" --ckpt-name "${CKPT_NAME}"
        --n-gpu "${GPUS}" --model-type "${MODEL_TYPE}" --data-dir "${DATA_DIR}"
        --num-workers 2 --dev-num "${DEV_NUM}" --eval-batch-size "${EVAL_BS}"
        --max-length "${MAX_LENGTH}" --max-prompt-length "${MAX_PROMPT_LENGTH}"
        --do-eval --save "${out}" --seed "${SEED}" --type os-val
        --deepspeed --deepspeed_config "${DS_CONFIG}"
    )
    if [ "${USE_CHAT_JSONL}" = "1" ]; then
        VAL_OPTS+=(--json-data)
    fi
    if [ "${EVAL_GEN_DURING_TRAIN}" = "1" ]; then
        VAL_OPTS+=(--eval-gen --do-sample --top-k 0 --top-p 1.0 --temperature 1.0)
    fi
    launch_finetune "${LOG_DIR}/3_val_${name}.log" "${VAL_OPTS[@]}"
done

python tools/os_block_select.py \
    --cache "${CACHE}" --pool "${RKL_POOL}" --student-init "${P2_INIT}" \
    --sft-init "${STUDENT_INIT}" --metric "${VAL_METRIC}" \
    2>&1 | tee -a "${LOG_DIR}/3_select.log"
RKL_TARGET=$(python -c "import json;print(json.load(open('${CACHE}/selection.json'))['rkl_target_path'])")
P2_MODEL=$(python -c "import json;print(json.load(open('${CACHE}/selection.json'))['student_init_path'])")
sync_small_results

# ------------------------------------------------------------------ 4. phase 2 (full-param refinement)
if [ ! -f "${P2_DIR}/.done" ]; then
    stage "4/6 phase 2: full-param refinement from ${P2_MODEL##*/} (${P2_EPOCHS} ep, lr=${LR_P2}, beta=${RKL_BETA})"
    build_common_args "${LR_P2}" "${MICRO_BS_P2}" "${GRAD_ACC_P2}" "${WARMUP_RATIO_P2}"
    launch_finetune "${LOG_DIR}/4_phase2.log" "${COMMON_ARGS[@]}" \
        --model-path "${P2_MODEL}" --save "${P2_DIR}" --epochs "${P2_EPOCHS}" \
        --eval-batch-size "${EVAL_BS}" --type "${P2_TYPE}" \
        --expert-model-path "${RKL_TARGET}" --expert-rkl-coef "${RKL_BETA}" \
        --expert-rkl-schedule "${RKL_SCHEDULE}" --expert-temp "${EXPERT_TEMP}"
    test -f "${P2_DIR}/final/config.json"
    touch "${P2_DIR}/.done"
else
    stage "4/6 phase 2 already finished"
fi
sync_small_results

P2_BEST=$(python tools/find_best_ckpt.py "${P2_DIR}" --metric "${VAL_METRIC}")
BEST_MODEL_EXPORT="${SAVED_MODEL_DIR}/best"
if [ ! -f "${BEST_MODEL_EXPORT}/.saved_step_${P2_BEST}" ]; then
    stage "export best phase-2 model (step ${P2_BEST}) -> ${BEST_MODEL_EXPORT}"
    rm -rf "${BEST_MODEL_EXPORT}"
    mkdir -p "${BEST_MODEL_EXPORT}"
    cp -a "${P2_DIR}/${P2_BEST}/." "${BEST_MODEL_EXPORT}/"
    echo "${P2_BEST}" > "${BEST_MODEL_EXPORT}/best_step.txt"
    touch "${BEST_MODEL_EXPORT}/.saved_step_${P2_BEST}"
fi

# ------------------------------------------------------------------ 5 & 6. Fair multi-candidate evaluation + report
EXPERT_NAMES=$(python -c "import json;m=json.load(open('${CACHE}/manifest.json'));print(' '.join(sorted(m['experts'].keys())))")

if [ "${EVAL_SUITE}" = "gpt2_5bench" ]; then
    stage "5/6 fair GPT-2 evaluation (5 benchmarks x 5 seeds, bs=${FINAL_EVAL_BS}, all_candidates=${EVAL_ALL_CANDIDATES})"
    mkdir -p "${EVAL_SAVE_ROOT}"
    REPORT_RUN_ARGS=()

    eval_gpt2_candidate() {
        local label=$1 model_dir=$2 tag=$3
        local summary_name
        summary_name=$(python -c '
import sys
parts = sys.argv[1].strip("/").split("/")
if parts[-1].isdigit():
    print(("_".join(parts[:-1]) + "#" + parts[-1]) if len(parts) > 1 else parts[-1])
else:
    print("_".join(parts))
' "${tag}")
        local summary="${EVAL_SAVE_ROOT}/_summary/${summary_name}.txt"
        if [ ! -f "${summary}" ]; then
            echo "--- evaluating [${label}] (${model_dir}) ---"
            MODEL_PATH_OVERRIDE="${model_dir}" EVAL_GPUS=1 EVAL_BATCH_SIZE="${FINAL_EVAL_BS}" \
                bash "${ROOT}/scripts/gpt2/eval/run_eval.sh" "${tag}" \
                2>&1 | tee -a "${LOG_DIR}/5_eval_${tag//\//_}.log"
        else
            echo "--- cached [${label}]: ${summary} ---"
        fi
        test -f "${summary}"
        REPORT_RUN_ARGS+=(--run "${label}=${summary}")
    }

    if [ "${EVAL_ALL_CANDIDATES}" = "1" ]; then
        eval_gpt2_candidate "Base Student (${CKPT_NAME})" "${STUDENT_INIT}" "${REL}/base_student"
        for exp in ${EXPERT_NAMES}; do
            eval_gpt2_candidate "Phase-1 Expert ${exp#expert}" "${CACHE}/${exp}" "${REL}/cache/${exp}"
        done
        if [ -d "${CACHE}/merged_avg" ]; then
            eval_gpt2_candidate "Phase-1 Merged (Avg)" "${CACHE}/merged_avg" "${REL}/cache/merged_avg"
        fi
        eval_gpt2_candidate "Phase-1 Merged (TIES)" "${CACHE}/merged_ties" "${REL}/cache/merged_ties"
    fi
    eval_gpt2_candidate "Phase-2 Final (${RUN_TAG})" "${P2_DIR}/${P2_BEST}" "${REL}/phase2/${P2_BEST}"

    stage "6/6 unified comparison report & analysis logs (GPT-2 vs WASD)"
    python tools/os_block_report.py \
        --protocol "${PROTOCOL}" \
        --out "${RUN_RESULTS_DIR}/report" \
        --bridge-diagnostics "${CACHE}/bridge_diagnostics.json" \
        --analysis-out "${RUN_RESULTS_DIR}/analysis_metrics.json" \
        "${REPORT_RUN_ARGS[@]}" \
        2>&1 | tee -a "${LOG_DIR}/6_report.log"
    cp -f "${RUN_RESULTS_DIR}/report.md" "${RUN_DIR}/report.md"
    cp -f "${RUN_RESULTS_DIR}/report.json" "${RUN_DIR}/report.json"
    cp -f "${RUN_RESULTS_DIR}/analysis_metrics.json" "${RUN_DIR}/analysis_metrics.json"

elif [ "${EVAL_SUITE}" = "code_pass1" ]; then
    stage "5/6 fair Code Generation pass@1 evaluation (HumanEval + MBPP, bs=${FINAL_EVAL_BS}, all_candidates=${EVAL_ALL_CANDIDATES})"
    CODE_EVAL_DIR="${RUN_RESULTS_DIR}/eval_code"
    mkdir -p "${CODE_EVAL_DIR}"

    CODE_RUN_ARGS=(--run "Base Student (Qwen2.5-Coder-1.5B)=${STUDENT_INIT}")
    if [ "${EVAL_ALL_CANDIDATES}" = "1" ]; then
        for exp in ${EXPERT_NAMES}; do
            CODE_RUN_ARGS+=(--run "Phase-1 Expert ${exp#expert}=${CACHE}/${exp}")
        done
        if [ -d "${CACHE}/merged_avg" ]; then
            CODE_RUN_ARGS+=(--run "Phase-1 Merged (Avg)=${CACHE}/merged_avg")
        fi
        CODE_RUN_ARGS+=(--run "Phase-1 Merged (TIES)=${CACHE}/merged_ties")
    fi
    CODE_RUN_ARGS+=(--run "Phase-2 Final (${RUN_TAG})=${BEST_MODEL_EXPORT}")

    FIRST_GPU="${CUDA_VISIBLE_DEVICES%%,*}"
    CUDA_VISIBLE_DEVICES="${FIRST_GPU}" python tools/eval_code_pass1.py \
        "${CODE_RUN_ARGS[@]}" \
        --data-root "${DATA_ROOT}" \
        --out-dir "${CODE_EVAL_DIR}" \
        --report-out "${RUN_RESULTS_DIR}/report" \
        --bridge-diagnostics "${CACHE}/bridge_diagnostics.json" \
        --analysis-out "${RUN_RESULTS_DIR}/analysis_metrics.json" \
        --batch-size "${FINAL_EVAL_BS}" \
        --max-new-tokens "${CODE_MAX_NEW_TOKENS}" \
        --timeout "${CODE_TIMEOUT}" \
        --workers "${CODE_WORKERS}" \
        --max-samples "${CODE_EVAL_MAX_SAMPLES}" \
        2>&1 | tee -a "${LOG_DIR}/5_eval_code.log"

    cp -f "${RUN_RESULTS_DIR}/report.md" "${RUN_DIR}/report.md"
    cp -f "${RUN_RESULTS_DIR}/report.json" "${RUN_DIR}/report.json"
    cp -f "${RUN_RESULTS_DIR}/analysis_metrics.json" "${RUN_DIR}/analysis_metrics.json"
else
    echo "ERROR: unsupported EVAL_SUITE=${EVAL_SUITE}" >&2
    exit 1
fi

python - "${RUN_RESULTS_DIR}/model_info.json" "${FAMILY}" "${PROTOCOL}" "${RUN_TAG}" "${P1_DIR}" "${CACHE}" "${P2_DIR}" "${P2_BEST}" "${BEST_MODEL_EXPORT}" "${PRESET_FILE}" <<'PY'
import json
import os
import sys

out_path, family, protocol, run_tag, p1_dir, cache_dir, p2_dir, p2_best, best_export, preset = sys.argv[1:11]
info = {
    "family": family,
    "protocol": protocol,
    "run_tag": run_tag,
    "preset": os.path.basename(preset),
    "phase1_dir": os.path.abspath(p1_dir),
    "phase1_final": os.path.abspath(os.path.join(p1_dir, "final")),
    "cache_dir": os.path.abspath(cache_dir),
    "merged_avg": os.path.abspath(os.path.join(cache_dir, "merged_avg")),
    "merged_ties": os.path.abspath(os.path.join(cache_dir, "merged_ties")),
    "bridge_diagnostics": os.path.abspath(os.path.join(cache_dir, "bridge_diagnostics.json")),
    "phase2_dir": os.path.abspath(p2_dir),
    "phase2_best_step": int(p2_best),
    "phase2_best_ckpt": os.path.abspath(os.path.join(p2_dir, str(p2_best))),
    "phase2_final_ckpt": os.path.abspath(os.path.join(p2_dir, "final")),
    "saved_best_model": os.path.abspath(best_export),
}
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(info, f, indent=2)
    f.write("\n")
PY

sync_small_results
echo
echo "ALL DONE - $(( $(date +%s) - T0 ))s"
echo "report:           ${RUN_RESULTS_DIR}/report.md"
echo "analysis metrics: ${RUN_RESULTS_DIR}/analysis_metrics.json"
echo "logs & results:   ${RUN_RESULTS_DIR}"
echo "saved best model: ${BEST_MODEL_EXPORT}"
