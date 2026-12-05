#!/usr/bin/env bash
# Offline end-to-end OS-VDKL two-phase block pipeline for Qwen2.5-Coder (WASD Table 8):
#   Qwen2.5-Coder-7B-Instruct (teacher) -> Qwen2.5-Coder-1.5B-Instruct (student)
#
#   0. Verify pre-downloaded offline models & datasets + split WizardCoder train/valid JSONL
#   1. Phase 1: train K=3 block LoRA experts on last4 MLP (gate_proj, up_proj, down_proj)
#   2. Fold experts + TIES merge into plain Qwen2ForCausalLM checkpoints (bf16)
#   3. Validate candidates on held-out WizardCoder valid split (NLL loss) -> select RKL expert
#   4. Phase 2: distill plain Qwen2.5-Coder-1.5B student with FKL(teacher) + beta RKL(expert)
#      + export best phase-2 checkpoint under ${BASE_DIR}/saved_models/
#   5. Evaluate base student + distilled OS-VDKL student on HumanEval (164) & MBPP (500 & 257)
#      using isolated local Python subprocesses (pass@1, zero API cost)
#   6. Write comparison report vs WASD Table 8 + sync all logs & results into RESULTS_ROOT
#
# Strictly offline: nothing is uploaded or pushed anywhere.

set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "${ROOT}"

PROJECT_NAME=${PROJECT_NAME:-aiskylimit_new_nothing}
BASE_DIR=${BASE_DIR:-"/mnt/local/${PROJECT_NAME}/os_vdkl_qwen_coder"}
RESULTS_ROOT=${RESULTS_ROOT:-"${ROOT}/results_qwen_coder"}

RUN_NAME=${RUN_NAME:-qwen25_coder_k3_r16_last4}
GPUS=${GPUS:-2}
PORT=${PORT:-2140}
BATCH=${BATCH:-32}
MICRO_BS_TARGET=${MICRO_BS_TARGET:-2}
if [ -z "${GRAD_ACC:-}" ]; then
    if [ $((BATCH % (GPUS * MICRO_BS_TARGET))) -eq 0 ]; then
        GRAD_ACC=$((BATCH / (GPUS * MICRO_BS_TARGET)))
    elif [ $((BATCH % GPUS)) -eq 0 ]; then
        GRAD_ACC=1
    else
        echo "ERROR: BATCH=${BATCH} is not divisible by GPUS=${GPUS}" >&2
        exit 1
    fi
fi
if [ $((BATCH % (GPUS * GRAD_ACC))) -ne 0 ]; then
    echo "ERROR: BATCH=${BATCH} is not divisible by GPUS*GRAD_ACC=$((GPUS * GRAD_ACC))" >&2
    exit 1
fi
MICRO_BS=$((BATCH / GPUS / GRAD_ACC))

LR=${LR:-5e-5}
SEED=${SEED:-42}
P1_EPOCHS=${P1_EPOCHS:-1}
P2_EPOCHS=${P2_EPOCHS:-1}
MAX_LENGTH=${MAX_LENGTH:-1024}
MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-512}
EVAL_BS=${EVAL_BS:-8}
P1_EVAL_BS=${P1_EVAL_BS:-4}
CODE_EVAL_BS=${CODE_EVAL_BS:-16}
CODE_MAX_NEW_TOKENS=${CODE_MAX_NEW_TOKENS:-512}
CODE_TIMEOUT=${CODE_TIMEOUT:-5.0}
CODE_WORKERS=${CODE_WORKERS:-8}
CODE_EVAL_MAX_SAMPLES=${CODE_EVAL_MAX_SAMPLES:-0}

K=${K:-3}
RANK=${RANK:-16}
ALPHA=${ALPHA:-16}
LORA_DROPOUT=${LORA_DROPOUT:-0.05}
LAYERS=${LAYERS:-last4}
TARGETS=${TARGETS:-mlp.gate_proj,mlp.up_proj,mlp.down_proj}
LAMBDA_LOCAL=${LAMBDA_LOCAL:-0.5}
MU_ORTHO=${MU_ORTHO:-0.1}
TOP_M=${TOP_M:-64}
SINK_EPS=${SINK_EPS:-0.05}
SINK_ITERS=${SINK_ITERS:-5}
ETA_SEM=${ETA_SEM:-0.05}
CHUNK_TOKENS=${CHUNK_TOKENS:-32}
TIES_DENSITY=${TIES_DENSITY:-0.2}
TIES_LAMBDA=${TIES_LAMBDA:-1.0}
RKL_POOL=${RKL_POOL:-experts}
P2_INIT=${P2_INIT:-merged}
RKL_BETA=${RKL_BETA:-0.5}
RKL_SCHEDULE=${RKL_SCHEDULE:-linear}
EXPERT_TEMP=${EXPERT_TEMP:-1.0}
STUDENT_TEMP=${STUDENT_TEMP:-2}
TRAIN_NUM=${TRAIN_NUM:--1}
DEV_NUM=${DEV_NUM:-1000}
TOTAL_ITERS=${TOTAL_ITERS:-}

# ---- Strict offline enforcement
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
export PYTORCH_ALLOC_CONF=${PYTORCH_ALLOC_CONF:-expandable_segments:True}
export CODE_BASE=HF
export HF_HOME="${HF_HOME:-${BASE_DIR}/.cache/huggingface}"
export TMPDIR="${TMPDIR:-${BASE_DIR}/tmp}"

MODELS_DIR="${BASE_DIR}/models"
DATA_ROOT="${BASE_DIR}/data"
DATA_DIR="${BASE_DIR}/processed_data/wizardcoder"
TRAIN_ROOT="${BASE_DIR}/results/qwen_coder/train"

TEACHER="${TEACHER_PATH:-${MODELS_DIR}/Qwen2.5-Coder-7B-Instruct}"
STUDENT_INIT="${STUDENT_INIT_PATH:-${MODELS_DIR}/Qwen2.5-Coder-1.5B-Instruct}"
DS_CONFIG="${ROOT}/configs/deepspeed/ds_config_zero1_bf16.json"

REL="1.5B_7B#os_block/${RUN_NAME}"
RUN_DIR="${TRAIN_ROOT}/${REL}"
P1_DIR="${RUN_DIR}/phase1"
CACHE="${RUN_DIR}/cache"
P2_DIR="${RUN_DIR}/phase2"
SAVED_MODEL_DIR="${BASE_DIR}/saved_models/${RUN_NAME}"

RUN_RESULTS_DIR="${RESULTS_ROOT}/${RUN_NAME}"
LOG_DIR="${RUN_RESULTS_DIR}/logs"
CODE_EVAL_DIR="${RUN_RESULTS_DIR}/eval_code"
mkdir -p "${P1_DIR}" "${CACHE}" "${P2_DIR}" "${SAVED_MODEL_DIR}" "${LOG_DIR}" "${CODE_EVAL_DIR}" "${TMPDIR}"

T0=$(date +%s)
stage() { echo; echo "==================== [$(date '+%F %T') | +$(( $(date +%s) - T0 ))s] $* ===================="; }

sync_small_results() {
    mkdir -p "${RUN_RESULTS_DIR}/phase1" "${RUN_RESULTS_DIR}/cache" "${RUN_RESULTS_DIR}/phase2"
    for f in log.txt val_scores.json time_estimate.json args.json; do
        [ -f "${P1_DIR}/${f}" ] && cp -f "${P1_DIR}/${f}" "${RUN_RESULTS_DIR}/phase1/${f}" || true
        [ -f "${P2_DIR}/${f}" ] && cp -f "${P2_DIR}/${f}" "${RUN_RESULTS_DIR}/phase2/${f}" || true
    done
    for f in manifest.json selection.json phase1_step.txt; do
        [ -f "${CACHE}/${f}" ] && cp -f "${CACHE}/${f}" "${RUN_RESULTS_DIR}/cache/${f}" || true
    done
    if [ -d "${CACHE}/val" ]; then
        for d in "${CACHE}"/val/*; do
            [ -d "${d}" ] || continue
            local cname
            cname=$(basename "${d}")
            mkdir -p "${RUN_RESULTS_DIR}/cache/val/${cname}"
            [ -f "${d}/log.txt" ] && cp -f "${d}/log.txt" "${RUN_RESULTS_DIR}/cache/val/${cname}/log.txt" || true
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

launch() {  # launch <port> <log> finetune options...
    local port=$1 log=$2
    shift 2
    torchrun --nproc_per_node "${GPUS}" --nnodes 1 --node_rank 0 \
        --master_addr localhost --master_port "${port}" \
        "${ROOT}/finetune.py" "$@" 2>&1 | tee -a "${log}"
}

COMMON=(
    --base-path "${ROOT}" --teacher-model-path "${TEACHER}" --ckpt-name qwen25-coder-1.5b --teacher-ckpt-name qwen25-coder-7b
    --n-gpu "${GPUS}" --model-type qwen2 --json-data
    --data-dir "${DATA_DIR}" --num-workers 4 --dev-num "${DEV_NUM}" --train-num "${TRAIN_NUM}"
    --lr "${LR}" --batch-size "${MICRO_BS}" --gradient-accumulation-steps "${GRAD_ACC}"
    --warmup-iters 0 --lr-decay-style cosine --weight-decay 1e-2 --clip-grad 1.0 --kd-ratio 1.0
    --max-length "${MAX_LENGTH}" --max-prompt-length "${MAX_PROMPT_LENGTH}"
    --gradient-checkpointing
    --do-train --do-valid --save-interval -1 --eval-interval -1 --log-interval 10 --mid-log-num -1
    --seed "${SEED}" --deepspeed --deepspeed_config "${DS_CONFIG}"
    --student-temp "${STUDENT_TEMP}"
    --resume --tqdm
    ${TOTAL_ITERS:+--total-iters "${TOTAL_ITERS}"}
)

echo "OS-VDKL offline Qwen2.5-Coder pipeline (WASD Table 8) | run ${REL}"
echo "BASE_DIR=${BASE_DIR}"
echo "RESULTS_ROOT=${RESULTS_ROOT}"
echo "batch ${BATCH} = ${GPUS} GPU x ${MICRO_BS} x grad_acc ${GRAD_ACC} | lr ${LR} | max_len ${MAX_LENGTH} (prompt ${MAX_PROMPT_LENGTH})"
echo "phase 1 ${P1_EPOCHS} ep | phase 2 ${P2_EPOCHS} ep | experts K=${K} r=${RANK} alpha=${ALPHA} on ${TARGETS} of ${LAYERS}"

# ------------------------------------------------------------------ 0. verify & split data
stage "0/6 verify offline Qwen2.5-Coder models/datasets and prepare WizardCoder split"
python tools/prepare_wizardcoder.py --base-dir "${BASE_DIR}" --dev-num "${DEV_NUM}" --seed "${SEED}" \
    2>&1 | tee -a "${LOG_DIR}/0_prepare.log"

# ------------------------------------------------------------------ 1. phase 1
if [ ! -f "${P1_DIR}/.done" ]; then
    stage "1/6 phase 1: K=${K} block experts on Qwen2.5-Coder-1.5B (${P1_EPOCHS} epoch, resumable)"
    launch "${PORT}" "${LOG_DIR}/1_phase1.log" "${COMMON[@]}" \
        --model-path "${STUDENT_INIT}" --save "${P1_DIR}" --epochs "${P1_EPOCHS}" \
        --eval-batch-size "${P1_EVAL_BS}" --type os-block \
        --os-block --os-num-branches "${K}" --os-lora-rank "${RANK}" --os-lora-alpha "${ALPHA}" \
        --os-lora-dropout "${LORA_DROPOUT}" --os-init-scale 0.02 \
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

# ------------------------------------------------------------------ 2. merge + cache
if [ ! -f "${CACHE}/.merged" ]; then
    stage "2/6 fold experts + TIES merge into plain Qwen2.5-Coder checkpoints (bf16)"
    P1_BEST=$(python tools/find_best_ckpt.py "${P1_DIR}" --metric loss)
    echo "phase-1 best checkpoint (lowest valid loss): step ${P1_BEST}"
    python tools/os_block_merge.py --phase1-ckpt "${P1_DIR}/${P1_BEST}" --out "${CACHE}" \
        --ties-density "${TIES_DENSITY}" --ties-lambda "${TIES_LAMBDA}" --save-dtype bf16 \
        2>&1 | tee -a "${LOG_DIR}/2_merge.log"
    echo "${P1_BEST}" > "${CACHE}/phase1_step.txt"
    touch "${CACHE}/.merged"
else
    stage "2/6 merged checkpoints already cached"
fi
sync_small_results

# ------------------------------------------------------------------ 3. validate candidates (loss) & select
stage "3/6 validation NLL of each candidate (WizardCoder valid, ${DEV_NUM} examples)"
CANDIDATES=$(python -c "import json;m=json.load(open('${CACHE}/manifest.json'));print(' '.join(list(m['experts'])+['merged_ties']))")
port=$((PORT + 1))
for name in ${CANDIDATES}; do
    out="${CACHE}/val/${name}"
    if [ -f "${out}/log.txt" ] && grep -q "test | avg_loss:" "${out}/log.txt"; then
        echo "${name}: cached"
        continue
    fi
    mkdir -p "${out}"
    launch "${port}" "${LOG_DIR}/3_val_${name}.log" \
        --base-path "${ROOT}" --model-path "${CACHE}/${name}" --ckpt-name qwen25-coder-1.5b --n-gpu "${GPUS}" \
        --model-type qwen2 --json-data --data-dir "${DATA_DIR}" --num-workers 2 --dev-num "${DEV_NUM}" \
        --eval-batch-size "${EVAL_BS}" --max-length "${MAX_LENGTH}" --max-prompt-length "${MAX_PROMPT_LENGTH}" \
        --do-eval --save "${out}" --seed "${SEED}" --type os-val \
        --deepspeed --deepspeed_config "${DS_CONFIG}"
    port=$((port + 1))
done
python tools/os_block_select.py --cache "${CACHE}" --pool "${RKL_POOL}" --student-init "${P2_INIT}" \
    --sft-init "${STUDENT_INIT}" --metric loss 2>&1 | tee -a "${LOG_DIR}/3_select.log"
RKL_TARGET=$(python -c "import json;print(json.load(open('${CACHE}/selection.json'))['rkl_target_path'])")
P2_MODEL=$(python -c "import json;print(json.load(open('${CACHE}/selection.json'))['student_init_path'])")
sync_small_results

# ------------------------------------------------------------------ 4. phase 2
if [ ! -f "${P2_DIR}/.done" ]; then
    stage "4/6 phase 2: FKL(teacher) + beta RKL(${RKL_TARGET##*/}) (${P2_EPOCHS} epoch, resumable)"
    launch "$((PORT + 20))" "${LOG_DIR}/4_phase2.log" "${COMMON[@]}" \
        --model-path "${P2_MODEL}" --save "${P2_DIR}" --epochs "${P2_EPOCHS}" \
        --eval-batch-size "${EVAL_BS}" --type os-p2 \
        --expert-model-path "${RKL_TARGET}" --expert-rkl-coef "${RKL_BETA}" \
        --expert-rkl-schedule "${RKL_SCHEDULE}" --expert-temp "${EXPERT_TEMP}"
    test -f "${P2_DIR}/final/config.json"
    touch "${P2_DIR}/.done"
else
    stage "4/6 phase 2 already finished"
fi
sync_small_results

# Export best phase-2 checkpoint to predictable local path
P2_BEST=$(python tools/find_best_ckpt.py "${P2_DIR}" --metric loss)
BEST_MODEL_EXPORT="${SAVED_MODEL_DIR}/best"
if [ ! -f "${BEST_MODEL_EXPORT}/.saved_step_${P2_BEST}" ]; then
    stage "save best phase-2 model (step ${P2_BEST}) -> ${BEST_MODEL_EXPORT}"
    rm -rf "${BEST_MODEL_EXPORT}"
    mkdir -p "${BEST_MODEL_EXPORT}"
    cp -a "${P2_DIR}/${P2_BEST}/." "${BEST_MODEL_EXPORT}/"
    echo "${P2_BEST}" > "${BEST_MODEL_EXPORT}/best_step.txt"
    touch "${BEST_MODEL_EXPORT}/.saved_step_${P2_BEST}"
fi

# ------------------------------------------------------------------ 5 & 6. offline HumanEval + MBPP pass@1 + report
stage "5/6 evaluate base student + OS-VDKL on HumanEval & MBPP (pass@1, 100% offline)"
FIRST_GPU="${CUDA_VISIBLE_DEVICES%%,*}"
CUDA_VISIBLE_DEVICES="${FIRST_GPU}" python tools/eval_code_pass1.py \
    --run "Base Student (Qwen2.5-Coder-1.5B)=${STUDENT_INIT}" \
    --run "OS-VDKL 2-phase (${RUN_NAME})=${BEST_MODEL_EXPORT}" \
    --data-root "${DATA_ROOT}" \
    --out-dir "${CODE_EVAL_DIR}" \
    --report-out "${RUN_RESULTS_DIR}/report" \
    --batch-size "${CODE_EVAL_BS}" \
    --max-new-tokens "${CODE_MAX_NEW_TOKENS}" \
    --timeout "${CODE_TIMEOUT}" \
    --workers "${CODE_WORKERS}" \
    --max-samples "${CODE_EVAL_MAX_SAMPLES}" \
    2>&1 | tee -a "${LOG_DIR}/5_eval_code.log"

cp -f "${RUN_RESULTS_DIR}/report.md" "${RUN_DIR}/report.md"
cp -f "${RUN_RESULTS_DIR}/report.json" "${RUN_DIR}/report.json"

python - "${RUN_RESULTS_DIR}/model_info.json" "${RUN_NAME}" "${P1_DIR}" "${CACHE}" "${P2_DIR}" "${P2_BEST}" "${BEST_MODEL_EXPORT}" <<'PY'
import json
import os
import sys

out_path, run_name, p1_dir, cache_dir, p2_dir, p2_best, best_export = sys.argv[1:8]
info = {
    "family": "Qwen2.5-Coder-7B-Instruct -> Qwen2.5-Coder-1.5B-Instruct",
    "reference": "WASD Table 8 (arXiv:2610.07706)",
    "run_name": run_name,
    "phase1_dir": os.path.abspath(p1_dir),
    "phase1_final": os.path.abspath(os.path.join(p1_dir, "final")),
    "cache_dir": os.path.abspath(cache_dir),
    "merged_ties": os.path.abspath(os.path.join(cache_dir, "merged_ties")),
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
echo "logs & results:   ${RUN_RESULTS_DIR}"
echo "saved best model: ${BEST_MODEL_EXPORT}"
