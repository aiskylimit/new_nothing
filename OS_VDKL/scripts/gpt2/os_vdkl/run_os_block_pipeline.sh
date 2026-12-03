#!/usr/bin/env bash
# Offline end-to-end OS-VDKL two-phase block pipeline:
#   0. verify pre-downloaded models and datasets (strictly offline, no downloads)
#   1. phase 1: train K block LoRA experts (resumable per epoch)
#   2. merge + cache: fold experts + TIES merge into plain GPT-2 checkpoints
#   3. validation of candidates on Dolly valid -> select phase-2 RKL expert
#   4. phase 2: distill plain GPT-2 student with FKL(teacher) + beta RKL(expert) (resumable per epoch)
#   5. evaluate best phase-2 checkpoint on 5 benchmarks x 5 seeds (resumable per benchmark/seed)
#   6. save best model + write comparison report vs WASD + sync logs/results
#
# Strictly offline: nothing is uploaded or pushed anywhere (no HF upload, no W&B, no telemetry).
# Large checkpoints and saved models stay under ${BASE_DIR}; small logs, metrics, eval summaries,
# and reports are saved under ${RESULTS_ROOT} (default: OS_VDKL/results/).

set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
cd "${ROOT}"

PROJECT_NAME=${PROJECT_NAME:-aiskylimit_new_nothing}
BASE_DIR=${BASE_DIR:-"/mnt/local/${PROJECT_NAME}/os_vdkl"}
RESULTS_ROOT=${RESULTS_ROOT:-"${ROOT}/results"}

PROTOCOL=${PROTOCOL:-B}
RUN_NAME=${RUN_NAME:-k3_r16_last4}
GPUS=${GPUS:-1}
PORT=${PORT:-2040}
BATCH=${BATCH:-32}
GRAD_ACC=${GRAD_ACC:-1}
LR=${LR:-0.0001}
SEED=${SEED:-10}
P1_EPOCHS=${P1_EPOCHS:-5}
P2_EPOCHS=${P2_EPOCHS:-20}
EVAL_BS=${EVAL_BS:-64}
P1_EVAL_BS=${P1_EVAL_BS:-32}
K=${K:-3}
RANK=${RANK:-16}
ALPHA=${ALPHA:-16}
LORA_DROPOUT=${LORA_DROPOUT:-0.05}
LAYERS=${LAYERS:-last4}
TARGETS=${TARGETS:-mlp.c_fc,mlp.c_proj}
LAMBDA_LOCAL=${LAMBDA_LOCAL:-0.5}
MU_ORTHO=${MU_ORTHO:-0.1}
TOP_M=${TOP_M:-64}
SINK_EPS=${SINK_EPS:-0.05}
SINK_ITERS=${SINK_ITERS:-5}
ETA_SEM=${ETA_SEM:-0.05}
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
export EVAL_EXTRA_ARGS=${EVAL_EXTRA_ARGS:-}

if [ $((BATCH % (GPUS * GRAD_ACC))) -ne 0 ]; then
    echo "ERROR: BATCH=${BATCH} is not divisible by GPUS*GRAD_ACC=$((GPUS * GRAD_ACC))" >&2
    exit 1
fi
MICRO_BS=$((BATCH / GPUS / GRAD_ACC))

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
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export CODE_BASE=HF
export HF_HOME="${HF_HOME:-${BASE_DIR}/.cache/huggingface}"
export TMPDIR="${TMPDIR:-${BASE_DIR}/tmp}"

# ---- Paths: models & large checkpoints under BASE_DIR; small logs & results under RESULTS_ROOT
MODELS_DIR="${BASE_DIR}/models"
DATA_ROOT="${BASE_DIR}/data"
PROCESSED_DATA_ROOT="${BASE_DIR}/processed_data"
TRAIN_ROOT="${BASE_DIR}/results/gpt2/train"
EVAL_SAVE_ROOT="${RESULTS_ROOT}/gpt2/eval_main"
export DATA_ROOT TRAIN_ROOT EVAL_SAVE_ROOT

REL="0.1B_1.5B#os_block/${PROTOCOL}_${RUN_NAME}"
RUN_DIR="${TRAIN_ROOT}/${REL}"
P1_DIR="${RUN_DIR}/phase1"
CACHE="${RUN_DIR}/cache"
P2_DIR="${RUN_DIR}/phase2"
SAVED_MODEL_DIR="${BASE_DIR}/saved_models/${PROTOCOL}_${RUN_NAME}"

RUN_RESULTS_DIR="${RESULTS_ROOT}/${PROTOCOL}_${RUN_NAME}"
LOG_DIR="${RUN_RESULTS_DIR}/logs"
mkdir -p "${P1_DIR}" "${CACHE}" "${P2_DIR}" "${SAVED_MODEL_DIR}" "${EVAL_SAVE_ROOT}" "${LOG_DIR}" "${TMPDIR}"

TEACHER="${TEACHER_PATH:-${MODELS_DIR}/teacher-gpt2-1.5B}"
DATA_DIR="${PROCESSED_DATA_ROOT}/dolly/full/gpt2"
LM_DATA_DIR=${LM_DATA_DIR:-"${PROCESSED_DATA_ROOT}/openwebtext/gpt2/512/10M"}
DS_CONFIG="${ROOT}/configs/deepspeed/ds_config_zero1_bf16.json"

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
    PROTOCOL_OPTS=()
else
    echo "ERROR: PROTOCOL must be A or B (got: ${PROTOCOL})" >&2
    exit 1
fi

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
    --base-path "${ROOT}" --teacher-model-path "${TEACHER}" --ckpt-name gpt2-base --teacher-ckpt-name xlarge-sft
    --teacher-model-fp16 --n-gpu "${GPUS}" --model-type gpt2
    --data-dir "${DATA_DIR}" --num-workers 4 --dev-num "${DEV_NUM}" --train-num "${TRAIN_NUM}"
    --lr "${LR}" --batch-size "${MICRO_BS}" --gradient-accumulation-steps "${GRAD_ACC}"
    --warmup-iters 0 --lr-decay-style cosine --weight-decay 1e-2 --clip-grad 1.0 --kd-ratio 1.0
    --max-length 512 --max-prompt-length 256
    --do-train --do-valid --eval-gen --save-interval -1 --eval-interval -1 --log-interval 4 --mid-log-num -1
    --seed "${SEED}" --deepspeed --deepspeed_config "${DS_CONFIG}"
    --do-sample --top-k 0 --top-p 1.0 --temperature 1.0 --student-temp "${STUDENT_TEMP}"
    --resume --tqdm
    ${TOTAL_ITERS:+--total-iters "${TOTAL_ITERS}"}
    ${PROTOCOL_OPTS[@]+"${PROTOCOL_OPTS[@]}"}
)

echo "OS-VDKL offline block pipeline | protocol ${PROTOCOL} | run ${REL}"
echo "BASE_DIR=${BASE_DIR}"
echo "RESULTS_ROOT=${RESULTS_ROOT}"
echo "batch ${BATCH} = ${GPUS} GPU x ${MICRO_BS} x grad_acc ${GRAD_ACC} | lr ${LR} | phase 1 ${P1_EPOCHS} ep | phase 2 ${P2_EPOCHS} ep"
echo "experts K=${K} r=${RANK} alpha=${ALPHA} dropout=${LORA_DROPOUT} on ${TARGETS} of ${LAYERS}"
echo "phase 2: FKL(teacher) + ${RKL_BETA} (${RKL_SCHEDULE}) RKL(expert) | init ${P2_INIT} | RKL pool ${RKL_POOL}"

# ------------------------------------------------------------------ 0. verify offline assets
stage "0/6 verify pre-downloaded offline models and datasets"
python tools/os_block_prepare.py --protocol "${PROTOCOL}" --base-dir "${BASE_DIR}" 2>&1 | tee -a "${LOG_DIR}/0_verify.log"

# ------------------------------------------------------------------ 1. phase 1
if [ ! -f "${P1_DIR}/.done" ]; then
    stage "1/6 phase 1: K=${K} block experts (${P1_EPOCHS} epochs, resumable)"
    launch "${PORT}" "${LOG_DIR}/1_phase1.log" "${COMMON[@]}" \
        --model-path "${STUDENT_INIT}" --save "${P1_DIR}" --epochs "${P1_EPOCHS}" \
        --eval-batch-size "${P1_EVAL_BS}" --type "${P1_TYPE}" \
        --os-block --os-num-branches "${K}" --os-lora-rank "${RANK}" --os-lora-alpha "${ALPHA}" \
        --os-lora-dropout "${LORA_DROPOUT}" --os-init-scale 0.02 \
        --os-block-layers "${LAYERS}" --os-block-targets "${TARGETS}" \
        --os-top-m "${TOP_M}" --os-sinkhorn-eps "${SINK_EPS}" --os-sinkhorn-iters "${SINK_ITERS}" \
        --os-lambda-local "${LAMBDA_LOCAL}" --os-mu-ortho "${MU_ORTHO}" --os-eta-sem "${ETA_SEM}" \
        --os-teacher-temp 1.0
    test -f "${P1_DIR}/final/os_block_lora.pt"
    touch "${P1_DIR}/.done"
else
    stage "1/6 phase 1 already finished"
fi
sync_small_results

# ------------------------------------------------------------------ 2. merge + cache
if [ ! -f "${CACHE}/.merged" ]; then
    stage "2/6 fold experts + TIES merge into plain GPT-2 checkpoints"
    P1_BEST=$(python tools/find_best_ckpt.py "${P1_DIR}")
    echo "phase-1 checkpoint with the best validation ROUGE-L (best expert): step ${P1_BEST}"
    python tools/os_block_merge.py --phase1-ckpt "${P1_DIR}/${P1_BEST}" --out "${CACHE}" \
        --ties-density "${TIES_DENSITY}" --ties-lambda "${TIES_LAMBDA}" 2>&1 | tee -a "${LOG_DIR}/2_merge.log"
    echo "${P1_BEST}" > "${CACHE}/phase1_step.txt"
    touch "${CACHE}/.merged"
else
    stage "2/6 merged checkpoints already cached"
fi
sync_small_results

# ------------------------------------------------------------------ 3. validation of candidates
stage "3/6 validation ROUGE-L of each candidate (Dolly valid, ${DEV_NUM} examples)"
CANDIDATES=$(python -c "import json;m=json.load(open('${CACHE}/manifest.json'));print(' '.join(list(m['experts'])+['merged_ties']))")
port=$((PORT + 1))
for name in ${CANDIDATES}; do
    out="${CACHE}/val/${name}"
    if [ -f "${out}/log.txt" ] && grep -q "test |" "${out}/log.txt"; then
        echo "${name}: cached"
        continue
    fi
    mkdir -p "${out}"
    launch "${port}" "${LOG_DIR}/3_val_${name}.log" \
        --base-path "${ROOT}" --model-path "${CACHE}/${name}" --ckpt-name gpt2-base --n-gpu "${GPUS}" \
        --model-type gpt2 --data-dir "${DATA_DIR}" --num-workers 2 --dev-num "${DEV_NUM}" \
        --eval-batch-size "${EVAL_BS}" --max-length 512 --max-prompt-length 256 \
        --do-eval --eval-gen --save "${out}" --seed "${SEED}" --type os-val \
        --deepspeed --deepspeed_config "${DS_CONFIG}" \
        --do-sample --top-k 0 --top-p 1.0 --temperature 1.0
    port=$((port + 1))
done
python tools/os_block_select.py --cache "${CACHE}" --pool "${RKL_POOL}" --student-init "${P2_INIT}" \
    --sft-init "${STUDENT_INIT}" 2>&1 | tee -a "${LOG_DIR}/3_select.log"
RKL_TARGET=$(python -c "import json;print(json.load(open('${CACHE}/selection.json'))['rkl_target_path'])")
P2_MODEL=$(python -c "import json;print(json.load(open('${CACHE}/selection.json'))['student_init_path'])")
sync_small_results

# ------------------------------------------------------------------ 4. phase 2
if [ ! -f "${P2_DIR}/.done" ]; then
    stage "4/6 phase 2: FKL(teacher) + beta RKL(${RKL_TARGET##*/}) (${P2_EPOCHS} epochs, resumable)"
    launch "$((PORT + 20))" "${LOG_DIR}/4_phase2.log" "${COMMON[@]}" \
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

# Save best phase-2 model checkpoint to a clean predictable local path
P2_BEST=$(python tools/find_best_ckpt.py "${P2_DIR}")
BEST_MODEL_EXPORT="${SAVED_MODEL_DIR}/best"
if [ ! -f "${BEST_MODEL_EXPORT}/.saved_step_${P2_BEST}" ]; then
    stage "save best phase-2 model (step ${P2_BEST}) -> ${BEST_MODEL_EXPORT}"
    rm -rf "${BEST_MODEL_EXPORT}"
    mkdir -p "${BEST_MODEL_EXPORT}"
    cp -a "${P2_DIR}/${P2_BEST}/." "${BEST_MODEL_EXPORT}/"
    echo "${P2_BEST}" > "${BEST_MODEL_EXPORT}/best_step.txt"
    touch "${BEST_MODEL_EXPORT}/.saved_step_${P2_BEST}"
fi

# ------------------------------------------------------------------ 5. evaluation (same protocol as WASD)
SUMMARY="${EVAL_SAVE_ROOT}/_summary/$(echo "${REL}/phase2" | tr '/' '_')#${P2_BEST}.txt"
if [ ! -f "${SUMMARY}" ]; then
    stage "5/6 evaluate phase-2 step ${P2_BEST}: 5 benchmarks x seeds 10..50"
    EVAL_GPUS=1 bash scripts/gpt2/eval/run_eval.sh "${REL}/phase2/${P2_BEST}" "$((PORT + 30))" 2>&1 | tee -a "${LOG_DIR}/5_eval.log"
else
    stage "5/6 evaluation already summarized"
fi
test -f "${SUMMARY}"

# ------------------------------------------------------------------ 6. report & model manifest
stage "6/6 comparison with WASD & save summary"
python tools/os_block_report.py --protocol "${PROTOCOL}" --out "${RUN_RESULTS_DIR}/report" \
    --run "OS-VDKL 2-phase (${PROTOCOL}_${RUN_NAME})=${SUMMARY}" 2>&1 | tee -a "${LOG_DIR}/6_report.log"
cp -f "${RUN_RESULTS_DIR}/report.md" "${RUN_DIR}/report.md"
cp -f "${RUN_RESULTS_DIR}/report.json" "${RUN_DIR}/report.json"

python - "${RUN_RESULTS_DIR}/model_info.json" "${PROTOCOL}" "${RUN_NAME}" "${P1_DIR}" "${CACHE}" "${P2_DIR}" "${P2_BEST}" "${BEST_MODEL_EXPORT}" "${SUMMARY}" <<'PY'
import json
import os
import sys

out_path, protocol, run_name, p1_dir, cache_dir, p2_dir, p2_best, best_export, summary = sys.argv[1:10]
info = {
    "protocol": protocol,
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
    "eval_summary": os.path.abspath(summary),
}
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(info, f, indent=2)
    f.write("\n")
PY

sync_small_results
echo
echo "ALL DONE - $(( $(date +%s) - T0 ))s"
echo "report:           ${RUN_RESULTS_DIR}/report.md"
echo "eval summary:     ${SUMMARY}"
echo "logs & results:   ${RUN_RESULTS_DIR}"
echo "saved best model: ${BEST_MODEL_EXPORT}"
