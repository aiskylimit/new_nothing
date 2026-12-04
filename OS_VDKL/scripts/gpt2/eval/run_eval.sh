#!/usr/bin/env bash
# Usage (from the repository root):
#   bash ./scripts/gpt2/eval/run_eval.sh <checkpoint> [MASTER_PORT]
#
# <checkpoint> is either a checkpoint directory <TRAIN_ROOT>/<run>/<step>
# or a training run directory                   <TRAIN_ROOT>/<run>
# (the step with the best validation ROUGE-L is selected).
# Resumable: any (benchmark, seed) whose log.txt already contains rougeL is skipped.
set -euo pipefail

ckpt=${1:?"usage: bash ./scripts/gpt2/eval/run_eval.sh <checkpoint> [MASTER_PORT]"}
MASTER_PORT=${2-29500}
TRAIN_ROOT=${TRAIN_ROOT:-"results/gpt2/train"}
EVAL_SAVE_ROOT=${EVAL_SAVE_ROOT:-"results/gpt2/eval_main"}
EVAL_GPUS=${EVAL_GPUS:-1}
export TRAIN_ROOT EVAL_SAVE_ROOT

# Normalize to a path relative to TRAIN_ROOT (or legacy results/gpt2/train/)
ckpt=${ckpt%/}
case "${ckpt}" in
    *"${TRAIN_ROOT}/"*) ckpt=${ckpt#*"${TRAIN_ROOT}/"} ;;
    *"results/gpt2/train/"*) ckpt=${ckpt#*"results/gpt2/train/"} ;;
esac

# A run directory: pick the checkpoint with the best validation ROUGE-L
if [[ ! "$(basename "${ckpt}")" =~ ^[0-9]+$ ]]; then
    step=$(python ./tools/find_best_ckpt.py "${TRAIN_ROOT}/${ckpt}") || exit 1
    ckpt="${ckpt}/${step}"
fi

if [ ! -d "${TRAIN_ROOT}/${ckpt}" ]; then
    echo "checkpoint not found: ${TRAIN_ROOT}/${ckpt}" >&2
    exit 1
fi
echo "Evaluating ${TRAIN_ROOT}/${ckpt} -> ${EVAL_SAVE_ROOT}"

# Match arguments.py eval_main directory naming for resume checks
eval_rel_name=$(python -c '
import sys
parts = sys.argv[1].strip("/").split("/")
if parts[-1].isdigit():
    print("_".join(parts[:-1]) + "/" + parts[-1])
else:
    print("_".join(parts))
' "${ckpt}")

run_bench() {
    local metric=$1 script=$2 seed=$3
    local log_path="${EVAL_SAVE_ROOT}/${metric}/${eval_rel_name}/${seed}/log.txt"
    if [ -f "${log_path}" ] && grep -q "'rougeL'" "${log_path}"; then
        echo "[eval] cached: ${metric} seed=${seed}"
        return 0
    fi
    # shellcheck disable=SC2086
    bash "./scripts/gpt2/eval/${script}" . "${MASTER_PORT}" "${EVAL_GPUS}" "${ckpt}" \
        --seed "${seed}" --eval-batch-size 16 ${EVAL_EXTRA_ARGS:-}
}

for seed in 10 20 30 40 50; do
    run_bench "dolly-512"     "eval_main_dolly.sh"     "${seed}"
    run_bench "self_inst-512" "eval_main_self_inst.sh" "${seed}"
    run_bench "vicuna-512"    "eval_main_vicuna.sh"    "${seed}"
    run_bench "sinst_11_-512" "eval_main_sinst.sh"     "${seed}"
    run_bench "uinst_11_-512" "eval_main_uinst.sh"     "${seed}"
done

# Mean / std of ROUGE-L over the seeds -> ${EVAL_SAVE_ROOT}/_summary/
python parse_result.py --model gpt2 --method "${ckpt}" --eval-dir "${EVAL_SAVE_ROOT}"
