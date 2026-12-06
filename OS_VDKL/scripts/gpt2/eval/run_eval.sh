#!/usr/bin/env bash
# Fair 5-benchmark x 5-seed GPT-2 evaluator (MiniLLM / AMiD / WASD protocol).
#
# Usage (from OS_VDKL root):
#   1) Legacy relative checkpoint under TRAIN_ROOT:
#        bash ./scripts/gpt2/eval/run_eval.sh <rel_ckpt_or_run>
#   2) Arbitrary checkpoint directory with explicit eval tag (for base / experts / merged / final):
#        MODEL_PATH_OVERRIDE=/abs/path/to/ckpt bash ./scripts/gpt2/eval/run_eval.sh <eval_tag>
#
# Resumable: any (benchmark, seed) whose log.txt already contains rougeL is skipped.
# Uses torchrun --standalone (no fixed port) and high EVAL_BATCH_SIZE (default 128 on B200).
set -euo pipefail

ckpt=${1:?"usage: bash ./scripts/gpt2/eval/run_eval.sh <checkpoint_or_eval_tag>"}
TRAIN_ROOT=${TRAIN_ROOT:-"results/gpt2/train"}
EVAL_SAVE_ROOT=${EVAL_SAVE_ROOT:-"results/gpt2/eval_main"}
EVAL_GPUS=${EVAL_GPUS:-1}
EVAL_BATCH_SIZE=${EVAL_BATCH_SIZE:-128}
export TRAIN_ROOT EVAL_SAVE_ROOT EVAL_BATCH_SIZE

ckpt=${ckpt%/}

if [ -n "${MODEL_PATH_OVERRIDE:-}" ]; then
    model_dir="${MODEL_PATH_OVERRIDE%/}"
    if [ ! -d "${model_dir}" ]; then
        echo "checkpoint not found (MODEL_PATH_OVERRIDE): ${model_dir}" >&2
        exit 1
    fi
    export MODEL_PATH_OVERRIDE="${model_dir}"
else
    case "${ckpt}" in
        *"${TRAIN_ROOT}/"*) ckpt=${ckpt#*"${TRAIN_ROOT}/"} ;;
        *"results/gpt2/train/"*) ckpt=${ckpt#*"results/gpt2/train/"} ;;
    esac
    # A run directory (no config.json directly inside): pick step with best validation ROUGE-L
    if [ -d "${TRAIN_ROOT}/${ckpt}" ] && [ ! -f "${TRAIN_ROOT}/${ckpt}/config.json" ] && [[ ! "$(basename "${ckpt}")" =~ ^[0-9]+$ ]]; then
        step=$(python ./tools/find_best_ckpt.py "${TRAIN_ROOT}/${ckpt}") || exit 1
        ckpt="${ckpt}/${step}"
    fi
    model_dir="${TRAIN_ROOT}/${ckpt}"
    if [ ! -d "${model_dir}" ]; then
        echo "checkpoint not found: ${model_dir}" >&2
        exit 1
    fi
fi

echo "Evaluating ${model_dir} (tag=${ckpt}, bs=${EVAL_BATCH_SIZE}) -> ${EVAL_SAVE_ROOT}"

# Match arguments.py eval_main directory naming for resume checks
eval_rel_name=$(python -c '
import sys
parts = sys.argv[1].strip("/").split("/")
if parts[-1].isdigit():
    print("_".join(parts[:-1]) + "/" + parts[-1] if len(parts) > 1 else parts[-1])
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
    bash "./scripts/gpt2/eval/${script}" . 0 "${EVAL_GPUS}" "${ckpt}" \
        --seed "${seed}" --eval-batch-size "${EVAL_BATCH_SIZE}" ${EVAL_EXTRA_ARGS:-}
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
