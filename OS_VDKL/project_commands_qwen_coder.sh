#!/usr/bin/env bash
# OS-VDKL v2 Qwen2.5-Coder-7B-Instruct -> Qwen2.5-Coder-1.5B-Instruct (WASD Table 8) offline job entrypoint.
# Delegates to the unified pipeline: scripts/run_os_vdkl.sh --preset qwen25_coder_1.5b
# See DESIGN_AND_HYPERPARAMS.md for full hyperparameter & fairness details.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"
ROOT="$(pwd)"

PROJECT_NAME="${PROJECT_NAME:-aiskylimit_new_nothing}"
BASE_DIR="${OS_VDKL_QWEN_BASE:-${BASE_DIR:-/mnt/local/${PROJECT_NAME}/os_vdkl_qwen_coder}}"
VENV="${OS_VDKL_VENV:-${ENV_DIR:-/mnt/local/uvenvs/os-vdkl}}"
RESULTS_ROOT="${OS_VDKL_QWEN_RESULTS_ROOT:-${ROOT}/results_qwen_coder}"

GPU_IDS="${OS_VDKL_GPU_IDS:-6,7}"
MIN_FREE_MB="${OS_VDKL_MIN_FREE_MB:-50000}"

if [ "${VENV}" != "none" ]; then
    if [ ! -f "${VENV}/bin/activate" ]; then
        echo "ERROR: ${VENV} does not exist. Run the env job first: header '#i os-vdkl.txt' in commands.sh" >&2
        exit 1
    fi
    # shellcheck disable=SC1091
    source "${VENV}/bin/activate"
fi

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
export HF_HOME="${HF_HOME:-${BASE_DIR}/.cache/huggingface}"
export TMPDIR="${TMPDIR:-${BASE_DIR}/tmp}"

export CUDA_VISIBLE_DEVICES="${GPU_IDS}"
GPUS=$(( $(tr -cd ',' <<< "${GPU_IDS}" | wc -c) + 1 ))
export PROJECT_NAME BASE_DIR RESULTS_ROOT GPUS

mkdir -p "${RESULTS_ROOT}/logs" "${BASE_DIR}" "${TMPDIR}"
JOB_LOG="${RESULTS_ROOT}/logs/job_qwen_coder_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "${JOB_LOG}") 2>&1

echo "=== OS-VDKL v2 Qwen2.5-Coder job start: $(date '+%F %T') ==="
echo "ROOT=${ROOT} | BASE_DIR=${BASE_DIR} | RESULTS_ROOT=${RESULTS_ROOT} | GPU_IDS=${GPU_IDS} (GPUS=${GPUS})"

if command -v nvidia-smi >/dev/null 2>&1 && [ "${MIN_FREE_MB}" -gt 0 ]; then
    for g in ${GPU_IDS//,/ }; do
        FREE_MB=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "${g}" | tr -d ' ')
        echo "GPU ${g}: ${FREE_MB} MiB free"
        if [ "${FREE_MB}" -lt "${MIN_FREE_MB}" ]; then
            echo "ERROR: GPU ${g} has only ${FREE_MB} MiB free (need >= ${MIN_FREE_MB} MiB)" >&2
            nvidia-smi
            exit 1
        fi
    done
fi

python -c '
import torch, transformers
print(f"env: torch={torch.__version__} cuda={torch.version.cuda} transformers={transformers.__version__}")
if torch.cuda.is_available():
    _ = torch.empty(1, device="cuda").normal_()
    print(f"cuda kernel ok: {torch.cuda.get_device_name(0)} cap={torch.cuda.get_device_capability(0)}")
'

bash "${ROOT}/scripts/run_os_vdkl.sh" --preset qwen25_coder_1.5b
