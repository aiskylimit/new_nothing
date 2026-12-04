#!/usr/bin/env bash
# OS-VDKL end-to-end offline job on the new_nothing server.
# commands.sh runs exactly "cd ./OS_VDKL" + "bash ./project_commands.sh", so every default
# below works out of the box; to change a setting, edit it here (or override via env vars).
#
# Full resumable pipeline:
#   0. Verify pre-downloaded offline models & datasets (from OS_VDKL/download.txt)
#   1. Phase 1: train K=3 block LoRA experts on GPT-2 Base (5 epochs, resumable per epoch)
#   2. Fold experts + TIES merge into plain GPT-2 checkpoints
#   3. Validate candidates on Dolly valid -> select best phase-2 RKL expert
#   4. Phase 2: distill plain GPT-2 student with FKL(teacher) + beta RKL(expert) (20 epochs, resumable)
#      + save best phase-2 model checkpoint locally under ${BASE_DIR}/saved_models/
#   5. Evaluate best phase-2 checkpoint on 5 benchmarks x 5 seeds (resumable per benchmark/seed)
#   6. Generate comparison report vs WASD and sync all logs & results into OS_VDKL/results/
#
# Strictly offline: no network calls, no HF Hub upload, no W&B, no telemetry.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"
ROOT="$(pwd)"

# Must match @PROJECT@ expanded by the provisioner in OS_VDKL/download.txt.
PROJECT_NAME="${PROJECT_NAME:-aiskylimit_new_nothing}"
BASE_DIR="${OS_VDKL_BASE:-${BASE_DIR:-/mnt/local/${PROJECT_NAME}/os_vdkl}}"
VENV="${OS_VDKL_VENV:-${ENV_DIR:-/mnt/local/uvenvs/os_vdkl}}"
RESULTS_ROOT="${OS_VDKL_RESULTS_ROOT:-${ROOT}/results}"

# GPU assignment on the shared server (edit here if another GPU is assigned).
GPU_IDS="${OS_VDKL_GPU_IDS:-6,7}"
MIN_FREE_MB="${OS_VDKL_MIN_FREE_MB:-20000}"

# Pipeline defaults (Protocol B = WASD Table 3 main setting; Protocol A = WASD Table 2).
PROTOCOL="${PROTOCOL:-B}"
RUN_NAME="${RUN_NAME:-k3_r16_last4}"
PORT="${PORT:-2040}"
BATCH="${BATCH:-32}"
GRAD_ACC="${GRAD_ACC:-1}"
LR="${LR:-0.0001}"
SEED="${SEED:-10}"
P1_EPOCHS="${P1_EPOCHS:-5}"
P2_EPOCHS="${P2_EPOCHS:-20}"

if [ "${VENV}" != "none" ]; then
    if [ ! -f "${VENV}/bin/activate" ]; then
        echo "ERROR: ${VENV} does not exist. Run the env job first: header '#i os_vdkl.txt' in commands.sh" >&2
        exit 1
    fi
    # shellcheck disable=SC1091
    source "${VENV}/bin/activate"
fi

# Strict offline enforcement: nothing phones home or pushes externally.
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
export PROJECT_NAME BASE_DIR RESULTS_ROOT
export PROTOCOL RUN_NAME GPUS PORT BATCH GRAD_ACC LR SEED P1_EPOCHS P2_EPOCHS

mkdir -p "${RESULTS_ROOT}/logs" "${BASE_DIR}" "${TMPDIR}"
JOB_LOG="${RESULTS_ROOT}/logs/job_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "${JOB_LOG}") 2>&1

echo "=== OS-VDKL job start: $(date '+%F %T') ==="
echo "ROOT=${ROOT}"
echo "BASE_DIR=${BASE_DIR}"
echo "RESULTS_ROOT=${RESULTS_ROOT}"
echo "GPU_IDS=${GPU_IDS} (GPUS=${GPUS}) | PROTOCOL=${PROTOCOL} | RUN_NAME=${RUN_NAME}"
echo "JOB_LOG=${JOB_LOG}"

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

bash "${ROOT}/scripts/gpt2/os_vdkl/run_os_block_pipeline.sh"
