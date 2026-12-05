#!/usr/bin/env bash
# OS-VDKL Qwen2.5-Coder-7B-Instruct -> Qwen2.5-Coder-1.5B-Instruct (WASD Table 8)
# End-to-end offline job on the new_nothing server (uses existing /mnt/local/uvenvs/os-vdkl).
#
# Full resumable pipeline:
#   0. Verify offline models/datasets & split WizardCoder (train/valid JSONL)
#   1. Phase 1: train K=3 block LoRA experts on last4 MLP (1 epoch, resumable)
#   2. Fold experts + TIES merge into plain Qwen2.5-Coder checkpoints (bf16)
#   3. Validate candidates on WizardCoder valid split (NLL loss) -> pick RKL expert
#   4. Phase 2: distill plain Qwen2.5-Coder-1.5B student with FKL(teacher) + beta RKL(expert)
#      + save best model locally under ${BASE_DIR}/saved_models/
#   5. Offline HumanEval (164) & MBPP (500 & 257) pass@1 evaluation (zero API cost)
#   6. Comparison table vs WASD Table 8 + sync logs & results into OS_VDKL/results_qwen_coder/
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"
ROOT="$(pwd)"

# Must match @PROJECT@ expanded by the provisioner in OS_VDKL/download_qwen_coder.txt.
PROJECT_NAME="${PROJECT_NAME:-aiskylimit_new_nothing}"
BASE_DIR="${OS_VDKL_QWEN_BASE:-${BASE_DIR:-/mnt/local/${PROJECT_NAME}/os_vdkl_qwen_coder}}"
VENV="${OS_VDKL_VENV:-${ENV_DIR:-/mnt/local/uvenvs/os-vdkl}}"
RESULTS_ROOT="${OS_VDKL_QWEN_RESULTS_ROOT:-${ROOT}/results_qwen_coder}"

# GPU assignment on the shared server (edit here if other GPUs are assigned).
GPU_IDS="${OS_VDKL_GPU_IDS:-6,7}"
MIN_FREE_MB="${OS_VDKL_MIN_FREE_MB:-50000}"

# WASD Table 8 defaults (1 epoch, batch size 32, lr 5e-5, max_length 1024).
RUN_NAME="${RUN_NAME:-qwen25_coder_k3_r16_last4}"
PORT="${PORT:-2140}"
BATCH="${BATCH:-32}"
LR="${LR:-5e-5}"
SEED="${SEED:-42}"
P1_EPOCHS="${P1_EPOCHS:-1}"
P2_EPOCHS="${P2_EPOCHS:-1}"
MAX_LENGTH="${MAX_LENGTH:-1024}"
MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-512}"

if [ "${VENV}" != "none" ]; then
    if [ ! -f "${VENV}/bin/activate" ]; then
        echo "ERROR: ${VENV} does not exist. Run the env job first: header '#i os-vdkl.txt' in commands.sh" >&2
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
export RUN_NAME GPUS PORT BATCH LR SEED P1_EPOCHS P2_EPOCHS MAX_LENGTH MAX_PROMPT_LENGTH

mkdir -p "${RESULTS_ROOT}/logs" "${BASE_DIR}" "${TMPDIR}"
JOB_LOG="${RESULTS_ROOT}/logs/job_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "${JOB_LOG}") 2>&1

echo "=== OS-VDKL Qwen2.5-Coder job start: $(date '+%F %T') ==="
echo "ROOT=${ROOT}"
echo "BASE_DIR=${BASE_DIR}"
echo "RESULTS_ROOT=${RESULTS_ROOT}"
echo "GPU_IDS=${GPU_IDS} (GPUS=${GPUS}) | RUN_NAME=${RUN_NAME}"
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

bash "${ROOT}/scripts/qwen_coder/run_os_block_pipeline.sh"
