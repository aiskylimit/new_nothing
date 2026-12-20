#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"

if [[ -d data/raw ]]; then
    bash scripts/utils/prepare_data.sh
fi

# CUDA_DEVICE=6 MODEL_NAME="${MRL_MODELS_DIR:-$PWD/models}/bert-base-uncased" bash ./scripts/run_flagmrl3.sh
# CUDA_DEVICE=4 MODEL=bert  bash scripts/run_main_experiments.sh &
# CUDA_DEVICE=5 MODEL=bgem3 bash scripts/run_main_experiments.sh &
CUDA_DEVICE=6 MODEL=qwen3 bash scripts/run_main_experiments.sh &

# Lambda sweep for BGE-M3 (FlagMRL-3, PCA init, 4*d=4096)
CUDA_DEVICE=7 MODEL_NAME="${MRL_MODELS_DIR:-$PWD/models}/bge-m3" U_INIT=pca PCA_SAMPLES=4096 LR_U_VALUES="0.05" RSD_TEMP=0.1 LAMBDA_RSD_VALUES="0.0 1.0 2.0 4.0 5.0" bash scripts/run_flagmrl3.sh &

wait
