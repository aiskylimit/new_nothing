#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"

if [[ -d data/raw ]]; then
    bash scripts/utils/prepare_data.sh
fi

# --- Previous runs (kept for reference; scripts/run_main_experiments.sh is untouched) ---
# CUDA_DEVICE=6 MODEL_NAME="${MRL_MODELS_DIR:-$PWD/models}/bert-base-uncased" bash ./scripts/run_flagmrl3.sh
# CUDA_DEVICE=4 MODEL=bert  bash scripts/run_main_experiments.sh &
# CUDA_DEVICE=5 MODEL=bgem3 bash scripts/run_main_experiments.sh &
# CUDA_DEVICE=6 MODEL=qwen3 bash scripts/run_main_experiments.sh &
# CUDA_DEVICE=7 MODEL_NAME="${MRL_MODELS_DIR:-$PWD/models}/bge-m3" U_INIT=pca PCA_SAMPLES=4096 LR_U_VALUES="0.05" RSD_TEMP=0.1 LAMBDA_RSD_VALUES="0.0 1.0 2.0 4.0 5.0" bash scripts/run_flagmrl3.sh &

# --- Paper re-runs & ablations (sequential on GPU 6; writes strictly to checkpoints/paper_runs/) ---
# MODE=main CUDA_DEVICE=6 RUN_QWEN_ESE_BF16=1 bash scripts/run_paper_experiments.sh
# MODE=ablations CUDA_DEVICE=6 bash scripts/run_paper_experiments.sh

# --- Paper motivation, analyses, efficiency benchmark & appendix tables (writes to paper_analysis/) ---
# CUDA_DEVICE=6 bash scripts/run_paper_analysis.sh

# --- B200 Inference Latency & TREC-COVID Top-100 Kendall's tau (reusing existing checkpoints) ---
# CUDA_DEVICE="${CUDA_DEVICE:-6}" bash scripts/run_b200_inference_and_tau.sh

# --- B200 Fair Controlled Training Benchmark: SpecMRL vs FlagMRL (BGE-M3) ---
# CUDA_DEVICE="${CUDA_DEVICE:-6}" bash scripts/run_b200_train_bench_spec_vs_flag.sh

# --- B200 ArguAna Retrieval Top-K Candidate Overlap ---
# CUDA_DEVICE="${CUDA_DEVICE:-3}" bash scripts/run_b200_arguana_overlap.sh

# --- Component Ablation: Vanilla MRL + Static U_PCA (w/o CSD, w/o Flag-RSGD) on BGE-M3 ---
# MODE=ablations ONLY_JOB=comp_static_pca_rsd0 CUDA_DEVICE="${CUDA_DEVICE:-3}" bash scripts/run_paper_experiments.sh

# --- Hyperparam Sweeps on BGE-M3 (6 new runs: eta_U in {0.01, 0.1, 0.2} + calibration N in {1024, 2048, 16384}) ---
# Split across 2 GPUs with MODE=sweep_lru / MODE=sweep_pca.
MODE=sweeps CUDA_DEVICE="${CUDA_DEVICE:-3}" bash scripts/run_paper_experiments.sh