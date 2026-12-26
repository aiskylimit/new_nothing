#!/usr/bin/env bash
set -euo pipefail

if [[ -f /mnt/local/uvenvs/mrl-text/bin/activate ]]; then
    source /mnt/local/uvenvs/mrl-text/bin/activate
elif [[ -f "$HOME/.venvs/ml-global/bin/activate" ]]; then
    source "$HOME/.venvs/ml-global/bin/activate"
fi
cd "$(dirname "${BASH_SOURCE[0]}")/.."

CUDA_DEVICE="${CUDA_DEVICE:-0}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$CUDA_DEVICE"

PYTHON_BIN="${PYTHON_BIN:-python}"
DEVICE="${DEVICE:-cuda}"
OUT_DIR="${OUT_DIR:-paper_analysis}"
DATA_PATH="${DATA_PATH:-$PWD/data/quora-duplicates-pair.csv}"
EVAL_DATA_DIR="${EVAL_DATA_DIR:-$PWD/data/mteb}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-512}"
EVAL_MAX_LENGTH="${EVAL_MAX_LENGTH:-256}"
PCA_SAMPLES="${PCA_SAMPLES:-4096}"
SEED="${SEED:-42}"

SKIP_MOTIVATION="${SKIP_MOTIVATION:-0}"
SKIP_FIDELITY="${SKIP_FIDELITY:-0}"
SKIP_UNSEEN="${SKIP_UNSEEN:-0}"
SKIP_EFFICIENCY="${SKIP_EFFICIENCY:-0}"
SKIP_INFERENCE_BENCH="${SKIP_INFERENCE_BENCH:-0}"
SKIP_TREC_KENDALL="${SKIP_TREC_KENDALL:-0}"
TOP_K="${TOP_K:-100}"
SKIP_APPENDIX="${SKIP_APPENDIX:-0}"

if [[ "$SKIP_MOTIVATION" != "1" ]]; then
    echo ">>> [1/6] Motivation tables (BERT, BGE-M3, Qwen3 across all 6 STS tasks)"
    "$PYTHON_BIN" -u analysis/run_motivation.py \
        --models bert bgem3 qwen3 \
        --data_path "$DATA_PATH" \
        --eval_data_dir "$EVAL_DATA_DIR" \
        --eval_batch_size "$EVAL_BATCH_SIZE" \
        --eval_max_length "$EVAL_MAX_LENGTH" \
        --pca_samples "$PCA_SAMPLES" \
        --device "$DEVICE" \
        --seed "$SEED" \
        --output_dir "$OUT_DIR"
fi

if [[ "$SKIP_FIDELITY" != "1" ]]; then
    echo ">>> [2/6] Analysis 1 tables: Truncation vs Full-Dim Spearman across ALL 6 STS tasks (BGE-M3)"
    "$PYTHON_BIN" -u analysis/run_similarity_fidelity.py \
        --models bgem3 \
        --eval_data_dir "$EVAL_DATA_DIR" \
        --eval_batch_size "$EVAL_BATCH_SIZE" \
        --eval_max_length "$EVAL_MAX_LENGTH" \
        --device "$DEVICE" \
        --seed "$SEED" \
        --output_dir "$OUT_DIR"
fi

if [[ "$SKIP_UNSEEN" != "1" ]]; then
    echo ">>> [3/6] Analysis 2 tables: Unseen / Arbitrary Truncation Dims (BGE-M3, ALL 13 tasks, ALL 5 methods)"
    "$PYTHON_BIN" -u analysis/run_unseen_dims.py \
        --model bgem3 \
        --unseen_dims 24 48 96 192 384 \
        --eval_data_dir "$EVAL_DATA_DIR" \
        --eval_batch_size "$EVAL_BATCH_SIZE" \
        --eval_max_length "$EVAL_MAX_LENGTH" \
        --device "$DEVICE" \
        --seed "$SEED" \
        --output_dir "$OUT_DIR"
fi

if [[ "$SKIP_EFFICIENCY" != "1" ]]; then
    echo ">>> [4/6] Analysis 3 tables: Fair Efficiency & Scaling + 20k QuoraRetrieval Inference Latency (BGE-M3)"
    EFF_FLAGS=()
    if [[ "${SKIP_TRAIN_BENCH:-0}" == "1" ]]; then
        EFF_FLAGS+=(--skip_train_bench)
    fi
    if [[ "$SKIP_INFERENCE_BENCH" == "1" ]]; then
        EFF_FLAGS+=(--skip_inference_bench)
    fi
    "$PYTHON_BIN" -u analysis/run_efficiency.py \
        --models bgem3 \
        --data_path "$DATA_PATH" \
        --eval_data_dir "$EVAL_DATA_DIR" \
        --pca_samples "$PCA_SAMPLES" \
        --inf_num_texts "${INF_NUM_TEXTS:-20000}" \
        --device "$DEVICE" \
        --seed "$SEED" \
        --output_dir "$OUT_DIR" \
        "${EFF_FLAGS[@]}"
fi

if [[ "$SKIP_TREC_KENDALL" != "1" ]]; then
    echo ">>> [5/6] TREC-COVID Top-${TOP_K} Kendall's tau (BGE-M3)"
    "$PYTHON_BIN" -u analysis/run_trec_kendall.py \
        --models bgem3 \
        --eval_data_dir "$EVAL_DATA_DIR" \
        --top_k "$TOP_K" \
        --eval_batch_size "$EVAL_BATCH_SIZE" \
        --eval_max_length "$EVAL_MAX_LENGTH" \
        --device "$DEVICE" \
        --seed "$SEED" \
        --output_dir "$OUT_DIR"
fi

if [[ "$SKIP_APPENDIX" != "1" ]]; then
    echo ">>> [6/6] Appendix & Main/Ablation CSV, Markdown & LaTeX tables"
    "$PYTHON_BIN" -u analysis/run_appendix_tables.py \
        --output_dir "$OUT_DIR"
fi

echo ">>> All analysis tables saved under: $OUT_DIR/"
