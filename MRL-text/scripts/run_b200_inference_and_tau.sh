#!/usr/bin/env bash
set -euo pipefail

if [[ -f /mnt/local/uvenvs/mrl-text/bin/activate ]]; then
    source /mnt/local/uvenvs/mrl-text/bin/activate
elif [[ -f "$HOME/.venvs/ml-global/bin/activate" ]]; then
    source "$HOME/.venvs/ml-global/bin/activate"
fi
cd "$(dirname "${BASH_SOURCE[0]}")/.."

CUDA_DEVICE="${CUDA_DEVICE:-6}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$CUDA_DEVICE"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false
export MTEB_CACHE="${MTEB_CACHE:-$PWD/data/.cache/mteb}"

PYTHON_BIN="${PYTHON_BIN:-python}"
DEVICE="${DEVICE:-cuda}"
MODELS="${MODELS:-bgem3}"
read -r -a MODEL_ARR <<< "$MODELS"
EVAL_DATA_DIR="${EVAL_DATA_DIR:-$PWD/data/mteb}"
OUT_DIR="${OUT_DIR:-paper_analysis/b200_inference_and_tau}"
CKPT_ROOT="${CKPT_ROOT:-}"
PRECISION="${PRECISION:-bf16}"
SEED="${SEED:-42}"

INF_NUM_TEXTS="${INF_NUM_TEXTS:-20000}"
INF_BATCH_SIZE="${INF_BATCH_SIZE:-128}"
INF_DIM="${INF_DIM:-64}"
INF_WARMUP_RUNS="${INF_WARMUP_RUNS:-2}"
INF_ROUNDS="${INF_ROUNDS:-5}"
HEAD_ROUNDS="${HEAD_ROUNDS:-30}"
MAX_LENGTH="${MAX_LENGTH:-256}"

TOP_K="${TOP_K:-100}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-512}"
EVAL_MAX_LENGTH="${EVAL_MAX_LENGTH:-256}"

SKIP_INFERENCE_BENCH="${SKIP_INFERENCE_BENCH:-0}"
SKIP_TREC_KENDALL="${SKIP_TREC_KENDALL:-0}"

echo "=================================================================="
echo "B200 Inference Latency & TREC-COVID Kendall's tau"
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES | MODELS=$MODELS | PRECISION=$PRECISION"
echo "OUT_DIR=$OUT_DIR | CKPT_ROOT=${CKPT_ROOT:-<canonical resolve_checkpoint>}"
echo "=================================================================="
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv || true
    echo "--- Active compute apps on GPU $CUDA_DEVICE ---"
    nvidia-smi -i "$CUDA_DEVICE" --query-compute-apps=pid,process_name,used_memory --format=csv || true
else
    echo "WARNING: nvidia-smi not found."
fi
echo "=================================================================="

if [[ "$SKIP_INFERENCE_BENCH" != "1" && ! -f "$EVAL_DATA_DIR/QuoraRetrieval/manifest.json" ]]; then
    echo "ERROR: Missing $EVAL_DATA_DIR/QuoraRetrieval/manifest.json" >&2
    exit 1
fi
if [[ "$SKIP_TREC_KENDALL" != "1" && ! -f "$EVAL_DATA_DIR/TRECCOVID/manifest.json" ]]; then
    echo "ERROR: Missing $EVAL_DATA_DIR/TRECCOVID/manifest.json" >&2
    exit 1
fi

mkdir -p "$OUT_DIR"

if [[ "$SKIP_INFERENCE_BENCH" != "1" ]]; then
    echo ">>> [1/2] Inference Latency on ${INF_NUM_TEXTS} QuoraRetrieval texts (dim=${INF_DIM}, rounds=${INF_ROUNDS}, head_rounds=${HEAD_ROUNDS})"
    EFF_CMD=(
        "$PYTHON_BIN" -u analysis/run_efficiency.py
        --models "${MODEL_ARR[@]}"
        --skip_train_bench
        --train_precision "$PRECISION"
        --max_length "$MAX_LENGTH"
        --eval_data_dir "$EVAL_DATA_DIR"
        --inf_num_texts "$INF_NUM_TEXTS"
        --inf_batch_size "$INF_BATCH_SIZE"
        --inf_dim "$INF_DIM"
        --inf_warmup_runs "$INF_WARMUP_RUNS"
        --inf_rounds "$INF_ROUNDS"
        --head_rounds "$HEAD_ROUNDS"
        --device "$DEVICE"
        --seed "$SEED"
        --output_dir "$OUT_DIR"
    )
    if [[ -n "$CKPT_ROOT" ]]; then
        EFF_CMD+=(--from_train_root "$CKPT_ROOT")
    fi
    "${EFF_CMD[@]}" 2>&1 | tee "$OUT_DIR/efficiency_console.log"
fi

if [[ "$SKIP_TREC_KENDALL" != "1" ]]; then
    echo ">>> [2/2] TREC-COVID Top-${TOP_K} Kendall's tau"
    TAU_CMD=(
        "$PYTHON_BIN" -u analysis/run_trec_kendall.py
        --models "${MODEL_ARR[@]}"
        --eval_data_dir "$EVAL_DATA_DIR"
        --top_k "$TOP_K"
        --eval_batch_size "$EVAL_BATCH_SIZE"
        --eval_max_length "$EVAL_MAX_LENGTH"
        --device "$DEVICE"
        --seed "$SEED"
        --output_dir "$OUT_DIR"
    )
    if [[ -n "$CKPT_ROOT" ]]; then
        TAU_CMD+=(--ckpt_root "$CKPT_ROOT")
    fi
    "${TAU_CMD[@]}" 2>&1 | tee "$OUT_DIR/trec_kendall_console.log"
fi

echo "=================================================================="
echo ">>> Done!"
echo "    Inference outputs: $OUT_DIR/efficiency/"
echo "    Kendall outputs:   $OUT_DIR/trec_kendall/"
echo "=================================================================="
