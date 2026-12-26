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
MODEL_DIR="${MODEL_DIR:-$PWD/models/bge-m3}"
DATA_PATH="${DATA_PATH:-$PWD/data/quora-duplicates-pair.csv}"
OUT_DIR="${OUT_DIR:-paper_analysis/b200_train_spec_vs_flag}"

PRECISION="${PRECISION:-bf16}"
BATCH_SIZE="${BATCH_SIZE:-64}"
MAX_LENGTH="${MAX_LENGTH:-256}"
MAX_TRAIN_SAMPLES="${MAX_TRAIN_SAMPLES:-150000}"
SEED="${SEED:-42}"

LR="${LR:-2e-5}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.01}"
WARMUP_RATIO="${WARMUP_RATIO:-0.1}"
MAX_GRAD_NORM="${MAX_GRAD_NORM:-1.0}"
TEMPERATURE="${TEMPERATURE:-0.05}"

PCA_SAMPLES="${PCA_SAMPLES:-4096}"
LR_U="${LR_U:-0.05}"
LAMBDA_RSD="${LAMBDA_RSD:-1.0}"
RSD_TEMP="${RSD_TEMP:-0.1}"

TRAIN_WARMUP_STEPS="${TRAIN_WARMUP_STEPS:-20}"
TRAIN_TIMED_STEPS="${TRAIN_TIMED_STEPS:-200}"
TRAIN_ROUNDS="${TRAIN_ROUNDS:-3}"

echo "=================================================================="
echo "B200 Fair Controlled Training Benchmark: SpecMRL vs FlagMRL (BGE-M3)"
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES | PRECISION=$PRECISION | BS=$BATCH_SIZE | MAX_LEN=$MAX_LENGTH"
echo "WARMUP=$TRAIN_WARMUP_STEPS | TIMED=$TRAIN_TIMED_STEPS | ROUNDS=$TRAIN_ROUNDS (alternating)"
echo "OUT_DIR=$OUT_DIR"
echo "=================================================================="
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv || true
    echo "--- Active compute apps on GPU $CUDA_DEVICE ---"
    nvidia-smi -i "$CUDA_DEVICE" --query-compute-apps=pid,process_name,used_memory --format=csv || true
else
    echo "WARNING: nvidia-smi not found."
fi
echo "=================================================================="

if [[ ! -f "$MODEL_DIR/config.json" ]]; then
    echo "ERROR: Missing $MODEL_DIR/config.json" >&2
    exit 1
fi
if [[ ! -f "$DATA_PATH" ]]; then
    echo "ERROR: Missing $DATA_PATH" >&2
    exit 1
fi

mkdir -p "$OUT_DIR"

"$PYTHON_BIN" -u analysis/run_efficiency.py \
    --models bgem3 \
    --methods spec_mrl flag_mrl \
    --skip_inference_bench \
    --data_path "$DATA_PATH" \
    --train_precision "$PRECISION" \
    --train_batch_size "$BATCH_SIZE" \
    --max_length "$MAX_LENGTH" \
    --max_train_samples "$MAX_TRAIN_SAMPLES" \
    --pca_samples "$PCA_SAMPLES" \
    --lr "$LR" \
    --weight_decay "$WEIGHT_DECAY" \
    --warmup_ratio "$WARMUP_RATIO" \
    --max_grad_norm "$MAX_GRAD_NORM" \
    --temperature "$TEMPERATURE" \
    --lr_u "$LR_U" \
    --lambda_rsd "$LAMBDA_RSD" \
    --rsd_temp "$RSD_TEMP" \
    --train_warmup_steps "$TRAIN_WARMUP_STEPS" \
    --train_timed_steps "$TRAIN_TIMED_STEPS" \
    --train_rounds "$TRAIN_ROUNDS" \
    --device "$DEVICE" \
    --seed "$SEED" \
    --output_dir "$OUT_DIR" 2>&1 | tee "$OUT_DIR/train_bench_console.log"

echo "=================================================================="
echo ">>> Done! Outputs saved under: $OUT_DIR/efficiency/"
echo "=================================================================="
