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
TASK="${TASK:-ArguAna}"
MODELS="${MODELS:-bgem3}"
read -r -a MODEL_ARR <<< "$MODELS"
METHODS="${METHODS:-}"
TOP_KS="${TOP_KS:-10 50 100}"
read -r -a TOP_K_ARR <<< "$TOP_KS"
EVAL_DATA_DIR="${EVAL_DATA_DIR:-$PWD/data/mteb}"
OUT_DIR="${OUT_DIR:-paper_analysis/b200_arguana_overlap}"
CKPT_ROOT="${CKPT_ROOT:-}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-512}"
EVAL_MAX_LENGTH="${EVAL_MAX_LENGTH:-256}"
MAX_QUERIES="${MAX_QUERIES:-0}"
Q_CHUNK_SIZE="${Q_CHUNK_SIZE:-1024}"
C_CHUNK_SIZE="${C_CHUNK_SIZE:-32768}"
SEED="${SEED:-42}"

echo "=================================================================="
echo "B200 Retrieval Top-K Candidate Overlap@K"
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES | TASK=$TASK | MODELS=$MODELS | TOP_KS=$TOP_KS"
echo "METHODS=${METHODS:-<all 5 canonical>} | OUT_DIR=$OUT_DIR"
echo "CKPT_ROOT=${CKPT_ROOT:-<canonical resolve_checkpoint>}"
echo "=================================================================="
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv || true
    echo "--- Active compute apps on GPU $CUDA_DEVICE ---"
    nvidia-smi -i "$CUDA_DEVICE" --query-compute-apps=pid,process_name,used_memory --format=csv || true
else
    echo "WARNING: nvidia-smi not found."
fi
echo "=================================================================="

if [[ ! -f "$EVAL_DATA_DIR/$TASK/manifest.json" ]]; then
    echo "ERROR: Missing $EVAL_DATA_DIR/$TASK/manifest.json" >&2
    exit 1
fi

mkdir -p "$OUT_DIR"

CMD=(
    "$PYTHON_BIN" -u analysis/run_retrieval_overlap.py
    --task "$TASK"
    --models "${MODEL_ARR[@]}"
    --top_ks "${TOP_K_ARR[@]}"
    --eval_data_dir "$EVAL_DATA_DIR"
    --eval_batch_size "$EVAL_BATCH_SIZE"
    --eval_max_length "$EVAL_MAX_LENGTH"
    --max_queries "$MAX_QUERIES"
    --q_chunk_size "$Q_CHUNK_SIZE"
    --c_chunk_size "$C_CHUNK_SIZE"
    --device "$DEVICE"
    --seed "$SEED"
    --output_dir "$OUT_DIR"
)
if [[ -n "$METHODS" ]]; then
    read -r -a METHOD_ARR <<< "$METHODS"
    CMD+=(--methods "${METHOD_ARR[@]}")
fi
if [[ -n "$CKPT_ROOT" ]]; then
    CMD+=(--ckpt_root "$CKPT_ROOT")
fi

echo ">>> [OVERLAP] Running ${TASK} Overlap@(${TOP_KS}) ..."
"${CMD[@]}" 2>&1 | tee "$OUT_DIR/overlap_console.log"

echo "=================================================================="
echo ">>> Done! Outputs saved under: $OUT_DIR/retrieval_overlap/"
echo "=================================================================="
