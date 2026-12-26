#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

PYTHON_BIN="${PYTHON_BIN:-python}"
MODEL_DIR="${MODEL_DIR:-$PWD/models/bge-m3}"
DATA_PATH="${DATA_PATH:-$PWD/data/quora-duplicates-pair.csv}"
EVAL_DATA_DIR="${EVAL_DATA_DIR:-$PWD/data/mteb}"
OUT_ROOT="${OUT_ROOT:-checkpoints/colab_a100/bge-m3}"
RESULTS_DIR="${RESULTS_DIR:-paper_analysis/colab_a100_bgem3}"
METHODS="${METHODS:-mrl ese spec_mrl flag_mrl}"

# Exact shared paper training configuration (BGE-M3)
EPOCHS="${EPOCHS:-1}"
BATCH_SIZE="${BATCH_SIZE:-64}"
LR="${LR:-2e-5}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.01}"
WARMUP_RATIO="${WARMUP_RATIO:-0.1}"
MAX_LENGTH="${MAX_LENGTH:-256}"
MAX_GRAD_NORM="${MAX_GRAD_NORM:-1.0}"
TEMPERATURE="${TEMPERATURE:-0.05}"
POOLING="${POOLING:-mean}"
MAX_TRAIN_SAMPLES="${MAX_TRAIN_SAMPLES:-150000}"
SEED="${SEED:-42}"
PRECISION="${PRECISION:-bf16}"
NUM_WORKERS="${NUM_WORKERS:-2}"
LOG_EVERY="${LOG_EVERY:-50}"

# NOMAD (FlagMRL-3) canonical hyperparameters
PCA_SAMPLES="${PCA_SAMPLES:-4096}"
LR_U="${LR_U:-0.05}"
LAMBDA_RSD="${LAMBDA_RSD:-1.0}"
RSD_TEMP="${RSD_TEMP:-0.1}"
RETRACTION="${RETRACTION:-newton_schulz}"

# Evaluation & benchmark toggles
RUN_EVAL="${RUN_EVAL:-0}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-512}"
EVAL_MAX_LENGTH="${EVAL_MAX_LENGTH:-256}"
MIPIC_GRAD_CKPT="${MIPIC_GRAD_CKPT:-0}"
SKIP_INFERENCE_BENCH="${SKIP_INFERENCE_BENCH:-0}"
FORCE="${FORCE:-0}"

INF_NUM_TEXTS="${INF_NUM_TEXTS:-20000}"
INF_BATCH_SIZE="${INF_BATCH_SIZE:-128}"
INF_ROUNDS="${INF_ROUNDS:-5}"
HEAD_ROUNDS="${HEAD_ROUNDS:-30}"

echo "=================================================================="
echo "GPU status check:"
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,memory.total,utilization.gpu --format=csv
else
    echo "WARNING: nvidia-smi not found!"
fi
echo "=================================================================="
echo "OUT_ROOT=$OUT_ROOT | RESULTS_DIR=$RESULTS_DIR | PRECISION=$PRECISION | RUN_EVAL=$RUN_EVAL"

if [[ "$MIPIC_GRAD_CKPT" == "1" ]]; then
    echo "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!"
    echo "WARNING: MIPIC_GRAD_CKPT=1 enabled (for A100 40GB fallback)."
    echo "MIPIC time and VRAM will NOT match exact no-ckpt paper config!"
    echo "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!"
fi

method_script() {
    case "$1" in
        mrl)      echo "MRL/train.py" ;;
        ese)      echo "ESE/train.py" ;;
        mipic)    echo "MIPIC/train.py" ;;
        spec_mrl) echo "SpecMRL/train.py" ;;
        flag_mrl) echo "FlagMRL3/train.py" ;;
        *) echo "Unknown method: $1" >&2; exit 1 ;;
    esac
}

for METHOD in $METHODS; do
    SCRIPT="$(method_script "$METHOD")"
    OUT_DIR="$OUT_ROOT/$METHOD"

    if [[ "$FORCE" != "1" && -f "$OUT_DIR/training_summary.json" ]]; then
        echo ">>> [SKIP] $METHOD (training_summary.json exists: $OUT_DIR)"
        continue
    fi

    CMD=(
        "$PYTHON_BIN" -u "$SCRIPT"
        --model_name "$MODEL_DIR"
        --output_dir "$OUT_DIR"
        --data_path "$DATA_PATH"
        --max_train_samples "$MAX_TRAIN_SAMPLES"
        --device cuda
        --precision "$PRECISION"
        --epochs "$EPOCHS"
        --batch_size "$BATCH_SIZE"
        --lr "$LR"
        --weight_decay "$WEIGHT_DECAY"
        --warmup_ratio "$WARMUP_RATIO"
        --max_length "$MAX_LENGTH"
        --max_grad_norm "$MAX_GRAD_NORM"
        --temperature "$TEMPERATURE"
        --pooling "$POOLING"
        --num_workers "$NUM_WORKERS"
        --log_every "$LOG_EVERY"
        --seed "$SEED"
        --run_eval "$RUN_EVAL"
        --eval_data_dir "$EVAL_DATA_DIR"
        --eval_batch_size "$EVAL_BATCH_SIZE"
        --eval_max_length "$EVAL_MAX_LENGTH"
        --eval_splits test
        --eval_languages eng
    )

    if [[ "$METHOD" == "flag_mrl" ]]; then
        CMD+=(
            --u_init pca
            --pca_samples "$PCA_SAMPLES"
            --lr_u "$LR_U"
            --lambda_rsd "$LAMBDA_RSD"
            --rsd_temp "$RSD_TEMP"
            --retraction "$RETRACTION"
        )
    fi

    if [[ "$METHOD" == "mipic" && "$MIPIC_GRAD_CKPT" == "1" ]]; then
        CMD+=(--gradient_checkpointing)
    fi

    echo "=================================================================="
    echo ">>> [TRAIN] BGE-M3 | method=$METHOD | out=$OUT_DIR"
    mkdir -p "$OUT_DIR"
    "${CMD[@]}" 2>&1 | tee "$OUT_DIR/console.log"
done

if [[ "$SKIP_INFERENCE_BENCH" != "1" ]]; then
    echo "=================================================================="
    echo ">>> [INFERENCE BENCH] 20k QuoraRetrieval interleaved + full-epoch summary"
    mkdir -p "$RESULTS_DIR"
    "$PYTHON_BIN" -u analysis/run_efficiency.py \
        --models bgem3 \
        --from_train_root "$OUT_ROOT" \
        --eval_data_dir "$EVAL_DATA_DIR" \
        --inf_num_texts "$INF_NUM_TEXTS" \
        --inf_batch_size "$INF_BATCH_SIZE" \
        --inf_rounds "$INF_ROUNDS" \
        --head_rounds "$HEAD_ROUNDS" \
        --device cuda \
        --seed "$SEED" \
        --output_dir "$RESULTS_DIR" 2>&1 | tee "$RESULTS_DIR/efficiency_console.log"
fi

echo ">>> Done! Summaries saved under: $OUT_ROOT and $RESULTS_DIR"
