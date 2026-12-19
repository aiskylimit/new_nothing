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

PYTHON_BIN="${PYTHON_BIN:-python}"
DEVICE="${DEVICE:-cuda}"
PRECISION="${PRECISION:-auto}"
EPOCHS="${EPOCHS:-1}"
BATCH_SIZE="${BATCH_SIZE:-64}"
LR="${LR:-2e-5}"
LR_SCHEDULER_TYPE="${LR_SCHEDULER_TYPE:-cosine}"
MIN_LR="${MIN_LR:-0.0}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.01}"
WARMUP_RATIO="${WARMUP_RATIO:-0.1}"
MAX_LENGTH="${MAX_LENGTH:-256}"
MAX_GRAD_NORM="${MAX_GRAD_NORM:-1.0}"
TEMPERATURE="${TEMPERATURE:-0.05}"
POOLING="${POOLING:-mean}"
BASIS_EPS="${BASIS_EPS:-1e-8}"

U_INIT="${U_INIT:-random}"
PCA_SAMPLES="${PCA_SAMPLES:-4096}"
RETRACTION="${RETRACTION:-newton_schulz}"
LR_U_VALUES="${LR_U_VALUES:-0.05}"
LAMBDA_RSD_VALUES="${LAMBDA_RSD_VALUES:-3.0}"
RSD_TEMP="${RSD_TEMP:-0.1}"

NUM_WORKERS="${NUM_WORKERS:-2}"
LOG_EVERY="${LOG_EVERY:-10}"
SEED="${SEED:-42}"
DATA_PATH="${DATA_PATH:-$PWD/data/quora-duplicates-pair.csv}"
EVAL_DATA_DIR="${EVAL_DATA_DIR:-$PWD/data/mteb}"
MAX_TRAIN_SAMPLES="${MAX_TRAIN_SAMPLES:-150000}"
MODEL_NAME="${MODEL_NAME:-${MRL_MODELS_DIR:-$PWD/models}/bert-base-uncased}"

EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-512}"
EVAL_MAX_LENGTH="${EVAL_MAX_LENGTH:-256}"
RUN_EVAL="${RUN_EVAL:-1}"

TRAIN_ARGS=(
    --model_name "$MODEL_NAME"
    --pooling "$POOLING"
    --data_path "$DATA_PATH"
    --max_train_samples "$MAX_TRAIN_SAMPLES"
    --device "$DEVICE"
    --precision "$PRECISION"
    --epochs "$EPOCHS"
    --batch_size "$BATCH_SIZE"
    --lr "$LR"
    --lr_scheduler_type "$LR_SCHEDULER_TYPE"
    --min_lr "$MIN_LR"
    --weight_decay "$WEIGHT_DECAY"
    --warmup_ratio "$WARMUP_RATIO"
    --max_length "$MAX_LENGTH"
    --max_grad_norm "$MAX_GRAD_NORM"
    --temperature "$TEMPERATURE"
    --u_init "$U_INIT"
    --pca_samples "$PCA_SAMPLES"
    --rsd_temp "$RSD_TEMP"
    --retraction "$RETRACTION"
    --basis_eps "$BASIS_EPS"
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
if [[ -n "${WARMUP_STEPS:-}" ]]; then TRAIN_ARGS+=(--warmup_steps "$WARMUP_STEPS"); fi

SCHEDULER_TAG="$LR_SCHEDULER_TYPE"
if [[ "$LR_SCHEDULER_TYPE" == cosine_with_min_lr ]]; then
    SCHEDULER_TAG="${SCHEDULER_TAG}_min${MIN_LR}"
fi

for LR_U in $LR_U_VALUES; do
    for LAMBDA_RSD in $LAMBDA_RSD_VALUES; do
        LRU_TAG="${LR_U//./p}"
        REG_TAG="rsd${LAMBDA_RSD//./p}_td${RSD_TEMP//./p}"
        OUTPUT_DIR="checkpoints/flag_mrl_3/${MODEL_NAME##*/}/bs${BATCH_SIZE}_lr${LR}_t${TEMPERATURE}_ep${EPOCHS}_s${SEED}_init${U_INIT}_lru${LRU_TAG}_${REG_TAG}_pool${POOLING}_wr${WARMUP_RATIO}_${SCHEDULER_TAG}"

        echo "FlagMRL-3 | model=$MODEL_NAME | u_init=$U_INIT | lr_u=$LR_U | lam_rsd=$LAMBDA_RSD | td=$RSD_TEMP -> $OUTPUT_DIR"
        "$PYTHON_BIN" -u FlagMRL3/train.py \
            "${TRAIN_ARGS[@]}" \
            --output_dir "$OUTPUT_DIR" \
            --lr_u "$LR_U" \
            --lambda_rsd "$LAMBDA_RSD"
    done
done
