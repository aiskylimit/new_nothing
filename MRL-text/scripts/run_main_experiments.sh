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
PRECISION="${PRECISION:-auto}"
MODELS_DIR="${MRL_MODELS_DIR:-$PWD/models}"
DATA_PATH="${DATA_PATH:-$PWD/data/quora-duplicates-pair.csv}"
EVAL_DATA_DIR="${EVAL_DATA_DIR:-$PWD/data/mteb}"
OUT_ROOT="${OUT_ROOT:-checkpoints/main_table}"

# Single target model (bert | bgem3 | qwen3 | local path) and methods
MODEL="${MODEL:-bert}"
METHODS="${METHODS:-mrl ese mipic spec_mrl flag3_random flag3_pca}"
SEEDS="${SEEDS:-42}"

# Shared training settings across all baselines and FlagMRL-3
EPOCHS="${EPOCHS:-1}"
BATCH_SIZE="${BATCH_SIZE:-64}"
LR="${LR:-2e-5}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.01}"
WARMUP_RATIO="${WARMUP_RATIO:-0.1}"
MAX_LENGTH="${MAX_LENGTH:-256}"
TEMPERATURE="${TEMPERATURE:-0.05}"
POOLING="${POOLING:-mean}"
MAX_TRAIN_SAMPLES="${MAX_TRAIN_SAMPLES:-150000}"
NUM_WORKERS="${NUM_WORKERS:-2}"
LOG_EVERY="${LOG_EVERY:-10}"

# FlagMRL-3 hyperparameters (fixed across all models)
PCA_MULT="${PCA_MULT:-4}"
LR_U="${LR_U:-0.05}"
LAMBDA_RSD="${LAMBDA_RSD:-3.0}"
RSD_TEMP="${RSD_TEMP:-0.1}"
RETRACTION="${RETRACTION:-newton_schulz}"

# Evaluation settings
RUN_EVAL="${RUN_EVAL:-1}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-512}"
EVAL_MAX_LENGTH="${EVAL_MAX_LENGTH:-256}"
DRY_RUN="${DRY_RUN:-0}"

resolve_model_dir() {
    case "$1" in
        bert)  echo "$MODELS_DIR/bert-base-uncased" ;;
        bgem3) echo "$MODELS_DIR/bge-m3" ;;
        qwen3) echo "$MODELS_DIR/Qwen3-Embedding-0.6B" ;;
        *)     echo "$1" ;;
    esac
}

resolve_model_dim() {
    local model_dir="$1"
    if [[ -f "$model_dir/config.json" ]]; then
        "$PYTHON_BIN" -c 'import json, sys; print(json.load(open(sys.argv[1]))["hidden_size"])' "$model_dir/config.json"
    else
        case "${model_dir##*/}" in
            bert-base-uncased) echo 768 ;;
            bge-m3|Qwen3-Embedding-0.6B) echo 1024 ;;
            *) echo "Cannot determine hidden_size for $model_dir" >&2; exit 1 ;;
        esac
    fi
}

method_script() {
    case "$1" in
        mrl)                      echo "MRL/train.py" ;;
        ese)                      echo "ESE/train.py" ;;
        mipic)                    echo "MIPIC/train.py" ;;
        spec_mrl)                 echo "SpecMRL/train.py" ;;
        flag3_random|flag3_pca)   echo "FlagMRL3/train.py" ;;
        *) echo "Unknown method: $1" >&2; exit 1 ;;
    esac
}

is_done() {
    local out_dir="$1"
    if [[ "$RUN_EVAL" == "1" ]]; then
        local res_file=""
        if [[ -f "$out_dir/result.json" ]]; then
            res_file="$out_dir/result.json"
        elif [[ -f "$out_dir/eval/result.json" ]]; then
            res_file="$out_dir/eval/result.json"
        else
            return 1
        fi
        "$PYTHON_BIN" -c '
import json, sys
try:
    data = json.load(open(sys.argv[1], encoding="utf-8"))
except Exception:
    sys.exit(1)
sys.exit(0 if data.get("status") == "complete" else 1)
' "$res_file"
    else
        [[ -f "$out_dir/flagmrl3_config.json" || -f "$out_dir/spec_config.json" || -d "$out_dir/encoder" || -f "$out_dir/config.json" ]]
    fi
}

MODEL_NAME="$(resolve_model_dir "$MODEL")"
MODEL_DIM="$(resolve_model_dim "$MODEL_NAME")"
PCA_SAMPLES=$((PCA_MULT * MODEL_DIM))

for SEED in $SEEDS; do
    for METHOD in $METHODS; do
        SCRIPT="$(method_script "$METHOD")"
        OUT_DIR="$OUT_ROOT/${MODEL_NAME##*/}/n${MAX_TRAIN_SAMPLES}_ep${EPOCHS}_s${SEED}/${METHOD}"

        if is_done "$OUT_DIR"; then
            echo ">>> [SKIP] $MODEL | s$SEED | $METHOD (already done: $OUT_DIR)"
            continue
        fi

        CMD=(
            "$PYTHON_BIN" -u "$SCRIPT"
            --model_name "$MODEL_NAME"
            --output_dir "$OUT_DIR"
            --data_path "$DATA_PATH"
            --max_train_samples "$MAX_TRAIN_SAMPLES"
            --device "$DEVICE"
            --precision "$PRECISION"
            --epochs "$EPOCHS"
            --batch_size "$BATCH_SIZE"
            --lr "$LR"
            --weight_decay "$WEIGHT_DECAY"
            --warmup_ratio "$WARMUP_RATIO"
            --max_length "$MAX_LENGTH"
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

        if [[ "$METHOD" == "flag3_random" ]]; then
            CMD+=(
                --u_init random
                --lr_u "$LR_U"
                --lambda_rsd "$LAMBDA_RSD"
                --rsd_temp "$RSD_TEMP"
                --retraction "$RETRACTION"
            )
        elif [[ "$METHOD" == "flag3_pca" ]]; then
            CMD+=(
                --u_init pca
                --pca_samples "$PCA_SAMPLES"
                --lr_u "$LR_U"
                --lambda_rsd "$LAMBDA_RSD"
                --rsd_temp "$RSD_TEMP"
                --retraction "$RETRACTION"
            )
        fi

        echo "=================================================================="
        echo ">>> [RUN] model=${MODEL_NAME##*/} (d=$MODEL_DIM) | seed=$SEED | method=$METHOD"
        if [[ "$METHOD" == "flag3_pca" ]]; then
            echo "    u_init=pca | pca_samples=$PCA_SAMPLES (${PCA_MULT}x${MODEL_DIM}) | lr_u=$LR_U | lam_rsd=$LAMBDA_RSD | td=$RSD_TEMP"
        fi
        echo "    out=$OUT_DIR"

        if [[ "$DRY_RUN" == "1" ]]; then
            printf '    %q' "${CMD[@]}"
            echo
        else
            mkdir -p "$OUT_DIR"
            "${CMD[@]}" 2>&1 | tee "$OUT_DIR/console.log"
        fi
    done
done
