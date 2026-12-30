#!/usr/bin/env bash
set -euo pipefail

if [[ -f /mnt/local/uvenvs/mrl-text/bin/activate ]]; then
    source /mnt/local/uvenvs/mrl-text/bin/activate
elif [[ -f "$HOME/.venvs/ml-global/bin/activate" ]]; then
    source "$HOME/.venvs/ml-global/bin/activate"
fi
cd "$(dirname "${BASH_SOURCE[0]}")/.."

# Standalone runner for paper re-runs and ablations.
# Leaves scripts/run_main_experiments.sh untouched and writes strictly under checkpoints/paper_runs/.
MODE="${MODE:-all}"                  # main | ablations | sweeps | sweep_lru | sweep_pca | all
CUDA_DEVICE="${CUDA_DEVICE:-0}"
MAIN_GPU="${MAIN_GPU:-$CUDA_DEVICE}"
ABLATION_GPU="${ABLATION_GPU:-$CUDA_DEVICE}"
PYTHON_BIN="${PYTHON_BIN:-python}"
DEVICE="${DEVICE:-cuda}"
PRECISION="${PRECISION:-bf16}"
MODELS_DIR="${MRL_MODELS_DIR:-$PWD/models}"
DATA_PATH="${DATA_PATH:-$PWD/data/quora-duplicates-pair.csv}"
EVAL_DATA_DIR="${EVAL_DATA_DIR:-$PWD/data/mteb}"
OUT_ROOT="${OUT_ROOT:-checkpoints/paper_runs}"
DRY_RUN="${DRY_RUN:-0}"
ONLY_JOB="${ONLY_JOB:-}"
RUN_QWEN_ESE_BF16="${RUN_QWEN_ESE_BF16:-1}"

# Shared training settings (matched with main table)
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
SEED="${SEED:-42}"

# Unified FlagMRL-3 hyperparameters across ALL models (BERT, BGE-M3, Qwen3)
PCA_SAMPLES="${PCA_SAMPLES:-4096}"
PCA_SMALL_N="${PCA_SMALL_N:-1024}"   # Small calibration size N (embeddings): default 1024 (= d)
LR_U="${LR_U:-0.05}"
LAMBDA_RSD="${LAMBDA_RSD:-1.0}"
RSD_TEMP="${RSD_TEMP:-0.1}"
RETRACTION="${RETRACTION:-newton_schulz}"

# Evaluation settings
RUN_EVAL="${RUN_EVAL:-1}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-512}"
EVAL_MAX_LENGTH="${EVAL_MAX_LENGTH:-256}"
EVAL_SPLITS="${EVAL_SPLITS:-test}"
EVAL_LANGUAGES="${EVAL_LANGUAGES:-eng}"

export CUDA_DEVICE_ORDER=PCI_BUS_ID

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
        [[ -f "$out_dir/flagmrl3_config.json" || -f "$out_dir/config.json" ]]
    fi
}

run_job() {
    local gpu="$1"
    local label="$2"
    local script="$3"
    local model_dir="$4"
    local out_dir="$5"
    shift 5

    if [[ -n "$ONLY_JOB" && "$label" != *"$ONLY_JOB"* ]]; then
        return 0
    fi

    if is_done "$out_dir"; then
        echo ">>> [SKIP] $label (already complete: $out_dir)"
        return 0
    fi

    local cmd=(
        "$PYTHON_BIN" -u "$script"
        --model_name "$model_dir"
        --output_dir "$out_dir"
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
        --eval_splits "$EVAL_SPLITS"
        --eval_languages "$EVAL_LANGUAGES"
        "$@"
    )

    echo "=================================================================="
    echo ">>> [RUN] $label | gpu=$gpu | precision=$PRECISION"
    echo "    out=$out_dir"
    if [[ "$DRY_RUN" == "1" ]]; then
        printf '    CUDA_VISIBLE_DEVICES=%s' "$gpu"
        printf ' %q' "${cmd[@]}"
        echo
    else
        mkdir -p "$out_dir"
        CUDA_VISIBLE_DEVICES="$gpu" "${cmd[@]}" 2>&1 | tee "$out_dir/console.log"
    fi
}

run_main_reruns() {
    local gpu="$1"
    local main_root="$OUT_ROOT/main_table"

    # 1. BERT-base FlagMRL-3 (PCA 4096, lambda_rsd=1.0, bf16)
    run_job "$gpu" \
        "main/bert/flag3_pca_rsd1_pca4096" \
        "FlagMRL3/train.py" \
        "$MODELS_DIR/bert-base-uncased" \
        "$main_root/bert-base-uncased/flag3_pca_rsd1_pca4096" \
        --u_init pca \
        --pca_samples "$PCA_SAMPLES" \
        --lr_u "$LR_U" \
        --lambda_rsd "$LAMBDA_RSD" \
        --rsd_temp "$RSD_TEMP" \
        --retraction "$RETRACTION"

    # 2. Qwen3-0.6B FlagMRL-3 (PCA 4096, lambda_rsd=1.0, bf16)
    run_job "$gpu" \
        "main/qwen3/flag3_pca_rsd1_pca4096" \
        "FlagMRL3/train.py" \
        "$MODELS_DIR/Qwen3-Embedding-0.6B" \
        "$main_root/Qwen3-Embedding-0.6B/flag3_pca_rsd1_pca4096" \
        --u_init pca \
        --pca_samples "$PCA_SAMPLES" \
        --lr_u "$LR_U" \
        --lambda_rsd "$LAMBDA_RSD" \
        --rsd_temp "$RSD_TEMP" \
        --retraction "$RETRACTION"

    # 3. Qwen3-0.6B Vanilla MRL (forced bf16 for fair comparison & 0 skipped steps)
    run_job "$gpu" \
        "main/qwen3/mrl_bf16" \
        "MRL/train.py" \
        "$MODELS_DIR/Qwen3-Embedding-0.6B" \
        "$main_root/Qwen3-Embedding-0.6B/mrl_bf16"

    # 4. (Optional) Qwen3-0.6B ESE (forced bf16)
    if [[ "$RUN_QWEN_ESE_BF16" == "1" ]]; then
        run_job "$gpu" \
            "main/qwen3/ese_bf16" \
            "ESE/train.py" \
            "$MODELS_DIR/Qwen3-Embedding-0.6B" \
            "$main_root/Qwen3-Embedding-0.6B/ese_bf16"
    fi
}

run_ablations() {
    local gpu="$1"
    local abl_root="$OUT_ROOT/ablations/bge-m3"
    local bgem3_dir="$MODELS_DIR/bge-m3"

    # Component Ablation (a): w/o Flag-RSGD (Static PCA + RSD)
    run_job "$gpu" \
        "ablation/bgem3/comp_static_pca_rsd1" \
        "FlagMRL3/train.py" \
        "$bgem3_dir" \
        "$abl_root/comp_static_pca_rsd1" \
        --u_init pca \
        --pca_samples "$PCA_SAMPLES" \
        --lr_u 0.0 \
        --lambda_rsd "$LAMBDA_RSD" \
        --rsd_temp "$RSD_TEMP" \
        --retraction "$RETRACTION"

    # Component Ablation (a): w/o Flag Basis (Vanilla MRL + RSD)
    run_job "$gpu" \
        "ablation/bgem3/comp_mrl_rsd1" \
        "FlagMRL3/train.py" \
        "$bgem3_dir" \
        "$abl_root/comp_mrl_rsd1" \
        --u_init identity \
        --lr_u 0.0 \
        --lambda_rsd "$LAMBDA_RSD" \
        --rsd_temp "$RSD_TEMP" \
        --retraction "$RETRACTION"

    # Component Ablation (a): Vanilla MRL + Static U_PCA (w/o CSD, w/o Flag-RSGD)
    run_job "$gpu" \
        "ablation/bgem3/comp_static_pca_rsd0" \
        "FlagMRL3/train.py" \
        "$bgem3_dir" \
        "$abl_root/comp_static_pca_rsd0" \
        --u_init pca \
        --pca_samples "$PCA_SAMPLES" \
        --lr_u 0.0 \
        --lambda_rsd 0.0 \
        --rsd_temp "$RSD_TEMP" \
        --retraction "$RETRACTION"

    # Initialization Ablation (b): u_init=identity
    run_job "$gpu" \
        "ablation/bgem3/init_identity_rsd1" \
        "FlagMRL3/train.py" \
        "$bgem3_dir" \
        "$abl_root/init_identity_rsd1" \
        --u_init identity \
        --lr_u "$LR_U" \
        --lambda_rsd "$LAMBDA_RSD" \
        --rsd_temp "$RSD_TEMP" \
        --retraction "$RETRACTION"

    # Initialization Ablation (b): u_init=random (Haar)
    run_job "$gpu" \
        "ablation/bgem3/init_random_rsd1" \
        "FlagMRL3/train.py" \
        "$bgem3_dir" \
        "$abl_root/init_random_rsd1" \
        --u_init random \
        --lr_u "$LR_U" \
        --lambda_rsd "$LAMBDA_RSD" \
        --rsd_temp "$RSD_TEMP" \
        --retraction "$RETRACTION"
}

run_sweep_lru() {
    local gpu="$1"
    local abl_root="$OUT_ROOT/ablations/bge-m3"
    local bgem3_dir="$MODELS_DIR/bge-m3"

    # Hyperparam Sweep: eta_U in {0.01, 0.1, 0.2} (reuses 0.0=comp_static_pca_rsd1 and 0.05=flag_mrl_full)
    for lru in 0.01 0.1 0.2; do
        local tag="${lru//./p}"
        run_job "$gpu" \
            "ablation/bgem3/sweep_lru_${tag}" \
            "FlagMRL3/train.py" \
            "$bgem3_dir" \
            "$abl_root/sweep_lru_${tag}" \
            --u_init pca \
            --pca_samples "$PCA_SAMPLES" \
            --lr_u "$lru" \
            --lambda_rsd "$LAMBDA_RSD" \
            --rsd_temp "$RSD_TEMP" \
            --retraction "$RETRACTION"
    done
}

run_sweep_pca() {
    local gpu="$1"
    local abl_root="$OUT_ROOT/ablations/bge-m3"
    local bgem3_dir="$MODELS_DIR/bge-m3"

    if ! [[ "$PCA_SMALL_N" =~ ^[0-9]+$ ]] || (( PCA_SMALL_N < 128 || PCA_SMALL_N % 128 != 0 )); then
        echo "ERROR: PCA_SMALL_N must be a positive multiple of 128 (e.g. 512 or 1024), got '$PCA_SMALL_N'." >&2
        exit 1
    fi

    # Hyperparam Sweep: calibration embeddings N in {PCA_SMALL_N, 2048, 16384} (reuses N=8192=flag_mrl_full).
    # FlagMRL3/train.py takes --pca_samples as max_pairs, and calibrate_pca_basis collects 2 embeddings per pair.
    for n_emb in "$PCA_SMALL_N" 2048 16384; do
        local n_pairs=$(( n_emb / 2 ))
        run_job "$gpu" \
            "ablation/bgem3/sweep_pca_n${n_emb}" \
            "FlagMRL3/train.py" \
            "$bgem3_dir" \
            "$abl_root/sweep_pca_n${n_emb}" \
            --u_init pca \
            --pca_samples "$n_pairs" \
            --lr_u "$LR_U" \
            --lambda_rsd "$LAMBDA_RSD" \
            --rsd_temp "$RSD_TEMP" \
            --retraction "$RETRACTION"
    done
}

run_sweeps() {
    local gpu="$1"
    run_sweep_lru "$gpu"
    run_sweep_pca "$gpu"
}

case "$MODE" in
    main)
        run_main_reruns "$MAIN_GPU"
        ;;
    ablations)
        run_ablations "$ABLATION_GPU"
        ;;
    sweeps)
        run_sweeps "$ABLATION_GPU"
        ;;
    sweep_lru)
        run_sweep_lru "$ABLATION_GPU"
        ;;
    sweep_pca)
        run_sweep_pca "$ABLATION_GPU"
        ;;
    all)
        if [[ "$MAIN_GPU" != "$ABLATION_GPU" ]]; then
            echo ">>> Launching MODE=main (GPU $MAIN_GPU) and MODE=ablations (GPU $ABLATION_GPU) in parallel"
            run_main_reruns "$MAIN_GPU" &
            pid_main=$!
            run_ablations "$ABLATION_GPU" &
            pid_abl=$!
            wait "$pid_main"
            wait "$pid_abl"
        else
            run_main_reruns "$CUDA_DEVICE"
            run_ablations "$CUDA_DEVICE"
        fi
        ;;
    *)
        echo "Unsupported MODE='$MODE'. Use: main | ablations | sweeps | sweep_lru | sweep_pca | all" >&2
        exit 1
        ;;
esac

echo ">>> Done: MODE=$MODE (output root: $OUT_ROOT)"
