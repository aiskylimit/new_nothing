#!/bin/bash
set -euo pipefail

# ----------------------------------------------------------------------------
# 4-GPU parallel sweep for Shrinkage LoRA-ADFP (EPOCHS=1) + comparison vs ADS
# Default layout on 4 GPUs (0,1,2,3):
#   - GPUs 0,1 -> OASST1 (round-robin LAMBDAS, both Qwen & Llama students)
#   - GPUs 2,3 -> GSM8K  (round-robin LAMBDAS, both Qwen & Llama students)
# ----------------------------------------------------------------------------

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}${ROOT_DIR}"
export PYTORCH_ALLOC_CONF="expandable_segments:True"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"
export HF_HUB_DISABLE_TELEMETRY="${HF_HUB_DISABLE_TELEMETRY:-1}"
export DO_NOT_TRACK="${DO_NOT_TRACK:-1}"

GPU_IDS="${GPU_IDS:-0,1,2,3}"
IFS=',' read -r -a gpu_arr <<< "$GPU_IDS"
NUM_GPUS="${#gpu_arr[@]}"
if [[ "$NUM_GPUS" -eq 0 ]]; then
    echo "GPU_IDS must not be empty" >&2
    exit 1
fi

EXP_ROOT="${EXP_ROOT:-${ROOT_DIR}/experiments}"
EPOCHS="${EPOCHS:-1}"
DATASETS="${DATASETS:-oasst1 gsm8k}"
STUDENTS="${STUDENTS:-models/Qwen2.5-3B models/Llama-3.2-3B}"
LAMBDAS="${LAMBDAS:-16 64 128 192}"

TEACHER_MODEL="${TEACHER_MODEL:-models/DeepSeek-R1-Distill-Qwen-7B}"
PROXY_MODEL="${PROXY_MODEL:-models/Qwen2.5-3B}"
GSM8K_PATH="${GSM8K_PATH:-datasets/gsm8k}"
OASST1_RAW_PATH="${OASST1_RAW_PATH:-datasets/oasst1}"

LORA_ADS_TOPK="${LORA_ADS_TOPK:-64}"
LORA_ADS_ALPHA="${LORA_ADS_ALPHA:-0.8}"
LORA_ADS_NORMALIZE="${LORA_ADS_NORMALIZE:-1}"
LORA_ADS_WEIGHT_SOURCE="${LORA_ADS_WEIGHT_SOURCE:-proxy}"
LORA_ADS_TOPK_MODE="${LORA_ADS_TOPK_MODE:-split}"
STAGE1_BATCH="${STAGE1_BATCH:-512}"
LEARNING_RATE="${LEARNING_RATE:-1e-4}"

read -r -a dataset_arr <<< "$DATASETS"
read -r -a student_arr <<< "$STUDENTS"
read -r -a lambda_arr <<< "$LAMBDAS"

NUM_DATASETS="${#dataset_arr[@]}"
if [[ "$NUM_DATASETS" -eq 0 ]]; then
    echo "DATASETS must not be empty" >&2
    exit 1
fi

# Build per-worker (gpu_id, dataset, shard_idx, num_shards_for_dataset) assignments.
# When NUM_GPUS >= NUM_DATASETS, partition GPUs evenly across datasets;
# otherwise assign all GPUs to iterate all datasets with disjoint lambda shards.
pids=()

run_worker() {
    local gpu_id="$1"
    local ds="$2"
    local shard_idx="$3"
    local num_shards="$4"

    local assigned_lams=()
    for li in "${!lambda_arr[@]}"; do
        if (( li % num_shards == shard_idx )); then
            assigned_lams+=("${lambda_arr[$li]}")
        fi
    done

    if [[ "${#assigned_lams[@]}" -eq 0 ]]; then
        return 0
    fi

    echo "[Worker GPU=${gpu_id}] dataset=${ds} | lambdas=(${assigned_lams[*]}) | students=(${student_arr[*]})"
    for lam in "${assigned_lams[@]}"; do
        for stu in "${student_arr[@]}"; do
            GPU_IDS="$gpu_id" \
            EXP_ROOT="$EXP_ROOT" \
            DATASET="$ds" \
            EPOCHS="$EPOCHS" \
            LAMBDA="$lam" \
            STUDENT_MODEL="$stu" \
            TEACHER_MODEL="$TEACHER_MODEL" \
            PROXY_MODEL="$PROXY_MODEL" \
            GSM8K_PATH="$GSM8K_PATH" \
            OASST1_RAW_PATH="$OASST1_RAW_PATH" \
            LORA_ADS_TOPK="$LORA_ADS_TOPK" \
            LORA_ADS_ALPHA="$LORA_ADS_ALPHA" \
            LORA_ADS_NORMALIZE="$LORA_ADS_NORMALIZE" \
            LORA_ADS_WEIGHT_SOURCE="$LORA_ADS_WEIGHT_SOURCE" \
            LORA_ADS_TOPK_MODE="$LORA_ADS_TOPK_MODE" \
            STAGE1_BATCH="$STAGE1_BATCH" \
            LEARNING_RATE="$LEARNING_RATE" \
            SKIP_STAGE5=1 \
            bash "${ROOT_DIR}/pipeline_lora_ads.sh"
        done
    done
}

if (( NUM_GPUS >= NUM_DATASETS )); then
    # Group GPUs by ds_idx = gpu_idx % NUM_DATASETS (for 4 GPUs & 2 datasets: [0,2] -> ds0, [1,3] -> ds1, or contiguous blocks)
    for ds_idx in "${!dataset_arr[@]}"; do
        ds="${dataset_arr[$ds_idx]}"
        ds_gpus=()
        for gi in "${!gpu_arr[@]}"; do
            block=$(( (gi * NUM_DATASETS) / NUM_GPUS ))
            if (( block == ds_idx )); then
                ds_gpus+=("${gpu_arr[$gi]// /}")
            fi
        done
        n_ds_gpus="${#ds_gpus[@]}"
        for s_idx in "${!ds_gpus[@]}"; do
            run_worker "${ds_gpus[$s_idx]}" "$ds" "$s_idx" "$n_ds_gpus" &
            pids+=("$!")
        done
    done
else
    for gi in "${!gpu_arr[@]}"; do
        gpu_id="${gpu_arr[$gi]// /}"
        (
            for ds in "${dataset_arr[@]}"; do
                run_worker "$gpu_id" "$ds" "$gi" "$NUM_GPUS"
            done
        ) &
        pids+=("$!")
    done
fi

status=0
for pid in "${pids[@]}"; do
    if ! wait "$pid"; then
        status=1
    fi
done
if [[ "$status" -ne 0 ]]; then
    echo "[run-lora-ads-4gpu] One or more GPU workers failed." >&2
    exit "$status"
fi

# Refresh Stage 5 plots, collect summary.csv, and run LoRA-ADFP vs ADFP comparison
for ds in "${dataset_arr[@]}"; do
    for exp_dir in "${EXP_ROOT%/}"/*_"${ds}"_n*; do
        [[ -d "$exp_dir" ]] || continue
        for stu in "${student_arr[@]}"; do
            stu_tag=$(python3 -c "from config import ExperimentLayout; print(ExperimentLayout._abbrev('${stu}'))")
            python "${ROOT_DIR}/stages/stage5_plotting.py" \
                --exp-dir "$exp_dir" \
                --student-tag "$stu_tag" \
                --epochs "$EPOCHS" \
                --variants open_unsupervised closed_unsupervised || true
        done
    done
done

python "${ROOT_DIR}/collect_eval_results.py" --exp-root "$EXP_ROOT" --include-figures
python "${ROOT_DIR}/diagnostics/compare_lora_ads_vs_ads.py" \
    --exp-root "$EXP_ROOT" \
    --epochs "$EPOCHS"
