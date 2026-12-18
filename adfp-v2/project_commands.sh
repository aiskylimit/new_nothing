source /mnt/local/uvenvs/adfp-v2/bin/activate

export VLLM_WORKER_MULTIPROC_METHOD=spawn

# python test.py

# CUDA_VISIBLE_DEVICES=6,7 python step4_train_keo.py \
#   --train_cache cache/Distill-Qwen-7B/fd_cache_train.pt \
#   --val_cache cache/Distill-Qwen-7B/fd_cache_val.pt \
#   --extract_cache cache/Distill-Qwen-7B/teacher_extract_train.pt \
#   --out_dir checkpoints/keo_k64_tau0.10 \
#   --d_model 96 --use_ffn \
#   --k_train 64 --tau 0.2 --delta_reg 1e-3 \
#   --epochs 10 --lr 2e-4\
#   --batch_size 128 \
#   --log_steps 50 \
#   --attn_impl sdpa \
#   --teacher_model models/DeepSeek-R1-Distill-Qwen-7B \
#   --rollouts_path cache/rollouts_train_deepseek_qwen.jsonl.gz


DELTAS=(0.5 0.75 1.0 1.25 1.5)
GPUS=(6 7)
LOG_DIR="logs/keo_k64_tau0.10"
mkdir -p "$LOG_DIR"

PIDS=()
cleanup() {
  for pid in "${PIDS[@]:-}"; do
    kill "$pid" 2>/dev/null || true
  done
}
trap cleanup INT TERM

for g_idx in "${!GPUS[@]}"; do
  GPU="${GPUS[$g_idx]}"
  (
    set -euo pipefail
    for (( i=g_idx; i<${#DELTAS[@]}; i+=${#GPUS[@]} )); do
      D="${DELTAS[$i]}"
      echo "[GPU ${GPU}] Starting DELTA=${D} -> ${LOG_DIR}/delta_${D}.log"
      GPU_IDS="${GPU}" DATASET=gsm8k GSM8K_PATH=datasets/gsm8k \
      STUDENT_MODEL=models/Llama-3.2-3B \
      KEO_CKPT=checkpoints/keo_k64_tau0.10/keo_best.pt \
      KEO_GEOM_PATH=cache/teacher_extract_train.pt \
      DELTA="$D" SKIP_STAGE5=1 bash pipeline_keo_adfp.sh \
        > "${LOG_DIR}/delta_${D}.log" 2>&1
      echo "[GPU ${GPU}] Finished DELTA=${D}"
    done
  ) &
  PIDS+=($!)
done

FAIL=0
for pid in "${PIDS[@]}"; do
  if ! wait "$pid"; then
    FAIL=1
  fi
done
exit "$FAIL"

# python stages/stage6_student_gsm8k_eval.py --method-filter keo-adfp

