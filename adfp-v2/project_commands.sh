source /mnt/local/uvenvs/adfp-v2/bin/activate

export VLLM_WORKER_MULTIPROC_METHOD=spawn

# python step4_train_keo.py \
#   --train_cache cache/Distill-Qwen-7B/fd_cache_train.pt \
#   --val_cache cache/Distill-Qwen-7B/fd_cache_val.pt \
#   --extract_cache cache/Distill-Qwen-7B/teacher_extract_train.pt \
#   --out_dir checkpoints/keo_k64_tau0.10 \
#   --k_train 64 \
#   --tau 0.10 \
#   --epochs 30 \
#   --batch_size 256 \
#   --log_steps 10 \
#   --attn_impl sdpa \
#   --teacher_model models/DeepSeek-R1-Distill-Qwen-7B \
#   --rollouts_path cache/rollouts_train_deepseek_qwen.jsonl.gz

# Quét thanh trượt cường độ liên tục từ đúng 1 checkpoint (vẽ đường Pareto trên GSM8K hoặc OASST1)
for D in 0.5 0.75 1.0; do
  GPU_IDS=6,7 DATASET=gsm8k \
  STUDENT_MODEL=models/Llama-3.2-3B \
  KEO_CKPT=checkpoints/keo_k64_tau0.10/keo_best.pt \
  KEO_GEOM_PATH=cache/teacher_extract_train.pt \
  DELTA=$D SKIP_STAGE5=1 bash pipeline_keo_adfp.sh
done

# python stages/stage6_student_gsm8k_eval.py --method-filter keo-adfp

