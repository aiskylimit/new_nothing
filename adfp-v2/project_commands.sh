source /mnt/local/uvenvs/adfp-v2/bin/activate

export VLLM_WORKER_MULTIPROC_METHOD=spawn

# python test.py

# python step4_train_keo.py \
#   --train_cache cache/Distill-Qwen-7B/fd_cache_train.pt \
#   --val_cache cache/Distill-Qwen-7B/fd_cache_val.pt \
#   --extract_cache cache/Distill-Qwen-7B/teacher_extract_train.pt \
#   --out_dir checkpoints/keo_k64_tau0.10 \
#   --d_model 128 --use_ffn \
#   --k_train 64 --tau 0.10 --delta_reg 1e-3 \
#   --epochs 3 \
#   --batch_size 256 \
#   --log_steps 50 \
#   --attn_impl sdpa \
#   --teacher_model models/DeepSeek-R1-Distill-Qwen-7B \
#   --rollouts_path cache/rollouts_train_deepseek_qwen.jsonl.gz

rm -rf cache/teacher_extract_train_h.pt

# Run 1 (Ablation A): tạo cache mới có cả ||x_t||_2 + h_t, chỉ bật --use_x_norm (~40.6K params)
python step4_train_keo.py \
  --train_cache cache/Distill-Qwen-7B/fd_cache_train.pt \
  --val_cache cache/Distill-Qwen-7B/fd_cache_val.pt \
  --extract_cache cache/teacher_extract_train_h.pt \
  --teacher_model models/DeepSeek-R1-Distill-Qwen-7B \
  --rollouts_path cache/rollouts_train_deepseek_qwen.jsonl.gz \
  --extract_hidden \
  --use_x_norm \
  --out_dir checkpoints/keo_abl_xnorm \
  --k_train 64 --tau 0.10 --delta_reg 1e-3 \
  --epochs 10 --batch_size 256 --lr 2e-3 --log_steps 50

# Run 2 (Ablation B): tái dùng teacher_extract_train_h.pt, bật bottleneck h_t theo FiLM (~107.2K params)
python step4_train_keo.py \
  --train_cache cache/Distill-Qwen-7B/fd_cache_train.pt \
  --val_cache cache/Distill-Qwen-7B/fd_cache_val.pt \
  --extract_cache cache/teacher_extract_train_h.pt \
  --teacher_model models/DeepSeek-R1-Distill-Qwen-7B \
  --rollouts_path cache/rollouts_train_deepseek_qwen.jsonl.gz \
  --use_hidden_state --hidden_bottleneck 16 --hidden_cond_mode film --hidden_dropout 0.1 \
  --out_dir checkpoints/keo_abl_h_film_b16 \
  --k_train 64 --tau 0.10 --delta_reg 1e-3 \
  --epochs 10 --batch_size 256 --lr 2e-3 --log_steps 50

python step4_train_keo.py \
  --train_cache cache/Distill-Qwen-7B/fd_cache_train.pt \
  --val_cache cache/Distill-Qwen-7B/fd_cache_val.pt \
  --extract_cache cache/teacher_extract_train_h.pt \
  --teacher_model models/DeepSeek-R1-Distill-Qwen-7B \
  --rollouts_path cache/rollouts_train_deepseek_qwen.jsonl.gz \
  --use_hidden_state --hidden_bottleneck 16 --hidden_cond_mode add --hidden_dropout 0.1 \
  --out_dir checkpoints/keo_abl_h_film_b16 \
  --k_train 64 --tau 0.10 --delta_reg 1e-3 \
  --epochs 10 --batch_size 256 --lr 2e-3 --log_steps 50

# Run 3 (Ablation A+B): bật cả --use_x_norm và --use_hidden_state (~107.3K params)
python step4_train_keo.py \
  --train_cache cache/Distill-Qwen-7B/fd_cache_train.pt \
  --val_cache cache/Distill-Qwen-7B/fd_cache_val.pt \
  --extract_cache cache/teacher_extract_train_h.pt \
  --teacher_model models/DeepSeek-R1-Distill-Qwen-7B \
  --rollouts_path cache/rollouts_train_deepseek_qwen.jsonl.gz \
  --use_x_norm --use_hidden_state --hidden_bottleneck 16 --hidden_cond_mode film --hidden_dropout 0.1 \
  --out_dir checkpoints/keo_abl_xnorm_h_film_b16 \
  --k_train 64 --tau 0.10 --delta_reg 1e-3 \
  --epochs 10 --batch_size 256 --lr 2e-3 --log_steps 50

python step4_train_keo.py \
  --train_cache cache/Distill-Qwen-7B/fd_cache_train.pt \
  --val_cache cache/Distill-Qwen-7B/fd_cache_val.pt \
  --extract_cache cache/teacher_extract_train_h.pt \
  --teacher_model models/DeepSeek-R1-Distill-Qwen-7B \
  --rollouts_path cache/rollouts_train_deepseek_qwen.jsonl.gz \
  --use_x_norm --use_hidden_state --hidden_bottleneck 16 --hidden_cond_mode add --hidden_dropout 0.1 \
  --out_dir checkpoints/keo_abl_xnorm_h_film_b16 \
  --k_train 64 --tau 0.10 --delta_reg 1e-3 \
  --epochs 10 --batch_size 256 --lr 2e-3 --log_steps 50


# for D in 0.5 0.75 1.0; do
#   GPU_IDS=6,7 DATASET=gsm8k GSM8K_PATH=datasets/gsm8k \
#   STUDENT_MODEL=models/Llama-3.2-3B \
#   KEO_CKPT=checkpoints/keo_k64_tau0.10/keo_best.pt \
#   KEO_GEOM_PATH=cache/teacher_extract_train.pt \
#   DELTA=$D SKIP_STAGE5=1 bash pipeline_keo_adfp.sh
# done

# python stages/stage6_student_gsm8k_eval.py --method-filter keo-adfp

