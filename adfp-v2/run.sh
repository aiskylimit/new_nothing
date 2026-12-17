export CUDA_VISIBLE_DEVICES=0

# CUDA_VISIBLE_DEVICES=0 python step1_rollout_vllm.py   --teacher_model Qwen/Qwen3-8B   --source_jsonl cache/rollouts_train_deepseek.jsonl.gz   --out_path cache/rollouts_train_qwen3.jsonl.gz   --temperature 0.6   --top_p 0.95   --top_k 20   --min_p 0.0   --max_tokens 1024   --tp_size 1

# CUDA_VISIBLE_DEVICES=0 python step1_rollout_vllm.py \
#   --teacher_model deepseek-ai/DeepSeek-R1-Distill-Qwen-7B \
#   --source_jsonl cache/rollouts_train_deepseek.jsonl.gz \
#   --out_path cache/rollouts_train_deepseek_qwen.jsonl.gz \
#   --temperature 0.7   --top_p 0.95  --max_tokens 1024   --tp_size 1 \
#   --resume --no_filter

# echo "step 2"
# CUDA_VISIBLE_DEVICES=0 python step2_extract_meta_topk.py \
#   --rollouts_path cache/rollouts_train_deepseek.jsonl.gz \
#   --teacher_model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
#   --out_dir cache/Distill-Llama-8B \
#   --k_cache 256 \
#   --attn_impl sdpa

# CUDA_VISIBLE_DEVICES=0 python step2_extract_meta_topk.py \
#   --rollouts_path cache/rollouts_train_deepseek_qwen.jsonl.gz \
#   --teacher_model deepseek-ai/DeepSeek-R1-Distill-Qwen-7B \
#   --out_dir cache/Distill-Qwen-7B \
#   --k_cache 256 \
#   --attn_impl sdpa

# CUDA_VISIBLE_DEVICES=0 python step2_extract_meta_topk.py \
#   --rollouts_path cache/rollouts_train_qwen3.jsonl.gz \
#   --teacher_model Qwen/Qwen3-8B \
#   --out_dir cache/qwen3 \
#   --k_cache 256 \
#   --attn_impl sdpa


# # 1) Train 8 LoRA (mỗi LoRA 1k mẫu ngẫu nhiên từ rollouts_train_10k; 4x 1ep + 4x 3ep, eff_bs=16)
# CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 train_proxy_lora_bank.py \
#   --proxy_model Qwen/Qwen2.5-3B \
#   --data_path cache/rollouts_train_deepseek_qwen.jsonl.gz \
#   --out_dir checkpoints/qwen2.5-3b_bank \
#   --samples_per_lora 1000 \
#   --epochs_schedule 1,1,1,1,3,3,3,3 \
#   --ranks_schedule 64,64,128,128,64,64,128,128 \
#   --batch_size 4 \
#   --grad_accum 4 \
#   --attn_impl sdpa --resume

# CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 train_proxy_lora_bank.py \
#   --proxy_model Qwen/Qwen2.5-3B \
#   --data_path cache/rollouts_train_qwen3.jsonl.gz \
#   --out_dir checkpoints/qwen2.5-3b-tqwen3_bank \
#   --samples_per_lora 1000 \
#   --epochs_schedule 1,1,1,1,3,3,3,3 \
#   --ranks_schedule 64,64,128,128,64,64,128,128 \
#   --batch_size 4 \
#   --grad_accum 4 \
#   --attn_impl sdpa --resume

# 2) Tính delta_exact (tự động gán 1 LoRA OOB / vị trí, fp32 không TF32, nén int16 ~5.25 MB)
CUDA_VISIBLE_DEVICES=0 PYTORCH_ALLOC_CONF=expandable_segments:True torchrun --nproc_per_node=1 step3_build_fd_cache.py \
  --meta_path ./cache/Distill-Qwen-7B/meta_topk_train.pt \
  --out_path cache/Distill-Qwen-7B/fd_cache_train.pt \
  --proxy_model Qwen/Qwen2.5-3B \
  --lora_bank_dir checkpoints/qwen2.5-3b_bank \
  --proxy_dtype fp32 \
  --fd_eps 1e-3 \
  --fd_mode central \
  --grad_ckpt_min_len 1200 \
  --attn_impl sdpa \
  --quant int16

# CUDA_VISIBLE_DEVICES=0 PYTORCH_ALLOC_CONF=expandable_segments:True torchrun --nproc_per_node=1 step3_build_fd_cache.py \
#   --meta_path ./cache/Distill-Qwen-7B/meta_topk_val.pt \
#   --out_path cache/Distill-Qwen-7B/fd_cache_val.pt \
#   --proxy_model Qwen/Qwen2.5-3B \
#   --lora_bank_dir checkpoints/qwen2.5-3b_bank \
#   --proxy_dtype fp32 \
#   --fd_eps 1e-3 \
#   --fd_mode central \
#   --grad_ckpt_min_len 1200 \
#   --attn_impl sdpa \
#   --quant int16

