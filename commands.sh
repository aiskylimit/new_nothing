#d
#datasets
--url https://huggingface.co/datasets/datht/unified-ie/resolve/main/processed_data.zip /mnt/local/@PROJECT@/unified-ie
--url https://huggingface.co/datasets/datht/unified-ie/resolve/main/mt_v2.zip /mnt/local/@PROJECT@/unified-ie
--url https://huggingface.co/datasets/datht/unified-ie/resolve/main/specific_domain.zip /mnt/local/@PROJECT@/unified-ie
--url https://huggingface.co/datasets/datht/unified-ie/resolve/main/vietnamese.zip /mnt/local/@PROJECT@/unified-ie
#models
--hf Qwen/Qwen3-0.6B /mnt/local/@PROJECT@/unified-ie/models/Qwen3-0.6B
--hf Qwen/Qwen3-4B-Instruct-2507 /mnt/local/@PROJECT@/unified-ie/models/Qwen3-4B-Instruct-2507

#unified
#v1


#2 -f-/mnt/local/aiskylimit_new_nothing/talas_vlm_embed/MMEB-evaloutputs-json-v2/ +a
#2 -f-/mnt/local/aiskylimit_new_nothing/unified-ie/logs/ +a
#2 -f-/mnt/local/aiskylimit_new_nothing/SElOT/results/logs/ +a
#2 -f-/mnt/local/aiskylimit_new_nothing/MRL-text/checkpoints/mrl/bge-m3/bs128_lr2e-5_t0.05_ep1_s42/mteb_epoch_1/ +a
#2 -f-/mnt/local/aiskylimit_new_nothing/OpenED/logs/p26_logs.tar.gz +a

# sleep 2
# kill -9 $(nvidia-smi -i 0,1,2,3 --query-compute-apps=pid --format=csv,noheader)
nvidia-smi


export PATH=/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export NCCL_DEBUG=WARN


# CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python ./cred/multi_gpu_v2.py


# cd ./cred
# bash ./project_commands.sh

# cd ./multi-mode-distill
# bash ./eval_rivad.sh
# bash ./project_commands.sh

# cd ./VLM_Embed_Gvendi
# bash ./project_commands.sh

cd ./unified-ie
bash ./project_commands.sh

# cd VLM_Distillation-main
# bash ./script_train/benchmark_qwen2_teacher_7b_fastvlm_student_05b_4gpu.sh
# bash ./project_commands_eval_qwen25vl_7b_gpu7.sh
# bash ./project_commands.sh
# bash ./project_commands_collect_eval_summary.sh
# bash ./project_commands_eval_base_model_1.sh

# cd ./SElOT
# bash ./project_commands.sh

# cd ./MRL-text
# bash ./project_commands.sh

# cd ./talas_vlm_embed
# bash ./project_commands.sh

# cd ./OpenED
# bash ./project_commands_26.sh