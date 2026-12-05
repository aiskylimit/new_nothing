#d
#datasets
--hf-dataset openai/gsm8k /mnt/local/@PROJECT@/adfp/datasets/gsm8k
--hf-dataset OpenAssistant/oasst1 /mnt/local/@PROJECT@/adfp/datasets/oasst1
#models
--hf deepseek-ai/DeepSeek-R1-Distill-Qwen-7B /mnt/local/@PROJECT@/adfp/models/DeepSeek-R1-Distill-Qwen-7B
--hf Qwen/Qwen2.5-3B /mnt/local/@PROJECT@/adfp/models/Qwen2.5-3B
--hf meta-llama/Llama-3.2-3B /mnt/local/@PROJECT@/adfp/models/Llama-3.2-3B

#OS_VDKL
#v1



#2 -f-/mnt/local/aiskylimit_new_nothing/unified-ie/logs/ +a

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

# cd ./unified-ie
# bash ./project_commands.sh

# cd ./adfp
# bash ./project_commands.sh

# cd ./OS_VDKL
# bash ./project_commands.sh
# bash ./project_commands_qwen_coder.sh

# cd ./MRL-text
# bash ./project_commands.sh

# cd ./talas_vlm_embed
# bash ./project_commands.sh

# cd ./OpenED
# bash ./project_commands_26.sh