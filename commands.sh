#d
#models
--hf MiniLLM/teacher-gpt2-1.5B /mnt/local/@PROJECT@/os_vdkl/models/teacher-gpt2-1.5B
--hf MiniLLM/init-gpt2-120M /mnt/local/@PROJECT@/os_vdkl/models/init-gpt2-120M
--hf openai-community/gpt2 /mnt/local/@PROJECT@/os_vdkl/models/gpt2-base
--hf Qwen/Qwen2.5-Coder-7B-Instruct /mnt/local/@PROJECT@/os_vdkl_qwen_coder/models/Qwen2.5-Coder-7B-Instruct
--hf Qwen/Qwen2.5-Coder-1.5B-Instruct /mnt/local/@PROJECT@/os_vdkl_qwen_coder/models/Qwen2.5-Coder-1.5B-Instruct
#datasets
--hf-dataset MiniLLM/dolly-processed /mnt/local/@PROJECT@/os_vdkl/processed_data/dolly
--hf-dataset MiniLLM/openwebtext-processed /mnt/local/@PROJECT@/os_vdkl/processed_data/openwebtext/gpt2/512/10M
--hf-dataset MiniLLM/dolly /mnt/local/@PROJECT@/os_vdkl/data/dolly
--hf-dataset MiniLLM/self-inst /mnt/local/@PROJECT@/os_vdkl/data/self-inst
--hf-dataset MiniLLM/Vicuna /mnt/local/@PROJECT@/os_vdkl/data/vicuna
--hf-dataset MiniLLM/sinst /mnt/local/@PROJECT@/os_vdkl/data/sinst
--hf-dataset MiniLLM/uinst /mnt/local/@PROJECT@/os_vdkl/data/uinst
--hf-dataset nickrosh/Evol-Instruct-Code-80k-v1 /mnt/local/@PROJECT@/os_vdkl_qwen_coder/data/wizardcoder
--hf-dataset openai/openai_humaneval /mnt/local/@PROJECT@/os_vdkl_qwen_coder/data/humaneval
--hf-dataset google-research-datasets/mbpp /mnt/local/@PROJECT@/os_vdkl_qwen_coder/data/mbpp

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