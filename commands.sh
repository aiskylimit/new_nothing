#d
#datasets
--hf-dataset TIGER-Lab/TheoremQA /mnt/local/@PROJECT@/multi-mode-distill/data/eval/theoremqa
--hf-dataset ChilleD/SVAMP /mnt/local/@PROJECT@/multi-mode-distill/data/eval/svamp
--hf-dataset EleutherAI/asdiv /mnt/local/@PROJECT@/multi-mode-distill/data/eval/asdiv

#v2



#2 -f-/mnt/local/aiskylimit_new_nothing/unified-ie/log2/ +a
#2 -f-/mnt/local/aiskylimit_new_nothing/adfp/experiments/final/ +a
#2 -f-/mnt/local/aiskylimit_new_nothing/adfp-v2/experiments/final +a
#2 -f-/mnt/local/aiskylimit_new_nothing/multi-mode-distill/results/rivad-2/qwen2.5-1.5B-Instruct/block50_wb4_g0.6_csd_TS_math_boxed_seed42/run.log +a

# sleep 20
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

cd ./multi-mode-distill 
tree results
# bash ./project_command.sh

# cd ./adfp-v2
# python collect_eval_results.py
# bash ./project_commands.sh

# cd ./VLM_Embed_Gvendi
# bash ./project_commands.sh

# cd ./unified-ie
# bash ./project_commands.sh
# bash ./clean_old_log2.sh

# cd ./adfp
# python collect_eval_results.py
# python collect_traces.py
# bash ./project_commands.sh

# cd ./MRL-text
# bash ./project_commands.sh

# cd ./talas_vlm_embed
# bash ./project_commands.sh

# cd ./OpenED
# bash ./project_commands_26.sh