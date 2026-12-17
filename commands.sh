#d
#datasets
--url https://huggingface.co/datasets/VoCuc/UltraInteract-Infer/resolve/main/Qwen/Qwen2.5-14B-Instruct/generated_train.jsonl /mnt/local/@PROJECT@/multi-mode-distill/data/raw/Qwen/Qwen2.5-14B-Instruct/
--url https://huggingface.co/datasets/VoCuc/UltraInteract-Infer/resolve/main/google/gemma-2-9b-it/generated_train.jsonl /mnt/local/@PROJECT@/multi-mode-distill/data/raw/google/gemma-2-9b-it/
--hf-dataset openai/gsm8k /mnt/local/@PROJECT@/multi-mode-distill/data/eval/gsm8k
--hf-dataset qintongli/GSM-Plus /mnt/local/@PROJECT@/multi-mode-distill/data/eval/gsm_plus
--hf-dataset EleutherAI/hendrycks_math /mnt/local/@PROJECT@/multi-mode-distill/data/eval/hendrycks_math
--hf-dataset google-research-datasets/mbpp /mnt/local/@PROJECT@/multi-mode-distill/data/eval/mbpp
--hf-dataset allenai/sciq /mnt/local/@PROJECT@/multi-mode-distill/data/eval/sciq
--hf-dataset cais/mmlu /mnt/local/@PROJECT@/multi-mode-distill/data/eval/mmlu
--hf-dataset TIGER-Lab/MMLU-Pro /mnt/local/@PROJECT@/multi-mode-distill/data/eval/mmlu_pro
--hf-dataset SaylorTwift/bbh /mnt/local/@PROJECT@/multi-mode-distill/data/eval/bbh
--hf-dataset HuggingFaceH4/MATH-500 /mnt/local/@PROJECT@/multi-mode-distill/data/eval/math500
--hf-dataset math-ai/amc23 /mnt/local/@PROJECT@/multi-mode-distill/data/eval/amc23
--hf-dataset math-ai/aime24 /mnt/local/@PROJECT@/multi-mode-distill/data/eval/aime24
--hf-dataset math-ai/aime25 /mnt/local/@PROJECT@/multi-mode-distill/data/eval/aime25
--hf-dataset math-ai/aime26 /mnt/local/@PROJECT@/multi-mode-distill/data/eval/aime26
--url https://raw.githubusercontent.com/huggingface/evaluate/v0.4.6/metrics/code_eval/code_eval.py /mnt/local/@PROJECT@/multi-mode-distill/data/eval/code_eval/
--url https://raw.githubusercontent.com/huggingface/evaluate/v0.4.6/metrics/code_eval/execute.py /mnt/local/@PROJECT@/multi-mode-distill/data/eval/code_eval/
#models
--hf Qwen/Qwen2.5-1.5B-Instruct /mnt/local/@PROJECT@/multi-mode-distill/models/Qwen2.5_1.5B-Instruct
--hf Qwen/Qwen2.5-14B-Instruct /mnt/local/@PROJECT@/multi-mode-distill/models/Qwen2.5_14B-Instruct
--hf Qwen/Qwen2.5-0.5B-Instruct /mnt/local/@PROJECT@/multi-mode-distill/models/Qwen/Qwen2.5-0.5B-Instruct
--hf google/gemma-2-9b-it /mnt/local/@PROJECT@/multi-mode-distill/models/google_gemma-2-9b-it
--hf google/gemma-2-2b-it /mnt/local/@PROJECT@/multi-mode-distill/models/google_gemma-2-2b-it

#unified
#v1



#2 -f-/mnt/local/aiskylimit_new_nothing/unified-ie/log2/ +a
#2 -f-/mnt/local/aiskylimit_new_nothing/adfp/experiments/final/ +a
#2 -f-/mnt/local/aiskylimit_new_nothing/adfp/trace_collect_parts/trace_collect.7z.000 +a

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

# cd ./multi-mode-distill
# bash ./eval_rivad.sh
# bash ./project_commands.sh

# cd ./VLM_Embed_Gvendi
# bash ./project_commands.sh

cd ./unified-ie
bash ./project_commands.sh
# GPU=0 bash dump_teachers.sh

# cd ./adfp
# python collect_eval_results.py
# python collect_traces.py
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