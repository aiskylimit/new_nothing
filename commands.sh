#1 +10
#log
#v1

for i in 4 5; do
  m=$(nvidia-smi -q -i $i | awk '/Minor Number/ {print $NF}')
  echo "== GPU $i (/dev/nvidia$m)"
  pids=$(find /proc/[0-9]*/fd -lname "/dev/nvidia$m" 2>/dev/null | cut -d/ -f3 | sort -un | paste -sd, -)
  if [ -n "$pids" ]; then
    ps -o pid,ppid,user,stat,etime,cmd -p "$pids"
  else
    echo "không thấy tiến trình nào"
  fi
done



#2 -f-/mnt/local/aiskylimit_new_nothing/unified-ie/log2/ +a
#2 -f-/mnt/local/aiskylimit_new_nothing/adfp/experiments/final/ +a
#2 -f-/mnt/local/aiskylimit_new_nothing/adfp-v2/experiments/final +a
#2 -f-/mnt/local/aiskylimit_new_nothing/adfp-v2/logs/keo_k64_tau0.10/ +a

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
# bash ./project_command.sh

# cd ./adfp-v2
# python collect_eval_results.py
# bash ./project_commands.sh

# cd ./VLM_Embed_Gvendi
# bash ./project_commands.sh

# cd ./unified-ie
# bash ./project_commands.sh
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