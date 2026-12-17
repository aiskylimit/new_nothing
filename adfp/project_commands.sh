source /mnt/local/uvenvs/adfp/bin/activate

export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_ENABLE_V1_MULTIPROCESSING=0


GPU_IDS=5,7 bash ./run-stage6-gsm8k-eval.sh &
# bash ./run-diagnose-lora-ntk.sh &
# bash ./run-lora-ads-4gpu.sh &
# bash ./run-diagnose-gates-57.sh

# (
#     # GPU_IDS=4 bash ./run-llama-gsm8k.sh
#     # GPU_IDS=4 bash ./run-qwen-gsm8k.sh
# ) &

# (
#     GPU_IDS=5 bash ./run-llama-oasst1.sh
#     # GPU_IDS=5 bash ./run-qwen-oasst1.sh
# ) &

# (
#     # # GPU_IDS=6 bash ./run-llama-gsm8k-r.sh
#     # GPU_IDS=6 bash ./run-qwen-gsm8k-r.sh
# ) &

# # (
# #     GPU_IDS=7 bash ./run-llama-oasst1-r.sh
#     GPU_IDS=7 bash ./run-qwen-oasst1-r.sh
# # ) &

wait