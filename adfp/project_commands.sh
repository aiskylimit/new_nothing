source /mnt/local/uvenvs/adfp/bin/activate

export VLLM_WORKER_MULTIPROC_METHOD=spawn


GPU_IDS=4 bash ./run-llama-gsm8k.sh
GPU_IDS=4 bash ./run-qwen-gsm8k.sh

# (
#     GPU_IDS=4 bash ./run-llama-gsm8k.sh
#     GPU_IDS=4 bash ./run-qwen-gsm8k.sh
# ) &

# (
#     GPU_IDS=5 bash ./run-llama-oasst1.sh
#     GPU_IDS=5 bash ./run-qwen-oasst1.sh
# ) &

wait