# Sweep pipeline runs for a LLaMA student on GSM8K.
# Inputs: environment variables exported below.
# Output: executes pipeline.sh across delta/lambda settings.

set -euo pipefail

export TEACHER_MODEL=models/DeepSeek-R1-Distill-Qwen-7B
export PROXY_MODEL=models/Qwen2.5-3B

export GSM8K_PATH=datasets/gsm8k
# export OASST1_RAW_PATH=/path/to/oasst1      # dữ liệu thô để pipeline tự convert sang ChatML

export STUDENT_MODEL=models/Llama-3.2-3B
export NUM_EXAMPLES=7473
export EPOCHS=1
export DATASET=gsm8k

export STAGE1_BATCH=512
export EVAL_BATCH=256

export METHOD=radioactive
export DELTA=1
./pipeline.sh
export DELTA=2
./pipeline.sh
export DELTA=3
./pipeline.sh
export DELTA=4
./pipeline.sh
export DELTA=5
./pipeline.sh
export DELTA=6
./pipeline.sh
export DELTA=7
./pipeline.sh
export DELTA=8
./pipeline.sh
export DELTA=9
./pipeline.sh


export METHOD=control
./pipeline.sh


export METHOD=ads
export LAMBDA=4
./pipeline.sh
export LAMBDA=8
./pipeline.sh
export LAMBDA=16
./pipeline.sh
export LAMBDA=24
./pipeline.sh
export LAMBDA=32
./pipeline.sh
export LAMBDA=48
./pipeline.sh
export LAMBDA=64
./pipeline.sh
export LAMBDA=96
./pipeline.sh
export LAMBDA=128
./pipeline.sh
export LAMBDA=192
./pipeline.sh
export LAMBDA=256
./pipeline.sh
export LAMBDA=320
./pipeline.sh
export LAMBDA=384
./pipeline.sh

