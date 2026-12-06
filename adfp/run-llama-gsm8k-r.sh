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

export METHOD=ads
for LAMBDA in 384 320 256 192 128 96 64 48 32 24 16 8 4; do
  export LAMBDA
  ./pipeline.sh
done

export METHOD=control
./pipeline.sh

export METHOD=radioactive
for DELTA in 9 8 7 6 5 4 3 2 1; do
  export DELTA
  ./pipeline.sh
done