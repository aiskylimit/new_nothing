#!/usr/bin/env bash
set -euo pipefail

BASE_PATH="${BASE_PATH:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$BASE_PATH"
unset PYTHONPATH
ASSET_ROOT="${ASSET_ROOT:-/mnt/local/aiskylimit_new_nothing/multi-mode-distill}"

EVAL_VENV_PATH="${EVAL_VENV_PATH:-/mnt/local/uvenvs/multi-mode-distill}"
PYTHON_BIN="${EVAL_PYTHON:-$EVAL_VENV_PATH/bin/python}"

export CUDA_VISIBLE_DEVICES="${CUDA_DEVICES:-${CUDA_VISIBLE_DEVICES:-4,5}}"
MODEL_PATH="${MODEL_PATH:-${CKPT:-$ASSET_ROOT/models/Qwen/Qwen2.5-0.5B-Instruct}}"
SAVE_PATH="${SAVE_PATH:-$BASE_PATH/results/qwen2.5-0.5B-Instruct-multi-mode}"
LORA_PATH="${LORA_PATH:-}"
OUT="${EVAL_OUTPUT_DIR:-$SAVE_PATH/evaluation}"

DTYPE="${EVAL_DTYPE:-bfloat16}"
MAX_MODEL_LENGTH="${EVAL_MAX_LENGTH:-8192}"
MAX_GEN_TOKS="${EVAL_MAX_NEW_TOKENS:-5120}"
MAX_LORA_RANK="${EVAL_MAX_LORA_RANK:-16}"

TASK_SCIQ="sciq"
TASK_BBH="bbh_cot_fewshot"
TASK_MBPP="mbpp"
TASK_MBPP_INSTRUCT="mbpp_instruct"
TASK_GSM8K="gsm8k"
TASK_GSM_PLUS="gsm_plus"
TASK_MINERVA="minerva_math"
TASK_MMLU_PRO_MATH="mmlu_pro_math"
TASK_MMLU="mmlu_stem"
TASK_Hendrycks_Math="hendrycks_math"
ALL_TASKS="$TASK_GSM8K,$TASK_MINERVA,$TASK_SCIQ,$TASK_BBH,$TASK_MMLU,$TASK_GSM_PLUS,$TASK_MMLU_PRO_MATH,$TASK_MBPP,$TASK_Hendrycks_Math"
LM_MATH_TASKS="$TASK_GSM8K,$TASK_GSM_PLUS,$TASK_MINERVA"

MATH_TASKS="${MATH_TASKS:-math500,aime24}"
TASK_GPQA_MAIN="${TASK_GPQA_MAIN:-gpqa_main_cot_zeroshot}"
TASK_GPQA_DIAMOND="${TASK_GPQA_DIAMOND:-gpqa_diamond_cot_zeroshot}"
GPQA_TASKS="$TASK_GPQA_MAIN,$TASK_GPQA_DIAMOND"
MATH_EVAL_K="${MATH_EVAL_K:-8}"
MATH_PASS_KS="${MATH_PASS_KS:-}"
MATH_GRADE_WORKERS="${MATH_GRADE_WORKERS:-16}"
MATH_EVAL_TEMPERATURE="${MATH_EVAL_TEMPERATURE:-0.6}"
MATH_EVAL_TOP_P="${MATH_EVAL_TOP_P:-0.95}"
MATH_EVAL_SEED="${MATH_EVAL_SEED:-42}"
MATH_PROMPT_STYLE="${MATH_PROMPT_STYLE:-ultrainteract}"
EVAL_CHAT_TEMPLATE_MODEL_PATH="${EVAL_CHAT_TEMPLATE_MODEL_PATH:-}"
LM_MATH_TASKS="${LM_MATH_TASKS-$TASK_GSM8K,$TASK_GSM_PLUS,$TASK_MINERVA}"
EVAL_TASK="${1:-${EVAL_TASK:-run}}"

IFS=',' read -r -a GPU_LIST <<< "$CUDA_VISIBLE_DEVICES"
DATA_PARALLEL_SIZE=${#GPU_LIST[@]}

export EVAL_DATA_DIR="${EVAL_DATA_DIR:-$ASSET_ROOT/data/eval}"
export HF_HOME="${EVAL_HF_HOME:-$BASE_PATH/.cache/eval/huggingface}"
export HF_DATASETS_CACHE="${EVAL_DATASETS_CACHE:-$HF_HOME/datasets}"
export HF_MODULES_CACHE="${EVAL_MODULES_CACHE:-$BASE_PATH/.cache/eval/modules}"
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_EVALUATE_OFFLINE=1
export HF_ALLOW_CODE_EVAL=1
export TOKENIZERS_PARALLELISM=false

[[ "${DRY_RUN:-0}" == 1 ]] || mkdir -p "$OUT" "$HF_DATASETS_CACHE" "$HF_MODULES_CACHE"

if [[ "$EVAL_TASK" == "check" ]]; then
    CHECK_TARGET="${2:-math_all}"
    case "$CHECK_TARGET" in
        general)
            "$PYTHON_BIN" scripts/eval/local_lm_eval.py check --tasks "$ALL_TASKS"
            ;;
        math)
            "$PYTHON_BIN" scripts/eval/eval_math.py check --tasks "$MATH_TASKS"
            ;;
        math_lm)
            "$PYTHON_BIN" scripts/eval/local_lm_eval.py check --tasks "$LM_MATH_TASKS"
            ;;
        gpqa)
            "$PYTHON_BIN" scripts/eval/local_lm_eval.py check --tasks "$GPQA_TASKS"
            ;;
        math_all)
            "$PYTHON_BIN" scripts/eval/eval_math.py check --tasks "$MATH_TASKS"
            "$PYTHON_BIN" scripts/eval/local_lm_eval.py check --tasks "$LM_MATH_TASKS"
            ;;
        all)
            "$PYTHON_BIN" scripts/eval/local_lm_eval.py check --tasks "$ALL_TASKS"
            "$PYTHON_BIN" scripts/eval/eval_math.py check --tasks "$MATH_TASKS"
            ;;
        *)
            printf 'Usage: %s check [general|math|math_lm|gpqa|math_all|all]\n' "$0" >&2
            exit 2
            ;;
    esac
    exit 0
fi

case "$EVAL_TASK" in
    run|general|math|math_lm|gpqa|math_all|all|summary) ;;
    *)
        printf 'Usage: %s [run|general|math|math_lm|gpqa|math_all|all|summary|check [general|math|math_lm|gpqa|math_all|all]]\n' "$0" >&2
        exit 2
        ;;
esac

if [[ "${NO_LORA:-0}" == 1 || "$LORA_PATH" == "none" ]]; then
    LORA_PATH=""
elif [[ -z "$LORA_PATH" ]]; then
    if [[ "${DRY_RUN:-0}" == 1 && ! -f "$SAVE_PATH/args.json" ]]; then
        LORA_PATH="$SAVE_PATH/<final_step>"
    else
        FINAL_STEP="$($PYTHON_BIN -c 'import json, sys; print(json.load(open(sys.argv[1]))["total_iters"])' "$SAVE_PATH/args.json")"
        LORA_PATH="$SAVE_PATH/$FINAL_STEP"
    fi
fi

MODEL_ARGS="pretrained=$MODEL_PATH,dtype=$DTYPE,max_length=$MAX_MODEL_LENGTH"
MODEL_ARGS+=",tensor_parallel_size=1,data_parallel_size=$DATA_PARALLEL_SIZE"
MODEL_ARGS+=",enable_prefix_caching=True,enable_chunked_prefill=True"
if [[ -n "$LORA_PATH" ]]; then
    MODEL_ARGS+=",lora_local_path=$LORA_PATH,max_lora_rank=$MAX_LORA_RANK"
fi

BASE_ARGS=(
    --model vllm
    --model_args "$MODEL_ARGS"
    --batch_size auto
    --log_samples
    --apply_chat_template
    --fewshot_as_multiturn
    --output_path "$OUT/general"
    --gen_kwargs "max_gen_toks=$MAX_GEN_TOKS,temperature=0.0"
)

BASE_ARGS_no_chat=(
    --model vllm
    --model_args "$MODEL_ARGS"
    --batch_size auto
    # --fewshot_as_multiturn
    --log_samples
    --output_path "$OUT/general"
    --gen_kwargs "max_gen_toks=$MAX_GEN_TOKS,temperature=0.0"
)

# MBPP: no chat template and no fewshot_as_multiturn.
BASE_ARGS_CODE=(
    --model vllm
    --model_args "$MODEL_ARGS"
    --batch_size auto
    --log_samples
    --confirm_run_unsafe_code
    --output_path "$OUT/code"
    --gen_kwargs "max_gen_toks=$MAX_GEN_TOKS,temperature=0.0"
)

BASE_ARGS_CODE_1=(
    --model vllm
    --model_args "$MODEL_ARGS"
    --batch_size auto
    --log_samples
    --confirm_run_unsafe_code
    --apply_chat_template
    --output_path "$OUT/code"
    --gen_kwargs "max_gen_toks=$MAX_GEN_TOKS,temperature=0.0"
)

# Math: no fewshot_as_multiturn.
BASE_ARGS_MATH=(
    --model vllm
    --model_args "$MODEL_ARGS"
    --batch_size auto
    --log_samples
    --output_path "$OUT/math"
    --gen_kwargs "max_gen_toks=$MAX_GEN_TOKS,temperature=0.0"
)

BASE_ARGS_MATH_1=(
    --model vllm
    --model_args "$MODEL_ARGS"
    --batch_size auto
    --log_samples
    --fewshot_as_multiturn
    --output_path "$OUT/math"
    --gen_kwargs "max_gen_toks=$MAX_GEN_TOKS,temperature=0.0"
)

echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
echo "data_parallel_size=$DATA_PARALLEL_SIZE"
echo "LoRA=${LORA_PATH:-<none (base model)>}"

run_eval() {
    local tasks="$1"
    shift
    local cmd=("$PYTHON_BIN" scripts/eval/local_lm_eval.py run --tasks "$tasks" "$@")
    if [[ "${DRY_RUN:-0}" == 1 ]]; then
        printf 'Command: '; printf '%q ' "${cmd[@]}"; printf '\n'
    else
        "${cmd[@]}"
    fi
}

run_general_eval() {
    run_eval "$TASK_GSM8K" "${BASE_ARGS[@]}"
    run_eval "$TASK_MINERVA" "${BASE_ARGS[@]}"
    run_eval "$TASK_SCIQ" "${BASE_ARGS[@]}"
    run_eval "$TASK_BBH" "${BASE_ARGS[@]}"
    run_eval "$TASK_MMLU" --num_fewshot 5 "${BASE_ARGS[@]}"
    run_eval "$TASK_GSM_PLUS" "${BASE_ARGS[@]}"
    run_eval "$TASK_MMLU_PRO_MATH" "${BASE_ARGS[@]}"
    run_eval "$TASK_MBPP" "${BASE_ARGS_CODE[@]}"
}

run_lm_math_eval() {
    run_eval "$TASK_GSM8K" "${BASE_ARGS[@]}"
    run_eval "$TASK_GSM_PLUS" "${BASE_ARGS[@]}"
    run_eval "$TASK_MINERVA" "${BASE_ARGS[@]}"
}

run_gpqa_eval() {
    run_eval "$TASK_GPQA_MAIN" "${BASE_ARGS[@]}"
    run_eval "$TASK_GPQA_DIAMOND" "${BASE_ARGS[@]}"
}

run_math_eval() {
    local cmd=(
        "$PYTHON_BIN" scripts/eval/eval_math.py run
        --tasks "$MATH_TASKS"
        --model-path "$MODEL_PATH"
        --lora-path "$LORA_PATH"
        --max-lora-rank "$MAX_LORA_RANK"
        --output-dir "$OUT/math"
        --dtype "$DTYPE"
        --max-model-len "$MAX_MODEL_LENGTH"
        --max-gen-toks "$MAX_GEN_TOKS"
        --k "$MATH_EVAL_K"
        --grade-workers "$MATH_GRADE_WORKERS"
        --temperature "$MATH_EVAL_TEMPERATURE"
        --top-p "$MATH_EVAL_TOP_P"
        --seed "$MATH_EVAL_SEED"
        --prompt-style "$MATH_PROMPT_STYLE"
    )
    if [[ -n "$MATH_PASS_KS" ]]; then
        cmd+=(--pass-ks "$MATH_PASS_KS")
    fi
    if [[ -n "$EVAL_CHAT_TEMPLATE_MODEL_PATH" ]]; then
        cmd+=(--chat-template-model-path "$EVAL_CHAT_TEMPLATE_MODEL_PATH")
    fi
    if [[ "${DRY_RUN:-0}" == 1 ]]; then
        printf 'Command: '; printf '%q ' "${cmd[@]}"; printf '\n'
    else
        "${cmd[@]}"
    fi
}

run_summary() {
    local cmd=(
        "$PYTHON_BIN" scripts/eval/summarize_eval.py
        --eval-dir "$OUT"
        --math-tasks "$MATH_TASKS"
        --lm-math-tasks "$LM_MATH_TASKS"
    )
    if [[ "${DRY_RUN:-0}" == 1 ]]; then
        printf 'Command: '; printf '%q ' "${cmd[@]}"; printf '\n'
    else
        "${cmd[@]}"
    fi
}

case "$EVAL_TASK" in
    run|math_all)
        run_math_eval
        run_lm_math_eval
        run_summary
        ;;
    general)
        run_general_eval
        MATH_TASKS="" LM_MATH_TASKS="$TASK_GSM8K,$TASK_MINERVA,$TASK_SCIQ,$TASK_BBH,$TASK_MMLU,$TASK_GSM_PLUS,$TASK_MMLU_PRO_MATH,$TASK_MBPP" run_summary
        ;;
    math)
        run_math_eval
        LM_MATH_TASKS="" run_summary
        ;;
    math_lm)
        run_lm_math_eval
        MATH_TASKS="" run_summary
        ;;
    gpqa)
        run_gpqa_eval
        MATH_TASKS="" LM_MATH_TASKS="$GPQA_TASKS" run_summary
        ;;
    summary)
        run_summary
        ;;
    all)
        run_general_eval
        run_math_eval
        ;;
esac
