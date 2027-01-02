#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES="${CUDA_DEVICES:-${CUDA_VISIBLE_DEVICES:-${GPU_IDS:-0,1}}}"
IFS=, read -r -a GPUS <<< "$CUDA_VISIBLE_DEVICES"

GPUS_PER_NODE=${#GPUS[@]}
NNODES="${NNODES:-1}"
DISTRIBUTED_ARGS=(
    --standalone
    --nproc_per_node "$GPUS_PER_NODE"
)

BASE_PATH="${BASE_PATH:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)}"
cd "$BASE_PATH"
BASE_PATH="$PWD"
ASSET_ROOT="${ASSET_ROOT:-/mnt/local/aiskylimit_new_nothing/multi-mode-distill}"
CKPT_NAME="${CKPT_NAME:-qwen2.5-0.5B-Instruct}"
TEACHER_CKPT_NAME="${TEACHER_CKPT_NAME:-qwen2.5-14B-Instruct}"
CKPT="${CKPT:-$ASSET_ROOT/models/Qwen/Qwen2.5-0.5B-Instruct}"
TEACHER_CKPT="${TEACHER_CKPT:-$ASSET_ROOT/models/Qwen2.5_14B-Instruct}"
PROCESSED_DATA_ROOT="${PROCESSED_DATA_ROOT:-$ASSET_ROOT/processed_data/ultraInteract}"
DATA_SUBSET="${DATA_SUBSET:-math_boxed}"
if [[ -z "${DATA_DIR:-}" ]]; then
    DATA_DIR="$(PYTHONPATH="$BASE_PATH${PYTHONPATH:+:$PYTHONPATH}" python3 -c \
        'import sys; from tools.process_data_ultraInteract import resolve_processed_data_dir; print(resolve_processed_data_dir(*sys.argv[1:]))' \
        "$PROCESSED_DATA_ROOT" "$CKPT" "$BASE_PATH" "$DATA_SUBSET")"
fi
DS_CONFIG="${DS_CONFIG:-$BASE_PATH/configs/deepspeed/ds_config_bf16.json}"

BATCH_SIZE="${BATCH_SIZE:-8}"
GRAD_ACC="${GRAD_ACC:-4}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-16}"
LR="${LR:-2e-5}"
EPOCHS="${EPOCHS:-2}"
LR_DECAY_STYLE="${LR_DECAY_STYLE:-wrmup_cosine}"
WARMUP_ITERS="${WARMUP_ITERS:-0}"
WARMUP_RATIO="${WARMUP_RATIO:-0.1}"
MAX_LENGTH="${MAX_LENGTH:-1024}"
MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-512}"
SELF_DISTILL_CONTEXT_MAX_TOKENS="${SELF_DISTILL_CONTEXT_MAX_TOKENS:-1024}"
T_MAX_PROMPT_LENGTH="${T_MAX_PROMPT_LENGTH:-1536}"
T_MAX_LENGTH="${T_MAX_LENGTH:-2560}"
NUM_WORKERS="${NUM_WORKERS:-4}"
DEV_NUM="${DEV_NUM:-512}"
SEED="${SEED:-42}"

# RIVAD-3 bridge decomposition & instance_3regime routing scheduler
ROUTING_STRATEGY="${ROUTING_STRATEGY:-bridge}"
INSTANCE_STUDENT_CRITERION="${INSTANCE_STUDENT_CRITERION:-teacher_nll}"
INSTANCE_TEACHER_WRONG_POLICY="${INSTANCE_TEACHER_WRONG_POLICY:-skip_double_fail}"
INSTANCE_TRUST_KAPPA="${INSTANCE_TRUST_KAPPA:-2.0}"
INSTANCE_KEEP_STUDENT_ROLLOUT="${INSTANCE_KEEP_STUDENT_ROLLOUT:-0}"
INSTANCE_ALLOW_PRIV_SFT_FALLBACK="${INSTANCE_ALLOW_PRIV_SFT_FALLBACK:-0}"
INSTANCE_PRIV_CONTEXT_MODE="${INSTANCE_PRIV_CONTEXT_MODE:-answer_hint}"
INSTANCE_DISABLE_PRIVILEGED="${INSTANCE_DISABLE_PRIVILEGED:-0}"
INSTANCE_NO_REQUIRE_BOXED="${INSTANCE_NO_REQUIRE_BOXED:-0}"
INSTANCE_TEACHER_VERIFY_WORKERS="${INSTANCE_TEACHER_VERIFY_WORKERS:-8}"
INSTANCE_VERIFY_TIMEOUT="${INSTANCE_VERIFY_TIMEOUT:-2}"
TRAIN_LONGEST_K="${TRAIN_LONGEST_K:-0}"
BLOCK_SIZE="${BLOCK_SIZE:-50}"
WARMUP_BLOCKS="${WARMUP_BLOCKS:-1}"
OFF_POLICY_WARMUP_RATIO="${OFF_POLICY_WARMUP_RATIO:-}"
BRIDGE_DEV_SIZE="${BRIDGE_DEV_SIZE:-128}"
BRIDGE_EVAL_BATCH_SIZE="${BRIDGE_EVAL_BATCH_SIZE:-0}"
BRIDGE_EVAL_CHUNK_TOKENS="${BRIDGE_EVAL_CHUNK_TOKENS:-512}"
BRIDGE_EMA="${BRIDGE_EMA:-0.6}"
BRIDGE_GAMMA="${BRIDGE_GAMMA:-3.0}"
BRIDGE_EPS="${BRIDGE_EPS:-1e-8}"
PRIVILEGED_SOURCE="${PRIVILEGED_SOURCE:-teacher}"
HARD_SWITCH="${HARD_SWITCH:-0}"
DISABLE_BRIDGE_GATE="${DISABLE_BRIDGE_GATE:-0}"
UNIFORM_MIX="${UNIFORM_MIX:-0}"
FIXED_MODE="${FIXED_MODE:-}"
MODE_SCHEDULE="${MODE_SCHEDULE:-}"
RANDOM_MODE="${RANDOM_MODE:-0}"

SELF_DISTILL_CONTEXT_DROP_RATIO="${SELF_DISTILL_CONTEXT_DROP_RATIO:-0.4}"
SELF_DISTILL_CONTEXT_SOURCE="${SELF_DISTILL_CONTEXT_SOURCE:-original_response}"
SELF_DISTILL_EMA_TAU="${SELF_DISTILL_EMA_TAU:-0.1}"
SELF_DISTILL_KEEP_FINAL_STEP="${SELF_DISTILL_KEEP_FINAL_STEP:-0}"
DISTILL_TOP_K="${DISTILL_TOP_K:-50}"
DISTILL_TEMPERATURE="${DISTILL_TEMPERATURE:-2.0}"
DISTILL_LOSS_TYPE="${DISTILL_LOSS_TYPE:-srkl}"
SELF_DISTILL_LOSS_TYPE="${SELF_DISTILL_LOSS_TYPE:-srkl}"
STEP_SEPARATOR="${STEP_SEPARATOR:-$'\n'}"

LORA_R="${LORA_R:-16}"
LORA_ALPHA="${LORA_ALPHA:-128}"
LORA_DROPOUT="${LORA_DROPOUT:-0.05}"

USE_VLLM="${USE_VLLM:-1}"
VLLM_GPU_MEMORY_UTILIZATION="${VLLM_GPU_MEMORY_UTILIZATION:-0.20}"
VLLM_ENABLE_SLEEP_MODE="${VLLM_ENABLE_SLEEP_MODE:-0}"
GEN_TEMPERATURE="${GEN_TEMPERATURE:-0.7}"
GEN_TOP_P="${GEN_TOP_P:-0.95}"
GEN_TOP_K="${GEN_TOP_K:-0}"

if [[ -n "$FIXED_MODE" ]]; then
    MODE_TAG="$FIXED_MODE"
elif [[ -n "$MODE_SCHEDULE" ]]; then
    MODE_TAG="sched_${MODE_SCHEDULE//,/-}"
elif [[ "$RANDOM_MODE" == 1 ]]; then
    MODE_TAG="random_b${BLOCK_SIZE}"
elif [[ "$UNIFORM_MIX" == 1 ]]; then
    MODE_TAG="uniform_b${BLOCK_SIZE}"
elif [[ "$ROUTING_STRATEGY" == instance_3regime ]]; then
    if [[ "$INSTANCE_KEEP_STUDENT_ROLLOUT" == 1 ]]; then
        MODE_TAG="sel_onpriv_b${BLOCK_SIZE}_${INSTANCE_PRIV_CONTEXT_MODE}"
    elif [[ "$INSTANCE_DISABLE_PRIVILEGED" == 1 ]]; then
        MODE_TAG="inst2r_b${BLOCK_SIZE}_nopriv"
    elif [[ "$INSTANCE_STUDENT_CRITERION" == pure_on_gated ]]; then
        MODE_TAG="pureon_${INSTANCE_TEACHER_WRONG_POLICY}_b${BLOCK_SIZE}_${INSTANCE_PRIV_CONTEXT_MODE}"
    elif [[ "$INSTANCE_STUDENT_CRITERION" == verifier_2x2 ]]; then
        MODE_TAG="v2x2_b${BLOCK_SIZE}_${INSTANCE_PRIV_CONTEXT_MODE}"
    else
        MODE_TAG="inst3r_b${BLOCK_SIZE}_${INSTANCE_PRIV_CONTEXT_MODE}"
    fi
else
    MODE_TAG="bridge_b${BLOCK_SIZE}"
    if [[ "$HARD_SWITCH" == 1 ]]; then
        MODE_TAG="${MODE_TAG}_hard"
    fi
    if [[ "$DISABLE_BRIDGE_GATE" == 1 ]]; then
        MODE_TAG="${MODE_TAG}_nogate"
    fi
fi
SAVE_PATH="${SAVE_PATH:-$BASE_PATH/results/rivad-3/${CKPT_NAME}/${MODE_TAG}_${DISTILL_LOSS_TYPE}_bs${BATCH_SIZE}_ga${GRAD_ACC}_lr${LR}_seed${SEED}}"

OPTS=(
    --base-path "$BASE_PATH"
    --model-path "$CKPT" --model-type qwen --ckpt-name "$CKPT_NAME"
    --teacher-model-path "$TEACHER_CKPT" --teacher-model-type qwen --teacher-ckpt-name "$TEACHER_CKPT_NAME"
    --n-gpu "$GPUS_PER_NODE" --n-nodes "$NNODES" --bf16
    --data-dir "$DATA_DIR" --json-data --num-workers "$NUM_WORKERS" --dev-num "$DEV_NUM"
    --lr "$LR" --batch-size "$BATCH_SIZE" --eval-batch-size "$EVAL_BATCH_SIZE"
    --gradient-accumulation-steps "$GRAD_ACC" --gradient-checkpointing
    --lr-decay-style "$LR_DECAY_STYLE" --warmup-iters "$WARMUP_ITERS" --warmup-ratio "$WARMUP_RATIO"
    --weight-decay 1e-2 --clip-grad 1.0 --epochs "$EPOCHS"
    --max-length "$MAX_LENGTH" --max-prompt-length "$MAX_PROMPT_LENGTH"
    --t-max-length "$T_MAX_LENGTH" --t-max-prompt-length "$T_MAX_PROMPT_LENGTH"
    --type kd --do-sample
    --routing-strategy "$ROUTING_STRATEGY"
    --instance-student-criterion "$INSTANCE_STUDENT_CRITERION"
    --instance-teacher-wrong-policy "$INSTANCE_TEACHER_WRONG_POLICY"
    --instance-trust-kappa "$INSTANCE_TRUST_KAPPA"
    --instance-priv-context-mode "$INSTANCE_PRIV_CONTEXT_MODE"
    --instance-teacher-verify-workers "$INSTANCE_TEACHER_VERIFY_WORKERS"
    --instance-verify-timeout "$INSTANCE_VERIFY_TIMEOUT"
    --train-longest-k "$TRAIN_LONGEST_K"
    --block-size "$BLOCK_SIZE"
    --warmup-blocks "$WARMUP_BLOCKS"
    --bridge-dev-size "$BRIDGE_DEV_SIZE"
    --bridge-eval-batch-size "$BRIDGE_EVAL_BATCH_SIZE"
    --bridge-eval-chunk-tokens "$BRIDGE_EVAL_CHUNK_TOKENS"
    --bridge-ema "$BRIDGE_EMA"
    --bridge-gamma "$BRIDGE_GAMMA"
    --bridge-eps "$BRIDGE_EPS"
    --privileged-source "$PRIVILEGED_SOURCE"
    --self-distill-eval-seed "${SELF_DISTILL_EVAL_SEED:-1234}"
    --self-distill-context-drop-ratio "$SELF_DISTILL_CONTEXT_DROP_RATIO"
    --self-distill-context-max-tokens "$SELF_DISTILL_CONTEXT_MAX_TOKENS"
    --self-distill-context-source "$SELF_DISTILL_CONTEXT_SOURCE"
    --self-distill-ema-tau "$SELF_DISTILL_EMA_TAU"
    --distill-top-k "$DISTILL_TOP_K" --distill-temperature "$DISTILL_TEMPERATURE"
    --distill-loss-type "$DISTILL_LOSS_TYPE"
    --step-separator "$STEP_SEPARATOR"
    --peft lora --peft-lora-r "$LORA_R" --peft-lora-alpha "$LORA_ALPHA" --peft-lora-dropout "$LORA_DROPOUT"
    --do-train --do-valid
    --save-interval "${SAVE_INTERVAL:--1}" --log-interval 10 --mid-log-num 0
    --save "$SAVE_PATH" --seed "$SEED" --seed-data "$SEED" --seed-lm "$SEED"
    --top-k "$GEN_TOP_K" --top-p "$GEN_TOP_P" --temperature "$GEN_TEMPERATURE" --repetition-penalty 1.0 --num-beams 1
    --deepspeed --deepspeed_config "$DS_CONFIG"
)
if [[ -n "$OFF_POLICY_WARMUP_RATIO" ]]; then
    OPTS+=(--off-policy-warmup-ratio "$OFF_POLICY_WARMUP_RATIO")
fi
if [[ "$HARD_SWITCH" == 1 ]]; then
    OPTS+=(--hard-switch)
fi
if [[ "$DISABLE_BRIDGE_GATE" == 1 ]]; then
    OPTS+=(--disable-bridge-gate)
fi
if [[ "$UNIFORM_MIX" == 1 ]]; then
    OPTS+=(--uniform-mix)
fi
if [[ -n "$FIXED_MODE" ]]; then
    OPTS+=(--fixed-mode "$FIXED_MODE")
fi
if [[ -n "$MODE_SCHEDULE" ]]; then
    OPTS+=(--mode-schedule "$MODE_SCHEDULE")
fi
if [[ "$RANDOM_MODE" == 1 ]]; then
    OPTS+=(--random-mode)
fi
if [[ "$INSTANCE_DISABLE_PRIVILEGED" == 1 ]]; then
    OPTS+=(--instance-disable-privileged)
fi
if [[ "$INSTANCE_NO_REQUIRE_BOXED" == 1 ]]; then
    OPTS+=(--instance-no-require-boxed)
fi
if [[ "$INSTANCE_KEEP_STUDENT_ROLLOUT" == 1 ]]; then
    OPTS+=(--instance-keep-student-rollout)
fi
if [[ "$INSTANCE_ALLOW_PRIV_SFT_FALLBACK" == 1 ]]; then
    OPTS+=(--instance-allow-priv-sft-fallback)
fi
if [[ "$USE_VLLM" == 1 ]]; then
    OPTS+=(--use-vllm --vllm-gpu-memory-utilization "$VLLM_GPU_MEMORY_UTILIZATION")
fi
if [[ "$VLLM_ENABLE_SLEEP_MODE" == 1 ]]; then
    OPTS+=(--vllm-enable-sleep-mode)
fi
if [[ -n "$SELF_DISTILL_LOSS_TYPE" ]]; then
    OPTS+=(--self-distill-loss-type "$SELF_DISTILL_LOSS_TYPE")
fi
if [[ "$SELF_DISTILL_KEEP_FINAL_STEP" == 1 ]]; then
    OPTS+=(--self-distill-keep-final-step)
fi
if [[ "$DISTILL_LOSS_TYPE" == amid || "$SELF_DISTILL_LOSS_TYPE" == amid ]]; then
    OPTS+=(
        --amid-div-name "${AMID_DIV_NAME:-ab}"
        --amid-div-order "${AMID_DIV_ORDER:-pr}"
        --amid-alpha "${AMID_ALPHA:--5.0}"
        --amid-lam "${AMID_LAM:-0.1}"
        --amid-ab-alpha "${AMID_AB_ALPHA:-0.2}"
        --amid-ab-beta "${AMID_AB_BETA:-0.7}"
    )
fi
if [[ "$DISTILL_LOSS_TYPE" == csd || "$SELF_DISTILL_LOSS_TYPE" == csd ]]; then
    OPTS+=(--csd-mode "${CSD_MODE:-TS}")
fi
if [[ "$DISTILL_LOSS_TYPE" == jsd || "$SELF_DISTILL_LOSS_TYPE" == jsd ]]; then
    OPTS+=(--jsd-lam "${JSD_LAM:-0.5}")
fi
if [[ "$DISTILL_LOSS_TYPE" == distillm || "$SELF_DISTILL_LOSS_TYPE" == distillm ]]; then
    OPTS+=(
        --distillm-loss-type "${DISTILLM_LOSS_TYPE:-srkl}"
        --skew-alpha "${SKEW_ALPHA:-0.1}"
    )
    if [[ "${DISTILLM_LOSS_TYPE:-srkl}" == jsd ]]; then
        OPTS+=(--jsd-lam "${JSD_LAM:-0.1}")
    fi
elif [[ "$DISTILL_LOSS_TYPE" == sfkl || "$DISTILL_LOSS_TYPE" == srkl || "$DISTILL_LOSS_TYPE" == pad_opd \
    || "$SELF_DISTILL_LOSS_TYPE" == sfkl || "$SELF_DISTILL_LOSS_TYPE" == srkl || "$SELF_DISTILL_LOSS_TYPE" == pad_opd \
    || "$ROUTING_STRATEGY" == contrastive ]]; then
    OPTS+=(--skew-alpha "${SKEW_ALPHA:-0.1}")
fi
if [[ -n "${EVAL_INTERVAL:-}" ]]; then
    OPTS+=(--eval-interval "$EVAL_INTERVAL")
fi
if [[ "$ROUTING_STRATEGY" == contrastive ]]; then
    OPTS+=(
        --contrastive-mode "${CONTRASTIVE_MODE:-outcome_priv}"
        --contrastive-num-rollouts "${CONTRASTIVE_NUM_ROLLOUTS:-4}"
        --contrastive-pos-weight "${CONTRASTIVE_POS_WEIGHT:-0.5}"
        --contrastive-base-alpha-1 "${CONTRASTIVE_BASE_ALPHA_1:-0.1}"
        --contrastive-base-alpha-2 "${CONTRASTIVE_BASE_ALPHA_2:-0.1}"
        --contrastive-margin-weight "${CONTRASTIVE_MARGIN_WEIGHT:-0.0}"
        --contrastive-margin-beta "${CONTRASTIVE_MARGIN_BETA:-2.0}"
        --contrastive-margin-gamma "${CONTRASTIVE_MARGIN_GAMMA:-0.5}"
        --pad-loss-chunk-tokens "${PAD_LOSS_CHUNK_TOKENS:-512}"
    )
    [[ "${CONTRASTIVE_ADAPTIVE_ALPHA:-0}" == 1 ]] && OPTS+=(--contrastive-adaptive-alpha)
    [[ "${CONTRASTIVE_GRADUAL_BETA:-0}" == 1 ]] && OPTS+=(--contrastive-gradual-beta)
fi
if [[ "$DISTILL_LOSS_TYPE" == pad_opd || "$SELF_DISTILL_LOSS_TYPE" == pad_opd ]]; then
    OPTS+=(
        --pad-prefix-margin "${PAD_PREFIX_MARGIN:-1.5}"
        --pad-prefix-beta "${PAD_PREFIX_BETA:-10.0}"
        --pad-prefix-min-weight "${PAD_PREFIX_MIN_WEIGHT:-0.05}"
        --pad-pivotal-eta "${PAD_PIVOTAL_ETA:-1.0}"
        --pad-entropy-quantile "${PAD_ENTROPY_QUANTILE:-0.75}"
        --pad-entropy-temp "${PAD_ENTROPY_TEMP:-0.5}"
        --pad-entropy-gate "${PAD_ENTROPY_GATE:-onesided}"
        --pad-loss-chunk-tokens "${PAD_LOSS_CHUNK_TOKENS:-512}"
    )
    [[ "${PAD_DISABLE_PREFIX_TRUST:-0}" == 1 ]] && OPTS+=(--pad-disable-prefix-trust)
    [[ "${PAD_PREFIX_WRONG_ONLY:-0}" == 1 ]] && OPTS+=(--pad-prefix-wrong-only)
    [[ "${PAD_DISABLE_PIVOTAL:-0}" == 1 ]] && OPTS+=(--pad-disable-pivotal)
    [[ "${PAD_DISABLE_SEQ_NORM:-0}" == 1 ]] && OPTS+=(--pad-disable-seq-norm)
    [[ "${PAD_DISABLE_ADAPTIVE_DIV:-0}" == 1 ]] && OPTS+=(--pad-disable-adaptive-div)
fi

export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export WANDB_DISABLED=True
export TF_CPP_MIN_LOG_LEVEL=3
if [[ "$VLLM_ENABLE_SLEEP_MODE" != 1 ]]; then
    export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
fi
export VLLM_ENABLE_V1_MULTIPROCESSING="${VLLM_ENABLE_V1_MULTIPROCESSING:-0}"
export PYTHONPATH="$BASE_PATH${PYTHONPATH:+:$PYTHONPATH}"
export CODE_BASE=HF

CMD=(torchrun "${DISTRIBUTED_ARGS[@]}" "$BASE_PATH/methods/rivad_3/finetune.py" "${OPTS[@]}" "$@")
printf 'CUDA_VISIBLE_DEVICES=%s\nCommand: ' "$CUDA_VISIBLE_DEVICES"
printf '%q ' "${CMD[@]}"
printf '\n'

if [[ "${DRY_RUN:-0}" == 1 ]]; then exit 0; fi
mkdir -p -- "$SAVE_PATH"
exec "${CMD[@]}"
