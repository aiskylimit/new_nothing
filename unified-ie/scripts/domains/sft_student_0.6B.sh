#! /bin/bash
# SFT of the Qwen3-0.6B student (full fine-tuning, CE only) on all three tasks of the biomedical or Vietnamese
# data at once, as sft_student_0.6B_mt_v2.sh does for general_domain (same hyperparameters, 5 epochs).
# Baseline of the multi-teacher students (bam_0.6B_4B.sh with DOMAIN=<domain>, same data).
#   bash scripts/domains/sft_student_0.6B.sh specific_domain   # NER + RE + EE, 3 datasets, 13,270 train rows
#   bash scripts/domains/sft_student_0.6B.sh vietnamese        # NER + RE + EE, 3 datasets, 16,127 train rows
# Dev/test are scored per task; the checkpoint is picked on the mean of the task dev scores.
# DATASET=<name> (bc5cdr, ddi, phee, vlsp2021, vlsp2020, bkee): only that dataset's rows of <domain>/all, the
# SFT baseline of a single-teacher KD run (bam_0.6B_4B.sh with the same DATASET); saved under sft_0.6B_all_<name>.
# TRAIN_ROWS=<json> (tools/build_selection.py): only those train rows, in that order, adds _rows<file name>;
# CURRICULUM=K: the first K epochs walk them in file order (easy to hard), the rest shuffled, adds _cur<K>;
# BUCKETS=B: those epochs cut the order into B equal parts, shuffled inside each part, adds _b<B>.
# MIX=bc5cdr=50-30-20,phee=30-30-40,ddi=20-40-40: with BUCKETS, the parts hold those percents of each dataset's
# rows, dealt at random every epoch (no easy-to-hard order), adds _mix<MIX>.
# EPOCHS=5: training epochs; another value adds _e<EPOCHS>.
# FAMILY=llama: Llama-3.2-1B-Instruct instead, data in processed_data/<domain>/all/llama (tools/qwen_to_llama.py),
# saved under results/llama3/<domain>/sft_1B_all.
# Data: processed_data/<domain>/all/qwen and data/<domain>/label_map.tsv. Saved under
# results/qwen3/<domain>/sft_0.6B_all. Standalone: run9.sh-style GPU and PORT (defaults below).

GPUS=(${GPU:-0})
export CUDA_VISIBLE_DEVICES=$(IFS=,; echo "${GPUS[*]}")

MASTER_ADDR=localhost
MASTER_PORT=${PORT:-29600}
NNODES=1
NODE_RANK=0
GPUS_PER_NODE=${#GPUS[@]}

DISTRIBUTED_ARGS="--nproc_per_node $GPUS_PER_NODE                   --nnodes $NNODES                   --node_rank $NODE_RANK                   --master_addr $MASTER_ADDR                   --master_port $MASTER_PORT"

DOMAIN=$1   # specific_domain | vietnamese
if [ -z "${DOMAIN}" ]; then
    echo "usage: bash scripts/domains/sft_student_0.6B.sh <specific_domain|vietnamese>"
    exit 1
fi
DATA=all
BASE_PATH=.
# model
CKPT_NAME="qwen3-0.6B"
CKPT="Qwen/Qwen3-0.6B"
[ -d models/Qwen3-0.6B ] && CKPT="models/Qwen3-0.6B"   # local copy from download.txt
FAMILY=${FAMILY:-qwen} RESULTS=qwen3 SIZE=0.6B
if [ "${FAMILY}" = llama ]; then
    CKPT_NAME="llama3.2-1B" CKPT="models/Llama-3.2-1B-Instruct" RESULTS=llama3 SIZE=1B
fi
# data
DATA_DIR="${BASE_PATH}/processed_data/${DOMAIN}/${DATA}/${FAMILY}/"
[ -f ${DATA_DIR}/train_0.bin ] || { echo "missing ${DATA_DIR}: unpack ${DOMAIN}.zip (run9.sh does)"; exit 1; }
# hp: one 80GB GPU (B200): micro-batch 16 x GRAD_ACC 2 = effective batch 32, as the general_domain students
BATCH_SIZE=16
LR=0.00005
STUDENT_LORA=${STUDENT_LORA:-0}           # 8 = LoRA student of the EventKD paper (see below), adds _lora8
[ "${STUDENT_LORA}" != 0 ] && LR=0.0001
LR=${STUDENT_LR:-${LR}}                   # STUDENT_LR=0.0002 overrides the lr, adds _lr<value>
GRAD_ACC=2
EVAL_BATCH_SIZE=128
EPOCHS=${EPOCHS:-5}
# length
MAX_LENGTH=768
# runtime
DATASET=${DATASET:-}
TRAIN_ROWS=${TRAIN_ROWS:-}
CURRICULUM=${CURRICULUM:-0}
BUCKETS=${BUCKETS:-0}
MIX=${MIX:-}
EVAL_MODE=${EVAL_MODE:-every}   # every: test answers after every epoch; best: only when dev improves
SEED=${SEED:-42}               # another value adds _seed<SEED> to the save dir
SAVE_PATH="${BASE_PATH}/results/${RESULTS}/${DOMAIN}/sft_${SIZE}_${DATA}${DATASET:+_${DATASET}}$([ "${STUDENT_LORA}" != 0 ] && echo "_lora${STUDENT_LORA}")${STUDENT_LR:+_lr${STUDENT_LR}}${TRAIN_ROWS:+_rows$(basename ${TRAIN_ROWS} .json)}$([ "${CURRICULUM}" != 0 ] && echo "_cur${CURRICULUM}")$([ "${BUCKETS}" != 0 ] && echo "_b${BUCKETS}")${MIX:+_mix${MIX//[=,]/}}$([ "${EPOCHS}" != 5 ] && echo "_e${EPOCHS}")$([ "${SEED}" != 42 ] && echo "_seed${SEED}")"

OPTS=""
# model
OPTS+=" --base-path ${BASE_PATH}"
OPTS+=" --model-path ${CKPT}"
OPTS+=" --ckpt-name ${CKPT_NAME}"
OPTS+=" --model-type ${FAMILY}"
OPTS+=" --n-gpu ${GPUS_PER_NODE}"
# data
OPTS+=" --data-dir ${DATA_DIR}"
OPTS+=" --num-workers 0"
OPTS+=" --dev-num -1"
[ -n "${DATASET}" ] && OPTS+=" --datasets ${DATASET}"
[ -n "${TRAIN_ROWS}" ] && OPTS+=" --train-rows ${TRAIN_ROWS}"
OPTS+=" --curriculum-epochs ${CURRICULUM}"
OPTS+=" --curriculum-buckets ${BUCKETS}"
[ -n "${MIX}" ] && OPTS+=" --curriculum-mix ${MIX}"
# score each source dataset in its own labels; dev answers every epoch, test answers every epoch
# (EVAL_MODE=every) or when the mean of the task scores on dev improves (best)
OPTS+=" --label-map ${BASE_PATH}/data/${DOMAIN}/label_map.tsv"
OPTS+=" --eval-gen-mode ${EVAL_MODE}"
# pad each batch to its longest row
OPTS+=" --dynamic-pad"
# hp
OPTS+=" --lr ${LR}"
OPTS+=" --batch-size ${BATCH_SIZE}"
OPTS+=" --eval-batch-size ${EVAL_BATCH_SIZE}"
OPTS+=" --gradient-accumulation-steps ${GRAD_ACC}"
OPTS+=" --warmup-iters 0"
OPTS+=" --warmup-ratio 0.1"
OPTS+=" --lr-decay-style wrmup_cosine"
OPTS+=" --weight-decay 1e-2"
OPTS+=" --clip-grad 1.0"
OPTS+=" --epochs ${EPOCHS}"
# length: the rows were tokenized with --max-prompt-length 480 --max-length 768
OPTS+=" --max-length ${MAX_LENGTH}"
OPTS+=" --max-prompt-length 480"
# runtime
OPTS+=" --do-train"
OPTS+=" --do-valid"
OPTS+=" --eval-gen"
OPTS+=" --save-interval -1"
OPTS+=" --eval-interval -1"
OPTS+=" --log-interval 20"
OPTS+=" --mid-log-num -1"
OPTS+=" --save ${SAVE_PATH}"
# seed
OPTS+=" --seed ${SEED}"
# deepspeed
OPTS+=" --deepspeed"
OPTS+=" --deepspeed_config ${BASE_PATH}/configs/deepspeed/ds_config_bf16.json"
# type
OPTS+=" --type lm"
# STUDENT_LORA > 0: LoRA student as in the EventKD paper (rank STUDENT_LORA, alpha 16, dropout 0.1, every
# projection), lr 1e-4; 0 = full fine-tuning
[ "${STUDENT_LORA}" != 0 ] && OPTS+=" --peft lora --peft-lora-r ${STUDENT_LORA} --peft-lora-alpha 16 --peft-lora-dropout 0.1"
# gen: greedy (no --do-sample)


export NCCL_DEBUG=""
export WANDB_DISABLED=True
export TF_CPP_MIN_LOG_LEVEL=3
export PYTHONPATH=${BASE_PATH}
CMD="torchrun ${DISTRIBUTED_ARGS} ${BASE_PATH}/finetune.py ${OPTS}"

echo ${CMD}
echo "PYTHONPATH=${PYTHONPATH}"
mkdir -p ${SAVE_PATH}
${CMD}
