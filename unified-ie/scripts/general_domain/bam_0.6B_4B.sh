#! /bin/bash
# Multi-teacher KD as in BAM (Clark et al. 2019): the Qwen3-0.6B student (full fine-tuning) learns from one
# Qwen3-4B LoRA teacher per source dataset, each row distilled from the teacher of its own dataset.
#   bash scripts/general_domain/bam_0.6B_4B.sh mt_v2   # EE + NER + RE in one student, 8 teachers
#   bash scripts/general_domain/bam_0.6B_4B.sh ee_v1   # EE only (ee_v1 or ee_v2), 4 teachers
#   DOMAIN=specific_domain bash scripts/general_domain/bam_0.6B_4B.sh all   # biomedical, 3 teachers
#   DOMAIN=vietnamese bash scripts/general_domain/bam_0.6B_4B.sh all        # Vietnamese, 3 teachers
# DOMAIN (default general_domain) picks data/<domain>, processed_data/<domain> and results/qwen3/<domain>;
# the other domains' teachers come from scripts/domains/sft_teacher_4B.sh, their SFT student from
# scripts/domains/sft_student_0.6B.sh.
# Same data and hyperparameters as the SFT student of that folder (sft_student_0.6B_mt_v2.sh,
# sft_student_0.6B_ee_v*.sh), so that student is the baseline.
# Each part is a switch (env variable, default = BAM); the run dir is named after them:
#   KD_SCHEDULE=anneal    BAM teacher annealing (KD weight 1 -> 0); constant = fixed KD_RATIO
#   KD_TYPE=fkl           forward KL, BAM's loss; sfkl = skewed forward KL of EventKD
#                         (also rkl, srkl, csd, amid: the KD baselines of run11.sh); adaptive-<loss> (adaptive-sfkl,
#                         adaptive-csd) = full DistiLLM: that loss plus its adaptive student-generated rows with a
#                         replay buffer (--student-gen); needs W_SPAN=0
#   W_SPAN=0              span loss off; 1.0 = EventKD span loss on teacher layers 33/36 (spans: EE trigger,
#                         type, argument, role; NER entity, type; RE subject, relation, object)
#   SPAN_LOCATE=response  with W_SPAN > 0: every span where the answer JSON writes it; legacy = the original
#                         EventKD search (first span usually in the input sentence, the rest in the answer)
#   SPAN_SCHEDULE=kd      with W_SPAN > 0: the span loss is part of the KD term (fades with annealing);
#                         constant = added on its own with weight W_SPAN all through training
#   SPAN_DIST=mse         with W_SPAN > 0: span similarities compared by squared difference (EventKD code);
#                         l1 = absolute difference, as the EventKD paper writes it (adds _l1 to the run dir)
#   KD_TOKEN_WEIGHT=none  teacher = each label token's KD weight times the teacher's probability of the gold
#                         token, its CE gets the rest (learn the gold label where the teacher is wrong or unsure)
#                         trust = weight min(p_T(gold) / p_S(gold), 1) (TrOPD's trust region on gold tokens:
#                         less KD where the teacher trusts the gold token less than the student); trust_bern = a
#                         0/1 draw with that probability; trust_hard = 1 where p_T(gold) >= p_S(gold), else 0.
#                         fkl, sfkl, rkl, srkl and csd; adds _tw / _trust / _trustb / _trusth
#   TRUST_POW=1           trust / trust_bern: weight to this power (2 = cut KD harder); other values add _tpow<P>
#   KD_GAP=none           dev / test = one KD ratio per teacher instead of KD_RATIO (KD_RATIO until the first
#                         evaluation, then 0.5 to 0.9 from the student's F1 gap to that teacher on dev or test;
#                         mto.GapKD). test is an oracle, not a result. Needs KD_SCHEDULE=constant, W_SPAN=0;
#                         adds _kdgap<split> to the run dir
#   MTO=none              one token mean over the batch; equal = mean of the EE, NER, RE losses; famo = FAMO;
#                         nashmtl = Nash-MTL; fairgrad = FairGrad (FAIRGRAD_ALPHA=2.0) task weights (mto.py).
#                         Each task's loss is CE, KD and span loss of its rows. nashmtl and fairgrad compute
#                         every task's gradient: one extra backward pass per task, so 2 to 4x slower.
#                         amtl = Achievement-based MTL: weights from each task's dev score over its teacher's
#                         (read from the teachers' log.txt), set after every dev evaluation; AMTL_POTENTIAL=
#                         "ee=76.2,ner=89.4,re=45.0" (dev %) overrides the teacher scores
#   W_FDD=0              FDD baseline (Gong et al. 2025, from open-ed/fdd_finetune.py) off; 1.0 = its loss
#                         added to the KD term on the S_LAYERS / T_LAYERS pairs (open-ed: S_LAYERS="9 18"
#                         T_LAYERS="11 23", KD_TYPE=sfkl); adds _fdd<W_FDD> to the run dir
#   S_LAYERS="25 28"      student layers of the span loss; T_LAYERS="33 36" the teacher layers they pair with
#   T_LAYERS="33 36"      (index as in HF hidden_states). Other values add _L<student>to<teacher> to the run dir
#   DATASET=              all source datasets of DATA; one name (ace, conll03, fewrel, ...) = only its rows and
#                         its one teacher, so no multi-teacher: with KD_SCHEDULE=constant that is plain
#                         single-teacher KD, as in the EventKD paper. Saved under bam_0.6B_4B_<DATA>_<DATASET>/
#   SUBSET=               all train rows; 0.5 = fixed square-root subset (same rows as the SFT student's SUBSET=0.5)
#   TRAIN_ROWS=           JSON of train rows (tools/build_selection.py, run20.sh): only those rows, in that order;
#                         adds _rows<file name> to the run dir
#   CURRICULUM=0          K = the first K epochs walk TRAIN_ROWS in file order (easy to hard), the rest shuffled;
#                         adds _cur<K> to the run dir
#   BUCKETS=0             with CURRICULUM: B = cut the order into B equal parts (easy .. hard), shuffled inside each
#                         part every epoch; adds _b<B> to the run dir
#   MIX=                  with BUCKETS: percent of each dataset's rows per part, e.g. bc5cdr=50-30-20,phee=30-30-40,
#                         ddi=20-40-40, dealt at random every epoch (no easy-to-hard order); adds _mix<MIX> to the run dir
#   TEACHERS=             name=lora_dir,...; empty = best dev epoch of each teacher run in results/ below
#   TEACHER_HOME=         dir that holds the teacher runs (sft_4B_*); empty = results/qwen3/<DOMAIN>
#   EVAL_MODE=every       test answers after every epoch (the table takes the epoch with the best dev);
#                         best = only when the dev score improves (faster, the setting up to run13)
#   SEED=42               training seed; another value adds _seed<SEED> to the run dir
#   STUDENT_LORA=0        full fine-tuning of the student; 8 = LoRA rank 8, alpha 16, dropout 0.1, lr 1e-4, the
#                         student of the EventKD paper; adds _lora<r> to the run dir
#   STUDENT_LR=           the lr above; a value (e.g. 0.0002) overrides it and adds _lr<value> to the run dir
#   FAMILY=qwen           llama = Llama-3.2-1B-Instruct student, Meta-Llama-3-8B-Instruct teachers (sft_8B_*, from
#                         scripts/domains/sft_teacher_4B.sh with FAMILY=llama), data in <DATA>/llama
#                         (tools/qwen_to_llama.py), span layers 14 16 / 29 32 (same relative depth as
#                         25 28 / 33 36), saved under results/llama3/<domain>/bam_1B_8B_<DATA>
#   EPOCHS=5              training epochs; another value adds _e<EPOCHS> to the run dir
# e.g. KD_SCHEDULE=constant KD_TYPE=sfkl W_SPAN=1.0 bash scripts/general_domain/bam_0.6B_4B.sh ee_v1
# Standalone; run.sh-style GPU and PORT (defaults below).

GPUS=(${GPU:-7})
export CUDA_VISIBLE_DEVICES=$(IFS=,; echo "${GPUS[*]}")

MASTER_ADDR=localhost
MASTER_PORT=${PORT:-29575}
NNODES=1
NODE_RANK=0
GPUS_PER_NODE=${#GPUS[@]}

DISTRIBUTED_ARGS="--nproc_per_node $GPUS_PER_NODE                   --nnodes $NNODES                   --node_rank $NODE_RANK                   --master_addr $MASTER_ADDR                   --master_port $MASTER_PORT"

DATA=${1:-mt_v2}
DOMAIN=${DOMAIN:-general_domain}
BASE_PATH=.
MAPS=${BASE_PATH}/data/${DOMAIN}
# per data folder: teacher runs (dataset=results dir), label maps, prompt width
case ${DOMAIN}:${DATA} in
    general_domain:ee_v1|general_domain:ee_v2)
        TEACHER_RUNS="ace=sft_4B_${DATA}_ace geneva=sft_4B_${DATA}_geneva maven=sft_4B_${DATA}_maven rams=sft_4B_${DATA}_rams"
        LABEL_MAP=${MAPS}/ee_label_map.tsv
        MAX_PROMPT=460;;
    general_domain:mt_v2)
        TEACHER_RUNS="ace=sft_4B_ee_v2_ace geneva=sft_4B_ee_v2_geneva maven=sft_4B_ee_v2_maven rams=sft_4B_ee_v2_rams"
        TEACHER_RUNS+=" conll03=sft_4B_ner_v2_conll03 ontonotes=sft_4B_ner_v2_ontonotes"
        TEACHER_RUNS+=" tacred=sft_4B_re_tacred fewrel=sft_4B_re_fewrel"
        LABEL_MAP=${MAPS}/ee_label_map.tsv,${MAPS}/ner_label_map.tsv
        MAX_PROMPT=480;;
    specific_domain:all)
        TEACHER_RUNS="bc5cdr=sft_4B_ner_bc5cdr ddi=sft_4B_re_ddi phee=sft_4B_ee_phee"
        LABEL_MAP=${MAPS}/label_map.tsv
        MAX_PROMPT=480;;
    vietnamese:all)
        TEACHER_RUNS="vlsp2021=sft_4B_ner_vlsp2021 vlsp2020=sft_4B_re_vlsp2020 bkee=sft_4B_ee_bkee"
        LABEL_MAP=${MAPS}/label_map.tsv
        MAX_PROMPT=480;;
    *)
        echo "unknown data folder ${DOMAIN}:${DATA} (general_domain: ee_v1, ee_v2, mt_v2; specific_domain, vietnamese: all)"
        exit 1;;
esac
# switches
KD_SCHEDULE=${KD_SCHEDULE:-anneal}
KD_RATIO=${KD_RATIO:-0.9}
KD_TYPE=${KD_TYPE:-fkl}
W_SPAN=${W_SPAN:-0}
SPAN_LOCATE=${SPAN_LOCATE:-response}
SPAN_SCHEDULE=${SPAN_SCHEDULE:-kd}
SPAN_DIST=${SPAN_DIST:-mse}
KD_TOKEN_WEIGHT=${KD_TOKEN_WEIGHT:-none}
TRUST_POW=${TRUST_POW:-1}
KD_GAP=${KD_GAP:-none}
MTO=${MTO:-none}
FAIRGRAD_ALPHA=${FAIRGRAD_ALPHA:-2.0}
AMTL_POTENTIAL=${AMTL_POTENTIAL:-}
W_FDD=${W_FDD:-0}
SUBSET=${SUBSET:-}
TRAIN_ROWS=${TRAIN_ROWS:-}
CURRICULUM=${CURRICULUM:-0}
BUCKETS=${BUCKETS:-0}
MIX=${MIX:-}
FAMILY=${FAMILY:-qwen} RESULTS=qwen3 SIZES=0.6B_4B S_DEFAULT="25 28" T_DEFAULT="33 36"
if [ "${FAMILY}" = llama ]; then
    RESULTS=llama3 SIZES=1B_8B S_DEFAULT="14 16" T_DEFAULT="29 32"
    TEACHER_RUNS=${TEACHER_RUNS//sft_4B_/sft_8B_}
fi
S_LAYERS=${S_LAYERS:-${S_DEFAULT}}
T_LAYERS=${T_LAYERS:-${T_DEFAULT}}
DATASET=${DATASET:-}
EVAL_MODE=${EVAL_MODE:-every}
SEED=${SEED:-42}
STUDENT_LORA=${STUDENT_LORA:-0}
if [ -n "${DATASET}" ]; then
    run=$(for t in ${TEACHER_RUNS}; do [ "${t%%=*}" = "${DATASET}" ] && echo ${t}; done)
    if [ -z "${run}" ]; then
        echo "no teacher for dataset ${DATASET} in ${DATA}"
        exit 1
    fi
    TEACHER_RUNS=${run}
fi
TEACHERS=${TEACHERS:-}
if [ -z "${TEACHERS}" ]; then
    for t in ${TEACHER_RUNS}; do
        lora=$(python tools/best_lora.py ${TEACHER_HOME:-${BASE_PATH}/results/${RESULTS}/${DOMAIN}}/${t#*=}) || exit 1
        TEACHERS+="${TEACHERS:+,}${t%%=*}=${lora}"
    done
fi
echo "teachers: ${TEACHERS}"
# model
CKPT_NAME="qwen3-0.6B"
CKPT="Qwen/Qwen3-0.6B"
[ -d models/Qwen3-0.6B ] && CKPT="models/Qwen3-0.6B"   # local copy from download.txt
TEACHER_CKPT_NAME="qwen3-4B"
TEACHER_CKPT="Qwen/Qwen3-4B-Instruct-2507"
[ -d models/Qwen3-4B-Instruct-2507 ] && TEACHER_CKPT="models/Qwen3-4B-Instruct-2507"
if [ "${FAMILY}" = llama ]; then
    CKPT_NAME="llama3.2-1B" CKPT="models/Llama-3.2-1B-Instruct"
    TEACHER_CKPT_NAME="llama3-8B" TEACHER_CKPT="models/Meta-Llama-3-8B-Instruct"
fi
# data (folders added after the first processed_data.zip, like mt_v2, come out of the zip here)
DATA_DIR="${BASE_PATH}/processed_data/${DOMAIN}/${DATA}/${FAMILY}/"
if [ ! -f ${DATA_DIR}/train_0.bin ]; then
    [ "${DOMAIN}" = general_domain ] || { echo "missing ${DATA_DIR}: unpack ${DOMAIN}.zip (run9.sh does)"; exit 1; }
    python tools/unpack_data.py ${DATA} || exit 1
fi
# hp: as the SFT student (LR, epochs, effective batch 32), but micro-batch 8 x GRAD_ACC 4 instead of
# 16 x 2: the teacher forward and the full-vocabulary KL need room on one 80GB GPU
BATCH_SIZE=8
LR=0.00005
[ "${STUDENT_LORA}" != 0 ] && LR=0.0001   # the EventKD paper's LoRA student
LR=${STUDENT_LR:-${LR}}
GRAD_ACC=4
EVAL_BATCH_SIZE=128
EPOCHS=${EPOCHS:-5}
# length
MAX_LENGTH=768
# runtime
RUN=${KD_TYPE}_${KD_SCHEDULE}$([ "${KD_SCHEDULE}" = constant ] && echo "_kd${KD_RATIO}")$([ "${KD_TOKEN_WEIGHT}" = teacher ] && echo "_tw")$([ "${KD_TOKEN_WEIGHT}" = trust ] && echo "_trust")$([ "${KD_TOKEN_WEIGHT}" = trust_bern ] && echo "_trustb")$([ "${KD_TOKEN_WEIGHT}" = trust_hard ] && echo "_trusth")$([ "${TRUST_POW}" != 1 ] && echo "_tpow${TRUST_POW}")$([ "${KD_GAP}" != none ] && echo "_kdgap${KD_GAP}")_span${W_SPAN}$([ "${W_SPAN}" != 0 ] && echo "_${SPAN_LOCATE}")$([ "${W_SPAN}" != 0 ] && [ "${SPAN_SCHEDULE}" = constant ] && echo "_spanconst")$([ "${W_SPAN}" != 0 ] && [ "${SPAN_DIST}" != mse ] && echo "_${SPAN_DIST}")${SUBSET:+_subset${SUBSET}}$([ "${MTO}" != none ] && echo "_mto${MTO}")$([ "${MTO}" = fairgrad ] && echo "${FAIRGRAD_ALPHA}")$([ "${W_FDD}" != 0 ] && echo "_fdd${W_FDD}")
[ "${S_LAYERS}" != "${S_DEFAULT}" ] || [ "${T_LAYERS}" != "${T_DEFAULT}" ] && RUN+="_L${S_LAYERS// /-}to${T_LAYERS// /-}"
[ -n "${TRAIN_ROWS}" ] && RUN+="_rows$(basename ${TRAIN_ROWS} .json)"
[ "${CURRICULUM}" != 0 ] && RUN+="_cur${CURRICULUM}"
[ "${BUCKETS}" != 0 ] && RUN+="_b${BUCKETS}"
[ -n "${MIX}" ] && RUN+="_mix${MIX//[=,]/}"
[ "${STUDENT_LORA}" != 0 ] && RUN+="_lora${STUDENT_LORA}"
[ -n "${STUDENT_LR:-}" ] && RUN+="_lr${STUDENT_LR}"
[ "${EPOCHS}" != 5 ] && RUN+="_e${EPOCHS}"
[ "${SEED}" != 42 ] && RUN+="_seed${SEED}"
SAVE_PATH="${BASE_PATH}/results/${RESULTS}/${DOMAIN}/bam_${SIZES}_${DATA}${DATASET:+_${DATASET}}/${RUN}"

OPTS=""
# model
OPTS+=" --base-path ${BASE_PATH}"
OPTS+=" --model-path ${CKPT}"
OPTS+=" --ckpt-name ${CKPT_NAME}"
OPTS+=" --teacher-model-path ${TEACHER_CKPT}"
OPTS+=" --teacher-ckpt-name ${TEACHER_CKPT_NAME}"
OPTS+=" --teacher-peft-paths ${TEACHERS}"
OPTS+=" --model-type ${FAMILY}"
OPTS+=" --n-gpu ${GPUS_PER_NODE}"
# data
OPTS+=" --data-dir ${DATA_DIR}"
OPTS+=" --num-workers 0"
OPTS+=" --dev-num -1"
[ -n "${SUBSET}" ] && OPTS+=" --subset-alpha ${SUBSET}"
[ -n "${DATASET}" ] && OPTS+=" --datasets ${DATASET}"
[ -n "${TRAIN_ROWS}" ] && OPTS+=" --train-rows ${TRAIN_ROWS}"
OPTS+=" --curriculum-epochs ${CURRICULUM}"
OPTS+=" --curriculum-buckets ${BUCKETS}"
[ -n "${MIX}" ] && OPTS+=" --curriculum-mix ${MIX}"
# score each source dataset in its own labels; dev answers every epoch, test answers every epoch (EVAL_MODE=every)
# or when the dev score (mean per-dataset F1; for mt_v2 the mean of the EE, NER and RE scores) improves (best)
OPTS+=" --label-map ${LABEL_MAP}"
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
OPTS+=" --kd-schedule ${KD_SCHEDULE}"
OPTS+=" --kd-ratio ${KD_RATIO}"
OPTS+=" --kd-token-weight ${KD_TOKEN_WEIGHT}"
OPTS+=" --trust-power ${TRUST_POW}"
OPTS+=" --kd-gap ${KD_GAP}"
OPTS+=" --mto ${MTO}"
OPTS+=" --fairgrad-alpha ${FAIRGRAD_ALPHA}"
[ -n "${AMTL_POTENTIAL}" ] && OPTS+=" --amtl-potential ${AMTL_POTENTIAL}"
# length
OPTS+=" --max-length ${MAX_LENGTH}"
OPTS+=" --max-prompt-length ${MAX_PROMPT}"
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
# type: KD loss on the logits
OPTS+=" --type ${KD_TYPE}"
# adaptive-*: DistiLLM's student-generated rows, sampled with top_k 0, top_p 1.0, temperature 1.0 (the defaults)
[[ "${KD_TYPE}" == adaptive* ]] && OPTS+=" --student-gen"
# STUDENT_LORA > 0: LoRA student as in the EventKD paper (rank STUDENT_LORA, alpha 16, dropout 0.1, every
# projection), lr 1e-4; 0 = full fine-tuning
[ "${STUDENT_LORA}" != 0 ] && OPTS+=" --peft lora --peft-lora-r ${STUDENT_LORA} --peft-lora-alpha 16 --peft-lora-dropout 0.1"
# span loss
OPTS+=" --w-span-loss ${W_SPAN}"
OPTS+=" --span-locate ${SPAN_LOCATE}"
OPTS+=" --span-schedule ${SPAN_SCHEDULE}"
OPTS+=" --span-dist ${SPAN_DIST}"
OPTS+=" --w-fdd-loss ${W_FDD}"
OPTS+=" --teacher_layer_mapping ${T_LAYERS}"
OPTS+=" --student_layer_mapping ${S_LAYERS}"
# gen: greedy (no --do-sample)


export NCCL_DEBUG=""
export WANDB_DISABLED=True
export TF_CPP_MIN_LOG_LEVEL=3
export PYTHONPATH=${BASE_PATH}
CMD="torchrun ${DISTRIBUTED_ARGS} ${BASE_PATH}/span_finetune.py ${OPTS}"

echo ${CMD}
echo "PYTHONPATH=${PYTHONPATH}"
mkdir -p ${SAVE_PATH}
${CMD}
