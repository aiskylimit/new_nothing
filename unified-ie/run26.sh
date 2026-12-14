#! /bin/bash
# run22-24's bio settings on the other two domains, each on its "random" selection (2000 rows per dataset at random,
# GENEVA all its 1872; tools/build_selection.py --random-only, no teacher dumps), LoRA r8, 10 epochs, lr 2e-4,
# KD 0.9, H200 teachers (each row distilled from its own dataset's teacher):
#    vn       Vietnamese: BKEE (EE) + VLSP2021 (NER) + VLSP2020 (RE), bam DATA=all, 6000 rows
#    general  mt_v2: ACE, GENEVA, MAVEN, RAMS (EE) + CoNLL03, OntoNotes (NER) + TACRED, FewRel (RE), 15,872 rows
# jobs per domain (log2/<vn|general>_sel_random_<order>_e10_<job>.log):
#    shuf_e10_sft                   SFT (CE only)
#    shuf_e10_rkl / srkl / csd      RKL, DistiLLM loss (skewed RKL), CSD
#    shuf_e10_eventkd_csd           EventKD with csd (span loss 1.0, layers 25/28 <-> 33/36)
#    tmix_e10_csd / eventkd_csd     task-mix curriculum, 3 parts per epoch, each dataset's rows dealt at random
#                                   by its task: NER 50/30/20 %, EE 30/30/40 %, RE 20/40/40 % (MIX, as run24)
#    shuf_e10_eventkd_csd_Lcka / Llast / Lmid   span layer pairs 16/24/27 <-> 19/32/35, 28 <-> 36, 14/21 <-> 18/27
#    shuf_e10_adaptive_sfkl / csd   full DistiLLM (student-generated rows, replay buffer), no span loss
# = 2 x 12 = 24 jobs on GPUs 0, 1, 2, 3, 6 (GPUS="..." picks others). vn ~2 h a job as bio; general ~2.6x the rows plus
# 8 dev/test sets every epoch, roughly 6 h or more; adaptive slower (no dynamic padding). A job whose console log
# already holds a finished run (WorkerState.SUCCEEDED) is skipped; FORCE=1 runs it again.
# results: grep -h 'RESULT test' log2/vn_sel_random_*_e10_*.log log2/general_sel_random_*_e10_*.log
# SMOKE=1 bash run26.sh: every job trains 2 optimizer steps on 64 rows, saves, scores 16 dev and 16 test rows,
# into results_smoke/ and log2/smoke_*.log on port +1 (never skipped).
cd "$(dirname "$0")"
mkdir -p log2

# every run needs the unified-ie venv (peft etc.); the image's own python3.10 has no peft
VENV=/mnt/local/uvenvs/unified-ie
if [ ! -f "${VENV}/bin/activate" ]; then
    echo "ERROR: ${VENV} does not exist: run install.sh" >&2
    exit 1
fi
source "${VENV}/bin/activate"

# the pod's PET_* rendezvous variables would override --master_port (see run.sh)
for v in $(compgen -e | grep '^PET_' || true); do unset "${v}"; done

# data: vietnamese.zip (download.txt) holds data/vietnamese/label_map.tsv and processed_data/vietnamese;
# mt_v2 comes from mt_v2.zip or processed_data.zip
if [ ! -f data/vietnamese/label_map.tsv ] || [ ! -f processed_data/vietnamese/all/qwen/train_0.bin ]; then
    [ -f vietnamese.zip ] || { echo "missing vietnamese.zip: fetch it with download.txt first"; exit 1; }
    echo "unpacking vietnamese.zip"
    python -c "import zipfile; zipfile.ZipFile('vietnamese.zip').extractall('.')" || exit 1
fi
[ -f processed_data/general_domain/mt_v2/qwen/train_0.bin ] || python tools/unpack_data.py mt_v2 || exit 1
for f in data/general_domain/ee_label_map.tsv data/general_domain/ner_label_map.tsv; do
    [ -f ${f} ] || { echo "missing ${f}"; exit 1; }
done

teacher_home () { echo $1/teachers/h200_qwen3-4b; }
for t in vietnamese/sft_4B_ner_vlsp2021 vietnamese/sft_4B_re_vlsp2020 vietnamese/sft_4B_ee_bkee \
         general_domain/sft_4B_ee_v2_ace general_domain/sft_4B_ee_v2_geneva general_domain/sft_4B_ee_v2_maven \
         general_domain/sft_4B_ee_v2_rams general_domain/sft_4B_ner_v2_conll03 general_domain/sft_4B_ner_v2_ontonotes \
         general_domain/sft_4B_re_tacred general_domain/sft_4B_re_fewrel; do
    python tools/best_lora.py $(teacher_home ${t%%/*})/${t#*/} > /dev/null || { echo "missing teacher ${t}: fetch download.txt"; exit 1; }
done

# the row selections (CPU, a few seconds)
VN_SEL=selections/vietnamese/n2000/random.json
GEN_SEL=selections/general_domain/n2000/random.json
[ -f ${VN_SEL} ] || python tools/build_selection.py --domain vietnamese --data all --n 2000 --random-only || exit 1
[ -f ${GEN_SEL} ] || python tools/build_selection.py --domain general_domain --data mt_v2 --n 2000 --random-only || exit 1

PREFIX="" PORT_OFFSET=0
if [ "${SMOKE:-0}" = 1 ]; then
    # a torchrun wrapper appends the smoke flags (argparse keeps the last value) and moves only the --save
    # dir to results_smoke/
    PREFIX="smoke_" PORT_OFFSET=1
    mkdir -p log2/smoke_bin
    cat > log2/smoke_bin/torchrun <<EOF
#!/bin/bash
args=() prev=""
for a in "\$@"; do
    [ "\${prev}" = "--save" ] && a="\${a/results\/qwen3/results_smoke/qwen3}"
    args+=("\${a}") prev="\${a}"
done
exec $(command -v torchrun) "\${args[@]}" --train-num 64 --dev-num 16 --epochs 1
EOF
    chmod +x log2/smoke_bin/torchrun
    export PATH="${PWD}/log2/smoke_bin:${PATH}"
fi

LORA="STUDENT_LORA=8 STUDENT_LR=0.0002 EPOCHS=10"
KD="${LORA} KD_SCHEDULE=constant KD_RATIO=0.9"
BAM="bash scripts/general_domain/bam_0.6B_4B.sh"
declare -A SEL=([vn]=${VN_SEL} [general]=${GEN_SEL})
declare -A DENV=([vn]="DOMAIN=vietnamese TEACHER_HOME=$(teacher_home vietnamese)"
                [general]="DOMAIN=general_domain TEACHER_HOME=$(teacher_home general_domain)")
declare -A DATA=([vn]=all [general]=mt_v2)
declare -A SFT=([vn]="bash scripts/domains/sft_student_0.6B.sh vietnamese"
                [general]="bash scripts/general_domain/mt/sft_student_0.6B_mt_v2.sh")
declare -A MIXES=([vn]="vlsp2021=50-30-20,bkee=30-30-40,vlsp2020=20-40-40"
                  [general]="conll03=50-30-20,ontonotes=50-30-20,ace=30-30-40,geneva=30-30-40,maven=30-30-40,rams=30-30-40,tacred=20-40-40,fewrel=20-40-40")
declare -A LAYERS=([cka]="S_LAYERS='16 24 27' T_LAYERS='19 32 35'" [last]="S_LAYERS=28 T_LAYERS=36"
                   [mid]="S_LAYERS='14 21' T_LAYERS='18 27'")

# every job as <log name> "<env and command>", dealt round-robin to the GPUs
GPU_LIST=(${GPUS:-0 1 2 3 6})
declare -A JOBS
k=0
add () {  # add <log name> <env and command>
    local g=${GPU_LIST[$((k % ${#GPU_LIST[@]}))]}
    JOBS[$g]+="$1|$2;"
    k=$((k + 1))
}
for d in vn general; do
    shuf="TRAIN_ROWS=${SEL[$d]} CURRICULUM=0"
    tmix="TRAIN_ROWS=${SEL[$d]} CURRICULUM=10 BUCKETS=3 MIX=${MIXES[$d]}"
    bam="${DENV[$d]} ${BAM} ${DATA[$d]}"
    add ${d}_sel_random_shuf_e10_sft "${shuf} ${LORA} ${SFT[$d]}"
    for loss in rkl srkl csd; do
        add ${d}_sel_random_shuf_e10_${loss} "${shuf} ${KD} KD_TYPE=${loss} ${bam}"
    done
    add ${d}_sel_random_shuf_e10_eventkd_csd "${shuf} ${KD} KD_TYPE=csd W_SPAN=1.0 ${bam}"
    add ${d}_sel_random_tmix_e10_csd "${tmix} ${KD} KD_TYPE=csd W_SPAN=0 ${bam}"
    add ${d}_sel_random_tmix_e10_eventkd_csd "${tmix} ${KD} KD_TYPE=csd W_SPAN=1.0 ${bam}"
    for l in cka last mid; do
        add ${d}_sel_random_shuf_e10_eventkd_csd_L${l} "${shuf} ${KD} KD_TYPE=csd W_SPAN=1.0 ${LAYERS[$l]} ${bam}"
    done
    for loss in sfkl csd; do
        add ${d}_sel_random_shuf_e10_adaptive_${loss} "${shuf} ${KD} KD_TYPE=adaptive-${loss} W_SPAN=0 ${bam}"
    done
done

QUEUE_LOGS=() QUEUE_PIDS=()
for gpu in "${GPU_LIST[@]}"; do
    mark=log2/.${PREFIX}run26_gpu${gpu}_started
    cmd=": > ${mark}; " names=""
    IFS=';' read -ra list <<< "${JOBS[$gpu]}"
    for job in "${list[@]}"; do
        name=${job%%|*} run=${job#*|}
        log=log2/${PREFIX}${name}.log
        if [ "${SMOKE:-0}" != 1 ] && [ "${FORCE:-0}" != 1 ] && grep -q "WorkerState.SUCCEEDED" ${log} 2>/dev/null; then
            echo "skip ${name}: already finished (${log}); FORCE=1 runs it again"
            continue
        fi
        cmd+="GPU=${gpu} PORT=$((30400 + 10 * gpu + PORT_OFFSET)) ${run} > ${log} 2>&1; "
        QUEUE_LOGS+=("${log}") names+=" ${name}"
        rm -f ${log}
    done
    [ -z "${names}" ] && { echo "gpu${gpu}: nothing left"; continue; }
    rm -f ${mark}
    nohup bash -c "${cmd}" > /dev/null 2>&1 &
    pid=$!
    QUEUE_PIDS+=(${pid})
    # the runner hangs up the session as soon as this script exits; a queue still starting up dies then
    # without a log (see run.sh). Wait until the queue's own bash runs.
    for i in $(seq 50); do [ -f ${mark} ] && break; sleep 0.2; done
    if [ -f ${mark} ]; then
        echo "started gpu${gpu} (pid ${pid}):${names}"
    else
        echo "gpu${gpu} queue did not start within 10 s"
    fi
done

if [ ${#QUEUE_PIDS[@]} = 0 ]; then
    echo "every run26 job already finished; FORCE=1 runs them again"
    exit 0
fi
echo "results: grep -h 'RESULT test' ${QUEUE_LOGS[*]}"

# the logs also go to this console until every queue ends; if the runner stops this script, only the
# console copy stops, the training goes on
tail -n +1 -F "${QUEUE_LOGS[@]}" 2>/dev/null &
TAIL=$!
alive () { for p in "${QUEUE_PIDS[@]}"; do kill -0 ${p} 2>/dev/null && return 0; done; return 1; }
while alive; do sleep 60; done
kill ${TAIL} 2>/dev/null
echo "run26 queues finished"
