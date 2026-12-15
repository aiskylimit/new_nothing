#! /bin/bash
# tuning EventKD csd on vn and bio, same setup as run26 / run27 ("random" 2000 rows per dataset, shuffled, LoRA r8,
# 10 epochs, lr 2e-4, KD 0.9, H200 teachers). Baselines stay without the gate.
# vn: EventKD (52.39) and its best gate trusth (52.73) still trail CSD (53.43), the gap sits in BKEE trigger and
# VLSP2020 RE, the part the gate does not touch is the span loss. So: lower span weight, lower KD, higher lr.
#    vn shuf_e10_eventkd_csd_span0.5          W_SPAN 0.5, no gate (span weight alone)
#    vn shuf_e10_eventkd_csd_trusth_span0.5   vn shuf_e10_eventkd_csd_trusth_span0.1
#    vn shuf_e10_eventkd_csd_trusth_kd0.7     vn shuf_e10_eventkd_csd_trusth_lr3e-4
# bio: best is EventKD trustb (68.64) vs CSD 68.03, tune around it:
#    bio shuf_e10_eventkd_csd_trustb_span0.5  bio shuf_e10_eventkd_csd_trustb_kd0.8
#    bio shuf_e10_eventkd_csd_trustb_lr3e-4   bio shuf_e10_eventkd_csd_trusth_span0.5
# = 9 jobs on GPUs 2, 3, 6 (GPUS="..." picks others), ~2 h a job, ~6 h in all. No wait for other runs.
# A job whose console log already holds a finished run (WorkerState.SUCCEEDED) is skipped; FORCE=1 runs it again.
# results: grep -h 'RESULT test.*tasks' log2/{bio,vn}_sel_random_shuf_e10_eventkd_csd_*{span0,kd0,lr3}*.log
# SMOKE=1 bash run28.sh: every job trains 2 optimizer steps on 64 rows, saves, scores 16 dev and 16 test rows,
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

# data: specific_domain.zip holds data/specific_domain/label_map.tsv and processed_data/specific_domain
if [ ! -f data/specific_domain/label_map.tsv ] || [ ! -f processed_data/specific_domain/all/qwen/train_0.bin ]; then
    [ -f specific_domain.zip ] || { echo "missing specific_domain.zip: fetch it with download.txt first"; exit 1; }
    echo "unpacking specific_domain.zip"
    python -c "import zipfile; zipfile.ZipFile('specific_domain.zip').extractall('.')" || exit 1
fi
# vietnamese.zip (download.txt) holds data/vietnamese/label_map.tsv and processed_data/vietnamese;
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
for t in specific_domain/sft_4B_ner_bc5cdr specific_domain/sft_4B_re_ddi specific_domain/sft_4B_ee_phee \
         vietnamese/sft_4B_ner_vlsp2021 vietnamese/sft_4B_re_vlsp2020 vietnamese/sft_4B_ee_bkee \
         general_domain/sft_4B_ee_v2_ace general_domain/sft_4B_ee_v2_geneva general_domain/sft_4B_ee_v2_maven \
         general_domain/sft_4B_ee_v2_rams general_domain/sft_4B_ner_v2_conll03 general_domain/sft_4B_ner_v2_ontonotes \
         general_domain/sft_4B_re_tacred general_domain/sft_4B_re_fewrel; do
    python tools/best_lora.py $(teacher_home ${t%%/*})/${t#*/} > /dev/null || { echo "missing teacher ${t}: fetch download.txt"; exit 1; }
done

# the row selections (CPU, a few seconds)
BIO_SEL=selections/specific_domain/n2000/random.json
[ -f ${BIO_SEL} ] || python tools/build_selection.py --domain specific_domain --n 2000 || exit 1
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
declare -A SEL=([bio]=${BIO_SEL} [vn]=${VN_SEL} [general]=${GEN_SEL})
declare -A DENV=([bio]="DOMAIN=specific_domain TEACHER_HOME=$(teacher_home specific_domain)"
                [vn]="DOMAIN=vietnamese TEACHER_HOME=$(teacher_home vietnamese)"
                [general]="DOMAIN=general_domain TEACHER_HOME=$(teacher_home general_domain)")
declare -A DATA=([bio]=all [vn]=all [general]=mt_v2)

# every job as <log name> "<env and command>", dealt round-robin to the GPUs
GPU_LIST=(${GPUS:-2 3 6})
declare -A JOBS
k=0
add () {  # add <log name> <env and command>
    local g=${GPU_LIST[$((k % ${#GPU_LIST[@]}))]}
    JOBS[$g]+="$1|$2;"
    k=$((k + 1))
}
d=vn
ek="TRAIN_ROWS=${SEL[$d]} CURRICULUM=0 ${LORA} KD_SCHEDULE=constant KD_TYPE=csd"
bam="${DENV[$d]} ${BAM} ${DATA[$d]}"
add vn_sel_random_shuf_e10_eventkd_csd_span0.5 "${ek} KD_RATIO=0.9 W_SPAN=0.5 ${bam}"
add vn_sel_random_shuf_e10_eventkd_csd_trusth_span0.5 "${ek} KD_RATIO=0.9 W_SPAN=0.5 KD_TOKEN_WEIGHT=trust_hard ${bam}"
add vn_sel_random_shuf_e10_eventkd_csd_trusth_span0.1 "${ek} KD_RATIO=0.9 W_SPAN=0.1 KD_TOKEN_WEIGHT=trust_hard ${bam}"
add vn_sel_random_shuf_e10_eventkd_csd_trusth_kd0.7 "${ek} KD_RATIO=0.7 W_SPAN=1.0 KD_TOKEN_WEIGHT=trust_hard ${bam}"
add vn_sel_random_shuf_e10_eventkd_csd_trusth_lr3e-4 "${ek/STUDENT_LR=0.0002/STUDENT_LR=0.0003} KD_RATIO=0.9 W_SPAN=1.0 KD_TOKEN_WEIGHT=trust_hard ${bam}"
d=bio
ek="TRAIN_ROWS=${SEL[$d]} CURRICULUM=0 ${LORA} KD_SCHEDULE=constant KD_TYPE=csd"
bam="${DENV[$d]} ${BAM} ${DATA[$d]}"
add bio_sel_random_shuf_e10_eventkd_csd_trustb_span0.5 "${ek} KD_RATIO=0.9 W_SPAN=0.5 KD_TOKEN_WEIGHT=trust_bern ${bam}"
add bio_sel_random_shuf_e10_eventkd_csd_trustb_kd0.8 "${ek} KD_RATIO=0.8 W_SPAN=1.0 KD_TOKEN_WEIGHT=trust_bern ${bam}"
add bio_sel_random_shuf_e10_eventkd_csd_trustb_lr3e-4 "${ek/STUDENT_LR=0.0002/STUDENT_LR=0.0003} KD_RATIO=0.9 W_SPAN=1.0 KD_TOKEN_WEIGHT=trust_bern ${bam}"
add bio_sel_random_shuf_e10_eventkd_csd_trusth_span0.5 "${ek} KD_RATIO=0.9 W_SPAN=0.5 KD_TOKEN_WEIGHT=trust_hard ${bam}"

QUEUE_LOGS=() QUEUE_PIDS=()
for gpu in "${GPU_LIST[@]}"; do
    mark=log2/.${PREFIX}run28_gpu${gpu}_started
    cmd=": > ${mark}; " names=""
    IFS=';' read -ra list <<< "${JOBS[$gpu]}"
    for job in "${list[@]}"; do
        name=${job%%|*} run=${job#*|}
        log=log2/${PREFIX}${name}.log
        if [ "${SMOKE:-0}" != 1 ] && [ "${FORCE:-0}" != 1 ] && grep -q "WorkerState.SUCCEEDED" ${log} 2>/dev/null; then
            echo "skip ${name}: already finished (${log}); FORCE=1 runs it again"
            continue
        fi
        cmd+="GPU=${gpu} PORT=$((30600 + 10 * gpu + PORT_OFFSET)) ${run} > ${log} 2>&1; "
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
    echo "every run28 job already finished; FORCE=1 runs them again"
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
echo "run28 queues finished"
