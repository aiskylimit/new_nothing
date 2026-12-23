#! /bin/bash
# Why Ours loses its n2000 lead on the full data, and a first tuning round there. run34 (full data, 5 epochs):
#    bio  Ours 68.69 vs CSD-all 69.42 (n2000: 68.64 vs 68.03)
#    vn   Ours 56.72 vs DistiLLM-all 56.47, CSD-all 55.85 (n2000: 55.31 vs 53.43)
# Ours ends with higher precision and lower recall than the baselines on most tasks (DDI recall 67.7 vs 70.1,
# BKEE trigger 51.6 vs 53.7, VLSP2020 52.4 vs 53.1): it under-generates. Each job below drops or softens one part:
#  bio (~3 h a job), Ours = csd + trust_bern + span 1.0, lr 2e-4
#    bio_full_csd             plain CSD with today's code (CSD-all ran on 2026-12-06 code: a drift check; it writes
#                             to CSD-all's run dir again)
#    bio_full_csd_span1       + span loss, no gate
#    bio_full_csd_trust_span1 soft gate instead of Bernoulli
#  vn (~4 h a job), Ours = csd + trust_hard + span 2.0, lr 5e-4 (the -all baselines: lr 2e-4)
#    vn_full_csd_lr5e-4               plain CSD at Ours' lr (how much is the lr alone)
#    vn_full_csd_span2_lr5e-4         + span loss, no gate
#    vn_full_csd_trust_span2_lr5e-4   soft gate instead of hard
#    vn_full_csd_trusth_span2_lr3e-4  Ours at lr 3e-4
# Everything else as run34 and the -all baselines of run18: full train data, LoRA r8, constant KD 0.9, 5 epochs,
# H200 teachers. = 7 jobs, ~25 GPU hours, each job on the GPU with the least estimated hours so far, ~10 h on
# GPUs 1, 2, 3 (GPU 0 runs run34; GPUS="..." picks others). No wait for other runs.
# A job whose console log already holds a finished run (WorkerState.SUCCEEDED) is skipped; FORCE=1 runs it again.
# results: grep -h 'RESULT test.*tasks' log2/*_full_*.log
# SMOKE=1 bash run35.sh: every job trains 2 optimizer steps on 64 rows, saves, scores 16 dev and 16 test rows,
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
# processed_data.zip holds the general_domain label maps (a fresh server has none)
if [ ! -f data/general_domain/ee_label_map.tsv ] || [ ! -f data/general_domain/ner_label_map.tsv ]; then
    [ -f processed_data.zip ] || { echo "missing processed_data.zip: fetch it with download.txt first"; exit 1; }
    echo "unpacking processed_data.zip"
    python -c "import zipfile; zipfile.ZipFile('processed_data.zip').extractall('.')" || exit 1
fi
[ -f processed_data/general_domain/mt_v2/qwen/train_0.bin ] || python tools/unpack_data.py mt_v2 || exit 1
[ -f processed_data/general_domain/ee_v2/qwen/train_0.bin ] || { echo "missing processed_data/general_domain/ee_v2: unpack processed_data.zip"; exit 1; }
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

BAM="bash scripts/general_domain/bam_0.6B_4B.sh"
declare -A DENV=([bio]="DOMAIN=specific_domain TEACHER_HOME=$(teacher_home specific_domain)"
                [vn]="DOMAIN=vietnamese TEACHER_HOME=$(teacher_home vietnamese)"
                [general]="DOMAIN=general_domain TEACHER_HOME=$(teacher_home general_domain)")

# every job as <log name> "<env and command>", put on the GPU with the least estimated hours so far
GPU_LIST=(${GPUS:-1 2 3})  # GPU 0 still runs run34's general mt_v2 (~24 h)
declare -A JOBS LOAD
for g in "${GPU_LIST[@]}"; do LOAD[$g]=0; done
add () {  # add <hours> <log name> <env and command>
    local g best=${GPU_LIST[0]}
    for g in "${GPU_LIST[@]}"; do [ ${LOAD[$g]} -lt ${LOAD[$best]} ] && best=$g; done
    JOBS[$best]+="$2|$3;"
    LOAD[$best]=$((LOAD[$best] + $1))
}
# no EPOCHS: the script's default 5, as the -all baselines
BASE="STUDENT_LORA=8 KD_SCHEDULE=constant KD_RATIO=0.9 KD_TYPE=csd"
BIO="${DENV[bio]} ${BAM} all"
VN="${DENV[vn]} ${BAM} all"
add 4 vn_full_csd_lr5e-4 "${BASE} STUDENT_LR=0.0005 ${VN}"
add 4 vn_full_csd_span2_lr5e-4 "${BASE} STUDENT_LR=0.0005 W_SPAN=2.0 ${VN}"
add 4 vn_full_csd_trust_span2_lr5e-4 "${BASE} STUDENT_LR=0.0005 W_SPAN=2.0 KD_TOKEN_WEIGHT=trust ${VN}"
add 4 vn_full_csd_trusth_span2_lr3e-4 "${BASE} STUDENT_LR=0.0003 W_SPAN=2.0 KD_TOKEN_WEIGHT=trust_hard ${VN}"
add 3 bio_full_csd "${BASE} STUDENT_LR=0.0002 ${BIO}"
add 3 bio_full_csd_span1 "${BASE} STUDENT_LR=0.0002 W_SPAN=1.0 ${BIO}"
add 3 bio_full_csd_trust_span1 "${BASE} STUDENT_LR=0.0002 W_SPAN=1.0 KD_TOKEN_WEIGHT=trust ${BIO}"

QUEUE_LOGS=() QUEUE_PIDS=()
for gpu in "${GPU_LIST[@]}"; do
    mark=log2/.${PREFIX}run35_gpu${gpu}_started
    cmd=": > ${mark}; " names=""
    IFS=';' read -ra list <<< "${JOBS[$gpu]}"
    for job in "${list[@]}"; do
        name=${job%%|*} run=${job#*|}
        log=log2/${PREFIX}${name}.log
        if [ "${SMOKE:-0}" != 1 ] && [ "${FORCE:-0}" != 1 ] && grep -q "WorkerState.SUCCEEDED" ${log} 2>/dev/null; then
            echo "skip ${name}: already finished (${log}); FORCE=1 runs it again"
            continue
        fi
        cmd+="GPU=${gpu} PORT=$((31300 + 10 * gpu + PORT_OFFSET)) ${run} > ${log} 2>&1; "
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
    echo "every run35 job already finished; FORCE=1 runs them again"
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
echo "run35 queues finished"
