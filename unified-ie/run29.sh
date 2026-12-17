#! /bin/bash
# after the 2026-12-16 server reset: every job of run26, run27 and run28 that had not finished, in one file.
# Teachers come from HF (download.txt), not retrained. Same setup: "random" 2000 rows per dataset (GENEVA 1872),
# shuffled, LoRA r8, 10 epochs, lr 2e-4, KD 0.9, H200 teachers. Only EventKD gets the trust gate.
# general (mt_v2), ~6 h a job:
#    run26 leftovers: shuf_e10_{csd,rkl,srkl,eventkd_csd}
#    run27 leftover:  shuf_e10_eventkd_csd_trusth (kd1.0_trustb dropped: RE collapses on every domain)
#    missing baselines: shuf_e10_{fkl,sfkl,amid,fdd}   (KD = fkl; FDD as run18: sfkl, layers 9/18 <-> 11/23)
# vn, ~2 h a job (run28): EventKD tuning
#    shuf_e10_eventkd_csd_span0.5 (no gate), shuf_e10_eventkd_csd_trusth_{span0.5,span0.1,kd0.7,lr3e-4}
# bio and vn, ~2 h a job (run28): shuf_e10_{fkl,sfkl,amid,fdd}
# = 9 general + 13 short = 22 jobs, ~80 GPU hours. Each job goes to the GPU with the least estimated hours so far
# (general first), ~20 h on GPUs 0, 1, 2, 3 (GPUS="..." picks others). No wait for other runs.
# A job whose console log already holds a finished run (WorkerState.SUCCEEDED) is skipped; FORCE=1 runs it again.
# results: grep -h 'RESULT test.*tasks' log2/*_sel_random_shuf_e10_*.log
# SMOKE=1 bash run29.sh: every job trains 2 optimizer steps on 64 rows, saves, scores 16 dev and 16 test rows,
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

# every job as <log name> "<env and command>", put on the GPU with the least estimated hours so far
GPU_LIST=(${GPUS:-0 1 2 3})
declare -A JOBS LOAD
for g in "${GPU_LIST[@]}"; do LOAD[$g]=0; done
add () {  # add <hours> <log name> <env and command>
    local g best=${GPU_LIST[0]}
    for g in "${GPU_LIST[@]}"; do [ ${LOAD[$g]} -lt ${LOAD[$best]} ] && best=$g; done
    JOBS[$best]+="$2|$3;"
    LOAD[$best]=$((LOAD[$best] + $1))
}
FDD='KD_TYPE=sfkl W_FDD=1.0 S_LAYERS="9 18" T_LAYERS="11 23"'
d=general
base="TRAIN_ROWS=${SEL[$d]} CURRICULUM=0 ${KD}"
bam="${DENV[$d]} ${BAM} ${DATA[$d]}"
add 6 general_sel_random_shuf_e10_eventkd_csd "${base} KD_TYPE=csd W_SPAN=1.0 ${bam}"
add 6 general_sel_random_shuf_e10_csd "${base} KD_TYPE=csd ${bam}"
add 6 general_sel_random_shuf_e10_srkl "${base} KD_TYPE=srkl ${bam}"
add 6 general_sel_random_shuf_e10_rkl "${base} KD_TYPE=rkl ${bam}"
add 6 general_sel_random_shuf_e10_eventkd_csd_trusth "${base} KD_TYPE=csd W_SPAN=1.0 KD_TOKEN_WEIGHT=trust_hard ${bam}"
for loss in fkl sfkl amid; do
    add 6 general_sel_random_shuf_e10_${loss} "${base} KD_TYPE=${loss} ${bam}"
done
add 6 general_sel_random_shuf_e10_fdd "${base} ${FDD} ${bam}"
d=vn
ek="TRAIN_ROWS=${SEL[$d]} CURRICULUM=0 ${LORA} KD_SCHEDULE=constant KD_TYPE=csd"
bam="${DENV[$d]} ${BAM} ${DATA[$d]}"
add 2 vn_sel_random_shuf_e10_eventkd_csd_span0.5 "${ek} KD_RATIO=0.9 W_SPAN=0.5 ${bam}"
add 2 vn_sel_random_shuf_e10_eventkd_csd_trusth_span0.5 "${ek} KD_RATIO=0.9 W_SPAN=0.5 KD_TOKEN_WEIGHT=trust_hard ${bam}"
add 2 vn_sel_random_shuf_e10_eventkd_csd_trusth_span0.1 "${ek} KD_RATIO=0.9 W_SPAN=0.1 KD_TOKEN_WEIGHT=trust_hard ${bam}"
add 2 vn_sel_random_shuf_e10_eventkd_csd_trusth_kd0.7 "${ek} KD_RATIO=0.7 W_SPAN=1.0 KD_TOKEN_WEIGHT=trust_hard ${bam}"
add 2 vn_sel_random_shuf_e10_eventkd_csd_trusth_lr3e-4 "${ek/STUDENT_LR=0.0002/STUDENT_LR=0.0003} KD_RATIO=0.9 W_SPAN=1.0 KD_TOKEN_WEIGHT=trust_hard ${bam}"
for d in bio vn; do
    base="TRAIN_ROWS=${SEL[$d]} CURRICULUM=0 ${KD}"
    bam="${DENV[$d]} ${BAM} ${DATA[$d]}"
    for loss in fkl sfkl amid; do
        add 2 ${d}_sel_random_shuf_e10_${loss} "${base} KD_TYPE=${loss} ${bam}"
    done
    add 2 ${d}_sel_random_shuf_e10_fdd "${base} ${FDD} ${bam}"
done

QUEUE_LOGS=() QUEUE_PIDS=()
for gpu in "${GPU_LIST[@]}"; do
    mark=log2/.${PREFIX}run29_gpu${gpu}_started
    cmd=": > ${mark}; " names=""
    IFS=';' read -ra list <<< "${JOBS[$gpu]}"
    for job in "${list[@]}"; do
        name=${job%%|*} run=${job#*|}
        log=log2/${PREFIX}${name}.log
        if [ "${SMOKE:-0}" != 1 ] && [ "${FORCE:-0}" != 1 ] && grep -q "WorkerState.SUCCEEDED" ${log} 2>/dev/null; then
            echo "skip ${name}: already finished (${log}); FORCE=1 runs it again"
            continue
        fi
        cmd+="GPU=${gpu} PORT=$((30700 + 10 * gpu + PORT_OFFSET)) ${run} > ${log} 2>&1; "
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
    echo "every run29 job already finished; FORCE=1 runs them again"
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
echo "run29 queues finished"
