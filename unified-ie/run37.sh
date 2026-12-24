#! /bin/bash
# Fills the empty ablation cells of the paper tables and tunes the one multi-task table where Ours still loses.
# 1) Table 7(a), general, full data (~21 h a job): Ours 57.60 vs SFKL-all 58.14, lost on GENEVA (trigger 50.20,
#    SFT-all 57.13). Lower KD ratio = more CE on the gold events; at 2000 rows KD 0.7 gave +1.0 (52.66 -> 53.66,
#    lr 2e-4). Otherwise as run34's general job (soft gate, lr 3e-4, span 1.0, 5 epochs):
#      general_full_ours_trust_kd0.7_lr3e-4     general_full_ours_trust_kd0.5_lr3e-4
# 2) Table 4, 2000 rows, 10 epochs: Ours minus one component, each domain at its Ours setting
#    (general: soft gate, lr 3e-4, span 1.0, 53.90; vn: hard gate, lr 5e-4, span 2.0, 55.31)
#      general_sel_random_shuf_e10_eventkd_csd_lr3e-4     span loss, no gate      (~13 h)
#      general_sel_random_shuf_e10_csd_trust_lr3e-4       gate, no span loss      (~13 h)
#      vn_sel_random_shuf_e10_eventkd_csd_lr5e-4_span2    span loss, no gate      (~6 h)
#      vn_sel_random_shuf_e10_csd_trusth_lr5e-4           gate, no span loss      (~6 h)
# 3) Table 5, bio, 2000 rows: span loss + Bernoulli gate on the other KD losses (~3.5 h a job)
#      bio_sel_random_shuf_e10_eventkd_rkl_trustb         bio_sel_random_shuf_e10_eventkd_srkl_trustb
#    (srkl + span loss alone already ran: bio_sel_random_shuf_e10_ours_srkl_kd0.9_span1, 66.31)
# These replace the ablation jobs of run30. LoRA r8, constant KD, 0.9 unless named, H200 teachers, seed 42.
# = 8 jobs, ~88 GPU hours, each job on the GPU with the least estimated minutes so far, ~23 h on GPUs 0-3
# (GPUS="..." picks others). Each GPU first waits for its run36 queue to end.
# A job whose console log already holds a finished run (WorkerState.SUCCEEDED) is skipped; FORCE=1 runs it again.
# results: grep 'RESULT test' log2/<job>.log
# SMOKE=1 bash run37.sh: every job trains 2 optimizer steps on 64 rows, saves, scores 16 dev and 16 test rows,
# into results_smoke/ and log2/smoke_*.log on port +1 (never skipped, no wait for run36).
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

# the 2000-row selections (CPU, a few seconds)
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

BAM="bash scripts/general_domain/bam_0.6B_4B.sh"
declare -A DENV=([bio]="DOMAIN=specific_domain TEACHER_HOME=$(teacher_home specific_domain)"
                [vn]="DOMAIN=vietnamese TEACHER_HOME=$(teacher_home vietnamese)"
                [general]="DOMAIN=general_domain TEACHER_HOME=$(teacher_home general_domain)")

# every job as <log name> "<env and command>", put on the GPU with the least estimated minutes so far
GPU_LIST=(${GPUS:-0 1 2 3})
declare -A JOBS LOAD
for g in "${GPU_LIST[@]}"; do LOAD[$g]=0; done
add () {  # add <minutes> <log name> <env and command>
    local g best=${GPU_LIST[0]}
    for g in "${GPU_LIST[@]}"; do [ ${LOAD[$g]} -lt ${LOAD[$best]} ] && best=$g; done
    JOBS[$best]+="$2|$3;"
    LOAD[$best]=$((LOAD[$best] + $1))
}
BASE="STUDENT_LORA=8 KD_SCHEDULE=constant"
N2000="${BASE} KD_RATIO=0.9 EPOCHS=10 CURRICULUM=0"
GEN="${N2000} STUDENT_LR=0.0003 TRAIN_ROWS=${GEN_SEL} KD_TYPE=csd"
VN="${N2000} STUDENT_LR=0.0005 TRAIN_ROWS=${VN_SEL} KD_TYPE=csd"
BIO="${N2000} STUDENT_LR=0.0002 TRAIN_ROWS=${BIO_SEL} W_SPAN=1.0 KD_TOKEN_WEIGHT=trust_bern"
# longest first, so the GPUs end about together. Full data: no EPOCHS, the script's default 5
for kd in 0.7 0.5; do
    add 1290 general_full_ours_trust_kd${kd}_lr3e-4 "${BASE} KD_RATIO=${kd} STUDENT_LR=0.0003 KD_TYPE=csd W_SPAN=1.0 KD_TOKEN_WEIGHT=trust ${DENV[general]} ${BAM} mt_v2"
done
add 790 general_sel_random_shuf_e10_eventkd_csd_lr3e-4 "${GEN} W_SPAN=1.0 ${DENV[general]} ${BAM} mt_v2"
add 790 general_sel_random_shuf_e10_csd_trust_lr3e-4 "${GEN} W_SPAN=0 KD_TOKEN_WEIGHT=trust ${DENV[general]} ${BAM} mt_v2"
add 350 vn_sel_random_shuf_e10_eventkd_csd_lr5e-4_span2 "${VN} W_SPAN=2.0 ${DENV[vn]} ${BAM} all"
add 350 vn_sel_random_shuf_e10_csd_trusth_lr5e-4 "${VN} W_SPAN=0 KD_TOKEN_WEIGHT=trust_hard ${DENV[vn]} ${BAM} all"
for loss in rkl srkl; do
    add 210 bio_sel_random_shuf_e10_eventkd_${loss}_trustb "${BIO} KD_TYPE=${loss} ${DENV[bio]} ${BAM} all"
done

QUEUE_LOGS=() QUEUE_PIDS=()
for gpu in "${GPU_LIST[@]}"; do
    mark=log2/.${PREFIX}run37_gpu${gpu}_started
    cmd=": > ${mark}; " names=""
    [ "${SMOKE:-0}" = 1 ] || cmd+="while pgrep -f '[.]run36_gpu${gpu}_' > /dev/null; do sleep 300; done; "
    IFS=';' read -ra list <<< "${JOBS[$gpu]}"
    for job in "${list[@]}"; do
        name=${job%%|*} run=${job#*|}
        log=log2/${PREFIX}${name}.log
        if [ "${SMOKE:-0}" != 1 ] && [ "${FORCE:-0}" != 1 ] && grep -q "WorkerState.SUCCEEDED" ${log} 2>/dev/null; then
            echo "skip ${name}: already finished (${log}); FORCE=1 runs it again"
            continue
        fi
        cmd+="GPU=${gpu} PORT=$((31500 + 10 * gpu + PORT_OFFSET)) ${run} > ${log} 2>&1; "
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
    echo "every run37 job already finished; FORCE=1 runs them again"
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
echo "run37 queues finished"
