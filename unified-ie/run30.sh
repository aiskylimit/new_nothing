#! /bin/bash
# 1) Ours on the full data. Ours = EventKD (csd, span loss 1.0) on one multi-task LoRA student (every dataset of a
# domain at once, each row distilled from its own dataset's teacher) + the trust gate on gold tokens, with the
# setting that won on the 2000-row runs (run24-29):
#    bio      KD_TOKEN_WEIGHT=trust_bern, lr 2e-4        (2000 rows: 68.81)
#    vn       KD_TOKEN_WEIGHT=trust_hard, lr 3e-4        (2000 rows: 53.49)
#    general  KD_TOKEN_WEIGHT=trust, lr 2e-4, mt_v2       (2000 rows: 52.66)
# plus the same runs without the gate (what the gate adds). Same setup as the "-all" baselines of run18: full train
# data, LoRA r8, constant KD 0.9, 5 epochs, H200 teachers. They replace the rows of the old "Ours" (BAM
# multi-teacher with RKL, no span loss).
#    bio_ours_all       bio_ours_notrust_all       vn_ours_all       vn_ours_notrust_all     (~3 h a job)
#    general_ours_mt_v2 general_ours_notrust_mt_v2                                           (~24 h a job)
# 2) the ablations the CL paper still needs, kept small. Same setup as run26-29: "random" 2000 rows per dataset
# (GENEVA 1872), shuffled, LoRA r8, 10 epochs, lr 2e-4, KD 0.9, H200 teachers. GATE = the trust gate picked
# for Ours (KD_TOKEN_WEIGHT: trust | trust_bern | trust_hard, default trust_bern); job names end in _${GATE}.
# Ablation table (gate without the span loss; base CSD, EventKD csd and Ours already ran):
#    <d>_sel_random_shuf_e10_csd_<gate>             d = bio, vn, general
# Divergence table, bio only (gate + span loss on other KD losses; rkl, srkl, eventkd_rkl already ran):
#    bio_sel_random_shuf_e10_eventkd_rkl_<gate>
#    bio_sel_random_shuf_e10_eventkd_srkl           bio_sel_random_shuf_e10_eventkd_srkl_<gate>
# = 6 + 6 jobs, ~76 GPU hours, each job on the GPU with the least estimated hours so far, ~24 h on GPUs 0, 1, 2, 3
# (GPUS="..." picks others). No wait for other runs.
# A job whose console log already holds a finished run (WorkerState.SUCCEEDED) is skipped; FORCE=1 runs it again.
# results: grep -h 'RESULT test.*tasks' log2/*_ours_*.log log2/*_sel_random_shuf_e10_{csd_trust,eventkd_rkl_trust,eventkd_srkl}*.log
# SMOKE=1 bash run30.sh: every job trains 2 optimizer steps on 64 rows, saves, scores 16 dev and 16 test rows,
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
OURS="STUDENT_LORA=8 KD_SCHEDULE=constant KD_RATIO=0.9 KD_TYPE=csd W_SPAN=1.0"
add 24 general_ours_mt_v2 "${OURS} STUDENT_LR=0.0002 KD_TOKEN_WEIGHT=trust ${DENV[general]} ${BAM} mt_v2"
add 24 general_ours_notrust_mt_v2 "${OURS} STUDENT_LR=0.0002 ${DENV[general]} ${BAM} mt_v2"
add 3 bio_ours_all "${OURS} STUDENT_LR=0.0002 KD_TOKEN_WEIGHT=trust_bern ${DENV[bio]} ${BAM} all"
add 3 bio_ours_notrust_all "${OURS} STUDENT_LR=0.0002 ${DENV[bio]} ${BAM} all"
add 3 vn_ours_all "${OURS} STUDENT_LR=0.0003 KD_TOKEN_WEIGHT=trust_hard ${DENV[vn]} ${BAM} all"
add 3 vn_ours_notrust_all "${OURS} STUDENT_LR=0.0003 ${DENV[vn]} ${BAM} all"
GATE=${GATE:-trust_bern}
declare -A GSUF=([trust]=trust [trust_bern]=trustb [trust_hard]=trusth)
g=${GSUF[$GATE]}
[ -n "${g}" ] || { echo "GATE must be trust, trust_bern or trust_hard"; exit 1; }
for d in general bio vn; do
    base="TRAIN_ROWS=${SEL[$d]} CURRICULUM=0 ${KD}"
    bam="${DENV[$d]} ${BAM} ${DATA[$d]}"
    h=2; [ $d = general ] && h=6
    add $h ${d}_sel_random_shuf_e10_csd_${g} "${base} KD_TYPE=csd KD_TOKEN_WEIGHT=${GATE} ${bam}"
done
d=bio
base="TRAIN_ROWS=${SEL[$d]} CURRICULUM=0 ${KD}"
bam="${DENV[$d]} ${BAM} ${DATA[$d]}"
add 2 bio_sel_random_shuf_e10_eventkd_rkl_${g} "${base} KD_TYPE=rkl W_SPAN=1.0 KD_TOKEN_WEIGHT=${GATE} ${bam}"
add 2 bio_sel_random_shuf_e10_eventkd_srkl "${base} KD_TYPE=srkl W_SPAN=1.0 ${bam}"
add 2 bio_sel_random_shuf_e10_eventkd_srkl_${g} "${base} KD_TYPE=srkl W_SPAN=1.0 KD_TOKEN_WEIGHT=${GATE} ${bam}"

QUEUE_LOGS=() QUEUE_PIDS=()
for gpu in "${GPU_LIST[@]}"; do
    mark=log2/.${PREFIX}run30_gpu${gpu}_started
    cmd=": > ${mark}; " names=""
    IFS=';' read -ra list <<< "${JOBS[$gpu]}"
    for job in "${list[@]}"; do
        name=${job%%|*} run=${job#*|}
        log=log2/${PREFIX}${name}.log
        if [ "${SMOKE:-0}" != 1 ] && [ "${FORCE:-0}" != 1 ] && grep -q "WorkerState.SUCCEEDED" ${log} 2>/dev/null; then
            echo "skip ${name}: already finished (${log}); FORCE=1 runs it again"
            continue
        fi
        cmd+="GPU=${gpu} PORT=$((30800 + 10 * gpu + PORT_OFFSET)) ${run} > ${log} 2>&1; "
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
    echo "every run30 job already finished; FORCE=1 runs them again"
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
echo "run30 queues finished"
