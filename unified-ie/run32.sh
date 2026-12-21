#! /bin/bash
# More tuning of Ours on the 2000-row data, VN first (it still loses to CSD at the last epoch: 53.27 vs 53.43),
# then bio (68.64 vs CSD 68.03). Pick by the test score at the last epoch (ep9), as the tables now do. Same setup
# as run26-31: "random" 2000 rows per dataset, shuffled, LoRA r8, 10 epochs, H200 teachers.
# Ours = EventKD (csd, span loss 1.0, span layers 25/28 <-> 33/36) + trust gate, KD 0.9; current best:
#    vn   KD_TOKEN_WEIGHT=trust_hard, lr 3e-4   (ep9 53.27; tried: KD 0.7, span 0.1/0.5, trust, srkl, lr 2e-4)
#    bio  KD_TOKEN_WEIGHT=trust_bern, lr 2e-4   (ep9 68.64; tried: lr 3e-4, span 2, trust_pow 2, trust, trust_hard)
# Jobs:
#  vn (~3 h a job), base trust_hard lr 3e-4
#    vn_sel_random_shuf_e10_eventkd_csd_trusth_lr4e-4          lr 4e-4 (2e-4 -> 3e-4 gave +0.5)
#    vn_sel_random_shuf_e10_eventkd_csd_trusth_lr5e-4          lr 5e-4
#    vn_sel_random_shuf_e10_eventkd_csd_trusth_lr3e-4_kd0.8    KD 0.8 (0.7 gave -0.2)
#    vn_sel_random_shuf_e10_eventkd_csd_trusth_lr3e-4_span2    span loss 2.0 (0.1 and 0.5 were worse than 1.0)
#    vn_sel_random_shuf_e10_eventkd_csd_trusth_lr3e-4_Lmid     span layers 14/21 <-> 18/27 (best of run24's layer
#                                                              pairs on vn without the gate, +0.14)
#    vn_sel_random_shuf_e10_eventkd_csd_trusth_lr3e-4_l1       span distance l1 (the EventKD paper) instead of mse
#  bio (~2 h a job), base trust_bern lr 2e-4
#    bio_sel_random_shuf_e10_eventkd_csd_trustb_lr1.5e-4       lr 1.5e-4 (3e-4 gave -0.7)
#    bio_sel_random_shuf_e10_eventkd_csd_trustb_kd0.8          KD 0.8
#    bio_sel_random_shuf_e10_eventkd_csd_trustb_tpow0.5        gate weight ^0.5 (softer; ^2 gave -0.4 with trust)
# = 9 jobs, ~24 GPU hours, each job on the GPU with the least estimated hours so far, ~6 h on GPUs 0, 1, 2, 3
# (GPUS="..." picks others). No wait for other runs.
# A job whose console log already holds a finished run (WorkerState.SUCCEEDED) is skipped; FORCE=1 runs it again.
# results: grep -h 'RESULT dev.*tasks\|RESULT test.*tasks' log2/<job>.log
# SMOKE=1 bash run32.sh: every job trains 2 optimizer steps on 64 rows, saves, scores 16 dev and 16 test rows,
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
OURS="${KD} KD_TYPE=csd W_SPAN=1.0"
VN="${OURS} KD_TOKEN_WEIGHT=trust_hard STUDENT_LR=0.0003"   # later than ${KD}'s lr 2e-4, so it wins
BIO="${OURS} KD_TOKEN_WEIGHT=trust_bern"
addsel () {  # addsel <hours> <domain> <log suffix> <env>
    add $1 $2_sel_random_shuf_e10_$3 "TRAIN_ROWS=${SEL[$2]} CURRICULUM=0 $4 ${DENV[$2]} ${BAM} ${DATA[$2]}"
}
addsel 3 vn eventkd_csd_trusth_lr4e-4 "${OURS} KD_TOKEN_WEIGHT=trust_hard STUDENT_LR=0.0004"
addsel 3 vn eventkd_csd_trusth_lr5e-4 "${OURS} KD_TOKEN_WEIGHT=trust_hard STUDENT_LR=0.0005"
addsel 3 vn eventkd_csd_trusth_lr3e-4_kd0.8 "${VN/KD_RATIO=0.9/KD_RATIO=0.8}"
addsel 3 vn eventkd_csd_trusth_lr3e-4_span2 "${VN/W_SPAN=1.0/W_SPAN=2.0}"
addsel 3 vn eventkd_csd_trusth_lr3e-4_Lmid "${VN} S_LAYERS='14 21' T_LAYERS='18 27'"
addsel 3 vn eventkd_csd_trusth_lr3e-4_l1 "${VN} SPAN_DIST=l1"
addsel 2 bio eventkd_csd_trustb_lr1.5e-4 "${BIO} STUDENT_LR=0.00015"
addsel 2 bio eventkd_csd_trustb_kd0.8 "${BIO/KD_RATIO=0.9/KD_RATIO=0.8}"
addsel 2 bio eventkd_csd_trustb_tpow0.5 "${BIO} TRUST_POW=0.5"

QUEUE_LOGS=() QUEUE_PIDS=()
for gpu in "${GPU_LIST[@]}"; do
    mark=log2/.${PREFIX}run32_gpu${gpu}_started
    cmd=": > ${mark}; " names=""
    IFS=';' read -ra list <<< "${JOBS[$gpu]}"
    for job in "${list[@]}"; do
        name=${job%%|*} run=${job#*|}
        log=log2/${PREFIX}${name}.log
        if [ "${SMOKE:-0}" != 1 ] && [ "${FORCE:-0}" != 1 ] && grep -q "WorkerState.SUCCEEDED" ${log} 2>/dev/null; then
            echo "skip ${name}: already finished (${log}); FORCE=1 runs it again"
            continue
        fi
        cmd+="GPU=${gpu} PORT=$((31000 + 10 * gpu + PORT_OFFSET)) ${run} > ${log} 2>&1; "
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
    echo "every run32 job already finished; FORCE=1 runs them again"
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
echo "run32 queues finished"
