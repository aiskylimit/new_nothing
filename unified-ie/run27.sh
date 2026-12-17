#! /bin/bash
# run24's trust-region gate (KD_TOKEN_WEIGHT, TrOPD on gold tokens) for EventKD on bio, vn (all) and general (mt_v2),
# same setup as run24 / run26: "random" selection (2000 rows per dataset, GENEVA 1872), shuffled, LoRA r8, 10 epochs, lr 2e-4, KD 0.9,
# H200 teachers. Only EventKD gets the gate and its tuning (the baselines stay without it); EventKD csd, span loss
# 1.0, per domain, vs run26's shuf_e10_eventkd_csd:
#    shuf_e10_eventkd_csd_trustb         trust_bern (bio best, 68.64)
#    shuf_e10_eventkd_csd_trust          soft trust weight
#    shuf_e10_eventkd_csd_kd1.0_trustb   KD 1.0 with trust_bern (the gate hands CE back where w < 1)
#    shuf_e10_eventkd_csd_trusth         hard gate, w = 1[p_T(gold) >= p_S(gold)]
# bio (was run25; trustb and trust already ran in run24), vs run24's shuf_e10_eventkd_csd_trustb (68.64):
#    shuf_e10_eventkd_csd_kd1.0_trustb   shuf_e10_eventkd_csd_trusth
#    shuf_e10_eventkd_csd_trust_p2       soft gate squared (TRUST_POW=2, cuts KD harder)
#    shuf_e10_eventkd_csd_tw             control, w = p_T(gold) (no student in the gate)
# = 4 bio + 2 x 4 = 12 jobs on GPUs 0, 1, 2, 3, 6 (GPUS="..." picks others). Each queue first waits for the run24 and
# run26 queues of its GPU. bio and vn ~2 h a job, general ~6 h. A job whose console log already holds a finished run (WorkerState.SUCCEEDED) is
# skipped; FORCE=1 runs it again.
# results: grep -h 'RESULT test' log2/{bio,vn,general}_sel_random_shuf_e10_eventkd_csd_*{trust,tw}*.log
# SMOKE=1 bash run27.sh: every job trains 2 optimizer steps on 64 rows, saves, scores 16 dev and 16 test rows,
# into results_smoke/ and log2/smoke_*.log on port +1 (never skipped, no wait).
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
GPU_LIST=(${GPUS:-0 1 2 3 6})
declare -A JOBS
k=0
add () {  # add <log name> <env and command>
    local g=${GPU_LIST[$((k % ${#GPU_LIST[@]}))]}
    JOBS[$g]+="$1|$2;"
    k=$((k + 1))
}
ek="TRAIN_ROWS=${BIO_SEL} CURRICULUM=0 ${LORA} KD_SCHEDULE=constant KD_TYPE=csd W_SPAN=1.0"
bam="${DENV[bio]} ${BAM} all"
add bio_sel_random_shuf_e10_eventkd_csd_kd1.0_trustb "${ek} KD_RATIO=1.0 KD_TOKEN_WEIGHT=trust_bern ${bam}"
add bio_sel_random_shuf_e10_eventkd_csd_trusth "${ek} KD_RATIO=0.9 KD_TOKEN_WEIGHT=trust_hard ${bam}"
add bio_sel_random_shuf_e10_eventkd_csd_trust_p2 "${ek} KD_RATIO=0.9 KD_TOKEN_WEIGHT=trust TRUST_POW=2 ${bam}"
add bio_sel_random_shuf_e10_eventkd_csd_tw "${ek} KD_RATIO=0.9 KD_TOKEN_WEIGHT=teacher ${bam}"
for d in vn general; do
    shuf="TRAIN_ROWS=${SEL[$d]} CURRICULUM=0"
    bam="${DENV[$d]} ${BAM} ${DATA[$d]}"
    ek="${shuf} ${LORA} KD_SCHEDULE=constant KD_TYPE=csd W_SPAN=1.0"
    add ${d}_sel_random_shuf_e10_eventkd_csd_trustb "${ek} KD_RATIO=0.9 KD_TOKEN_WEIGHT=trust_bern ${bam}"
    add ${d}_sel_random_shuf_e10_eventkd_csd_trust "${ek} KD_RATIO=0.9 KD_TOKEN_WEIGHT=trust ${bam}"
    add ${d}_sel_random_shuf_e10_eventkd_csd_kd1.0_trustb "${ek} KD_RATIO=1.0 KD_TOKEN_WEIGHT=trust_bern ${bam}"
    add ${d}_sel_random_shuf_e10_eventkd_csd_trusth "${ek} KD_RATIO=0.9 KD_TOKEN_WEIGHT=trust_hard ${bam}"
done

QUEUE_LOGS=() QUEUE_PIDS=()
for gpu in "${GPU_LIST[@]}"; do
    mark=log2/.${PREFIX}run27_gpu${gpu}_started
    cmd=": > ${mark}; " names=""
    # wait for this GPU's run24 and run26 queues ("[.]" so the pattern does not match this queue's own command line)
    [ "${SMOKE:-0}" = 1 ] || cmd+="while pgrep -f '[.]run2[46]_gpu${gpu}_' > /dev/null; do sleep 300; done; "
    IFS=';' read -ra list <<< "${JOBS[$gpu]}"
    for job in "${list[@]}"; do
        name=${job%%|*} run=${job#*|}
        log=log2/${PREFIX}${name}.log
        if [ "${SMOKE:-0}" != 1 ] && [ "${FORCE:-0}" != 1 ] && grep -q "WorkerState.SUCCEEDED" ${log} 2>/dev/null; then
            echo "skip ${name}: already finished (${log}); FORCE=1 runs it again"
            continue
        fi
        cmd+="GPU=${gpu} PORT=$((30500 + 10 * gpu + PORT_OFFSET)) ${run} > ${log} 2>&1; "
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
    echo "every run27 job already finished; FORCE=1 runs them again"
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
echo "run27 queues finished"
