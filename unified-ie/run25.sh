#! /bin/bash
# Tuning the trust-region gate of run24 (KD_TOKEN_WEIGHT) on the bio "random" selection (2000 rows per dataset),
# shuffled, 10 epochs, LoRA r8, lr 2e-4, csd, H200 teachers. Base rows: run24's shuf_e10_eventkd_csd_trustb (68.64,
# span loss 1.0) and shuf_e10_ours_csd_kd0.9_trust (68.47, no span loss).
#    KD 1.0 with the gate: without it KD 1.0 kills DDI (~3-5 F1, no CE); the gate hands CE back where w < 1
#      shuf_e10_eventkd_csd_kd1.0_trustb    shuf_e10_ours_csd_kd1.0_trust
#    hard gate, w = 1[p_T(gold) >= p_S(gold)]:
#      shuf_e10_eventkd_csd_trusth          shuf_e10_ours_csd_kd0.9_trusth
#    soft gate squared (TRUST_POW=2, cuts KD harder):
#      shuf_e10_eventkd_csd_trust_p2        shuf_e10_ours_csd_kd0.9_trust_p2
#    control, w = p_T(gold) (no student in the gate):
#      shuf_e10_eventkd_csd_tw              shuf_e10_ours_csd_kd0.9_tw
# = 8 jobs, ~2 h each, 1-2 per GPU on 0 1 2 3 6. Each queue first waits for the run24 queue of its GPU.
# GPUS="0 1 2 3 6" (default) picks the GPUs. A job whose console log already holds a finished run (WorkerState.SUCCEEDED) is
# skipped; FORCE=1 runs it again.
# Console output: log2/bio_sel_random_shuf_e10_<job>.log;
# results: grep -h 'RESULT test' log2/bio_sel_random_shuf_e10_*_{kd1.0_trust*,trusth,trust_p2,tw}.log
# SMOKE=1 bash run25.sh: every job trains 2 optimizer steps on 64 rows, saves, scores 16 dev and 16 test rows,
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

# data: specific_domain.zip (download.txt) holds data/specific_domain/label_map.tsv and processed_data/specific_domain
if [ ! -f data/specific_domain/label_map.tsv ] || [ ! -f processed_data/specific_domain/all/qwen/train_0.bin ]; then
    [ -f specific_domain.zip ] || { echo "missing specific_domain.zip: fetch it with download.txt first"; exit 1; }
    echo "unpacking specific_domain.zip"
    python -c "import zipfile; zipfile.ZipFile('specific_domain.zip').extractall('.')" || exit 1
fi

teacher_home () { echo $1/teachers/h200_qwen3-4b; }
for t in sft_4B_ner_bc5cdr sft_4B_re_ddi sft_4B_ee_phee; do
    python tools/best_lora.py $(teacher_home specific_domain)/${t} > /dev/null || { echo "missing teacher ${t}: fetch download.txt"; exit 1; }
done

# the row selections (CPU, a few seconds)
SEL=selections/specific_domain/n2000
if [ ! -f ${SEL}/strat.json ]; then
    python tools/build_selection.py --domain specific_domain --n 2000 || { echo "build_selection failed: run dump_teachers.sh first"; exit 1; }
fi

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
BIO="DOMAIN=specific_domain TEACHER_HOME=$(teacher_home specific_domain)"
BAM="${BIO} bash scripts/general_domain/bam_0.6B_4B.sh all"
BASE="TRAIN_ROWS=${SEL}/random.json CURRICULUM=0 ${LORA} KD_SCHEDULE=constant"

# every job as <log name> "<env and command>", dealt round-robin to the GPUs
GPU_LIST=(${GPUS:-0 1 2 3 6})
declare -A JOBS
k=0
add () {  # add <log name> <env and command>
    local g=${GPU_LIST[$((k % ${#GPU_LIST[@]}))]}
    JOBS[$g]+="$1|$2;"
    k=$((k + 1))
}
EK="${BASE} KD_TYPE=csd W_SPAN=1.0"   # EventKD with csd
OC="${BASE} KD_TYPE=csd W_SPAN=0"     # Ours with csd
add bio_sel_random_shuf_e10_eventkd_csd_kd1.0_trustb "${EK} KD_RATIO=1.0 KD_TOKEN_WEIGHT=trust_bern ${BAM}"
add bio_sel_random_shuf_e10_ours_csd_kd1.0_trust "${OC} KD_RATIO=1.0 KD_TOKEN_WEIGHT=trust ${BAM}"
add bio_sel_random_shuf_e10_eventkd_csd_trusth "${EK} KD_RATIO=0.9 KD_TOKEN_WEIGHT=trust_hard ${BAM}"
add bio_sel_random_shuf_e10_ours_csd_kd0.9_trusth "${OC} KD_RATIO=0.9 KD_TOKEN_WEIGHT=trust_hard ${BAM}"
add bio_sel_random_shuf_e10_eventkd_csd_trust_p2 "${EK} KD_RATIO=0.9 KD_TOKEN_WEIGHT=trust TRUST_POW=2 ${BAM}"
add bio_sel_random_shuf_e10_ours_csd_kd0.9_trust_p2 "${OC} KD_RATIO=0.9 KD_TOKEN_WEIGHT=trust TRUST_POW=2 ${BAM}"
add bio_sel_random_shuf_e10_eventkd_csd_tw "${EK} KD_RATIO=0.9 KD_TOKEN_WEIGHT=teacher ${BAM}"
add bio_sel_random_shuf_e10_ours_csd_kd0.9_tw "${OC} KD_RATIO=0.9 KD_TOKEN_WEIGHT=teacher ${BAM}"

QUEUE_LOGS=() QUEUE_PIDS=()
for gpu in "${GPU_LIST[@]}"; do
    mark=log2/.${PREFIX}run25_gpu${gpu}_started
    cmd=": > ${mark}; " names=""
    # wait for this GPU's run24 queue ("[.]" so the pattern does not match this queue's own command line)
    [ "${SMOKE:-0}" = 1 ] || cmd+="while pgrep -f '[.]run24_gpu${gpu}_' > /dev/null; do sleep 300; done; "
    IFS=';' read -ra list <<< "${JOBS[$gpu]}"
    for job in "${list[@]}"; do
        name=${job%%|*} run=${job#*|}
        log=log2/${PREFIX}${name}.log
        if [ "${SMOKE:-0}" != 1 ] && [ "${FORCE:-0}" != 1 ] && grep -q "WorkerState.SUCCEEDED" ${log} 2>/dev/null; then
            echo "skip ${name}: already finished (${log}); FORCE=1 runs it again"
            continue
        fi
        cmd+="GPU=${gpu} PORT=$((30300 + 10 * gpu + PORT_OFFSET)) ${run} > ${log} 2>&1; "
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
    echo "every run25 job already finished; FORCE=1 runs them again"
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
echo "run25 queues finished"
