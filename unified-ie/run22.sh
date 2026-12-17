#! /bin/bash
# Bucketed curriculum on the bio data selection setup of run20/run21: the "random" selection (2000 rows per
# dataset, selections/specific_domain/n2000/random.json), 10 epochs, in two orders:
#    shuf   every epoch shuffled as usual                                              (CURRICULUM=0)
#    b3     every epoch: the easy third, then the middle third, then the hard third, each third
#           shuffled anew every epoch (CURRICULUM=10 BUCKETS=3, CurriculumSampler --curriculum-buckets)
# Easy to hard = the order build_selection.py writes (epoch0 teacher's normalized entropy on the gold answer,
# as a percentile inside each dataset), so every third holds about the same rows of each dataset.
# jobs (LoRA r8, EPOCHS=10, H200 teachers as run18/run20), per order:
#    sft rkl srkl csd   run20's settings (lr 2e-4, constant KD 0.9)
#    eventkd            as run21 (sfkl, KD 0.9, span loss 1.0, lr 2e-4)
#    ours               run21's best: fkl, constant KD 0.3, lr 3e-4, no span loss
# = 2 x 6 = 12 jobs, ~2 h each, 4 GPU queues of 3, ~6 h. Each queue first waits for the run21 queue of its GPU.
# GPUS="0 1 2 3" picks the GPUs. A job whose console log already holds a finished run (WorkerState.SUCCEEDED) is
# skipped; FORCE=1 runs it again.
# Console output: log2/bio_sel_random_<order>_e10_<method>.log;
# results: grep -h 'RESULT test' log2/bio_sel_random_*_e10_*.log
# SMOKE=1 bash run22.sh: every job trains 2 optimizer steps on 64 rows, saves, scores 16 dev and 16 test rows,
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
declare -A METHOD=(
    [sft]="${LORA} bash scripts/domains/sft_student_0.6B.sh specific_domain"
    [rkl]="${LORA} KD_SCHEDULE=constant KD_RATIO=0.9 KD_TYPE=rkl ${BAM}"
    [srkl]="${LORA} KD_SCHEDULE=constant KD_RATIO=0.9 KD_TYPE=srkl ${BAM}"
    [csd]="${LORA} KD_SCHEDULE=constant KD_RATIO=0.9 KD_TYPE=csd ${BAM}"
    [eventkd]="${LORA} KD_SCHEDULE=constant KD_RATIO=0.9 KD_TYPE=sfkl W_SPAN=1.0 ${BAM}"
    [ours]="STUDENT_LORA=8 STUDENT_LR=0.0003 EPOCHS=10 KD_SCHEDULE=constant KD_RATIO=0.3 KD_TYPE=fkl W_SPAN=0 ${BAM}"
)
declare -A ORDER=([shuf]="CURRICULUM=0" [b3]="CURRICULUM=10 BUCKETS=3")

# every job as <log name> "<env and command>", dealt round-robin to the GPUs
GPU_LIST=(${GPUS:-0 1 2 3})
declare -A JOBS
k=0
add () {  # add <log name> <env and command>
    local g=${GPU_LIST[$((k % ${#GPU_LIST[@]}))]}
    JOBS[$g]+="$1|$2;"
    k=$((k + 1))
}
for order in shuf b3; do
    for m in sft rkl srkl csd eventkd ours; do
        add bio_sel_random_${order}_e10_${m} "TRAIN_ROWS=${SEL}/random.json ${ORDER[$order]} ${METHOD[$m]}"
    done
done

QUEUE_LOGS=() QUEUE_PIDS=()
for gpu in "${GPU_LIST[@]}"; do
    mark=log2/.${PREFIX}run22_gpu${gpu}_started
    cmd=": > ${mark}; " names=""
    # wait for this GPU's run21 queue ("[.]" so the pattern does not match this queue's own command line)
    [ "${SMOKE:-0}" = 1 ] || cmd+="while pgrep -f '[.]run21_gpu${gpu}_' > /dev/null; do sleep 300; done; "
    IFS=';' read -ra list <<< "${JOBS[$gpu]}"
    for job in "${list[@]}"; do
        name=${job%%|*} run=${job#*|}
        log=log2/${PREFIX}${name}.log
        if [ "${SMOKE:-0}" != 1 ] && [ "${FORCE:-0}" != 1 ] && grep -q "WorkerState.SUCCEEDED" ${log} 2>/dev/null; then
            echo "skip ${name}: already finished (${log}); FORCE=1 runs it again"
            continue
        fi
        cmd+="GPU=${gpu} PORT=$((30000 + 10 * gpu + PORT_OFFSET)) ${run} > ${log} 2>&1; "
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
    echo "every run22 job already finished; FORCE=1 runs them again"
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
echo "run22 queues finished"
