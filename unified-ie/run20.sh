#! /bin/bash
# Data selection on bio (PHEE + BC5CDR + DDI, merged): train on 2000 rows per dataset (6000 of 13,270) instead of
# every row, picked from the teacher dumps of dump_teachers.sh (teacher_train_outputs/specific_domain, must be
# there) by tools/build_selection.py into selections/specific_domain/n2000/:
#    random   2000 rows per dataset at random
#    correct  2000 rows the best teacher answers right (PHEE 2248, BC5CDR 4437, DDI 5845 such rows)
#    strat    by difficulty (epoch0 teacher entropy on the gold answer, percentile inside each dataset): 25% from
#             the easiest third, 35% the middle, 40% the hardest (a random draw takes 1/3 of each)
# each trained two ways:
#    shuffled     epochs shuffled as usual
#    curriculum   epochs 0-3 walk the rows easy to hard (datasets interleaved by percentile), epoch 4 shuffled
#                 (CURRICULUM=4)
# with 5 methods, the settings of the "-all" rows (LoRA r8, lr 2e-4, 5 epochs, H200 teachers as run18):
#    sft  SFT (CE only)     rkl  RKL     srkl  DistiLLM     csd  CSD     (constant KD 0.9, as run18)
#    ours Ours (fkl, constant KD 0.5, no span loss)
# = 30 jobs, compared with the full-data runs (bio SFT-all, Ours, run18 baselines). ~1 h each (6000 rows; bio
# full data took ~2.5 h), 4 GPU queues of 7-8 jobs, ~8 h. Each queue first waits for the run18 queue of its GPU.
# GPUS="0 1 2 3" picks the GPUs. A job whose console log already holds a finished run (WorkerState.SUCCEEDED) is
# skipped; FORCE=1 runs it again.
# Console output: logs/bio_sel_<selection>_<shuf|cur4>_<method>.log; results: grep -h 'RESULT test' logs/bio_sel_*.log
# SMOKE=1 bash run20.sh: every job trains 2 optimizer steps on 64 rows, saves, scores 16 dev and 16 test rows,
# into results_smoke/ and logs/smoke_*.log on port +1 (never skipped, no wait).
cd "$(dirname "$0")"
mkdir -p logs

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
    mkdir -p logs/smoke_bin
    cat > logs/smoke_bin/torchrun <<EOF
#!/bin/bash
args=() prev=""
for a in "\$@"; do
    [ "\${prev}" = "--save" ] && a="\${a/results\/qwen3/results_smoke/qwen3}"
    args+=("\${a}") prev="\${a}"
done
exec $(command -v torchrun) "\${args[@]}" --train-num 64 --dev-num 16 --epochs 1
EOF
    chmod +x logs/smoke_bin/torchrun
    export PATH="${PWD}/logs/smoke_bin:${PATH}"
fi

LORA="STUDENT_LORA=8 STUDENT_LR=0.0002"
BIO="DOMAIN=specific_domain TEACHER_HOME=$(teacher_home specific_domain)"
BAM="${BIO} bash scripts/general_domain/bam_0.6B_4B.sh all"
declare -A METHOD=(
    [sft]="${LORA} bash scripts/domains/sft_student_0.6B.sh specific_domain"
    [rkl]="${LORA} KD_SCHEDULE=constant KD_RATIO=0.9 KD_TYPE=rkl ${BAM}"
    [srkl]="${LORA} KD_SCHEDULE=constant KD_RATIO=0.9 KD_TYPE=srkl ${BAM}"
    [csd]="${LORA} KD_SCHEDULE=constant KD_RATIO=0.9 KD_TYPE=csd ${BAM}"
    [ours]="${LORA} KD_SCHEDULE=constant KD_RATIO=0.5 KD_TYPE=fkl W_SPAN=0 ${BAM}"
)
declare -A ORDER=([shuf]="CURRICULUM=0" [cur4]="CURRICULUM=4")

# every job as <log name> "<env and command>", dealt round-robin to the GPUs
GPU_LIST=(${GPUS:-0 1 2 3})
declare -A JOBS
k=0
for sel in random correct strat; do
    for order in shuf cur4; do
        for m in sft rkl srkl csd ours; do
            g=${GPU_LIST[$((k % ${#GPU_LIST[@]}))]}
            JOBS[$g]+="bio_sel_${sel}_${order}_${m}|TRAIN_ROWS=${SEL}/${sel}.json ${ORDER[$order]} ${METHOD[$m]};"
            k=$((k + 1))
        done
    done
done

QUEUE_LOGS=() QUEUE_PIDS=()
for gpu in "${GPU_LIST[@]}"; do
    mark=logs/.${PREFIX}run20_gpu${gpu}_started
    cmd=": > ${mark}; " names=""
    # wait for this GPU's run18 queue ("[.]" so the pattern does not match this queue's own command line)
    [ "${SMOKE:-0}" = 1 ] || cmd+="while pgrep -f '[.]run18_gpu${gpu}_' > /dev/null; do sleep 300; done; "
    IFS=';' read -ra list <<< "${JOBS[$gpu]}"
    for job in "${list[@]}"; do
        name=${job%%|*} run=${job#*|}
        log=logs/${PREFIX}${name}.log
        if [ "${SMOKE:-0}" != 1 ] && [ "${FORCE:-0}" != 1 ] && grep -q "WorkerState.SUCCEEDED" ${log} 2>/dev/null; then
            echo "skip ${name}: already finished (${log}); FORCE=1 runs it again"
            continue
        fi
        cmd+="GPU=${gpu} PORT=$((29800 + 10 * gpu + PORT_OFFSET)) ${run} > ${log} 2>&1; "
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
    echo "every run20 job already finished; FORCE=1 runs them again"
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
echo "run20 queues finished"
