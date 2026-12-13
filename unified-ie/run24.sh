#! /bin/bash
# Fills the gaps of run22/run23 on the bio "random" selection (2000 rows per dataset,
# selections/specific_domain/n2000/random.json), LoRA r8, 10 epochs, H200 teachers:
#    b3_e10_eventkd_csd             EventKD with csd: KD 0.9, span loss 1.0, lr 2e-4, curriculum b3 (CURRICULUM=10 BUCKETS=3)
# Ours csd/rkl at KD 0.9 are not here: with no span loss they are the same command as run22's csd/rkl rows.
# TrOPD's trust region (arXiv 2606.01249) on gold tokens, shuffled, csd, KD 0.9, lr 2e-4: KD_TOKEN_WEIGHT=trust gives
# gold token t the KD weight min(p_T(y_t) / p_S(y_t), 1) and its CE the rest; trust_bern draws that weight as 0/1:
#    shuf_e10_eventkd_csd_trust     EventKD with csd (span loss 1.0) + trust   vs run23's shuf_e10_eventkd_csd
#    shuf_e10_eventkd_csd_trustb    the same with trust_bern
#    shuf_e10_eventkd_csd_span2_trust[b]  the same with span loss 2.0   vs run23's shuf_e10_eventkd_csd_span2 (best)
#    shuf_e10_ours_csd_kd0.9_trust  csd, no span loss + trust                  vs run22's shuf_e10_csd
#    shuf_e10_ours_csd_kd0.9_trustb the same with trust_bern
# Task-mix curriculum (MIX), csd, KD 0.9, lr 2e-4: every epoch runs 3 parts of 2000 rows; each part takes a fixed
# share of each dataset's rows, drawn at random every epoch and shuffled inside the part (no teacher entropy):
#    part 1: 50% NER (bc5cdr 1000), 30% EE (phee 600), 20% RE (ddi 400)
#    part 2: 30% NER (bc5cdr  600), 30% EE (phee 600), 40% RE (ddi 800)
#    part 3: 20% NER (bc5cdr  400), 40% EE (phee 800), 40% RE (ddi 800)
# so DDI's empty rows no longer pile up next to each other as in b3:
#    tmix_e10_csd                   csd, no span loss                  vs run22's shuf_e10_csd / b3_e10_csd
#    tmix_e10_eventkd_csd           EventKD with csd (span loss 1.0)   vs run23's shuf_e10_eventkd_csd / b3 above
# Full DistiLLM (adaptive student-generated rows + replay buffer, --student-gen), shuffled, KD 0.9, lr 2e-4,
# no span loss; each generated row keeps its dataset's teacher:
#    shuf_e10_adaptive_sfkl         DistiLLM's adaptive generation with sfkl
#    shuf_e10_adaptive_csd          the same with csd                 vs run22's shuf_e10_csd
# Student generation turns dynamic padding off (rows padded to 768), so these 2 run slower than the rest.
# Span loss layer pairs (S_LAYERS student <-> T_LAYERS teacher, HF hidden_states index; 0.6B has 28 layers, 4B 36),
# EventKD with csd, shuffled, KD 0.9, span loss 1.0, lr 2e-4, vs run23's shuf_e10_eventkd_csd (25/28 <-> 33/36):
#    shuf_e10_eventkd_csd_Lcka      16/24/27 <-> 19/32/35 (CKA-matched, as run6/run8)
#    shuf_e10_eventkd_csd_Llast     28 <-> 36 (last layer only)
#    shuf_e10_eventkd_csd_Lmid      14/21 <-> 18/27 (middle layers)
# = 14 jobs, ~2 h each (adaptive longer), 3-4 per GPU. Each queue first waits for the run23 queue of its GPU.
# GPUS="0 1 2 3" picks the GPUs. A job whose console log already holds a finished run (WorkerState.SUCCEEDED) is
# skipped; FORCE=1 runs it again.
# Console output: log2/bio_sel_random_<shuf|b3|tmix>_e10_<job>.log;
# results: grep -h 'RESULT test' log2/bio_sel_random_b3_e10_eventkd_csd.log log2/bio_sel_random_shuf_e10_*_trust*.log \
#        log2/bio_sel_random_tmix_e10_*.log log2/bio_sel_random_shuf_e10_adaptive_*.log \
#        log2/bio_sel_random_shuf_e10_eventkd_csd_L*.log
# SMOKE=1 bash run24.sh: every job trains 2 optimizer steps on 64 rows, saves, scores 16 dev and 16 test rows,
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
B3="TRAIN_ROWS=${SEL}/random.json CURRICULUM=10 BUCKETS=3 ${LORA} KD_SCHEDULE=constant"
TMIX="TRAIN_ROWS=${SEL}/random.json CURRICULUM=10 BUCKETS=3 MIX=bc5cdr=50-30-20,phee=30-30-40,ddi=20-40-40 ${LORA} KD_SCHEDULE=constant"

# every job as <log name> "<env and command>", dealt round-robin to the GPUs
GPU_LIST=(${GPUS:-0 1 2 3})
declare -A JOBS
k=0
add () {  # add <log name> <env and command>
    local g=${GPU_LIST[$((k % ${#GPU_LIST[@]}))]}
    JOBS[$g]+="$1|$2;"
    k=$((k + 1))
}
add bio_sel_random_b3_e10_eventkd_csd "${B3} KD_TYPE=csd KD_RATIO=0.9 W_SPAN=1.0 ${BAM}"
for tw in trust trust_bern; do
    sfx=$([ ${tw} = trust ] && echo trust || echo trustb)
    add bio_sel_random_shuf_e10_eventkd_csd_${sfx} "${BASE} KD_TYPE=csd KD_RATIO=0.9 W_SPAN=1.0 KD_TOKEN_WEIGHT=${tw} ${BAM}"
    add bio_sel_random_shuf_e10_eventkd_csd_span2_${sfx} "${BASE} KD_TYPE=csd KD_RATIO=0.9 W_SPAN=2.0 KD_TOKEN_WEIGHT=${tw} ${BAM}"
    add bio_sel_random_shuf_e10_ours_csd_kd0.9_${sfx} "${BASE} KD_TYPE=csd KD_RATIO=0.9 W_SPAN=0 KD_TOKEN_WEIGHT=${tw} ${BAM}"
done
add bio_sel_random_tmix_e10_csd "${TMIX} KD_TYPE=csd KD_RATIO=0.9 W_SPAN=0 ${BAM}"
add bio_sel_random_tmix_e10_eventkd_csd "${TMIX} KD_TYPE=csd KD_RATIO=0.9 W_SPAN=1.0 ${BAM}"
for loss in sfkl csd; do
    add bio_sel_random_shuf_e10_adaptive_${loss} "${BASE} KD_TYPE=adaptive-${loss} KD_RATIO=0.9 W_SPAN=0 ${BAM}"
done
declare -A LAYERS=([cka]="S_LAYERS='16 24 27' T_LAYERS='19 32 35'" [last]="S_LAYERS=28 T_LAYERS=36"
                   [mid]="S_LAYERS='14 21' T_LAYERS='18 27'")
for l in cka last mid; do
    add bio_sel_random_shuf_e10_eventkd_csd_L${l} "${BASE} KD_TYPE=csd KD_RATIO=0.9 W_SPAN=1.0 ${LAYERS[$l]} ${BAM}"
done

QUEUE_LOGS=() QUEUE_PIDS=()
for gpu in "${GPU_LIST[@]}"; do
    mark=log2/.${PREFIX}run24_gpu${gpu}_started
    cmd=": > ${mark}; " names=""
    # wait for this GPU's run23 queue ("[.]" so the pattern does not match this queue's own command line)
    [ "${SMOKE:-0}" = 1 ] || cmd+="while pgrep -f '[.]run23_gpu${gpu}_' > /dev/null; do sleep 300; done; "
    IFS=';' read -ra list <<< "${JOBS[$gpu]}"
    for job in "${list[@]}"; do
        name=${job%%|*} run=${job#*|}
        log=log2/${PREFIX}${name}.log
        if [ "${SMOKE:-0}" != 1 ] && [ "${FORCE:-0}" != 1 ] && grep -q "WorkerState.SUCCEEDED" ${log} 2>/dev/null; then
            echo "skip ${name}: already finished (${log}); FORCE=1 runs it again"
            continue
        fi
        cmd+="GPU=${gpu} PORT=$((30200 + 10 * gpu + PORT_OFFSET)) ${run} > ${log} 2>&1; "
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
    echo "every run24 job already finished; FORCE=1 runs them again"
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
echo "run24 queues finished"
