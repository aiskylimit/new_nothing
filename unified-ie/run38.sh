#! /bin/bash
# "Other model families" table, Llama rows (biomedical): Meta-Llama-3-8B-Instruct teachers, Llama-3.2-1B-Instruct
# student. No Gemma. The setting of the final Qwen runs, the same for every method: 2000 rows per dataset (the
# rows of the Qwen runs), 10 epochs, LoRA r8, lr 3e-4, constant KD 0.9, seed 42.
#   llama_bio_teacher_{ddi,bc5cdr,phee}   one LoRA teacher per dataset, all its rows, 5 epochs (as the Qwen teachers)
#   llama_bio_sel_random_shuf_e10_sft_lr3e-4         SFT
#   llama_bio_sel_random_shuf_e10_srkl_lr3e-4        DistiLLM
#   llama_bio_sel_random_shuf_e10_csd_lr3e-4         CSD
#   llama_bio_sel_random_shuf_e10_amid_lr3e-4        AMiD
#   llama_bio_sel_random_shuf_e10_eventkd_csd_trust_lr3e-4   Ours: CSD + span loss 1.0 + soft gate
# Span layers 14 16 / 29 32 (16 and 32 layers in all): the relative depth of Qwen's 25 28 / 33 36.
# The KD students wait until the three teachers are done; SFT does not. 8 jobs, ~22 GPU hours, ~6.5 h on GPUs 0-3
# (GPUS="..." picks others). Each GPU first waits for its run37 queue to end.
# Needs models/Meta-Llama-3-8B-Instruct and models/Llama-3.2-1B-Instruct (download.txt, gated on HF).
# A job whose console log already holds a finished run (WorkerState.SUCCEEDED) is skipped; FORCE=1 runs it again.
# results: grep 'RESULT test' log2/llama_bio_*.log   (teachers: the epoch of the last 'BEST dev' line; students: epoch 9)
# SMOKE=1 bash run38.sh: every job trains 2 optimizer steps on 64 rows, saves, scores 16 dev and 16 test rows,
# into results_smoke/ and log2/smoke_*.log on port +1 (never skipped, no wait for run37).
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
for m in Meta-Llama-3-8B-Instruct Llama-3.2-1B-Instruct; do
    [ -f models/${m}/config.json ] || { echo "missing models/${m}: fetch it with download.txt first"; exit 1; }
done
# the bio rows in Llama's chat format, same rows and order as the Qwen folders (CPU, under a minute)
LLAMA_DIRS=()
for d in ner re ee all; do
    [ -f processed_data/specific_domain/${d}/llama/train.jsonl ] || LLAMA_DIRS+=(processed_data/specific_domain/${d})
done
if [ ${#LLAMA_DIRS[@]} -gt 0 ]; then
    PYTHONPATH=. python tools/qwen_to_llama.py --tokenizer models/Llama-3.2-1B-Instruct "${LLAMA_DIRS[@]}" || exit 1
fi
BIO_SEL=selections/specific_domain/n2000/random.json
[ -f ${BIO_SEL} ] || python tools/build_selection.py --domain specific_domain --n 2000 || exit 1

PREFIX="" PORT_OFFSET=0 RESULTS=results
if [ "${SMOKE:-0}" = 1 ]; then
    # a torchrun wrapper appends the smoke flags (argparse keeps the last value) and moves only the --save
    # dir to results_smoke/
    PREFIX="smoke_" PORT_OFFSET=1 RESULTS=results_smoke
    mkdir -p log2/smoke_bin
    cat > log2/smoke_bin/torchrun <<EOF
#!/bin/bash
args=() prev=""
for a in "\$@"; do
    [ "\${prev}" = "--save" ] && a="\${a/results\//results_smoke/}"
    args+=("\${a}") prev="\${a}"
done
exec $(command -v torchrun) "\${args[@]}" --train-num 64 --dev-num 16 --epochs 1
EOF
    chmod +x log2/smoke_bin/torchrun
    export PATH="${PWD}/log2/smoke_bin:${PATH}"
fi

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
TEACHER="FAMILY=llama bash scripts/domains/sft_teacher_4B.sh specific_domain"
STUDENT="FAMILY=llama STUDENT_LORA=8 STUDENT_LR=0.0003 EPOCHS=10 CURRICULUM=0 TRAIN_ROWS=${BIO_SEL}"
KD="${STUDENT} KD_SCHEDULE=constant KD_RATIO=0.9 DOMAIN=specific_domain TEACHER_HOME=${RESULTS}/llama3/specific_domain"
BAM="bash scripts/general_domain/bam_0.6B_4B.sh all"
# teachers first on every GPU, so a student waiting for them never blocks one
TEACHER_LOGS=()
add 100 llama_bio_teacher_bc5cdr "${TEACHER} ner bc5cdr"
add 80 llama_bio_teacher_ddi "${TEACHER} re ddi"
add 70 llama_bio_teacher_phee "${TEACHER} ee phee"
for d in bc5cdr ddi phee; do TEACHER_LOGS+=(log2/${PREFIX}llama_bio_teacher_${d}.log); done
SEL=llama_bio_sel_random_shuf_e10
add 150 ${SEL}_sft_lr3e-4 "${STUDENT} bash scripts/domains/sft_student_0.6B.sh specific_domain"
add 230 ${SEL}_eventkd_csd_trust_lr3e-4 "${KD} KD_TYPE=csd W_SPAN=1.0 KD_TOKEN_WEIGHT=trust ${BAM}"
add 220 ${SEL}_csd_lr3e-4 "${KD} KD_TYPE=csd W_SPAN=0 ${BAM}"
add 220 ${SEL}_srkl_lr3e-4 "${KD} KD_TYPE=srkl W_SPAN=0 ${BAM}"
add 230 ${SEL}_amid_lr3e-4 "${KD} KD_TYPE=amid W_SPAN=0 ${BAM}"

# a finished or failed teacher leaves its .end file (a skipped one too); the KD students start when all three are
# there and stop with a message if a teacher log has no finished run, instead of using a half-trained teacher
ENDS=("${TEACHER_LOGS[@]/%/.end}")
rm -f "${ENDS[@]}"
WAIT="until ls ${ENDS[*]} > /dev/null 2>&1; do sleep 20; done; "

QUEUE_LOGS=() QUEUE_PIDS=()
for gpu in "${GPU_LIST[@]}"; do
    mark=log2/.${PREFIX}run38_gpu${gpu}_started
    cmd=": > ${mark}; " names=""
    [ "${SMOKE:-0}" = 1 ] || cmd+="while pgrep -f '[.]run37_gpu${gpu}_' > /dev/null; do sleep 300; done; "
    IFS=';' read -ra list <<< "${JOBS[$gpu]}"
    for job in "${list[@]}"; do
        name=${job%%|*} run=${job#*|}
        log=log2/${PREFIX}${name}.log
        end=""
        [[ ${name} == *_teacher_* ]] && end=": > ${log}.end; "
        if [ "${SMOKE:-0}" != 1 ] && [ "${FORCE:-0}" != 1 ] && grep -q "WorkerState.SUCCEEDED" ${log} 2>/dev/null; then
            echo "skip ${name}: already finished (${log}); FORCE=1 runs it again"
            [[ ${name} == *_teacher_* ]] && : > ${log}.end
            continue
        fi
        start="GPU=${gpu} PORT=$((31600 + 10 * gpu + PORT_OFFSET)) ${run} > ${log} 2>&1; "
        if [[ ${run} == *TEACHER_HOME=* ]]; then
            cmd+="${WAIT}bad=\$(grep -L WorkerState.SUCCEEDED ${TEACHER_LOGS[*]}); "
            cmd+="if [ -n \"\${bad}\" ]; then echo \"not started, teacher did not finish:\" \${bad} > ${log}; else ${start}fi; "
        else
            cmd+="${start}${end}"
        fi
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
    echo "every run38 job already finished; FORCE=1 runs them again"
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
echo "run38 queues finished"
