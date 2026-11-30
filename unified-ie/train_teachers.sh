#! /bin/bash
# Trains only the Qwen3-4B LoRA teachers, one per source dataset, on GPUs 0-7: the 8 general_domain teachers
# of run7.sh and the 6 biomedical / Vietnamese teachers of run9.sh, same scripts and settings (5 epochs; the
# KD runs read the best dev epoch with tools/best_lora.py). Test is scored after every epoch.
# A teacher whose results dir already has a finished epoch (tools/best_lora.py finds a LoRA) is skipped, so the
# KD baselines keep the teachers they were trained with; FORCE=1 trains every teacher again (same dirs).
# Run it before run13.sh on a fresh server; both use all 8 GPUs, so not at the same time.
# Train time per teacher (run7.sh, run9.sh logs) plus test after every epoch: GPU 0 (OntoNotes) ~4.5 h,
# the others 1 to 2.5 h, +-30%. Teachers stay on the server (no HF upload from here).
# Needs, after a fresh clone: the venv (install.sh), download.txt (models, processed_data.zip, mt_v2.zip,
# specific_domain.zip, vietnamese.zip).
# Console output: logs/{sft,bio,vn}_teacher_4B_*.log; training logs: results/qwen3/<domain>/sft_4B_*/<settings>/log.txt
# SMOKE=1 bash train_teachers.sh: every job trains 2 optimizer steps on 64 rows, saves, scores 16 dev and 16 test
# rows, into results_smoke/ and logs/smoke_*.log on port +1 (never skipped).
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

# data: general_domain folders + label maps from processed_data.zip, mt_v2 from mt_v2.zip; <domain>.zip holds data/<domain>/label_map.tsv
# and processed_data/<domain>/*/qwen (all via download.txt). Python's zipfile: the image has no unzip binary.
if [ ! -f data/general_domain/ner_label_map.tsv ] || [ ! -f processed_data/general_domain/ner_v2/qwen/train_0.bin ]; then
    [ -f processed_data.zip ] || { echo "missing processed_data.zip: fetch it with download.txt first"; exit 1; }
    echo "unpacking processed_data.zip"
    python -c "import zipfile; zipfile.ZipFile('processed_data.zip').extractall('.')" || exit 1
fi
# mt_v2 (from mt_v2.zip) is for the students, unpacked here too so one script readies all the data
if [ ! -f processed_data/general_domain/mt_v2/qwen/train_0.bin ]; then
    python tools/unpack_data.py mt_v2 || exit 1
fi
for d in specific_domain vietnamese; do
    if [ ! -f data/${d}/label_map.tsv ] || [ ! -f processed_data/${d}/all/qwen/train_0.bin ]; then
        [ -f ${d}.zip ] || { echo "missing ${d}.zip: fetch it with download.txt first"; exit 1; }
        echo "unpacking ${d}.zip"
        python -c "import zipfile; zipfile.ZipFile('${d}.zip').extractall('.')" || exit 1
    fi
done
for f in processed_data/general_domain/{ee_v2,ner_v2,re_tacred,re_fewrel}/qwen/train_0.bin \
         processed_data/{specific_domain,vietnamese}/{ner,re,ee}/qwen/train_0.bin \
         data/general_domain/ee_label_map.tsv data/general_domain/ner_label_map.tsv; do
    [ -f ${f} ] || { echo "missing ${f} after unpacking"; exit 1; }
done

PREFIX="" PORT_OFFSET=0
if [ "${SMOKE:-0}" = 1 ]; then
    # a torchrun wrapper appends the smoke flags (argparse keeps the last value) and moves the --save dir
    # to results_smoke/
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

EE="bash scripts/general_domain/ee/sft_teacher_4B_ee_v2.sh"
NER="bash scripts/general_domain/ner/sft_teacher_4B_ner.sh"
T="bash scripts/domains/sft_teacher_4B.sh"

QUEUE_LOGS=() QUEUE_PIDS=()
start () {  # $1 = GPU, then pairs: <log name> "<env and command>", run one after the other on that GPU
    local gpu=$1; shift
    local mark=logs/.${PREFIX}teachers_gpu${gpu}_started
    local cmd=": > ${mark}; " names=""
    while [ $# -gt 0 ]; do
        local log=logs/${PREFIX}$1.log
        cmd+="GPU=${gpu} PORT=$((29600 + 10 * gpu + PORT_OFFSET)) $2 > ${log} 2>&1; "
        QUEUE_LOGS+=("${log}") names+=" $1"
        rm -f ${log}
        shift 2
    done
    rm -f ${mark}
    nohup bash -c "${cmd}" > /dev/null 2>&1 &
    local pid=$!
    QUEUE_PIDS+=(${pid})
    # the runner hangs up the session as soon as this script exits; a queue still starting up dies then
    # without a log (see run.sh). Wait until the queue's own bash runs.
    for i in $(seq 50); do [ -f ${mark} ] && break; sleep 0.2; done
    if [ -f ${mark} ]; then
        echo "started gpu${gpu} (pid ${pid}):${names}"
    else
        echo "gpu${gpu} queue did not start within 10 s"
    fi
}

teachers () {  # $1 = GPU, then dataset names, trained in that order; teachers already trained are skipped
    local gpu=$1; shift
    local args=() log dir cmd
    for ds in "$@"; do
        case ${ds} in
            ace|geneva|maven|rams) log=sft_teacher_4B_ee_v2_${ds} dir=general_domain/sft_4B_ee_v2_${ds} cmd="${EE} ${ds}";;
            conll03|ontonotes)     log=sft_teacher_4B_ner_${ds} dir=general_domain/sft_4B_ner_v2_${ds} cmd="${NER} ${ds}";;
            tacred|fewrel)         log=sft_teacher_4B_re_${ds} dir=general_domain/sft_4B_re_${ds}
                                   cmd="bash scripts/general_domain/re/sft_teacher_4B_re_${ds}.sh";;
            bc5cdr)                log=bio_teacher_ner_${ds} dir=specific_domain/sft_4B_ner_${ds} cmd="${T} specific_domain ner ${ds}";;
            ddi)                   log=bio_teacher_re_${ds} dir=specific_domain/sft_4B_re_${ds} cmd="${T} specific_domain re ${ds}";;
            phee)                  log=bio_teacher_ee_${ds} dir=specific_domain/sft_4B_ee_${ds} cmd="${T} specific_domain ee ${ds}";;
            vlsp2021)              log=vn_teacher_ner_${ds} dir=vietnamese/sft_4B_ner_${ds} cmd="${T} vietnamese ner ${ds}";;
            vlsp2020)              log=vn_teacher_re_${ds} dir=vietnamese/sft_4B_re_${ds} cmd="${T} vietnamese re ${ds}";;
            bkee)                  log=vn_teacher_ee_${ds} dir=vietnamese/sft_4B_ee_${ds} cmd="${T} vietnamese ee ${ds}";;
            *) echo "unknown dataset ${ds}"; exit 1;;
        esac
        if [ "${SMOKE:-0}" != 1 ] && [ "${FORCE:-0}" != 1 ] && \
           lora=$(python tools/best_lora.py results/qwen3/${dir} 2>/dev/null); then
            echo "skip ${ds}: already trained (${lora}); FORCE=1 trains it again"
            continue
        fi
        args+=(${log} "${cmd}")
    done
    [ ${#args[@]} -gt 0 ] && start ${gpu} "${args[@]}"
}

# longest first; ~train hours from the run7/run9 logs in brackets
teachers 0 ontonotes                  # 3.1
teachers 1 fewrel                     # 1.6
teachers 2 maven                      # 1.5
teachers 3 conll03 ace geneva         # 0.7 + 0.2 + 0.2
teachers 4 bkee rams                  # 0.6 + 0.4
teachers 5 ddi phee                   # 0.3 + 0.2
teachers 6 bc5cdr vlsp2021            # 0.2 + 0.3
teachers 7 tacred vlsp2020            # 0.3 + 0.1

if [ ${#QUEUE_PIDS[@]} = 0 ]; then
    echo "every teacher is already trained; FORCE=1 trains them again"
    exit 0
fi
echo "follow: tail -f ${QUEUE_LOGS[*]}"
echo "results: grep -rh 'RESULT test' results/qwen3/*/sft_4B_* --include=log.txt"

# the logs also go to this console until every queue ends; if the runner stops this script, only the
# console copy stops, the training goes on
tail -n +1 -F "${QUEUE_LOGS[@]}" 2>/dev/null &
TAIL=$!
alive () { for p in "${QUEUE_PIDS[@]}"; do kill -0 ${p} 2>/dev/null && return 0; done; return 1; }
while alive; do sleep 60; done
kill ${TAIL} 2>/dev/null
echo "teacher queues finished"
