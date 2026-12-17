#! /bin/bash
# The run14.sh jobs that had not finished when the server crashed (2026-12-02), same settings and same log /
# results names, so their results replace the unfinished ones. Last log upload before the crash (01:20 UTC):
# 86 of 104 done; these 18 were running or waiting:
#    FewRel, LoRA student: RKL, SFKL, CSD, AMiD
#    OntoNotes, LoRA student: all 9 (SFT, KD, RKL, SFKL, FDD, DistiLLM, CSD, AMiD, EventKD)
#    Ours EE (bam_kd0.5 on ee_v2, LoRA): base, lr 2e-4, 10 epochs
#    Achievement-based MTL (amtl), bio and vn, full fine-tuning
# A job whose console log already ends with a finished run (WorkerState.SUCCEEDED, e.g. one that ended after
# the last upload) is skipped and its log kept; FORCE=1 runs it again. A crashed job starts over from epoch 0.
# If the crash lost a teacher, train_teachers.sh runs first (it skips the teachers still there).
# All 8 GPUs, no wait for a free GPU (the pod's GPU guard keeps idle GPUs busy). ~9 h (+-30%) if all 18 run:
# KD on OntoNotes ~4.5 h each (one per GPU), FewRel ~2.3 h, Ours EE ~3 h (10 epochs ~6 h), amtl ~2 h.
# Console output and results: as run14.sh (logs/*_lora8*.log, logs/{bio,vn}_bam_kd0.5_amtl.log).
# SMOKE=1 bash run15.sh: every job trains 2 optimizer steps on 64 rows, saves, scores 16 dev and 16 test rows,
# into results_smoke/ and logs/smoke_*.log on port +1 (never skipped).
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

# data (download.txt): processed_data.zip holds the general_domain folders (ee_v2 too) and label maps, mt_v2.zip
# mt_v2. Python's zipfile: the image has no unzip binary.
if [ ! -f data/general_domain/ner_label_map.tsv ] || [ ! -f processed_data/general_domain/ee_v2/qwen/train_0.bin ]; then
    [ -f processed_data.zip ] || { echo "missing processed_data.zip: fetch it with download.txt first"; exit 1; }
    echo "unpacking processed_data.zip"
    python -c "import zipfile; zipfile.ZipFile('processed_data.zip').extractall('.')" || exit 1
fi
if [ ! -f processed_data/general_domain/mt_v2/qwen/train_0.bin ]; then
    python tools/unpack_data.py mt_v2 || exit 1
fi
# <domain>.zip: data/<domain>/label_map.tsv and processed_data/<domain>/*/qwen (amtl bio / vn)
for d in specific_domain vietnamese; do
    if [ ! -f data/${d}/label_map.tsv ] || [ ! -f processed_data/${d}/all/qwen/train_0.bin ]; then
        [ -f ${d}.zip ] || { echo "missing ${d}.zip: fetch it with download.txt first"; exit 1; }
        echo "unpacking ${d}.zip"
        python -c "import zipfile; zipfile.ZipFile('${d}.zip').extractall('.')" || exit 1
    fi
done
for f in data/general_domain/ee_label_map.tsv processed_data/general_domain/{ee_v2,mt_v2}/qwen/train_0.bin \
         processed_data/{specific_domain,vietnamese}/all/qwen/train_0.bin; do
    [ -f ${f} ] || { echo "missing ${f} after unpacking"; exit 1; }
done

TEACHERS="general_domain/sft_4B_ee_v2_ace general_domain/sft_4B_ee_v2_geneva general_domain/sft_4B_ee_v2_maven
          general_domain/sft_4B_ee_v2_rams general_domain/sft_4B_ner_v2_conll03 general_domain/sft_4B_ner_v2_ontonotes
          general_domain/sft_4B_re_tacred general_domain/sft_4B_re_fewrel specific_domain/sft_4B_ner_bc5cdr
          specific_domain/sft_4B_re_ddi specific_domain/sft_4B_ee_phee vietnamese/sft_4B_ner_vlsp2021
          vietnamese/sft_4B_re_vlsp2020 vietnamese/sft_4B_ee_bkee"
check_teachers () {
    for t in ${TEACHERS}; do
        python tools/best_lora.py results/qwen3/${t} > /dev/null 2>&1 || return 1
    done
}
if [ "${SMOKE:-0}" != 1 ] && ! check_teachers; then
    echo "a teacher is missing after the crash: train_teachers.sh first (skips the teachers still there)"
    bash train_teachers.sh || exit 1
fi
echo "teachers (best dev checkpoint, from train_teachers.sh):"
for t in ${TEACHERS}; do
    lora=$(python tools/best_lora.py results/qwen3/${t}) || { echo "missing teacher ${t}: run train_teachers.sh"; exit 1; }
    echo "  ${t}: ${lora}"
done

PREFIX="" PORT_OFFSET=0
if [ "${SMOKE:-0}" = 1 ]; then
    # a torchrun wrapper appends the smoke flags (argparse keeps the last value) and moves only the --save
    # dir to results_smoke/ (the teacher paths also contain results/qwen3 and must stay)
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

LORA="STUDENT_LORA=8"
SFT="bash scripts/general_domain/mt/sft_student_0.6B_mt_v2.sh"
BAM="bash scripts/general_domain/bam_0.6B_4B.sh mt_v2"
ONE="KD_SCHEDULE=constant KD_RATIO=0.9"     # single-teacher setting of the other baselines
FDD='KD_TYPE=sfkl W_FDD=1.0 S_LAYERS="9 18" T_LAYERS="11 23"'   # open-ed/scripts/qwen/fdd
KD05="KD_SCHEDULE=constant KD_RATIO=0.5"    # bam_kd0.5 of run5.sh
BAM_ALL="bash scripts/general_domain/bam_0.6B_4B.sh all"   # with DOMAIN=specific_domain or vietnamese

QUEUE_LOGS=() QUEUE_PIDS=()
start () {  # $1 = GPU, then pairs: <log name> "<env and command>", run one after the other on that GPU
    local gpu=$1; shift
    local mark=logs/.${PREFIX}run15_gpu${gpu}_started
    local cmd=": > ${mark}; " names=""
    while [ $# -gt 0 ]; do
        local log=logs/${PREFIX}$1.log
        if [ "${SMOKE:-0}" != 1 ] && [ "${FORCE:-0}" != 1 ] && grep -q "WorkerState.SUCCEEDED" ${log} 2>/dev/null; then
            echo "skip $1: finished before the crash (${log}); FORCE=1 runs it again"
            shift 2
            continue
        fi
        cmd+="GPU=${gpu} PORT=$((29600 + 10 * gpu + PORT_OFFSET)) $2 > ${log} 2>&1; "
        QUEUE_LOGS+=("${log}") names+=" $1"
        rm -f ${log}
        shift 2
    done
    [ -z "${names}" ] && { echo "gpu${gpu}: nothing left"; return; }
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

jobs () {  # $1 = GPU, then <method>:<dataset> ... (LoRA student, general domain), run in that order; ours:ee =
           # bam_kd0.5 on ee_v2; amtl:<bio|vn> = multi-task bam_kd0.5 with MTO=amtl, full fine-tuning (as run14.sh)
    local gpu=$1; shift
    local args=() m ds
    for x in "$@"; do
        m=${x%%:*} ds=${x#*:}
        case ${m} in
            amtl)    case ${ds} in
                         bio)     args+=(bio_bam_kd0.5_amtl "DOMAIN=specific_domain ${KD05} MTO=amtl ${BAM_ALL}");;
                         vn)      args+=(vn_bam_kd0.5_amtl "DOMAIN=vietnamese ${KD05} MTO=amtl ${BAM_ALL}");;
                     esac;;
            ours)    args+=(general_bam_kd0.5_ee_v2_lora8${ds#ee} "${LORA} KD_SCHEDULE=constant KD_RATIO=0.5 $(
                         case ${ds} in ee_lr2e-4) echo STUDENT_LR=0.0002;; ee_e10) echo EPOCHS=10;; esac
                     ) bash scripts/general_domain/bam_0.6B_4B.sh ee_v2");;
            sft)     args+=(general_sft_${ds}_lora8 "${LORA} DATASET=${ds} ${SFT}");;
            eventkd) args+=(general_eventkd_${ds}_lora8 "${LORA} DATASET=${ds} ${ONE} KD_TYPE=sfkl W_SPAN=2.0 ${BAM}");;
            fdd)     args+=(general_fdd_${ds}_lora8 "${LORA} DATASET=${ds} ${ONE} ${FDD} ${BAM}");;
            *)       args+=(general_${m}_${ds}_lora8 "${LORA} DATASET=${ds} ${ONE} KD_TYPE=${m} ${BAM}");;
        esac
    done
    start ${gpu} "${args[@]}"
}

# hours per GPU (run14 LoRA times): ~7.5 to 9 each; short jobs first, one KD on OntoNotes per GPU
jobs 0 ours:ee_e10 sft:ontonotes                       # 6 + 1.7
jobs 1 sfkl:ontonotes srkl:ontonotes                   # 4.5 + 4.5
jobs 2 ours:ee fkl:ontonotes                           # 3 + 4.5
jobs 3 ours:ee_lr2e-4 rkl:ontonotes                    # 3 + 4.5
jobs 4 rkl:fewrel amtl:bio fdd:ontonotes               # 2.3 + 2 + 4.5
jobs 5 sfkl:fewrel amtl:vn eventkd:ontonotes           # 2.3 + 2 + 4.5
jobs 6 csd:fewrel csd:ontonotes                        # 2.3 + 4.5
jobs 7 amid:fewrel amid:ontonotes                      # 2.3 + 4.5

if [ ${#QUEUE_PIDS[@]} = 0 ]; then
    echo "every run15 job already finished; FORCE=1 runs them again"
    exit 0
fi
echo "follow: tail -f ${QUEUE_LOGS[*]}"
echo "results: grep -h 'RESULT test' ${QUEUE_LOGS[*]}"

# the logs also go to this console until every queue ends; if the runner stops this script, only the
# console copy stops, the training goes on
tail -n +1 -F "${QUEUE_LOGS[@]}" 2>/dev/null &
TAIL=$!
alive () { for p in "${QUEUE_PIDS[@]}"; do kill -0 ${p} 2>/dev/null && return 0; done; return 1; }
while alive; do sleep 60; done
kill ${TAIL} 2>/dev/null
echo "run15 queues finished"
