#! /bin/bash
# Tuning of EventKD and Ours (LoRA student, as run14/run15), picked later by dev at the last epoch:
#    EventKD (sfkl + span loss 2.0, single teacher) at lr 2e-4 and 3e-4 on the 11 datasets of run14 (run14 had
#      lr 1e-4); the open-ed EventKD scripts use 2e-4, and 2e-4 gave Ours EE +2.5 trigger / +3.9 argument dev F1
#    Ours EE (multi-teacher BAM on ee_v2, lr 2e-4): KD type rkl / srkl, sfkl + span loss 2.0 (the EventKD loss
#      with one teacher per dataset) at KD ratio 0.5 and 0.9, fkl at KD ratio 0.9, fkl at lr 3e-4
#      (run15 has fkl, KD ratio 0.5 at lr 1e-4 and 2e-4, and 10 epochs)
#    Ours bio / vn (multi-teacher BAM on all 3 datasets of the domain, lr 2e-4): fkl KD ratio 0.5, and sfkl +
#      span loss 2.0 (Ours LoRA has no bio / vn run yet)
#    SFT LoRA at lr 2e-4 on the same merged data as Ours (ee_v2, bio all, vn all): no teacher, so Ours minus
#      SFT shows what the multi-teacher KD adds beyond training on the merged data
# The students use the teachers that run15 trained again after the crash. Each GPU queue first waits for the
# run15 queue of the same GPU to end (if still running), not for free GPU memory (the GPU guard keeps idle
# GPUs busy, see run14.sh). A job whose console log already holds a finished run (WorkerState.SUCCEEDED) is
# skipped; FORCE=1 runs it again.
# ~12 h per GPU (run14 LoRA times; the span loss turns off dynamic padding, so span runs may take longer).
# Console output: logs/{general,bio,vn}_eventkd_<dataset>_lora8_lr{2e-4,3e-4}.log,
# logs/general_bam_<variant>_ee_v2_lora8_lr*.log, logs/{bio,vn}_bam_<variant>_lora8_lr2e-4.log,
# logs/general_sft_ee_v2_lora8_lr2e-4.log, logs/{bio,vn}_sft_all_lora8_lr2e-4.log.
# SMOKE=1 bash run16.sh: every job trains 2 optimizer steps on 64 rows, saves, scores 16 dev and 16 test rows,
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
# <domain>.zip: data/<domain>/label_map.tsv and processed_data/<domain>/*/qwen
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
    echo "a teacher is missing: train_teachers.sh first (skips the teachers still there)"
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
BAM="bash scripts/general_domain/bam_0.6B_4B.sh mt_v2"
EE="bash scripts/general_domain/bam_0.6B_4B.sh ee_v2"
BAM_ALL="bash scripts/general_domain/bam_0.6B_4B.sh all"   # with DOMAIN=specific_domain or vietnamese
ONE="KD_SCHEDULE=constant KD_RATIO=0.9"     # single-teacher setting of the baselines
KD05="KD_SCHEDULE=constant KD_RATIO=0.5"
KD09="KD_SCHEDULE=constant KD_RATIO=0.9"
SPAN="KD_TYPE=sfkl W_SPAN=2.0"              # the EventKD loss
LR2="STUDENT_LR=0.0002"

QUEUE_LOGS=() QUEUE_PIDS=()
start () {  # $1 = GPU, then pairs: <log name> "<env and command>", run one after the other on that GPU
    local gpu=$1; shift
    local mark=logs/.${PREFIX}run16_gpu${gpu}_started
    local cmd=": > ${mark}; " names=""
    # wait for this GPU's run15 queue ("[.]" so the pattern does not match this queue's own command line)
    [ "${SMOKE:-0}" = 1 ] || cmd+="while pgrep -f '[.]run15_gpu${gpu}_' > /dev/null; do sleep 300; done; "
    while [ $# -gt 0 ]; do
        local log=logs/${PREFIX}$1.log
        if [ "${SMOKE:-0}" != 1 ] && [ "${FORCE:-0}" != 1 ] && grep -q "WorkerState.SUCCEEDED" ${log} 2>/dev/null; then
            echo "skip $1: already finished (${log}); FORCE=1 runs it again"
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

jobs () {  # $1 = GPU, then jobs, run in that order:
           #   eventkd:<dataset>@<lr>   EventKD LoRA student on one dataset, lr 2e-4 or 3e-4
           #   ours:<variant>           Ours, see the case list
           #   sft:<ee|bio|vn>          SFT LoRA student at lr 2e-4 on the merged data of Ours (no teacher)
    local gpu=$1; shift
    local args=() m ds lr p kd
    for x in "$@"; do
        m=${x%%:*} ds=${x#*:}
        case ${m} in
            eventkd)
                lr=${ds#*@} ds=${ds%@*}
                case ${ds} in
                    phee|bc5cdr|ddi)        p=bio kd="DOMAIN=specific_domain ${BAM_ALL}";;
                    bkee|vlsp2021|vlsp2020) p=vn kd="DOMAIN=vietnamese ${BAM_ALL}";;
                    *)                      p=general kd="${BAM}";;
                esac
                args+=(${p}_eventkd_${ds}_lora8_lr${lr} \
                       "${LORA} STUDENT_LR=$(python -c "print(float('${lr}'))") DATASET=${ds} ${ONE} ${SPAN} ${kd}");;
            ours)
                case ${ds} in
                    ee_rkl)        args+=(general_bam_rkl_kd0.5_ee_v2_lora8_lr2e-4 "${LORA} ${LR2} ${KD05} KD_TYPE=rkl ${EE}");;
                    ee_srkl)       args+=(general_bam_srkl_kd0.5_ee_v2_lora8_lr2e-4 "${LORA} ${LR2} ${KD05} KD_TYPE=srkl ${EE}");;
                    ee_span)       args+=(general_bam_sfkl_kd0.5_span2_ee_v2_lora8_lr2e-4 "${LORA} ${LR2} ${KD05} ${SPAN} ${EE}");;
                    ee_span_kd0.9) args+=(general_bam_sfkl_kd0.9_span2_ee_v2_lora8_lr2e-4 "${LORA} ${LR2} ${KD09} ${SPAN} ${EE}");;
                    ee_kd0.9)      args+=(general_bam_kd0.9_ee_v2_lora8_lr2e-4 "${LORA} ${LR2} ${KD09} ${EE}");;
                    ee_lr3e-4)     args+=(general_bam_kd0.5_ee_v2_lora8_lr3e-4 "${LORA} STUDENT_LR=0.0003 ${KD05} ${EE}");;
                    bio)           args+=(bio_bam_kd0.5_lora8_lr2e-4 "${LORA} ${LR2} DOMAIN=specific_domain ${KD05} ${BAM_ALL}");;
                    bio_span)      args+=(bio_bam_sfkl_kd0.5_span2_lora8_lr2e-4 "${LORA} ${LR2} DOMAIN=specific_domain ${KD05} ${SPAN} ${BAM_ALL}");;
                    vn)            args+=(vn_bam_kd0.5_lora8_lr2e-4 "${LORA} ${LR2} DOMAIN=vietnamese ${KD05} ${BAM_ALL}");;
                    vn_span)       args+=(vn_bam_sfkl_kd0.5_span2_lora8_lr2e-4 "${LORA} ${LR2} DOMAIN=vietnamese ${KD05} ${SPAN} ${BAM_ALL}");;
                    *)             echo "unknown Ours variant ${ds}"; exit 1;;
                esac;;
            sft)
                case ${ds} in
                    ee)  args+=(general_sft_ee_v2_lora8_lr2e-4 "${LORA} ${LR2} EVAL_MODE=every bash scripts/general_domain/ee/sft_student_0.6B_ee_v2.sh");;
                    bio) args+=(bio_sft_all_lora8_lr2e-4 "${LORA} ${LR2} bash scripts/domains/sft_student_0.6B.sh specific_domain");;
                    vn)  args+=(vn_sft_all_lora8_lr2e-4 "${LORA} ${LR2} bash scripts/domains/sft_student_0.6B.sh vietnamese");;
                    *)   echo "unknown SFT data ${ds}"; exit 1;;
                esac;;
            *) echo "unknown job ${x}"; exit 1;;
        esac
    done
    start ${gpu} "${args[@]}"
}

# hours per GPU (run14 LoRA times; Ours EE ~6 h, with span loss maybe ~7; SFT ~half of KD): longest jobs first.
# GPU 0 gets the lightest queue: its run15 queue (SFT OntoNotes) may still be running.
jobs 0 ours:bio ours:bio_span eventkd:ddi@2e-4 eventkd:ddi@3e-4 eventkd:vlsp2020@2e-4 eventkd:vlsp2020@3e-4 \
       sft:bio                                                                          # 2.5 + 2.8 + 1.5 + 1.2 + 1.5
jobs 1 ours:ee_span eventkd:ontonotes@2e-4                                              # 7 + 4.5
jobs 2 ours:ee_span_kd0.9 eventkd:ontonotes@3e-4                                        # 7 + 4.5
jobs 3 ours:ee_rkl eventkd:fewrel@2e-4 eventkd:vlsp2021@2e-4 eventkd:phee@2e-4          # 6 + 2.7 + 1.4 + 0.5
jobs 4 ours:ee_srkl eventkd:fewrel@3e-4 eventkd:vlsp2021@3e-4 eventkd:phee@3e-4         # 6 + 2.7 + 1.4 + 0.5
jobs 5 ours:ee_kd0.9 eventkd:conll03@2e-4 eventkd:conll03@3e-4 eventkd:rams@2e-4 eventkd:rams@3e-4 \
       eventkd:tacred@2e-4                                                              # 6 + 2.7 + 1 + 0.6
jobs 6 ours:ee_lr3e-4 eventkd:bkee@2e-4 eventkd:bkee@3e-4 eventkd:tacred@3e-4 sft:ee    # 6 + 2.6 + 0.6 + 2.8
jobs 7 ours:vn ours:vn_span eventkd:bc5cdr@2e-4 eventkd:bc5cdr@3e-4 sft:vn             # 3.5 + 3.9 + 1.6 + 2.5

if [ ${#QUEUE_PIDS[@]} = 0 ]; then
    echo "every run16 job already finished; FORCE=1 runs them again"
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
echo "run16 queues finished"
