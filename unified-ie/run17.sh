#! /bin/bash
# Ours on the whole general domain (LoRA student, as run14-16): one student learns EE, NER and RE at once on mt_v2
# (ACE, GENEVA, MAVEN, RAMS, CoNLL-2003, OntoNotes, TACRED, FewRel; 148.6k train rows), multi-teacher BAM with the
# 8 teachers, so the general table gets Ours for CoNLL03, OntoNotes, TACRED, FewRel (run14-16 ran Ours on ee_v2
# only). Same merged-data setting as Ours bio / vn in run16. Picked later by dev at the last epoch:
#    fkl, KD ratio 0.5, lr 2e-4 (Ours bio / vn of run16)
#    fkl, KD ratio 0.5, lr 3e-4 (best dev of Ours EE in run15-16)
#    rkl, KD ratio 0.5, lr 2e-4 (second dev, best test of Ours EE in run16)
#    SFT LoRA at lr 2e-4 on mt_v2 (no teacher): the SFT-all row for NER and RE
# Also more tuning of Ours bio (multi-teacher BAM on all 3 biomedical datasets; run16 had fkl KD 0.5 and sfkl +
# span loss 2.0, both at lr 2e-4, 5 epochs), run first on each GPU since they are short: lr 3e-4 (EventKD's best
# PHEE lr), 10 epochs (the DDI dev score was still rising at epoch 5), KD ratio 0.9, rkl, and the span loss with
# lr 3e-4, 10 epochs and KD ratio 0.9.
# The students use the teachers that run15 trained again after the crash. Each GPU queue first waits for the
# run16 queue of the same GPU to end (if still running). A job whose console log already holds a finished run
# (WorkerState.SUCCEEDED) is skipped; FORCE=1 runs it again.
# ~24 h per Ours mt_v2 job (Ours EE took 6 h for 1173 steps per epoch, mt_v2 has 4643), ~12 h for SFT, ~2.5 h
# per bio job at 5 epochs (span loss ~2.8 h); ~30 h per GPU.
# Console output: logs/general_bam_{kd0.5,rkl_kd0.5}_mt_v2_lora8_lr*.log, logs/general_sft_mt_v2_lora8_lr2e-4.log,
# logs/bio_bam_<variant>_lora8_lr*.log.
# SMOKE=1 bash run17.sh: every job trains 2 optimizer steps on 64 rows, saves, scores 16 dev and 16 test rows,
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

# data (download.txt): processed_data.zip holds the general_domain label maps, mt_v2.zip mt_v2.
# Python's zipfile: the image has no unzip binary.
if [ ! -f data/general_domain/ner_label_map.tsv ] || [ ! -f data/general_domain/ee_label_map.tsv ]; then
    [ -f processed_data.zip ] || { echo "missing processed_data.zip: fetch it with download.txt first"; exit 1; }
    echo "unpacking processed_data.zip"
    python -c "import zipfile; zipfile.ZipFile('processed_data.zip').extractall('.')" || exit 1
fi
if [ ! -f processed_data/general_domain/mt_v2/qwen/train_0.bin ]; then
    python tools/unpack_data.py mt_v2 || exit 1
fi
# specific_domain.zip: data/specific_domain/label_map.tsv and processed_data/specific_domain/*/qwen
if [ ! -f data/specific_domain/label_map.tsv ] || [ ! -f processed_data/specific_domain/all/qwen/train_0.bin ]; then
    [ -f specific_domain.zip ] || { echo "missing specific_domain.zip: fetch it with download.txt first"; exit 1; }
    echo "unpacking specific_domain.zip"
    python -c "import zipfile; zipfile.ZipFile('specific_domain.zip').extractall('.')" || exit 1
fi
for f in data/general_domain/{ee,ner}_label_map.tsv processed_data/general_domain/mt_v2/qwen/train_0.bin          data/specific_domain/label_map.tsv processed_data/specific_domain/all/qwen/train_0.bin; do
    [ -f ${f} ] || { echo "missing ${f} after unpacking"; exit 1; }
done

TEACHERS="general_domain/sft_4B_ee_v2_ace general_domain/sft_4B_ee_v2_geneva general_domain/sft_4B_ee_v2_maven
          general_domain/sft_4B_ee_v2_rams general_domain/sft_4B_ner_v2_conll03 general_domain/sft_4B_ner_v2_ontonotes
          general_domain/sft_4B_re_tacred general_domain/sft_4B_re_fewrel specific_domain/sft_4B_ner_bc5cdr
          specific_domain/sft_4B_re_ddi specific_domain/sft_4B_ee_phee"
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
BIO="DOMAIN=specific_domain bash scripts/general_domain/bam_0.6B_4B.sh all"
KD05="KD_SCHEDULE=constant KD_RATIO=0.5"
KD09="KD_SCHEDULE=constant KD_RATIO=0.9"
SPAN="KD_TYPE=sfkl W_SPAN=2.0"              # the EventKD loss
LR2="STUDENT_LR=0.0002"
LR3="STUDENT_LR=0.0003"

QUEUE_LOGS=() QUEUE_PIDS=()
start () {  # $1 = GPU, then pairs: <log name> "<env and command>", run one after the other on that GPU
    local gpu=$1; shift
    local mark=logs/.${PREFIX}run17_gpu${gpu}_started
    local cmd=": > ${mark}; " names=""
    # wait for this GPU's run16 queue ("[.]" so the pattern does not match this queue's own command line)
    [ "${SMOKE:-0}" = 1 ] || cmd+="while pgrep -f '[.]run16_gpu${gpu}_' > /dev/null; do sleep 300; done; "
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

# hours per GPU: bio jobs first (short), then the mt_v2 job
start 0 bio_bam_kd0.5_lora8_lr3e-4                "${LORA} ${LR3} ${KD05} ${BIO}"         bio_bam_sfkl_kd0.5_span2_lora8_lr3e-4     "${LORA} ${LR3} ${KD05} ${SPAN} ${BIO}"         general_bam_kd0.5_mt_v2_lora8_lr2e-4      "${LORA} ${LR2} ${KD05} ${BAM}"               # 2.5 + 2.8 + 24
start 1 bio_bam_kd0.9_lora8_lr2e-4                "${LORA} ${LR2} ${KD09} ${BIO}"         bio_bam_sfkl_kd0.9_span2_lora8_lr2e-4     "${LORA} ${LR2} ${KD09} ${SPAN} ${BIO}"         general_bam_kd0.5_mt_v2_lora8_lr3e-4      "${LORA} ${LR3} ${KD05} ${BAM}"               # 2.5 + 2.8 + 24
start 2 bio_bam_rkl_kd0.5_lora8_lr2e-4            "${LORA} ${LR2} ${KD05} KD_TYPE=rkl ${BIO}"         general_bam_rkl_kd0.5_mt_v2_lora8_lr2e-4  "${LORA} ${LR2} ${KD05} KD_TYPE=rkl ${BAM}"   # 2.5 + 24
start 3 bio_bam_kd0.5_lora8_lr2e-4_e10            "${LORA} ${LR2} ${KD05} EPOCHS=10 ${BIO}"         bio_bam_kd0.5_lora8_lr3e-4_e10            "${LORA} ${LR3} ${KD05} EPOCHS=10 ${BIO}"         bio_bam_sfkl_kd0.5_span2_lora8_lr2e-4_e10 "${LORA} ${LR2} ${KD05} ${SPAN} EPOCHS=10 ${BIO}"         general_sft_mt_v2_lora8_lr2e-4            "${LORA} ${LR2} bash scripts/general_domain/mt/sft_student_0.6B_mt_v2.sh"  # 5 + 5 + 5.6 + 12

if [ ${#QUEUE_PIDS[@]} = 0 ]; then
    echo "every run17 job already finished; FORCE=1 runs them again"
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
echo "run17 queues finished"
