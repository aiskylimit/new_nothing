#! /bin/bash
# 1) Reruns the RAMS jobs of run12.sh (same settings, same log names and result dirs), after the fix in
# data_utils/lm_datasets.py: rows without argument annotation (MAVEN, RAMS) had no loss on their " []" slot.
# Fine in multi-task runs, where ACE and GENEVA teach it, but a student of MAVEN or RAMS alone never learned
# that token, wrote broken JSON and scored ~0 trigger F1 in run12 (MAVEN 0.00, RAMS 0 to 13). Now the slot
# keeps its loss when no row of the data annotates arguments; mt_v2 and every other run are unchanged.
#   methods: sft, fkl, amid, eventkd (sfkl + span 1.0), sfkl, rkl, srkl, csd; 8 runs
# MAVEN is not rerun: its baselines come from the EventKD paper.
# 2) bam_kd0.5 of run5.sh (best mt_v2 student so far, old teachers) on the new teachers and the other domains:
#    multi-task student, one teacher per dataset (BAM routing), fkl, KD weight fixed at 0.5, no span loss.
#    general (mt_v2, 8 teachers, ~22 h), specific_domain and vietnamese (all, 3 teachers, ~2 h each).
# 3) Nash-MTL and FairGrad (MTO=nashmtl / fairgrad, alpha 2) on bio and vn bam_kd0.5: task weights from the
#    EE, NER, RE gradients. A pilot (4 runs) next to 2); general only if they help here (~2-4x slower).
# 4) FDD baseline (W_FDD=1.0, open-ed's sfkl and layers 9/18 <-> 11/23) per dataset, single teacher, KD 0.9
#    like the other baselines: the 11 datasets without an EventKD-paper number (RAMS, CoNLL03, OntoNotes,
#    TACRED, FewRel, PHEE, BC5CDR, DDI, BKEE, VLSP2021, VLSP2020).
# Every job scores test after every epoch (EVAL_MODE=every, the scripts' default now).
# GPUs 0-7, after train_teachers.sh (needs every teacher; same GPUs, so not at the same time). GPU 0: general
# bam_kd0.5 ~22 h; GPUs 1-7: 5 to 8 h each. +-30% (Nash-MTL / FairGrad times are guesses).
# Console output: logs/general_<method>_rams.log (the run12 logs of those jobs are replaced; they are on
# HF logs/2026-11-25/), logs/{general,bio,vn}_bam_kd0.5.log; training logs: results/qwen3/general_domain/
# {sft_0.6B_mt_v2_<ds>, bam_0.6B_4B_mt_v2_<ds>/<settings>}/log.txt and
# results/qwen3/<domain>/bam_0.6B_4B_{mt_v2,all}/fkl_constant_kd0.5_span0/log.txt; logs/{bio,vn}_bam_kd0.5_
# {nashmtl,fairgrad}.log (run dir ..._mtonashmtl, ..._mtofairgrad2.0); logs/{general,bio,vn}_fdd_<ds>.log (run
# dir bam_0.6B_4B_<data>_<ds>/sfkl_constant_kd0.9_span0_fdd1.0_L9-18to11-23)
# SMOKE=1 bash run13.sh: every job trains 2 optimizer steps on 64 rows, saves, scores 16 dev and 16 test rows,
# into results_smoke/ and logs/smoke_*.log on port +1.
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

# data (download.txt): processed_data.zip holds the general_domain folders and label maps, mt_v2.zip mt_v2,
# <domain>.zip data/<domain>/label_map.tsv and processed_data/<domain>/*/qwen. Unpacked here on a fresh server
# (as train_teachers.sh does). Python's zipfile: the image has no unzip binary.
if [ ! -f data/general_domain/ner_label_map.tsv ] || [ ! -f processed_data/general_domain/ner_v2/qwen/train_0.bin ]; then
    [ -f processed_data.zip ] || { echo "missing processed_data.zip: fetch it with download.txt first"; exit 1; }
    echo "unpacking processed_data.zip"
    python -c "import zipfile; zipfile.ZipFile('processed_data.zip').extractall('.')" || exit 1
fi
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
for f in data/general_domain/ee_label_map.tsv data/general_domain/ner_label_map.tsv \
         processed_data/{specific_domain,vietnamese}/all/qwen/train_0.bin; do
    [ -f ${f} ] || { echo "missing ${f} after unpacking"; exit 1; }
done

echo "teachers (best dev checkpoint, from train_teachers.sh / run7.sh / run9.sh):"
for t in general_domain/sft_4B_ee_v2_{ace,geneva,maven,rams} general_domain/sft_4B_ner_v2_{conll03,ontonotes}          general_domain/sft_4B_re_{tacred,fewrel} specific_domain/sft_4B_{ner_bc5cdr,re_ddi,ee_phee}          vietnamese/sft_4B_{ner_vlsp2021,re_vlsp2020,ee_bkee}; do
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

SFT="bash scripts/general_domain/mt/sft_student_0.6B_mt_v2.sh"
BAM="bash scripts/general_domain/bam_0.6B_4B.sh mt_v2"
ONE="KD_SCHEDULE=constant KD_RATIO=0.9"     # single-teacher setting of run6.sh and run10.sh
KD05="KD_SCHEDULE=constant KD_RATIO=0.5"    # bam_kd0.5 of run5.sh
BAM_ALL="bash scripts/general_domain/bam_0.6B_4B.sh all"   # with DOMAIN=specific_domain or vietnamese
FDD='KD_TYPE=sfkl W_FDD=1.0 S_LAYERS="9 18" T_LAYERS="11 23"'   # open-ed/scripts/qwen/fdd (ACE, MAVEN, RAMS)

QUEUE_LOGS=() QUEUE_PIDS=()
start () {  # $1 = GPU, then pairs: <log name> "<env and command>", run one after the other on that GPU
    local gpu=$1; shift
    local mark=logs/.${PREFIX}run13_gpu${gpu}_started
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

jobs () {  # $1 = GPU, then <method>:<dataset> ..., run in that order; bam:<general|bio|vn> = multi-task bam_kd0.5,
           # nashmtl:<bio|vn>, fairgrad:<bio|vn> = the same with that task weighting; fdd:<any dataset>
    local gpu=$1; shift
    local args=() m ds
    for x in "$@"; do
        m=${x%%:*} ds=${x#*:}
        case ${m} in
            sft)     args+=(general_sft_${ds} "DATASET=${ds} ${SFT}");;
            bam)     case ${ds} in
                         general) args+=(general_bam_kd0.5 "${KD05} ${BAM}");;
                         bio)     args+=(bio_bam_kd0.5 "DOMAIN=specific_domain ${KD05} ${BAM_ALL}");;
                         vn)      args+=(vn_bam_kd0.5 "DOMAIN=vietnamese ${KD05} ${BAM_ALL}");;
                     esac;;
            nashmtl|fairgrad)
                     case ${ds} in
                         bio)     args+=(bio_bam_kd0.5_${m} "DOMAIN=specific_domain ${KD05} MTO=${m} ${BAM_ALL}");;
                         vn)      args+=(vn_bam_kd0.5_${m} "DOMAIN=vietnamese ${KD05} MTO=${m} ${BAM_ALL}");;
                     esac;;
            fdd)     case ${ds} in
                         phee|bc5cdr|ddi)        args+=(bio_fdd_${ds} "DOMAIN=specific_domain DATASET=${ds} ${ONE} ${FDD} ${BAM_ALL}");;
                         bkee|vlsp2021|vlsp2020) args+=(vn_fdd_${ds} "DOMAIN=vietnamese DATASET=${ds} ${ONE} ${FDD} ${BAM_ALL}");;
                         *)                      args+=(general_fdd_${ds} "DATASET=${ds} ${ONE} ${FDD} ${BAM}");;
                     esac;;
            eventkd) args+=(general_eventkd_${ds} "DATASET=${ds} ${ONE} KD_TYPE=sfkl W_SPAN=1.0 ${BAM}");;
            *)       args+=(general_${m}_${ds} "DATASET=${ds} ${ONE} KD_TYPE=${m} ${BAM}");;
        esac
    done
    start ${gpu} "${args[@]}"
}

# hours in brackets (FDD: the single-teacher KD time of that dataset plus test every epoch)
jobs 0 bam:general                                                               # 22
jobs 1 bam:bio nashmtl:bio                                                       # 2 + ~5.5
jobs 2 bam:vn nashmtl:vn                                                         # 2 + ~6
jobs 3 sft:rams fkl:rams fairgrad:bio                                            # 1 + ~5.5
jobs 4 amid:rams eventkd:rams fairgrad:vn                                        # 1 + ~6
jobs 5 sfkl:rams rkl:rams fdd:ontonotes fdd:rams                                 # 1 + 4.7 + 0.5
jobs 6 srkl:rams fdd:fewrel fdd:conll03 fdd:tacred fdd:ddi                       # 0.5 + 2.5 + 1.1 + 0.4 + 0.5
jobs 7 csd:rams fdd:vlsp2021 fdd:bkee fdd:bc5cdr fdd:vlsp2020 fdd:phee           # 0.5 + 1.3 + 1.1 + 0.8 + 0.5 + 0.4

echo "follow: tail -f ${QUEUE_LOGS[*]}"
echo "results: grep -rh 'RESULT test' results/qwen3/general_domain/{sft_0.6B_mt_v2_,bam_0.6B_4B_mt_v2_}rams* --include=log.txt"
echo "         grep -rh 'RESULT test' results/qwen3/*/bam_0.6B_4B_{mt_v2,all}/fkl_constant_kd0.5_span0* --include=log.txt
         grep -rh 'RESULT test' results/qwen3/*/bam_0.6B_4B_*/*_fdd1.0_* --include=log.txt"

# the logs also go to this console until every queue ends; if the runner stops this script, only the
# console copy stops, the training goes on
tail -n +1 -F "${QUEUE_LOGS[@]}" 2>/dev/null &
TAIL=$!
alive () { for p in "${QUEUE_PIDS[@]}"; do kill -0 ${p} 2>/dev/null && return 0; done; return 1; }
while alive; do sleep 60; done
kill ${TAIL} 2>/dev/null
echo "run13 queues finished"
