#! /bin/bash
# First runs with a LoRA student, as in the EventKD paper (STUDENT_LORA=8: rank 8, alpha 16, dropout 0.1, every
# projection, lr 1e-4); every student up to run13 was fully fine-tuned. Teachers unchanged (LoRA rank 32).
# 1) RAMS alone, single teacher, KD fixed at 0.9 (the other baselines' setting): SFT, KD (fkl), RKL, SFKL, FDD,
#    DistiLLM (srkl), CSD, AMiD, EventKD (sfkl + span 2.0, the paper's lambda); 9 runs
# 2) Ours on EE: bam_kd0.5 (multi-teacher BAM, fkl, KD fixed at 0.5) on ee_v2 = ACE, GENEVA, MAVEN, RAMS together,
#    4 teachers; comparable with the EventKD paper's ACE / GENEVA / MAVEN numbers
# 3) The same Ours EE with lr 2e-4 (GPU 3, ~3.5 h) and with 10 epochs (GPU 4, ~7 h); pick by dev, not test.
# 4) Achievement-based MTL (MTO=amtl, Yun and Cho 2023) on bio and vn bam_kd0.5, next to run13's Nash-MTL and
#    FairGrad: full fine-tuning like those (no LoRA), task potentials = the teachers' dev scores; ~2 h each.
# 5) The same 9 baselines as 1), LoRA student, on every other dataset the EventKD paper has no number for:
#    CoNLL03, OntoNotes, TACRED, FewRel, PHEE, BC5CDR, DDI, BKEE, VLSP2021, VLSP2020; 90 runs, ~110 GPU-hours
#    (full fine-tuning times of run10-13; OntoNotes ~4.3 h per KD run, a third of the total).
# All 8 GPUs, spread so they end together: ~18 h (+-30%). Each GPU's queue first waits until that GPU is free
# (under 2 GB used, checked every 5 min), so run13's jobs (general bam_kd0.5 on GPU 0) can finish first; GPU 0
# got ~9 h less work for that.
# Console output: logs/{general,bio,vn}_<method>_<dataset>_lora8.log, logs/general_bam_kd0.5_ee_v2_lora8*.log,
# logs/{bio,vn}_bam_kd0.5_amtl.log; training logs: results/qwen3/general_domain/{sft_0.6B_mt_v2_<dataset>_lora8,
# bam_0.6B_4B_mt_v2_<dataset>/<settings>_lora8, bam_0.6B_4B_ee_v2/fkl_constant_kd0.5_span0_lora8*}/log.txt,
# results/qwen3/{specific_domain,vietnamese}/{sft_0.6B_all_<dataset>_lora8,bam_0.6B_4B_all_<dataset>/<settings>_lora8}
# /log.txt, results/qwen3/{specific_domain,vietnamese}/bam_0.6B_4B_all/fkl_constant_kd0.5_span0_mtoamtl/log.txt
# SMOKE=1 bash run14.sh: every job trains 2 optimizer steps on 64 rows, saves, scores 16 dev and 16 test rows,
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
# <domain>.zip: data/<domain>/label_map.tsv and processed_data/<domain>/*/qwen (amtl bio / vn, as run13.sh)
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

echo "teachers (best dev checkpoint, from train_teachers.sh):"
for t in general_domain/sft_4B_ee_v2_{ace,geneva,maven,rams} general_domain/sft_4B_{ner_v2_conll03,ner_v2_ontonotes} \
         general_domain/sft_4B_{re_tacred,re_fewrel} specific_domain/sft_4B_{ner_bc5cdr,re_ddi,ee_phee} \
         vietnamese/sft_4B_{ner_vlsp2021,re_vlsp2020,ee_bkee}; do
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
SFT_D="bash scripts/domains/sft_student_0.6B.sh"           # then the domain

QUEUE_LOGS=() QUEUE_PIDS=()
start () {  # $1 = GPU, then pairs: <log name> "<env and command>", run one after the other on that GPU
    local gpu=$1; shift
    local mark=logs/.${PREFIX}run14_gpu${gpu}_started
    local cmd=": > ${mark}; " names=""
    # wait until nothing else (run13) holds this GPU; a failing nvidia-smi ends the wait
    [ "${SMOKE:-0}" = 1 ] || cmd+="while [ \$(nvidia-smi -i ${gpu} --query-gpu=memory.used --format=csv,noheader,nounits) -gt 2000 ]; do sleep 300; done; "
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

jobs () {  # $1 = GPU, then <method>:<dataset> ... (LoRA student), run in that order; ours:ee = bam_kd0.5 on
           # ee_v2; amtl:<bio|vn> = multi-task bam_kd0.5 with MTO=amtl, full fine-tuning
    local gpu=$1; shift
    local args=() m ds p sft kd
    for x in "$@"; do
        m=${x%%:*} ds=${x#*:}
        # domain of the dataset: log prefix, SFT script, KD script (as run10.sh, run11.sh, run12.sh)
        case ${ds} in
            phee|bc5cdr|ddi)        p=bio sft="${SFT_D} specific_domain" kd="DOMAIN=specific_domain ${BAM_ALL}";;
            bkee|vlsp2021|vlsp2020) p=vn sft="${SFT_D} vietnamese" kd="DOMAIN=vietnamese ${BAM_ALL}";;
            *)                      p=general sft="${SFT}" kd="${BAM}";;
        esac
        case ${m} in
            amtl)    case ${ds} in
                         bio)     args+=(bio_bam_kd0.5_amtl "DOMAIN=specific_domain ${KD05} MTO=amtl ${BAM_ALL}");;
                         vn)      args+=(vn_bam_kd0.5_amtl "DOMAIN=vietnamese ${KD05} MTO=amtl ${BAM_ALL}");;
                     esac;;
            ours)    args+=(general_bam_kd0.5_ee_v2_lora8${ds#ee} "${LORA} KD_SCHEDULE=constant KD_RATIO=0.5 $(
                         case ${ds} in ee_lr2e-4) echo STUDENT_LR=0.0002;; ee_e10) echo EPOCHS=10;; esac
                     ) bash scripts/general_domain/bam_0.6B_4B.sh ee_v2");;
            sft)     args+=(${p}_sft_${ds}_lora8 "${LORA} DATASET=${ds} ${sft}");;
            eventkd) args+=(${p}_eventkd_${ds}_lora8 "${LORA} DATASET=${ds} ${ONE} KD_TYPE=sfkl W_SPAN=2.0 ${kd}");;
            fdd)     args+=(${p}_fdd_${ds}_lora8 "${LORA} DATASET=${ds} ${ONE} ${FDD} ${kd}");;
            *)       args+=(${p}_${m}_${ds}_lora8 "${LORA} DATASET=${ds} ${ONE} KD_TYPE=${m} ${kd}");;
        esac
    done
    start ${gpu} "${args[@]}"
}

# RE entity F1 as OpenED scores it (ed_eval.re_evaluate_by_dataset "entity"), for every finished run on this
# server from its saved answers: CPU only, a few minutes, output in logs/rescore_re.log
[ "${SMOKE:-0}" = 1 ] || { python tools/rescore_re.py --all results/qwen3 > logs/rescore_re.log 2>&1 & }
# why RE pair recall is low (missed gold pairs by kind), same runs, logs/re_errors.log
[ "${SMOKE:-0}" = 1 ] || { python tools/re_error_breakdown.py --all results/qwen3 > logs/re_errors.log 2>&1 & }

# hours per GPU (full fine-tuning times; GPU 0 also waits ~9 h for run13's general bam_kd0.5): ~18 each
jobs 0 sft:ddi sfkl:phee sfkl:vlsp2020 eventkd:vlsp2020 rkl:ddi eventkd:bc5cdr csd:bkee fdd:conll03 fdd:vlsp2021 \
       eventkd:fewrel
jobs 1 eventkd:phee fkl:vlsp2020 amid:vlsp2020 csd:ddi sft:bkee srkl:bc5cdr rkl:bkee rkl:conll03 rkl:vlsp2021 \
       fkl:fewrel srkl:ontonotes fdd:ontonotes
jobs 2 fdd:phee rkl:tacred csd:tacred eventkd:ddi sft:bc5cdr sfkl:bc5cdr fkl:bkee fkl:conll03 fkl:vlsp2021 \
       fdd:fewrel sfkl:ontonotes eventkd:ontonotes
jobs 3 srkl:phee csd:phee srkl:vlsp2020 fdd:vlsp2020 srkl:ddi fkl:bc5cdr sft:fewrel amid:conll03 srkl:vlsp2021 \
       csd:vlsp2021 sfkl:fewrel ours:ee_lr2e-4 rkl:ontonotes
jobs 4 sft:vlsp2020 amid:phee srkl:tacred fdd:tacred sfkl:ddi fdd:bc5cdr sfkl:bkee eventkd:bkee sfkl:conll03 \
       srkl:fewrel amid:fewrel ours:ee_e10
jobs 5 fkl:tacred amid:tacred amid:ddi sft:conll03 rkl:bc5cdr srkl:bkee fdd:bkee sfkl:vlsp2021 amid:vlsp2021 \
       rkl:fewrel ours:ee fkl:ontonotes
jobs 6 sft:rams sft:phee rkl:phee fkl:rams rkl:rams sfkl:rams fdd:rams sfkl:tacred eventkd:tacred fkl:ddi csd:bc5cdr \
       amid:bkee eventkd:conll03 eventkd:vlsp2021 csd:fewrel amtl:bio csd:ontonotes
jobs 7 sft:tacred fkl:phee srkl:rams csd:rams amid:rams eventkd:rams rkl:vlsp2020 csd:vlsp2020 fdd:ddi amid:bc5cdr \
       sft:vlsp2021 srkl:conll03 csd:conll03 sft:ontonotes amtl:vn amid:ontonotes

echo "follow: tail -f ${QUEUE_LOGS[*]}"
echo "results: grep -rh 'RESULT test' results/qwen3/general_domain/{sft_0.6B_mt_v2_*_lora8,bam_0.6B_4B_mt_v2_*/*_lora8,bam_0.6B_4B_ee_v2/*_lora8*} --include=log.txt"
echo "         grep -rh 'RESULT test' results/qwen3/{specific_domain,vietnamese}/{sft_0.6B_all_*_lora8,bam_0.6B_4B_all_*/*_lora8} --include=log.txt"
echo "         grep -rh 'RESULT test\|^amtl' results/qwen3/*/bam_0.6B_4B_all/*_mtoamtl --include=log.txt"

# the logs also go to this console until every queue ends; if the runner stops this script, only the
# console copy stops, the training goes on
tail -n +1 -F "${QUEUE_LOGS[@]}" 2>/dev/null &
TAIL=$!
alive () { for p in "${QUEUE_PIDS[@]}"; do kill -0 ${p} 2>/dev/null && return 0; done; return 1; }
while alive; do sleep 60; done
kill ${TAIL} 2>/dev/null
echo "run14 queues finished"
