#! /bin/bash
# The KD baselines on merged data ("<method>-all" rows): the SFT-all student of run16-17 (one LoRA student learns
# every dataset of a domain at once, lr 2e-4) plus the KD loss of one baseline. Each train row is distilled from
# the teacher of its own dataset; constant KD ratio 0.9 as in the single-dataset baselines of run14 (no teacher
# annealing). Loss per baseline, as in run14:
#    fkl      KD (forward KL)            rkl   RKL            sfkl  SFKL (skewed forward KL)
#    srkl     DistiLLM (skewed reverse KL, skew 0.1)          csd   CSD            amid  AMiD
#    fdd      FDD (sfkl + FDD loss on student layers 9/18 <-> teacher 11/23)
#    eventkd  EventKD (sfkl + span loss 1.0)
# Data per domain, the same as SFT-all and Ours:
#    bio: PHEE + BC5CDR + DDI          vn: BKEE + VLSP2021 + VLSP2020
#    general: ee_v2 (ACE, GENEVA, MAVEN, RAMS) for the EE columns, mt_v2 (the 8 datasets) for NER and RE
# The server was reset on 2026-12-05 (every checkpoint lost), so the teachers are the 14 H200 teachers (same script and
# seed, 2026-12-03), fetched by download.txt (--hf-dataset datht/unified-ie) into hf_data/<domain>/teachers/h200_qwen3-4b/
# sft_4B_* and passed to the scripts with TEACHER_HOME (best dev epoch, tools/best_lora.py); their test F1 is
# within ~1 point of the run15 teachers that the run15-17 students used. Each GPU queue first waits for the run17
# queue of the same GPU to end (if still running). A job whose console log already holds a finished run
# (WorkerState.SUCCEEDED) is skipped; FORCE=1 runs it again.
# Also, first in the queues of GPUs 0-2: an oracle check of a per-teacher KD ratio on Ours (--kd-gap test,
# mto.GapKD). Ours = LoRA r8, fkl, constant KD 0.5, no span loss (bio / vn at lr 2e-4, general EE on ee_v2 at
# lr 3e-4, the table rows). With --kd-gap each teacher gets its own KD ratio: 0.5 until the first evaluation, then
# after every epoch gap_k = max(0, (teacher test F1 - student test F1) / teacher test F1) and
# kd_k = 0.5 + 0.4 * min(1, gap_k / 0.1), so a dataset the student is still far from learns more from its teacher.
# The gap is read on TEST: a go / no-go check of the idea, never a number for the paper (the method would use dev).
# Compared with the old Ours numbers (run15 teachers, test F1 within ~1 point of the H200 ones, MAVEN -1.2); epoch 0
# of an oracle run is Ours with the H200 teachers (KD 0.5 everywhere until the first evaluation).
# Times from run16-17 (Ours LoRA): bio ~2.5 h, vn ~3 h, ee_v2 ~6 h, mt_v2 ~24 h per job; 2 baselines per GPU,
# the mt_v2 jobs last: ~23 h (+2.5 / 3 / 6 h of oracle on GPUs 0 / 1 / 2), then ~48 h of mt_v2 per GPU (32 + 3
# jobs, ~3 days).
# Console output: logs/{bio,vn}_<method>_all_lora8_lr2e-4.log, logs/general_<method>_{ee_v2,mt_v2}_lora8_lr2e-4.log,
# oracle: logs/{bio,vn}_bam_kd0.5_kdgaptest_lora8_lr2e-4.log, logs/general_bam_kd0.5_kdgaptest_ee_v2_lora8_lr3e-4.log
# (the KD ratios: grep "kd gap" <log>)
# SMOKE=1 bash run18.sh: every job trains 2 optimizer steps on 64 rows, saves, scores 16 dev and 16 test rows,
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

# the HF repo snapshot of download.txt: the zips below and the teachers
HF_DATA=hf_data
for z in processed_data mt_v2 specific_domain vietnamese; do
    [ -f ${z}.zip ] || [ ! -f ${HF_DATA}/${z}.zip ] || ln -s ${HF_DATA}/${z}.zip ${z}.zip
done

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
teacher_home () { echo ${HF_DATA}/$1/teachers/h200_qwen3-4b; }   # $1 = domain
check_teachers () {
    for t in ${TEACHERS}; do
        python tools/best_lora.py $(teacher_home ${t%%/*})/${t#*/} > /dev/null 2>&1 || return 1
    done
}
if [ "${SMOKE:-0}" != 1 ] && ! check_teachers; then
    echo "a teacher is missing: fetch the H200 teachers with download.txt first"
    exit 1
fi
echo "teachers (best dev checkpoint, from download.txt):"
for t in ${TEACHERS}; do
    lora=$(python tools/best_lora.py $(teacher_home ${t%%/*})/${t#*/}) || { echo "missing teacher ${t}: fetch download.txt"; exit 1; }
    echo "  ${t}: ${lora}"
done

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

# the SFT-all setting (LoRA r8, lr 2e-4) + constant KD 0.9 of the single-dataset baselines
BASE="STUDENT_LORA=8 STUDENT_LR=0.0002 KD_SCHEDULE=constant KD_RATIO=0.9"
BAM="bash scripts/general_domain/bam_0.6B_4B.sh"
BIO="DOMAIN=specific_domain TEACHER_HOME=$(teacher_home specific_domain)"
VN="DOMAIN=vietnamese TEACHER_HOME=$(teacher_home vietnamese)"
GEN="TEACHER_HOME=$(teacher_home general_domain)"
declare -A LOSS=(
    [fkl]="KD_TYPE=fkl" [rkl]="KD_TYPE=rkl" [sfkl]="KD_TYPE=sfkl" [srkl]="KD_TYPE=srkl"
    [csd]="KD_TYPE=csd" [amid]="KD_TYPE=amid"
    [fdd]='KD_TYPE=sfkl W_FDD=1.0 S_LAYERS="9 18" T_LAYERS="11 23"'
    [eventkd]="KD_TYPE=sfkl W_SPAN=1.0"
)

# the oracle job of a GPU (log name, then env and command), run before its baselines
ORACLE="STUDENT_LORA=8 KD_SCHEDULE=constant KD_RATIO=0.5 KD_TYPE=fkl W_SPAN=0 KD_GAP=test"
declare -A ORACLE_LOG=(
    [0]=bio_bam_kd0.5_kdgaptest_lora8_lr2e-4
    [1]=vn_bam_kd0.5_kdgaptest_lora8_lr2e-4
    [2]=general_bam_kd0.5_kdgaptest_ee_v2_lora8_lr3e-4
)
declare -A ORACLE_CMD=(
    [0]="${ORACLE} STUDENT_LR=0.0002 ${BIO} ${BAM} all"
    [1]="${ORACLE} STUDENT_LR=0.0002 ${VN} ${BAM} all"
    [2]="${ORACLE} STUDENT_LR=0.0003 ${GEN} ${BAM} ee_v2"
)

QUEUE_LOGS=() QUEUE_PIDS=()
start () {  # $1 = GPU, then pairs: <log name> "<env and command>", run one after the other on that GPU
    local gpu=$1; shift
    local mark=logs/.${PREFIX}run18_gpu${gpu}_started
    local cmd=": > ${mark}; " names=""
    # wait for this GPU's run17 queue ("[.]" so the pattern does not match this queue's own command line)
    [ "${SMOKE:-0}" = 1 ] || cmd+="while pgrep -f '[.]run17_gpu${gpu}_' > /dev/null; do sleep 300; done; "
    while [ $# -gt 0 ]; do
        local log=logs/${PREFIX}$1.log
        if [ "${SMOKE:-0}" != 1 ] && [ "${FORCE:-0}" != 1 ] && grep -q "WorkerState.SUCCEEDED" ${log} 2>/dev/null; then
            echo "skip $1: already finished (${log}); FORCE=1 runs it again"
            shift 2
            continue
        fi
        cmd+="GPU=${gpu} PORT=$((29700 + 10 * gpu + PORT_OFFSET)) $2 > ${log} 2>&1; "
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

queue () {  # $1 = GPU, then the baselines it runs: the GPU's oracle job, bio, vn, ee_v2 of each (short), then
            # mt_v2 of each
    local gpu=$1; shift
    local args=() m
    [ -n "${ORACLE_LOG[$gpu]:-}" ] && args+=("${ORACLE_LOG[$gpu]}" "${ORACLE_CMD[$gpu]}")
    for m in "$@"; do
        args+=(bio_${m}_all_lora8_lr2e-4 "${BASE} ${LOSS[$m]} ${BIO} ${BAM} all"
               vn_${m}_all_lora8_lr2e-4 "${BASE} ${LOSS[$m]} ${VN} ${BAM} all"
               general_${m}_ee_v2_lora8_lr2e-4 "${BASE} ${LOSS[$m]} ${GEN} ${BAM} ee_v2")
    done
    for m in "$@"; do
        args+=(general_${m}_mt_v2_lora8_lr2e-4 "${BASE} ${LOSS[$m]} ${GEN} ${BAM} mt_v2")
    done
    start ${gpu} "${args[@]}"
}

queue 0 fkl rkl
queue 1 sfkl fdd
queue 2 srkl csd
queue 3 amid eventkd

if [ ${#QUEUE_PIDS[@]} = 0 ]; then
    echo "every run18 job already finished; FORCE=1 runs them again"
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
echo "run18 queues finished"
