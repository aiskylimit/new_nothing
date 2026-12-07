#! /bin/bash
# Dumps what each teacher of a domain does on the train rows of its own dataset (tools/dump_teacher.py): its own
# greedy answer (scored row by row against gold) and, teacher-forced on the gold answer and on its own answer, per
# answer token the entropy, the log-probability of the token and the top-k tokens. For data selection (random,
# teacher-correct rows, easy-to-hard by teacher entropy).
#   bash dump_teachers.sh                         # biomedical: PHEE, BC5CDR, DDI
#   DOMAIN=vietnamese bash dump_teachers.sh       # BKEE, VLSP2021, VLSP2020
#   DOMAIN=general_domain bash dump_teachers.sh   # the 8 general teachers
#   SMOKE=1 bash dump_teachers.sh                 # 32 rows per teacher into teacher_train_outputs_smoke/
# Teachers: the H200 teachers of download.txt, <domain>/teachers/h200_qwen3-4b/sft_4B_<folder>_<dataset>, each on
# the train rows of its own dataset in processed_data/<domain>/<folder>/qwen (the rows it was trained on).
# CKPTS="best epoch0": best = best dev epoch (tools/best_lora.py, the KD teacher); epoch0 = after its first epoch
# (less fitted to the train rows: the best teachers have train loss 0.001-0.14 per token).
# Output: teacher_train_outputs/<domain>/<dataset>/<checkpoint>/part_XXX/{rows.jsonl,gold.npz,gen.npz} (each part
# under PART_MB MB), e.g. teacher_train_outputs/specific_domain/phee/best_epoch2/: <dataset> = the teacher's dataset
# (= the train rows it ran on), <checkpoint> = best_epoch<e> (best dev epoch e, 0-based as in log.txt) or epoch0
# and meta.json (written last: a ckpt dir with meta.json is done and is skipped; FORCE=1 redoes it).
# Decoding in vLLM when the venv finds one (gen_backend.find_vllm_python, VLLM_GPU_GB of the card), else HF generate.
# Runs on GPU (default 3) next to the run18 queue there: one 4B teacher, about 10-40 GB.
# Console: logs/dump_teachers_<domain>.log (grep DONE: one json line per teacher and checkpoint).
cd "$(dirname "$0")"
mkdir -p logs

DOMAIN=${DOMAIN:-specific_domain}
GPU=${GPU:-3}
CKPTS=${CKPTS:-best epoch0}
TOPK=${TOPK:-5}
PART_MB=${PART_MB:-20}
export VLLM_GPU_GB=${VLLM_GPU_GB:-30}
case ${DOMAIN} in
    specific_domain)
        RUNS="sft_4B_ee_phee sft_4B_ner_bc5cdr sft_4B_re_ddi"
        LABEL_MAP=data/specific_domain/label_map.tsv;;
    vietnamese)
        RUNS="sft_4B_ee_bkee sft_4B_ner_vlsp2021 sft_4B_re_vlsp2020"
        LABEL_MAP=data/vietnamese/label_map.tsv;;
    general_domain)
        RUNS="sft_4B_ee_v2_ace sft_4B_ee_v2_geneva sft_4B_ee_v2_maven sft_4B_ee_v2_rams sft_4B_ner_v2_conll03
              sft_4B_ner_v2_ontonotes sft_4B_re_tacred sft_4B_re_fewrel"
        LABEL_MAP=data/general_domain/ee_label_map.tsv,data/general_domain/ner_label_map.tsv;;
    *)
        echo "unknown DOMAIN ${DOMAIN} (specific_domain, vietnamese, general_domain)"; exit 1;;
esac
OUT=teacher_train_outputs EXTRA="" LOG=logs/dump_teachers_${DOMAIN}.log
if [ "${SMOKE:-0}" = 1 ]; then
    OUT=teacher_train_outputs_smoke EXTRA="--limit 32" LOG=logs/smoke_dump_teachers_${DOMAIN}.log
fi

if [ "${INNER:-0}" != 1 ]; then
    # the runner hangs up the session when this script exits (see run.sh): run the loop under nohup, wait until
    # it has started, then copy its log to this console until it ends
    VENV=/mnt/local/uvenvs/unified-ie
    [ -f "${VENV}/bin/activate" ] || { echo "ERROR: ${VENV} does not exist: run install.sh" >&2; exit 1; }
    mark=logs/.dump_teachers_${DOMAIN}_started
    rm -f ${mark} ${LOG}
    INNER=1 MARK=${mark} nohup bash "$0" > ${LOG} 2>&1 &
    pid=$!
    for i in $(seq 50); do [ -f ${mark} ] && break; sleep 0.2; done
    [ -f ${mark} ] || { echo "dump queue did not start within 10 s"; exit 1; }
    echo "started (pid ${pid}) on GPU ${GPU}: ${LOG}"
    tail -n +1 -F ${LOG} 2>/dev/null &
    TAIL=$!
    while kill -0 ${pid} 2>/dev/null; do sleep 30; done
    kill ${TAIL} 2>/dev/null
    echo "dump_teachers ${DOMAIN} finished"
    exit 0
fi

: > ${MARK}
source /mnt/local/uvenvs/unified-ie/bin/activate
for v in $(compgen -e | grep '^PET_' || true); do unset "${v}"; done
export CUDA_VISIBLE_DEVICES=${GPU}
BASE=Qwen/Qwen3-4B-Instruct-2507
[ -d models/Qwen3-4B-Instruct-2507 ] && BASE=models/Qwen3-4B-Instruct-2507

for run in ${RUNS}; do
    dataset=${run##*_}                       # sft_4B_<folder>_<dataset>
    folder=${run#sft_4B_}; folder=${folder%_${dataset}}
    [ -d processed_data/${DOMAIN}/${folder}/qwen ] || folder=${folder}_${dataset}   # general RE: re_tacred, re_fewrel
    home=${DOMAIN}/teachers/h200_qwen3-4b/${run}
    best=$(python tools/best_lora.py ${home}) || { echo "missing teacher ${home}: fetch download.txt"; exit 1; }
    steps=($(ls $(dirname ${best}) | grep -E '^[0-9]+$' | sort -n))   # one step dir per epoch, epoch e = steps[e]
    for ckpt in ${CKPTS}; do
        case ${ckpt} in
            best)
                lora=${best}
                for e in "${!steps[@]}"; do [ "${steps[$e]}" = "$(basename ${best})" ] && name=best_epoch${e}; done;;
            epoch0) lora=$(dirname ${best})/${steps[0]} name=epoch0;;
            *) echo "unknown checkpoint ${ckpt} (best, epoch0)"; exit 1;;
        esac
        out=${OUT}/${DOMAIN}/${dataset}/${name}
        if [ "${name}" = best_epoch0 ] && [ "${ckpt}" = epoch0 ]; then
            echo "skip epoch0 of ${dataset}: its best dev epoch is epoch 0 (best_epoch0)"
            continue
        fi
        if [ -f ${out}/meta.json ] && [ "${FORCE:-0}" != 1 ] && [ "${SMOKE:-0}" != 1 ]; then
            echo "skip ${out}: done (FORCE=1 redoes it)"
            continue
        fi
        echo "=== ${run} ${ckpt}: ${lora} -> ${out} ($(date))"
        python tools/dump_teacher.py --base ${BASE} --lora ${lora} --data-dir processed_data/${DOMAIN}/${folder}/qwen \
            --dataset ${dataset} --label-map ${LABEL_MAP} --out ${out} --topk ${TOPK} --part-mb ${PART_MB} ${EXTRA} \
            || echo "FAILED ${run} ${ckpt}"
    done
done
du -sh ${OUT}/${DOMAIN}/*/* 2>/dev/null
echo "all done"
