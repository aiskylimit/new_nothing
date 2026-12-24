#! /bin/bash
# Removes the finished logs of run29-35 from log2/, file by file. The runner skips uploading a log folder above
# 25 MB and log2/ is at that size. Only the files named below go; anything else in log2/ (run36, run37, later
# runs) stays. Training logs under results/ stay too.
# A rerun of run29-35 no longer sees these jobs as finished and trains them again.
cd "$(dirname "$0")"
[ -d log2 ] || { echo "no log2/ folder"; exit 0; }
echo "log2/ before: $(du -sh log2 | cut -f1)"
n=0
while read -r f; do
    [ -f "log2/${f}" ] || continue
    rm -f "log2/${f}" && n=$((n + 1))
done <<'EOF'
.run29_gpu0_started
.run29_gpu1_started
.run29_gpu2_started
.run29_gpu3_started
.run31_gpu0_started
.run31_gpu1_started
.run31_gpu2_started
.run31_gpu3_started
.run32_gpu0_started
.run32_gpu1_started
.run32_gpu2_started
.run32_gpu3_started
.run33_gpu0_started
.run33_gpu1_started
.run33_gpu2_started
.run33_gpu3_started
.run34_gpu0_started
.run34_gpu1_started
.run34_gpu2_started
.run34_gpu3_started
.run35_gpu1_started
.run35_gpu2_started
.run35_gpu3_started
bio_full_ours_trust.log
bio_full_ours_trust_tpow0.5.log
bio_full_ours_trustb_tpow0.5.log
bio_ours_final_all.log
bio_sel_random_shuf_e10_amid.log
bio_sel_random_shuf_e10_eventkd_csd_trustb_kd0.8.log
bio_sel_random_shuf_e10_eventkd_csd_trustb_kd0.95.log
bio_sel_random_shuf_e10_eventkd_csd_trustb_l1.log
bio_sel_random_shuf_e10_eventkd_csd_trustb_lr1.5e-4.log
bio_sel_random_shuf_e10_eventkd_csd_trustb_lr2.5e-4.log
bio_sel_random_shuf_e10_eventkd_csd_trustb_lr3e-4.log
bio_sel_random_shuf_e10_eventkd_csd_trustb_span0.5.log
bio_sel_random_shuf_e10_eventkd_csd_trustb_tpow0.5.log
bio_sel_random_shuf_e10_fdd.log
bio_sel_random_shuf_e10_fkl.log
bio_sel_random_shuf_e10_sfkl.log
general_ours_final_ee_v2.log
general_ours_final_mt_v2.log
general_sel_random_shuf_e10_amid.log
general_sel_random_shuf_e10_csd.log
general_sel_random_shuf_e10_eventkd_csd.log
general_sel_random_shuf_e10_eventkd_csd_trust_kd0.7.log
general_sel_random_shuf_e10_eventkd_csd_trust_lr3e-4.log
general_sel_random_shuf_e10_eventkd_csd_trust_span0.5.log
general_sel_random_shuf_e10_eventkd_csd_trusth.log
general_sel_random_shuf_e10_eventkd_srkl_trust.log
general_sel_random_shuf_e10_fdd.log
general_sel_random_shuf_e10_fkl.log
general_sel_random_shuf_e10_rkl.log
general_sel_random_shuf_e10_sfkl.log
general_sel_random_shuf_e10_srkl.log
vn_full_ours_trust_lr3e-4.log
vn_full_ours_trust_lr5e-4.log
vn_full_ours_trust_tpow0.5_lr5e-4.log
vn_full_ours_trustb_lr5e-4.log
vn_ours_final_all.log
vn_sel_random_shuf_e10_amid.log
vn_sel_random_shuf_e10_eventkd_csd_span0.5.log
vn_sel_random_shuf_e10_eventkd_csd_trust_lr3e-4.log
vn_sel_random_shuf_e10_eventkd_csd_trusth_kd0.7.log
vn_sel_random_shuf_e10_eventkd_csd_trusth_lr3e-4.log
vn_sel_random_shuf_e10_eventkd_csd_trusth_lr3e-4_Lmid.log
vn_sel_random_shuf_e10_eventkd_csd_trusth_lr3e-4_kd0.7.log
vn_sel_random_shuf_e10_eventkd_csd_trusth_lr3e-4_kd0.8.log
vn_sel_random_shuf_e10_eventkd_csd_trusth_lr3e-4_l1.log
vn_sel_random_shuf_e10_eventkd_csd_trusth_lr3e-4_span2.log
vn_sel_random_shuf_e10_eventkd_csd_trusth_lr3e-4_span2_kd0.8.log
vn_sel_random_shuf_e10_eventkd_csd_trusth_lr3e-4_span2_l1.log
vn_sel_random_shuf_e10_eventkd_csd_trusth_lr3e-4_span3.log
vn_sel_random_shuf_e10_eventkd_csd_trusth_lr3e-4_span4.log
vn_sel_random_shuf_e10_eventkd_csd_trusth_lr4e-4.log
vn_sel_random_shuf_e10_eventkd_csd_trusth_lr5e-4.log
vn_sel_random_shuf_e10_eventkd_csd_trusth_lr5e-4_span2.log
vn_sel_random_shuf_e10_eventkd_csd_trusth_span0.1.log
vn_sel_random_shuf_e10_eventkd_csd_trusth_span0.5.log
vn_sel_random_shuf_e10_eventkd_srkl_trusth_lr3e-4.log
vn_sel_random_shuf_e10_fdd.log
vn_sel_random_shuf_e10_fkl.log
vn_sel_random_shuf_e10_sfkl.log
EOF
echo "removed ${n} files"
echo "log2/ after: $(du -sh log2 | cut -f1), left:"
ls -A log2
