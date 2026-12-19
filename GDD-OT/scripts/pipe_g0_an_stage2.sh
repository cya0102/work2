#!/usr/bin/env bash
set -euo pipefail
cd /data/chenyuan/videogrounding/work2/GDD-OT

echo "[$(date '+%F %T')] [PIPE g0_an_stage2] Waiting for all 5 ch_abl_a ALL DONE..."
for tag in ch_O2_ref_bs64 ch_O2_noSemCov ch_O2_noTmpCov ch_O2_noLocRes ch_O2_noRank; do
  while ! grep -q "ALL DONE" "logs_v2/${tag}.log" 2>/dev/null; do sleep 30; done
done

PY="/home/chenyuan/miniconda3/envs/ratsg/bin/python"
run_an_step() {
  bash scripts/v2_wait_slot.sh 18000 0 11000 30
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONUNBUFFERED=1 \
  "$PY" scripts/v2_multi_train.py \
    --task activitynet_RF --gpu 0 --batch_size_override 64 --eval_batch_size 64 \
    --epochs_override 30 --early_stop_min_ep 20 --early_stop_patience 6 --skip_done \
    --specs "$@"
}

echo "[$(date '+%F %T')] [PIPE g0_an_stage2] Step 1/8: an_abl_1 (3 models)"
run_an_step \
  "an_O2_ref_bs64:O2:12345:GDDv2_O2_ref_bs64_s12345" \
  "an_O2_noSemCov:O2:12345:GDDv2_O2_noSemCov_s12345:--ablate_semantic_cov true" \
  "an_O2_noTmpCov:O2:12345:GDDv2_O2_noTmpCov_s12345:--ablate_temporal_cov true"

echo "[$(date '+%F %T')] [PIPE g0_an_stage2] Step 2/8: an_abl_2 (3 models)"
run_an_step \
  "an_O2_noLocRes:O2:12345:GDDv2_O2_noLocRes_s12345:--ablate_loc_residual true" \
  "an_O2_noRank:O2:12345:GDDv2_O2_noRank_s12345:--ablate_rank_loss true" \
  "an_O2_noPair:O2:12345:GDDv2_O2_noPair_s12345:--ablate_pair_loss true"

echo "[$(date '+%F %T')] [PIPE g0_an_stage2] Step 3/8: an_abl_3 (2 models)"
run_an_step \
  "an_O2_noSmooth:O2:12345:GDDv2_O2_noSmooth_s12345:--aca_sigmas none" \
  "an_O2_unifQ:O2:12345:GDDv2_O2_unifQ_s12345:--query_weight_mode uniform"

echo "[$(date '+%F %T')] [PIPE g0_an_stage2] Step 4/8: an_abl_4 (2 models)"
run_an_step \
  "an_O2_mixedGrad:O2:12345:GDDv2_O2_mixedGrad_s12345:--query_weight_mode mixed_grad" \
  "an_O2_noSqrt:O2:12345:GDDv2_O2_noSqrt_s12345:--ablate_smooth_sqrt true"

echo "[$(date '+%F %T')] [PIPE g0_an_stage2] Step 5/8: an_sweep_1 (3 models)"
run_an_step \
  "an_A1_ref_bs64:A1:12345:GDDv2_A1_ref_bs64_s12345" \
  "an_A1_eps005:A1:12345:GDDv2_A1_eps005_s12345:--ot_eps 0.05" \
  "an_A1_eps020:A1:12345:GDDv2_A1_eps020_s12345:--ot_eps 0.20"

echo "[$(date '+%F %T')] [PIPE g0_an_stage2] Step 6/8: an_sweep_2 (3 models)"
run_an_step \
  "an_O2_eps005:O2:12345:GDDv2_O2_eps005_s12345:--ot_eps 0.05" \
  "an_O2_eps020:O2:12345:GDDv2_O2_eps020_s12345:--ot_eps 0.20" \
  "an_O2_rho06_gc12:O2:12345:GDDv2_O2_rho06_gc12_s12345:--uot_lambda 0.6 --capacity_scale 1.2"

echo "[$(date '+%F %T')] [PIPE g0_an_stage2] Step 7/8: an_sweep_3 (2 models)"
run_an_step \
  "an_O2_rho02_gc18:O2:12345:GDDv2_O2_rho02_gc18_s12345:--uot_lambda 0.2 --capacity_scale 1.8" \
  "an_A2_eta05:A2:12345:GDDv2_A2_eta05_s12345:--static_bias_eta 0.5"

echo "[$(date '+%F %T')] [PIPE g0_an_stage2] Step 8/8: an_sweep_4 (2 models)"
run_an_step \
  "an_A3_eta05:A3:12345:GDDv2_A3_eta05_s12345:--posthoc_penalty_eta 0.5" \
  "an_O2_beta12:O2:12345:GDDv2_O2_beta12_s12345:--ot_loc_beta_max 12.0"

echo "[$(date '+%F %T')] [PIPE g0_an_stage2] ALL 8 STEPS COMPLETE!"
