#!/usr/bin/env bash
set -euo pipefail
cd /data/chenyuan/videogrounding/work2/GDD-OT

PY="/home/chenyuan/miniconda3/envs/ratsg/bin/python"
run_ch_step() {
  local epochs="$1" min_ep="$2" pat="$3"; shift 3
  bash scripts/v2_wait_slot.sh 18000 1 14000 30
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONUNBUFFERED=1 \
  "$PY" scripts/v2_multi_train.py \
    --task charades_RF --gpu 1 --batch_size_override 64 --eval_batch_size 64 \
    --epochs_override "$epochs" --early_stop_min_ep "$min_ep" --early_stop_patience "$pat" --skip_done \
    --specs "$@"
}

echo "[$(date '+%F %T')] [PIPE g1_ch_stage2] Step 1/10: ch_abl_b1 (2 models, 55 ep)"
run_ch_step 55 35 10 \
  "ch_O2_noPair:O2:12345:GDDv2_O2_noPair_s12345:--ablate_pair_loss true" \
  "ch_O2_noSmooth:O2:12345:GDDv2_O2_noSmooth_s12345:--aca_sigmas none"

echo "[$(date '+%F %T')] [PIPE g1_ch_stage2] Step 2/10: ch_abl_b2 (2 models, 55 ep)"
run_ch_step 55 35 10 \
  "ch_O2_unifQ:O2:12345:GDDv2_O2_unifQ_s12345:--query_weight_mode uniform" \
  "ch_O2_mixedGrad:O2:12345:GDDv2_O2_mixedGrad_s12345:--query_weight_mode mixed_grad"

echo "[$(date '+%F %T')] [PIPE g1_ch_stage2] Step 3/10: ch_abl_b3 (1 model, 55 ep)"
run_ch_step 55 35 10 \
  "ch_O2_noSqrt:O2:12345:GDDv2_O2_noSqrt_s12345:--ablate_smooth_sqrt true"

echo "[$(date '+%F %T')] [PIPE g1_ch_stage2] Step 4/10: ch_sweep_1 (2 models, 42 ep)"
run_ch_step 42 28 8 \
  "ch_A1_ref_bs64:A1:12345:GDDv2_A1_ref_bs64_s12345" \
  "ch_A1_eps005:A1:12345:GDDv2_A1_eps005_s12345:--ot_eps 0.05"

echo "[$(date '+%F %T')] [PIPE g1_ch_stage2] Step 5/10: ch_sweep_2 (2 models, 42 ep)"
run_ch_step 42 28 8 \
  "ch_A1_eps020:A1:12345:GDDv2_A1_eps020_s12345:--ot_eps 0.20" \
  "ch_O2_eps005:O2:12345:GDDv2_O2_eps005_s12345:--ot_eps 0.05"

echo "[$(date '+%F %T')] [PIPE g1_ch_stage2] Step 6/10: ch_sweep_3 (2 models, 42 ep)"
run_ch_step 42 28 8 \
  "ch_O2_eps020:O2:12345:GDDv2_O2_eps020_s12345:--ot_eps 0.20" \
  "ch_O2_rho06_gc12:O2:12345:GDDv2_O2_rho06_gc12_s12345:--uot_lambda 0.6 --capacity_scale 1.2"

echo "[$(date '+%F %T')] [PIPE g1_ch_stage2] Step 7/10: ch_sweep_4 (2 models, 42 ep)"
run_ch_step 42 28 8 \
  "ch_O2_rho02_gc18:O2:12345:GDDv2_O2_rho02_gc18_s12345:--uot_lambda 0.2 --capacity_scale 1.8" \
  "ch_A2_eta05:A2:12345:GDDv2_A2_eta05_s12345:--static_bias_eta 0.5"

echo "[$(date '+%F %T')] [PIPE g1_ch_stage2] Step 8/10: ch_sweep_5 (2 models, 42 ep)"
run_ch_step 42 28 8 \
  "ch_A3_eta05:A3:12345:GDDv2_A3_eta05_s12345:--posthoc_penalty_eta 0.5" \
  "ch_O2_beta12:O2:12345:GDDv2_O2_beta12_s12345:--ot_loc_beta_max 12.0"

echo "[$(date '+%F %T')] [PIPE g1_ch_stage2] Step 9/10: ch_sweep_6a (2 models, 42 ep)"
run_ch_step 42 28 8 \
  "ch_O2_pureAlpha:O2:12345:GDDv2_O2_pureAlpha_s12345:--query_uniform_ratio 0.0" \
  "ch_A2_eta20:A2:12345:GDDv2_A2_eta20_s12345:--static_bias_eta 2.0"

echo "[$(date '+%F %T')] [PIPE g1_ch_stage2] Step 10/10: ch_sweep_6b (1 model, 42 ep)"
run_ch_step 42 28 8 \
  "ch_A3_eta20:A3:12345:GDDv2_A3_eta20_s12345:--posthoc_penalty_eta 2.0"

echo "[$(date '+%F %T')] [PIPE g1_ch_stage2] ALL 10 STEPS COMPLETE!"
