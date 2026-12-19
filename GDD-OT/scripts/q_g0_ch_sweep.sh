#!/usr/bin/env bash
set -euo pipefail
cd /data/chenyuan/videogrounding/work2/GDD-OT
echo "[$(date '+%F %T')] [QUEUE q_g0_ch_sweep] Waiting for ch_O2_noSqrt ALL DONE..."
while ! grep -q "ALL DONE" logs_v2/ch_O2_noSqrt.log 2>/dev/null; do sleep 60; done
flock -x /tmp/gdd_v2_g0_stage2.lock -c '
  bash scripts/v2_wait_slot.sh 18000 0 13000 60
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONUNBUFFERED=1 \
  /home/chenyuan/miniconda3/envs/ratsg/bin/python scripts/v2_multi_train.py \
    --task charades_RF --gpu 0 --batch_size_override 64 --epochs_override 55 \
    --early_stop_min_ep 35 --early_stop_patience 10 --skip_done --specs \
    "ch_A1_ref_bs64:A1:12345:GDDv2_A1_ref_bs64_s12345" \
    "ch_A1_eps005:A1:12345:GDDv2_A1_eps005_s12345:--ot_eps 0.05" \
    "ch_A1_eps020:A1:12345:GDDv2_A1_eps020_s12345:--ot_eps 0.20" \
    "ch_O2_eps005:O2:12345:GDDv2_O2_eps005_s12345:--ot_eps 0.05" \
    "ch_O2_eps020:O2:12345:GDDv2_O2_eps020_s12345:--ot_eps 0.20" \
    "ch_O2_rho06_gc12:O2:12345:GDDv2_O2_rho06_gc12_s12345:--uot_lambda 0.6 --capacity_scale 1.2" \
    "ch_O2_rho02_gc18:O2:12345:GDDv2_O2_rho02_gc18_s12345:--uot_lambda 0.2 --capacity_scale 1.8" \
    "ch_A2_eta05:A2:12345:GDDv2_A2_eta05_s12345:--static_bias_eta 0.5" \
    "ch_A3_eta05:A3:12345:GDDv2_A3_eta05_s12345:--posthoc_penalty_eta 0.5" \
    "ch_O2_beta12:O2:12345:GDDv2_O2_beta12_s12345:--ot_loc_beta_max 12.0"
  bash scripts/v2_wait_slot.sh 18000 0 13000 30
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONUNBUFFERED=1 \
  /home/chenyuan/miniconda3/envs/ratsg/bin/python scripts/v2_multi_train.py \
    --task charades_RF --gpu 0 --batch_size_override 64 --epochs_override 55 \
    --early_stop_min_ep 35 --early_stop_patience 10 --skip_done --specs \
    "ch_A2_eta20:A2:12345:GDDv2_A2_eta20_s12345:--static_bias_eta 2.0" \
    "ch_A3_eta20:A3:12345:GDDv2_A3_eta20_s12345:--posthoc_penalty_eta 2.0" \
    "ch_O2_pureAlpha:O2:12345:GDDv2_O2_pureAlpha_s12345:--query_uniform_ratio 0.0"
'
