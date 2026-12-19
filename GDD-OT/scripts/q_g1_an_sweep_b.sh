#!/usr/bin/env bash
set -euo pipefail
cd /data/chenyuan/videogrounding/work2/GDD-OT
echo "[$(date '+%F %T')] [QUEUE q_g1_an_sweep_b] Waiting for all 5 an_sweep_a ALL DONE..."
for tag in an_A1_ref_bs64 an_A1_eps005 an_A1_eps020 an_O2_eps005 an_O2_eps020; do
  while ! grep -q "ALL DONE" "logs_v2/${tag}.log" 2>/dev/null; do sleep 30; done
done
flock -x /tmp/gdd_v2_g1_stage2.lock -c '
  bash scripts/v2_wait_slot.sh 18000 1 5000 30
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONUNBUFFERED=1 \
  /home/chenyuan/miniconda3/envs/ratsg/bin/python scripts/v2_multi_train.py \
    --task activitynet_RF --gpu 1 --batch_size_override 64 --epochs_override 30 \
    --early_stop_min_ep 20 --early_stop_patience 6 --skip_done --specs \
    "an_O2_rho06_gc12:O2:12345:GDDv2_O2_rho06_gc12_s12345:--uot_lambda 0.6 --capacity_scale 1.2" \
    "an_O2_rho02_gc18:O2:12345:GDDv2_O2_rho02_gc18_s12345:--uot_lambda 0.2 --capacity_scale 1.8" \
    "an_A2_eta05:A2:12345:GDDv2_A2_eta05_s12345:--static_bias_eta 0.5" \
    "an_A3_eta05:A3:12345:GDDv2_A3_eta05_s12345:--posthoc_penalty_eta 0.5" \
    "an_O2_beta12:O2:12345:GDDv2_O2_beta12_s12345:--ot_loc_beta_max 12.0"
'
