#!/usr/bin/env bash
set -euo pipefail
cd /data/chenyuan/videogrounding/work2/GDD-OT
echo "[$(date '+%F %T')] [QUEUE q_g0_ch_sweep_a] Waiting for all 5 ch_abl_b ALL DONE..."
for tag in ch_O2_noPair ch_O2_noSmooth ch_O2_unifQ ch_O2_mixedGrad ch_O2_noSqrt; do
  while ! grep -q "ALL DONE" "logs_v2/${tag}.log" 2>/dev/null; do sleep 30; done
done
flock -x /tmp/gdd_v2_g0_stage2.lock -c '
  bash scripts/v2_wait_slot.sh 16000 0 8500 30
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONUNBUFFERED=1 \
  /home/chenyuan/miniconda3/envs/ratsg/bin/python scripts/v2_multi_train.py \
    --task charades_RF --gpu 0 --batch_size_override 64 --epochs_override 42 \
    --early_stop_min_ep 28 --early_stop_patience 8 --skip_done --specs \
    "ch_A1_ref_bs64:A1:12345:GDDv2_A1_ref_bs64_s12345" \
    "ch_A1_eps005:A1:12345:GDDv2_A1_eps005_s12345:--ot_eps 0.05" \
    "ch_A1_eps020:A1:12345:GDDv2_A1_eps020_s12345:--ot_eps 0.20" \
    "ch_O2_eps005:O2:12345:GDDv2_O2_eps005_s12345:--ot_eps 0.05" \
    "ch_O2_eps020:O2:12345:GDDv2_O2_eps020_s12345:--ot_eps 0.20" \
    "ch_O2_rho06_gc12:O2:12345:GDDv2_O2_rho06_gc12_s12345:--uot_lambda 0.6 --capacity_scale 1.2"
'
