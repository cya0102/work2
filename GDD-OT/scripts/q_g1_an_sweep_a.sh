#!/usr/bin/env bash
set -euo pipefail
cd /data/chenyuan/videogrounding/work2/GDD-OT
echo "[$(date '+%F %T')] [QUEUE q_g1_an_sweep_a] Waiting for an_A3 & all 10 core1+core2 ALL DONE..."
for tag in an_A3 an_A2 an_O1 an_B2_unidir an_O2_unidir an_B2_s23456 an_A1_s23456 an_O2_s23456 an_B2_s34567 an_A1_s34567 an_O2_s34567; do
  while ! grep -q "ALL DONE" "logs_v2/${tag}.log" 2>/dev/null; do sleep 30; done
done
flock -x /tmp/gdd_v2_g1_stage2.lock -c '
  bash scripts/v2_wait_slot.sh 18000 1 5000 30
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONUNBUFFERED=1 \
  /home/chenyuan/miniconda3/envs/ratsg/bin/python scripts/v2_multi_train.py \
    --task activitynet_RF --gpu 1 --batch_size_override 64 --epochs_override 30 \
    --early_stop_min_ep 20 --early_stop_patience 6 --skip_done --specs \
    "an_A1_ref_bs64:A1:12345:GDDv2_A1_ref_bs64_s12345" \
    "an_A1_eps005:A1:12345:GDDv2_A1_eps005_s12345:--ot_eps 0.05" \
    "an_A1_eps020:A1:12345:GDDv2_A1_eps020_s12345:--ot_eps 0.20" \
    "an_O2_eps005:O2:12345:GDDv2_O2_eps005_s12345:--ot_eps 0.05" \
    "an_O2_eps020:O2:12345:GDDv2_O2_eps020_s12345:--ot_eps 0.20"
'
