#!/usr/bin/env bash
set -euo pipefail
cd /data/chenyuan/videogrounding/work2/GDD-OT

echo "[$(date "+%F %T")] [PIPE g1_sweep_early] Waiting for an_O1 and an_B2_s23456 ALL DONE..."
while true; do
  if grep -q "ALL DONE" logs_v2/an_O1.log 2>/dev/null && grep -q "ALL DONE" logs_v2/an_B2_s23456.log 2>/dev/null && ! pgrep -f "an_B2_s23456" >/dev/null 2>&1; then
    break
  fi
  sleep 10
done

echo "[$(date "+%F %T")] [PIPE g1_sweep_early] core1 complete! Waiting for GPU 1 slot..."
bash scripts/v2_wait_slot.sh 18000 1 14000 30

PY="/home/chenyuan/miniconda3/envs/ratsg/bin/python"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONUNBUFFERED=1 \
"$PY" scripts/v2_multi_train.py \
  --task activitynet_RF --gpu 1 --batch_size_override 64 --eval_batch_size 64 \
  --epochs_override 20 --early_stop_min_ep 14 --early_stop_patience 4 --skip_done \
  --specs "an_O2_eps020:O2:12345:GDDv2_O2_eps020_s12345:--ot_eps 0.20"

echo "[$(date "+%F %T")] [PIPE g1_sweep_early] AN_O2_EPS020 COMPLETE!"
