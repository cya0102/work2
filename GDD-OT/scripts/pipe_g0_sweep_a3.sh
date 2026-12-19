#!/usr/bin/env bash
set -euo pipefail
cd /data/chenyuan/videogrounding/work2/GDD-OT

echo "[$(date "+%F %T")] [PIPE g0_sweep_a3] Waiting for an_O2_rho02_gc18 and an_A2_eta05 ALL DONE..."
while true; do
  if grep -q "ALL DONE" logs_v2/an_O2_rho02_gc18.log 2>/dev/null && grep -q "ALL DONE" logs_v2/an_A2_eta05.log 2>/dev/null && ! pgrep -f "an_A2_eta05" >/dev/null 2>&1; then
    break
  fi
  sleep 5
done

echo "[$(date "+%F %T")] [PIPE g0_sweep_a3] Followup Batch A complete! Waiting for GPU 0 slot..."
bash scripts/v2_wait_slot.sh 18000 0 14000 30

PY="/home/chenyuan/miniconda3/envs/ratsg/bin/python"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONUNBUFFERED=1 \
"$PY" scripts/v2_multi_train.py \
  --task activitynet_RF --gpu 0 --batch_size_override 64 --eval_batch_size 64 \
  --epochs_override 20 --early_stop_min_ep 14 --early_stop_patience 4 --skip_done \
  --specs "an_A3_eta05:A3:12345:GDDv2_A3_eta05_s12345:--posthoc_penalty_eta 0.5"

echo "[$(date "+%F %T")] [PIPE g0_sweep_a3] AN_A3_ETA05 COMPLETE!"
