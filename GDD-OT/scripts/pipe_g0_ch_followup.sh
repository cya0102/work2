#!/usr/bin/env bash
set -euo pipefail
cd /data/chenyuan/videogrounding/work2/GDD-OT

echo "[$(date "+%F %T")] [PIPE g0_ch_followup] Waiting for all 8 ch_core ALL DONE and process exit..."
while true; do
  ALL_OK=1
  for tag in ch_O1 ch_B2_unidir ch_O2_unidir ch_A1_s23456 ch_O2_s23456 ch_B2_s34567 ch_A1_s34567 ch_O2_s34567; do
    if ! grep -q "ALL DONE" "logs_v2/${tag}.log" 2>/dev/null; then
      ALL_OK=0
      break
    fi
  done
  if [ "$ALL_OK" -eq 1 ] && ! pgrep -f "ch_O2_s34567" >/dev/null 2>&1; then
    break
  fi
  sleep 15
done

echo "[$(date "+%F %T")] [PIPE g0_ch_followup] ch_core complete! Waiting for GPU 0 slot..."
bash scripts/v2_wait_slot.sh 18000 0 13500 30

PY="/home/chenyuan/miniconda3/envs/ratsg/bin/python"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONUNBUFFERED=1 \
"$PY" scripts/v2_multi_train.py \
  --task activitynet_RF --gpu 0 --batch_size_override 64 --eval_batch_size 64 \
  --epochs_override 20 --early_stop_min_ep 14 --early_stop_patience 4 --skip_done \
  --specs \
    "an_O2_rho02_gc18:O2:12345:GDDv2_O2_rho02_gc18_s12345:--uot_lambda 0.2 --capacity_scale 1.8" \
    "an_A2_eta05:A2:12345:GDDv2_A2_eta05_s12345:--static_bias_eta 0.5"

echo "[$(date "+%F %T")] [PIPE g0_ch_followup] BATCH A COMPLETE!"
