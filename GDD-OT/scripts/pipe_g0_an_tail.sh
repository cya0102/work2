#!/usr/bin/env bash
set -euo pipefail
cd /data/chenyuan/videogrounding/work2/GDD-OT

echo "[$(date "+%F %T")] [PIPE g0_an_tail] Waiting for all 6 an_abl_1..2 ALL DONE and process exit..."
while true; do
  ALL_OK=1
  for tag in an_O2_ref_bs64 an_O2_noSemCov an_O2_noTmpCov an_O2_noLocRes an_O2_noRank an_O2_noPair; do
    if ! grep -q "ALL DONE" "logs_v2/${tag}.log" 2>/dev/null; then
      ALL_OK=0
      break
    fi
  done
  if [ "$ALL_OK" -eq 1 ] && ! pgrep -f "an_O2_noPair" >/dev/null 2>&1; then
    break
  fi
  sleep 2
done

echo "[$(date "+%F %T")] [PIPE g0_an_tail] an_abl_2 complete! Handing over from pipe_g0_an_stage2..."
tmux kill-window -t gdd_v2:pipe_g0_an_stage2 2>/dev/null || true
pkill -f "[s]cripts/pipe_g0_an_stage2.sh" 2>/dev/null || true
pkill -f -- "--gpu 0 .*an_O2_noSmooth" 2>/dev/null || true
pkill -f -- "--gpu 0 .*an_A1_ref_bs64" 2>/dev/null || true
sleep 5

bash scripts/v2_wait_slot.sh 18000 0 14000 30

PY="/home/chenyuan/miniconda3/envs/ratsg/bin/python"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONUNBUFFERED=1 \
"$PY" scripts/v2_multi_train.py \
  --task activitynet_RF --gpu 0 --batch_size_override 64 --eval_batch_size 64 \
  --epochs_override 20 --early_stop_min_ep 14 --early_stop_patience 4 --skip_done \
  --specs "an_O2_beta12:O2:12345:GDDv2_O2_beta12_s12345:--ot_loc_beta_max 12.0"

echo "[$(date "+%F %T")] [PIPE g0_an_tail] AN_O2_BETA12 COMPLETE!"
