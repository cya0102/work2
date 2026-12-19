#!/usr/bin/env bash
set -euo pipefail
cd /data/chenyuan/videogrounding/work2/GDD-OT

echo "[$(date "+%F %T")] [PIPE g1_an_tail] Waiting for ch_A3_eta20 ALL DONE and process exit..."
while true; do
  if grep -q "ALL DONE" logs_v2/ch_A3_eta20.log 2>/dev/null && ! pgrep -f "ch_A3_eta20" >/dev/null 2>&1; then
    break
  fi
  sleep 20
done
sleep 10

PY="/home/chenyuan/miniconda3/envs/ratsg/bin/python"
run_g1_an_step() {
  local epochs="$1" min_ep="$2" pat="$3"; shift 3
  bash scripts/v2_wait_slot.sh 18000 1 14000 30
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONUNBUFFERED=1 \
  "$PY" scripts/v2_multi_train.py \
    --task activitynet_RF --gpu 1 --batch_size_override 64 --eval_batch_size 64 \
    --epochs_override "$epochs" --early_stop_min_ep "$min_ep" --early_stop_patience "$pat" --skip_done \
    --specs "$@"
}

echo "[$(date "+%F %T")] [PIPE g1_an_tail] Step 1/5: an_abl_3 (2 models, 30 ep)"
run_g1_an_step 30 20 6 \
  "an_O2_noSmooth:O2:12345:GDDv2_O2_noSmooth_s12345:--aca_sigmas none" \
  "an_O2_unifQ:O2:12345:GDDv2_O2_unifQ_s12345:--query_weight_mode uniform"

echo "[$(date "+%F %T")] [PIPE g1_an_tail] Step 2/5: an_abl_4 (2 models, 30 ep)"
run_g1_an_step 30 20 6 \
  "an_O2_mixedGrad:O2:12345:GDDv2_O2_mixedGrad_s12345:--query_weight_mode mixed_grad" \
  "an_O2_noSqrt:O2:12345:GDDv2_O2_noSqrt_s12345:--ablate_smooth_sqrt true"

echo "[$(date "+%F %T")] [PIPE g1_an_tail] Step 3/5: an_sweep_g1_1 (2 models, 20 ep)"
run_g1_an_step 20 14 4 \
  "an_A1_ref_bs64:A1:12345:GDDv2_A1_ref_bs64_s12345" \
  "an_A1_eps005:A1:12345:GDDv2_A1_eps005_s12345:--ot_eps 0.05"

echo "[$(date "+%F %T")] [PIPE g1_an_tail] Step 4/5: an_sweep_g1_2 (2 models, 20 ep)"
run_g1_an_step 20 14 4 \
  "an_A1_eps020:A1:12345:GDDv2_A1_eps020_s12345:--ot_eps 0.20" \
  "an_O2_eps005:O2:12345:GDDv2_O2_eps005_s12345:--ot_eps 0.05"

echo "[$(date "+%F %T")] [PIPE g1_an_tail] Step 5/5: an_sweep_g1_3 (2 models, 20 ep)"
run_g1_an_step 20 14 4 \
  "an_O2_eps020:O2:12345:GDDv2_O2_eps020_s12345:--ot_eps 0.20" \
  "an_O2_rho06_gc12:O2:12345:GDDv2_O2_rho06_gc12_s12345:--uot_lambda 0.6 --capacity_scale 1.2"

echo "[$(date "+%F %T")] [PIPE g1_an_tail] ALL 5 STEPS COMPLETE!"
