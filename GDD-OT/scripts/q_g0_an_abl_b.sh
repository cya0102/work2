#!/usr/bin/env bash
set -euo pipefail
cd /data/chenyuan/videogrounding/work2/GDD-OT
echo "[$(date '+%F %T')] [QUEUE q_g0_an_abl_b] Waiting for all 5 an_abl_a ALL DONE..."
for tag in an_O2_ref_bs64 an_O2_noSemCov an_O2_noTmpCov an_O2_noLocRes an_O2_noRank; do
  while ! grep -q "ALL DONE" "logs_v2/${tag}.log" 2>/dev/null; do sleep 30; done
done
flock -x /tmp/gdd_v2_g0_stage2.lock -c '
  bash scripts/v2_wait_slot.sh 18000 0 5000 30
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONUNBUFFERED=1 \
  /home/chenyuan/miniconda3/envs/ratsg/bin/python scripts/v2_multi_train.py \
    --task activitynet_RF --gpu 0 --batch_size_override 64 --epochs_override 30 \
    --early_stop_min_ep 20 --early_stop_patience 6 --skip_done --specs \
    "an_O2_noPair:O2:12345:GDDv2_O2_noPair_s12345:--ablate_pair_loss true" \
    "an_O2_noSmooth:O2:12345:GDDv2_O2_noSmooth_s12345:--aca_sigmas none" \
    "an_O2_unifQ:O2:12345:GDDv2_O2_unifQ_s12345:--query_weight_mode uniform" \
    "an_O2_mixedGrad:O2:12345:GDDv2_O2_mixedGrad_s12345:--query_weight_mode mixed_grad" \
    "an_O2_noSqrt:O2:12345:GDDv2_O2_noSqrt_s12345:--ablate_smooth_sqrt true"
'
