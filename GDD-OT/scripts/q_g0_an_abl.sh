#!/usr/bin/env bash
set -euo pipefail
cd /data/chenyuan/videogrounding/work2/GDD-OT
echo "[$(date '+%F %T')] [QUEUE q_g0_an_abl] Waiting for all ch_sweep (3 tail) & all ch_core (8) ALL DONE..."
for tag in ch_A2_eta20 ch_A3_eta20 ch_O2_pureAlpha ch_O1 ch_B2_unidir ch_O2_unidir ch_A1_s23456 ch_O2_s23456 ch_B2_s34567 ch_A1_s34567 ch_O2_s34567; do
  while ! grep -q "ALL DONE" "logs_v2/${tag}.log" 2>/dev/null; do sleep 60; done
done
flock -x /tmp/gdd_v2_g0_stage2.lock -c '
  bash scripts/v2_wait_slot.sh 20000 0 11000 60
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONUNBUFFERED=1 \
  /home/chenyuan/miniconda3/envs/ratsg/bin/python scripts/v2_multi_train.py \
    --task activitynet_RF --gpu 0 --batch_size_override 64 --epochs_override 38 \
    --early_stop_min_ep 24 --early_stop_patience 8 --skip_done --specs \
    "an_O2_ref_bs64:O2:12345:GDDv2_O2_ref_bs64_s12345" \
    "an_O2_noSemCov:O2:12345:GDDv2_O2_noSemCov_s12345:--ablate_semantic_cov true" \
    "an_O2_noTmpCov:O2:12345:GDDv2_O2_noTmpCov_s12345:--ablate_temporal_cov true" \
    "an_O2_noLocRes:O2:12345:GDDv2_O2_noLocRes_s12345:--ablate_loc_residual true" \
    "an_O2_noRank:O2:12345:GDDv2_O2_noRank_s12345:--ablate_rank_loss true" \
    "an_O2_noPair:O2:12345:GDDv2_O2_noPair_s12345:--ablate_pair_loss true" \
    "an_O2_noSmooth:O2:12345:GDDv2_O2_noSmooth_s12345:--aca_sigmas none" \
    "an_O2_unifQ:O2:12345:GDDv2_O2_unifQ_s12345:--query_weight_mode uniform" \
    "an_O2_mixedGrad:O2:12345:GDDv2_O2_mixedGrad_s12345:--query_weight_mode mixed_grad" \
    "an_O2_noSqrt:O2:12345:GDDv2_O2_noSqrt_s12345:--ablate_smooth_sqrt true"
'
