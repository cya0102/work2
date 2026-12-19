#!/usr/bin/env bash
set -euo pipefail
cd /data/chenyuan/videogrounding/work2/GDD-OT
echo "[$(date '+%F %T')] [QUEUE q_g0_ch_abl] Waiting for an_O2_fb ALL DONE..."
while ! grep -q "ALL DONE" logs_v2/an_O2_fb.log 2>/dev/null; do sleep 60; done
flock -x /tmp/gdd_v2_g0_stage2.lock -c '
  bash scripts/v2_wait_slot.sh 18000 0 13000 60
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONUNBUFFERED=1 \
  /home/chenyuan/miniconda3/envs/ratsg/bin/python scripts/v2_multi_train.py \
    --task charades_RF --gpu 0 --batch_size_override 64 --epochs_override 55 \
    --early_stop_min_ep 35 --early_stop_patience 10 --skip_done --specs \
    "ch_O2_ref_bs64:O2:12345:GDDv2_O2_ref_bs64_s12345" \
    "ch_O2_noSemCov:O2:12345:GDDv2_O2_noSemCov_s12345:--ablate_semantic_cov true" \
    "ch_O2_noTmpCov:O2:12345:GDDv2_O2_noTmpCov_s12345:--ablate_temporal_cov true" \
    "ch_O2_noLocRes:O2:12345:GDDv2_O2_noLocRes_s12345:--ablate_loc_residual true" \
    "ch_O2_noRank:O2:12345:GDDv2_O2_noRank_s12345:--ablate_rank_loss true" \
    "ch_O2_noPair:O2:12345:GDDv2_O2_noPair_s12345:--ablate_pair_loss true" \
    "ch_O2_noSmooth:O2:12345:GDDv2_O2_noSmooth_s12345:--aca_sigmas none" \
    "ch_O2_unifQ:O2:12345:GDDv2_O2_unifQ_s12345:--query_weight_mode uniform" \
    "ch_O2_mixedGrad:O2:12345:GDDv2_O2_mixedGrad_s12345:--query_weight_mode mixed_grad" \
    "ch_O2_noSqrt:O2:12345:GDDv2_O2_noSqrt_s12345:--ablate_smooth_sqrt true"
'
