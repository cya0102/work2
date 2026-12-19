#!/usr/bin/env bash
set -euo pipefail
cd /data/chenyuan/videogrounding/work2/GDD-OT
echo "[$(date '+%F %T')] [QUEUE q_g0_ch_abl_a] Waiting for all 5 an_*_fb ALL DONE..."
for tag in an_A1_fb an_A2_fb an_A3_fb an_O1_fb an_O2_fb; do
  while ! grep -q "ALL DONE" "logs_v2/${tag}.log" 2>/dev/null; do sleep 30; done
done
bash scripts/v2_wait_slot.sh 16000 0 12000 30
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONUNBUFFERED=1 \
/home/chenyuan/miniconda3/envs/ratsg/bin/python scripts/v2_multi_train.py \
  --task charades_RF --gpu 0 --batch_size_override 64 --epochs_override 55 \
  --early_stop_min_ep 35 --early_stop_patience 10 --skip_done --specs \
  "ch_O2_ref_bs64:O2:12345:GDDv2_O2_ref_bs64_s12345" \
  "ch_O2_noSemCov:O2:12345:GDDv2_O2_noSemCov_s12345:--ablate_semantic_cov true" \
  "ch_O2_noTmpCov:O2:12345:GDDv2_O2_noTmpCov_s12345:--ablate_temporal_cov true" \
  "ch_O2_noLocRes:O2:12345:GDDv2_O2_noLocRes_s12345:--ablate_loc_residual true" \
  "ch_O2_noRank:O2:12345:GDDv2_O2_noRank_s12345:--ablate_rank_loss true"
