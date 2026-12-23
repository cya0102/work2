#!/usr/bin/env bash
set -e
cd /data/chenyuan/videogrounding/work2/CausalVTG-main
PY=/data/chenyuan/environments/causalvtg/bin/python
echo "[$(date)] === START activitynet_rf_internvideo FP32 (seed=61371645, val.interval=10, GPU 1) ==="
CUDA_VISIBLE_DEVICES=1 $PY tools/launch.py \
  --config configs/activitynet/activitynet_rf_internvideo_fastval.py \
  --work_dir work_dirs/repro_activitynet_rf_internvideo_fp32 \
  --seed 61371645 \
  --amp none
echo "[$(date)] === DONE activitynet_rf_internvideo FP32 ==="
