#!/usr/bin/env bash
set -e
cd /data/chenyuan/videogrounding/work2/CausalVTG-main
PY=/data/chenyuan/environments/causalvtg/bin/python

echo "[$(date)] === RESUME: activitynet_internvideo from epoch_2.pth (val.interval=10, GPU 1, seed 20) ==="
CUDA_VISIBLE_DEVICES=1 $PY tools/launch.py \
  --config configs/activitynet/activitynet_internvideo_fastval.py \
  --resume work_dirs/repro_activitynet_internvideo/epoch_2.pth \
  --work_dir work_dirs/repro_activitynet_internvideo \
  --seed 20

echo "[$(date)] === ACTIVITYNET TRAINING DONE ==="
