#!/usr/bin/env bash
set -e
cd /data/chenyuan/videogrounding/work2/CausalVTG-main
PY=/data/chenyuan/environments/causalvtg/bin/python

for ep in 33 36; do
  echo "[$(date)] === EVAL activitynet_internvideo repro ep=$ep (std, GPU 0) ==="
  CUDA_VISIBLE_DEVICES=0 $PY tools/launch.py \
    --config configs/activitynet/activitynet_internvideo.py \
    --checkpoint work_dirs/repro_activitynet_internvideo/epoch_${ep}.pth \
    --eval 2>&1 | grep -E "Evaluation results|Loaded checkpoint"
done
echo "[$(date)] === EXTRA ANET STD EVALS DONE ==="
