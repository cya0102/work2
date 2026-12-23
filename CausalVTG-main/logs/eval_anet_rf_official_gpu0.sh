#!/usr/bin/env bash
set -e
cd /data/chenyuan/videogrounding/work2/CausalVTG-main
PY=/data/chenyuan/environments/causalvtg/bin/python

echo "[$(date)] === EVAL official activitynet_rf_internvideo_9_epoch_31.pth (GPU 0, cfg bs=1) ==="
CUDA_VISIBLE_DEVICES=0 $PY tools/launch.py \
  --config configs/activitynet/activitynet_rf_internvideo.py \
  --checkpoint official_ckpts/activitynet_rf_internvideo_9_epoch_31.pth \
  --eval 2>&1 | grep -E "Evaluation results|no_answer accuracy|Loaded checkpoint"
echo "[$(date)] === OFFICIAL ANET-RF EVAL DONE ==="
