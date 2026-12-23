#!/usr/bin/env bash
set -e
cd /data/chenyuan/videogrounding/work2/CausalVTG-main
PY=/data/chenyuan/environments/causalvtg/bin/python

echo "[$(date)] === TRAIN 1: charades_internvideo (50 epochs, GPU 0) ==="
CUDA_VISIBLE_DEVICES=0 $PY tools/launch.py \
  --config configs/charades/charades_internvideo.py \
  --work_dir work_dirs/repro_charades_internvideo \
  --seed 20

echo "[$(date)] === TRAIN 2: charades_clip (50 epochs, GPU 0) ==="
CUDA_VISIBLE_DEVICES=0 $PY tools/launch.py \
  --config configs/charades/charades_clip.py \
  --work_dir work_dirs/repro_charades_clip \
  --seed 20

echo "[$(date)] === ALL CHARADES TRAINING DONE ==="
