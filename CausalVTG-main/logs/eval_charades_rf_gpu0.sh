#!/usr/bin/env bash
set -e
cd /data/chenyuan/videogrounding/work2/CausalVTG-main
PY=/data/chenyuan/environments/causalvtg/bin/python

for ep in 33 48 50; do
  echo "[$(date)] === EVAL charades_rf_internvideo repro ep=$ep ==="
  CUDA_VISIBLE_DEVICES=0 $PY tools/launch.py \
    --config configs/charades/charades_rf_internvideo.py \
    --checkpoint work_dirs/repro_charades_internvideo/epoch_${ep}.pth \
    --eval 2>&1 | grep -E "Evaluation results|no_answer accuracy|Loaded checkpoint"
done

for ep in 29 44 50; do
  echo "[$(date)] === EVAL charades_rf_clip repro ep=$ep ==="
  CUDA_VISIBLE_DEVICES=0 $PY tools/launch.py \
    --config configs/charades/charades_rf_clip.py \
    --checkpoint work_dirs/repro_charades_clip/epoch_${ep}.pth \
    --eval 2>&1 | grep -E "Evaluation results|no_answer accuracy|Loaded checkpoint"
done

echo "[$(date)] === ALL CHARADES-RF REPRO EVALS DONE ==="
