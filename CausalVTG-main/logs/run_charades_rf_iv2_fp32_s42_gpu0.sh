#!/usr/bin/env bash
set -e
cd /data/chenyuan/videogrounding/work2/CausalVTG-main
PY=/data/chenyuan/environments/causalvtg/bin/python
echo "[$(date)] === START charades_rf_internvideo FP32 (seed=42, GPU 0) ==="
CUDA_VISIBLE_DEVICES=0 $PY tools/launch.py \
  --config configs/charades/charades_rf_internvideo.py \
  --work_dir work_dirs/repro_charades_rf_internvideo_fp32_s42 \
  --seed 42 \
  --amp none
echo "[$(date)] === DONE charades_rf_internvideo FP32 s42 ==="
