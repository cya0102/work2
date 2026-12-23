#!/usr/bin/env bash
set -e
cd /data/chenyuan/videogrounding/work2/CausalVTG-main
PY=/data/chenyuan/environments/causalvtg/bin/python
echo "[$(date)] === START charades_rf_clip FP32 (seed=82614634, GPU 1) ==="
CUDA_VISIBLE_DEVICES=1 $PY tools/launch.py \
  --config configs/charades/charades_rf_clip.py \
  --work_dir work_dirs/repro_charades_rf_clip_fp32_s82614634 \
  --seed 82614634 \
  --amp none
echo "[$(date)] === DONE charades_rf_clip FP32 s82614634 ==="
