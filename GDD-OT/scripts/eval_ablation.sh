#!/usr/bin/env bash
set -euo pipefail
cd /data/chenyuan/videogrounding/work2/GDD-OT
TASK="${1:?Usage: $0 <charades_RF|activitynet_RF> <model_name> [threshold] [gpu]}"
MNAME="${2:?Usage: $0 <charades_RF|activitynet_RF> <model_name> [threshold] [gpu]}"
if [ "$TASK" = "activitynet_RF" ]; then
  THR="${3:-0.4}"
  MDIR="checkpoints/activitynet_rf"
  EXTRA="--video_feature_dim 500"
else
  THR="${3:-0.5}"
  MDIR="checkpoints/charades_rf"
  EXTRA=""
fi
GPU="${4:-0}"
python main.py --task "$TASK" --save_dir datasets --model_dir "$MDIR" --model_name "$MNAME" \
  --batch_size 16 --mode test --threshold "$THR" --gpu_idx "$GPU" $EXTRA
