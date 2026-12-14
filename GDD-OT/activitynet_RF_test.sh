#!/usr/bin/env bash
set -euo pipefail
cd -- /data/chenyuan/videogrounding/work2/GDD-OT
python main.py --task activitynet_RF --save_dir /data/chenyuan/videogrounding/work2/GDD-OT/datasets --model_dir /data/chenyuan/videogrounding/work2/GDD-OT/checkpoints/activitynet_rf --model_name RaTSG --batch_size 16 --mode test --threshold .4 --video_feature_dim 500
