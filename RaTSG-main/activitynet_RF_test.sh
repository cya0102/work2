#!/usr/bin/env bash
set -euo pipefail
cd -- /data/chenyuan/videogrounding/w2m1/RaTSG-main
python main.py --task activitynet_RF --save_dir /data/chenyuan/videogrounding/w2m1/RaTSG-main/datasets --model_dir /data/chenyuan/videogrounding/w2m1/RaTSG-main/checkpoints/activitynet_rf --model_name RaTSG --batch_size 16 --mode test --threshold .4 --video_feature_dim 500
