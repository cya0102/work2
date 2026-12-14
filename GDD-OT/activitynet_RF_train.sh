#!/usr/bin/env bash
set -euo pipefail
cd -- /data/chenyuan/videogrounding/work2/GDD-OT
python main.py --task activitynet_RF --save_dir /data/chenyuan/videogrounding/work2/GDD-OT/datasets --model_dir /data/chenyuan/videogrounding/work2/GDD-OT/checkpoints/activitynet_rf --model_name RaTSG --test_name activitynet_test2.0.json --val_name activitynet_val2.0.json --batch_size 16 --init_lr 2e-3 --video_feature_dim 500 --warmup_proportion 0. --epochs 150 --mode train --threshold 0.5 --gama 6. --beta 5. --n_heads 8
