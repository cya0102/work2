#!/usr/bin/env bash
set -euo pipefail
cd -- /data/chenyuan/videogrounding/w2m1/RaTSG-main
python main.py --task charades_RF --save_dir /data/chenyuan/videogrounding/w2m1/RaTSG-main/datasets --model_dir /data/chenyuan/videogrounding/w2m1/RaTSG-main/checkpoints/charades_rf --model_name RaTSG --batch_size 16 --mode test --threshold .5
