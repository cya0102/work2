#!/usr/bin/env bash
set -euo pipefail
cd -- /data/chenyuan/videogrounding/work2/GDD-OT
python main.py --task charades_RF --save_dir /data/chenyuan/videogrounding/work2/GDD-OT/datasets --model_dir /data/chenyuan/videogrounding/work2/GDD-OT/checkpoints/charades_rf --model_name RaTSG --batch_size 16 --mode test --threshold .5
