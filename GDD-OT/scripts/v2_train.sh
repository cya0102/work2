#!/usr/bin/env bash
set -euo pipefail

cd /data/chenyuan/videogrounding/work2/GDD-OT

TASK_RAW="${1:?Usage: $0 <charades_RF|activitynet_RF> <B1|B2|A1|A2|A3|O1|O2|O3> [gpu] [seed] [extra_args...]}"
VARIANT="${2:?Usage: $0 <charades_RF|activitynet_RF> <B1|B2|A1|A2|A3|O1|O2|O3> [gpu] [seed] [extra_args...]}"
GPU="${3:-0}"
SEED="${4:-12345}"
if [ "$#" -ge 4 ]; then
  shift 4
else
  shift "$#"
fi

case "$TASK_RAW" in
  charades|charades_RF)
    TASK="charades_RF"
    VAL_NAME="charades_sta_val2.0.json"
    TEST_NAME="charades_sta_test2.0.json"
    EPOCHS=100
    MDIR="checkpoints_v2/charades_rf"
    EXTRA_DATA=()
    ;;
  activitynet|activitynet_RF)
    TASK="activitynet_RF"
    VAL_NAME="activitynet_val2.0.json"
    TEST_NAME="activitynet_test2.0.json"
    EPOCHS=150
    MDIR="checkpoints_v2/activitynet_rf"
    EXTRA_DATA=(--video_feature_dim 500)
    ;;
  *)
    echo "Unsupported dataset/task: $TASK_RAW (expected charades_RF or activitynet_RF)" >&2
    exit 1
    ;;
esac

case "$VARIANT" in
  B1|B2|A1|A2|A3|O1|O2|O3)
    ;;
  *)
    echo "Unsupported v2 variant: $VARIANT (expected B1|B2|A1|A2|A3|O1|O2|O3)" >&2
    exit 1
    ;;
esac

PYTHON_BIN="${PYTHON_BIN:-/home/chenyuan/miniconda3/envs/ratsg/bin/python}"
MODEL_NAME="GDDv2_${VARIANT}_s${SEED}"

exec "$PYTHON_BIN" main.py \
  --model_version v2 \
  --v2_variant "$VARIANT" \
  --task "$TASK" \
  --save_dir datasets \
  --model_dir "$MDIR" \
  --model_name "$MODEL_NAME" \
  --val_name "$VAL_NAME" \
  --test_name "$TEST_NAME" \
  --batch_size 16 \
  --epochs "$EPOCHS" \
  --seed "$SEED" \
  --mode train \
  --gpu_idx "$GPU" \
  "${EXTRA_DATA[@]}" \
  "$@"
