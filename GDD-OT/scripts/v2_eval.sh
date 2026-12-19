#!/usr/bin/env bash
set -euo pipefail

cd /data/chenyuan/videogrounding/work2/GDD-OT

TASK_RAW="${1:?Usage: $0 <charades_RF|activitynet_RF> <model_name> [v1|v2] [gpu] [threshold|auto] [model_dir] [extra_args...]}"
MODEL_NAME="${2:?Usage: $0 <charades_RF|activitynet_RF> <model_name> [v1|v2] [gpu] [threshold|auto] [model_dir] [extra_args...]}"
MODEL_VERSION="${3:-v2}"
GPU="${4:-0}"
THR="${5:-auto}"
MDIR_OVERRIDE="${6:-}"
if [ "$#" -ge 6 ]; then
  shift 6
else
  shift "$#"
fi

case "$TASK_RAW" in
  charades|charades_RF)
    TASK="charades_RF"
    SUBDIR="charades_rf"
    REF_THR="0.5"
    EXTRA_DATA=()
    ;;
  activitynet|activitynet_RF)
    TASK="activitynet_RF"
    SUBDIR="activitynet_rf"
    REF_THR="0.4"
    EXTRA_DATA=(--video_feature_dim 500)
    ;;
  *)
    echo "Unsupported dataset/task: $TASK_RAW" >&2
    exit 1
    ;;
esac

if [ "$MODEL_VERSION" = "v3" ]; then
  MODEL_VERSION="v2"
fi

if [ -n "$MDIR_OVERRIDE" ]; then
  MDIR="$MDIR_OVERRIDE"
elif [ "$MODEL_VERSION" = "v1" ]; then
  MDIR="checkpoints/${SUBDIR}"
else
  MDIR="checkpoints_v2/${SUBDIR}"
fi

PYTHON_BIN="${PYTHON_BIN:-/home/chenyuan/miniconda3/envs/ratsg/bin/python}"

if [ "$MODEL_VERSION" = "v1" ]; then
  EVAL_THR="$THR"
  if [ "$EVAL_THR" = "auto" ]; then
    EVAL_THR="$REF_THR"
  fi
  echo "=== [v1 Eval] task=${TASK} model=${MODEL_NAME} thr=${EVAL_THR} ==="
  exec "$PYTHON_BIN" main.py \
    --model_version v1 \
    --task "$TASK" \
    --save_dir datasets \
    --model_dir "$MDIR" \
    --model_name "$MODEL_NAME" \
    --batch_size 16 \
    --mode test \
    --threshold "$EVAL_THR" \
    --gpu_idx "$GPU" \
    "${EXTRA_DATA[@]}" \
    "$@"
fi

if [ "$THR" = "auto" ]; then
  echo "=== [v2 Eval Primary: Frozen t_B] task=${TASK} model=${MODEL_NAME} ==="
  "$PYTHON_BIN" main.py \
    --model_version v2 \
    --task "$TASK" \
    --save_dir datasets \
    --model_dir "$MDIR" \
    --model_name "$MODEL_NAME" \
    --batch_size 16 \
    --mode test \
    --gpu_idx "$GPU" \
    "${EXTRA_DATA[@]}" \
    "$@"

  echo "=== [v2 Eval Reference: Fixed thr=${REF_THR}] task=${TASK} model=${MODEL_NAME} ==="
  "$PYTHON_BIN" main.py \
    --model_version v2 \
    --task "$TASK" \
    --save_dir datasets \
    --model_dir "$MDIR" \
    --model_name "$MODEL_NAME" \
    --batch_size 16 \
    --mode test \
    --threshold "$REF_THR" \
    --gpu_idx "$GPU" \
    "${EXTRA_DATA[@]}" \
    "$@"
else
  echo "=== [v2 Eval Custom thr=${THR}] task=${TASK} model=${MODEL_NAME} ==="
  "$PYTHON_BIN" main.py \
    --model_version v2 \
    --task "$TASK" \
    --save_dir datasets \
    --model_dir "$MDIR" \
    --model_name "$MODEL_NAME" \
    --batch_size 16 \
    --mode test \
    --threshold "$THR" \
    --gpu_idx "$GPU" \
    "${EXTRA_DATA[@]}" \
    "$@"
fi
