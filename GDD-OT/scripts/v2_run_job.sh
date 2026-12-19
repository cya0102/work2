#!/usr/bin/env bash
set -euo pipefail

cd /data/chenyuan/videogrounding/work2/GDD-OT

TAG="${1:?Usage: $0 <tag> <task> <variant> <gpu> <seed> <model_name> [extra_train_args...]}"
TASK="${2:?}"
VARIANT="${3:?}"
GPU="${4:?}"
SEED="${5:?}"
MODEL_NAME="${6:?}"
shift 6

case "${TASK}" in
  charades|charades_RF)
    TASK_NORM="charades_RF"
    SUBDIR="charades_rf"
    ;;
  activitynet|activitynet_RF)
    TASK_NORM="activitynet_RF"
    SUBDIR="activitynet_rf"
    ;;
  *)
    TASK_NORM="${TASK}"
    SUBDIR="${TASK}"
    ;;
esac

LOG_FILE="logs_v2/${TAG}.log"
CFG_CHECK="checkpoints_v2/${SUBDIR}/${MODEL_NAME}_${TASK_NORM}_i3d_128/model/configs.json"
if [ -f "${CFG_CHECK}" ]; then
  echo "=== [$(date '+%F %T')] [SKIP] ${MODEL_NAME} already started/completed (${CFG_CHECK}) ===" | tee -a "${LOG_FILE}"
  exit 0
fi

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${GPU}"

{
  echo "=== [$(date '+%F %T')] START ${TAG} (task=${TASK}, variant=${VARIANT}, phys_gpu=${GPU}, seed=${SEED}, model=${MODEL_NAME}) ==="
  bash scripts/v2_train.sh "${TASK}" "${VARIANT}" "0" "${SEED}" --model_name "${MODEL_NAME}" "$@"
  echo "=== [$(date '+%F %T')] TRAIN DONE ${TAG}, STARTING EVAL ==="
  bash scripts/v2_eval.sh "${TASK}" "${MODEL_NAME}" v2 "0" auto
  if [ "${VARIANT}" = "O2" ]; then
    echo "=== [$(date '+%F %T')] EXTRA O2 EVAL (three_way) ${TAG} ==="
    bash scripts/v2_eval.sh "${TASK}" "${MODEL_NAME}" v2 "0" auto "" --calibrator_mode three_way
  fi
  echo "=== [$(date '+%F %T')] ALL DONE ${TAG} ==="
} 2>&1 | tee -a "${LOG_FILE}"
