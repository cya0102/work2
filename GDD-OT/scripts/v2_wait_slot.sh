#!/usr/bin/env bash
set -euo pipefail

MIN_AVAIL_MB="${1:?Usage: $0 <min_avail_mb> <gpu_idx> <max_gpu_used_mb> [cooldown_sec]}"
GPU_IDX="${2:?}"
MAX_GPU_MB="${3:?}"
COOLDOWN_SEC="${4:-90}"

LOCK_FILE="/tmp/gdd_v2_admit.lock"
TS_FILE="/tmp/gdd_v2_last_admit_ts"

while true; do
  ADMITTED=0
  exec 9>"${LOCK_FILE}"
  if flock -w 5 9; then
    AVAIL_MB=$(free -m | awk '/^Mem:/ {print $7}')
    GPU_USED_MB=$(nvidia-smi --id="${GPU_IDX}" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
    NOW_TS=$(date +%s)
    LAST_TS=0
    if [ -f "${TS_FILE}" ]; then
      LAST_TS=$(cat "${TS_FILE}" 2>/dev/null || echo 0)
    fi
    ELAPSED=$((NOW_TS - LAST_TS))
    if [ "${AVAIL_MB}" -ge "${MIN_AVAIL_MB}" ] && [ "${GPU_USED_MB}" -le "${MAX_GPU_MB}" ] && [ "${ELAPSED}" -ge "${COOLDOWN_SEC}" ]; then
      echo "${NOW_TS}" > "${TS_FILE}"
      ADMITTED=1
      echo "[$(date '+%F %T')] Slot admitted: avail=${AVAIL_MB}MB (>=${MIN_AVAIL_MB}), gpu${GPU_IDX}_used=${GPU_USED_MB}MB (<=${MAX_GPU_MB}), elapsed=${ELAPSED}s"
    fi
  fi
  exec 9>&-
  if [ "${ADMITTED}" -eq 1 ]; then
    break
  fi
  sleep 20
done
