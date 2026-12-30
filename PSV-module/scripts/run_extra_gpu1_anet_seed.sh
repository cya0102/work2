#!/usr/bin/env bash
set -euo pipefail

SEED="${1:?Usage: $0 <seed> [wait_pid]}"
WAIT_PID="${2:-}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2

PYTHON="${PYTHON:-/data/chenyuan/environments/causalvtg/bin/python}"
OUT_ROOT="${OUT_ROOT:-work_dirs/r01_scratch}"
ANET_E4_CFG="configs/activitynet/ncps_r01_anet_e4_full_ep50_s30_k64.py"

if [ -n "$WAIT_PID" ]; then
  echo "=== [EXTRA GPU 1] Waiting for PID $WAIT_PID to finish before starting ANet s${SEED} ==="
  while kill -0 "$WAIT_PID" 2>/dev/null; do
    sleep 15
  done
  echo "=== [EXTRA GPU 1] PID $WAIT_PID exited; starting ANet s${SEED} ==="
fi

echo "=== [EXTRA GPU 1] ActivityNet-RF E4 K64 s${SEED} ==="
"$PYTHON" -Bu tools/launch.py \
  --config "$ANET_E4_CFG" \
  --work_dir "$OUT_ROOT/anet_e4_k64_s${SEED}" \
  --seed "$SEED" --amp fp16

echo "--- ActivityNet E4 K64 s${SEED}: eval test_rf (mode=disable, FP32) ---"
"$PYTHON" -Bu tools/r01_eval_integrated.py \
  --mode disable \
  --config "$ANET_E4_CFG" \
  --base_checkpoint "$OUT_ROOT/anet_e4_k64_s${SEED}/epoch_50.pth" \
  --source_manifest "$OUT_ROOT/anet_e4_k64_s${SEED}/run_manifest.json" \
  --split_path data/activitynet/activitynet_test_rf.jsonl \
  --seed "$SEED" \
  --out "$OUT_ROOT/eval_test_anet_s${SEED}"

echo "=== [EXTRA GPU 1] ActivityNet s${SEED} COMPLETE ==="
