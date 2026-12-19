#!/usr/bin/env bash
set -euo pipefail

cd /data/chenyuan/videogrounding/work2/GDD-OT

GPU="${1:-0}"
PYTHON_BIN="${PYTHON_BIN:-/home/chenyuan/miniconda3/envs/ratsg/bin/python}"

echo "================================================================"
echo "[1/3] Phase 0 Unit Tests & Dual-Dataset bs=16 GPU Smoke Check"
echo "================================================================"
GDD_TEST_GPU="$GPU" "$PYTHON_BIN" tests/test_gdd_ot_v2_phase0.py -v

echo "================================================================"
echo "[2/3] Historical GDD_E2 v1 Backward-Compatibility Check (Charades)"
echo "================================================================"
"$PYTHON_BIN" main.py \
  --task charades_RF \
  --save_dir datasets \
  --model_dir checkpoints/charades_rf \
  --model_name GDD_E2 \
  --batch_size 16 \
  --mode test \
  --threshold 0.5 \
  --gpu_idx "$GPU" | tee /tmp/gdd_e2_v1_compat_check.log

if ! grep -q "61.84" /tmp/gdd_e2_v1_compat_check.log || ! grep -q "75.19" /tmp/gdd_e2_v1_compat_check.log; then
  echo "ERROR: GDD_E2 v1 compatibility regression! Expected bs=16 baseline mIoU=61.84 and Acc=75.19." >&2
  exit 1
fi

echo "================================================================"
echo "[3/3] Phase 0 Gate Passed (Unit + Smoke + GDD_E2 v1 Compat)"
echo "================================================================"
