#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2

PYTHON="${PYTHON:-/data/chenyuan/environments/causalvtg/bin/python}"
OUT_ROOT="${OUT_ROOT:-work_dirs/r01_scratch}"
CH_E4_CFG="configs/charades/ncps_r01_e4_full_ep50_s30_k256.py"
CH_E2_CFG="configs/charades/ncps_r01_e2_train_sub_ep50_s30_k256.py"

echo "=== [EXTRA GPU 0] Charades-STA-RF E4 K256 (s7, s123) + E2 s2026 ==="
for S in 7 123; do
  echo "--- Charades E4 s${S}: train ---"
  "$PYTHON" -Bu tools/launch.py \
    --config "$CH_E4_CFG" \
    --work_dir "$OUT_ROOT/ch_e4_k256_s${S}" \
    --seed "$S" --amp fp16

  echo "--- Charades E4 s${S}: bundle single model.pth & eval test_rf (mode=enable, FP32) ---"
  "$PYTHON" -Bu tools/r01_eval_integrated.py \
    --mode enable \
    --config "$CH_E4_CFG" \
    --base_checkpoint "$OUT_ROOT/ch_e4_k256_s${S}/epoch_50.pth" \
    --head_pt "$OUT_ROOT/semantic_head/head.pt" \
    --cal_json "$OUT_ROOT/semantic_head/cal.json" \
    --source_manifest "$OUT_ROOT/ch_e4_k256_s${S}/run_manifest.json" \
    --split_path data/charades/charades_sta_test_rf.jsonl \
    --upstream_gt data/charades/charades_sta_test_rf.jsonl \
    --seed "$S" \
    --out "$OUT_ROOT/integrated_charades_s${S}"
done

echo "--- Charades E2 s2026: train ---"
"$PYTHON" -Bu tools/launch.py \
  --config "$CH_E2_CFG" \
  --work_dir "$OUT_ROOT/ch_e2_s2026" \
  --seed 2026 --amp fp16

echo "--- Charades E2 s2026: eval dev_rf ---"
"$PYTHON" -Bu tools/eval_ncps.py \
  --config "$CH_E2_CFG" \
  --checkpoint "$OUT_ROOT/ch_e2_s2026/epoch_50.pth" \
  --split_path data/charades/charades_sta_dev_rf.jsonl \
  --out "$OUT_ROOT/eval_dev_ch_e2_s2026"

echo "=== [EXTRA GPU 0] Extra Charades queue COMPLETE ==="
