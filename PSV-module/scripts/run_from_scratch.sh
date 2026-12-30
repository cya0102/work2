#!/usr/bin/env bash
set -euo pipefail

# End-to-end from-scratch training & evaluation pipeline for NCPS-VTG-R01.
# Run from the repository root: bash scripts/run_from_scratch.sh
#
# Environment overrides:
#   PYTHON=/data/chenyuan/environments/causalvtg/bin/python
#   DATASET=all       (all | charades | activitynet)
#   GPU_CH=1          (Charades GPU index, PCI_BUS_ID)
#   GPU_ANET=0        (ActivityNet GPU index, PCI_BUS_ID)
#   OUT_ROOT=work_dirs/r01_scratch
#   CHARADES_SEEDS="42 100 2026"
#   ANET_SEEDS="42 100"
#   REFIT_CLUSTERS=0  (set 1 to re-fit K-Means cluster centers before training)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=4

PYTHON="${PYTHON:-/data/chenyuan/environments/causalvtg/bin/python}"
DATASET="${DATASET:-all}"
GPU_CH="${GPU_CH:-1}"
GPU_ANET="${GPU_ANET:-0}"
OUT_ROOT="${OUT_ROOT:-work_dirs/r01_scratch}"
CHARADES_SEEDS="${CHARADES_SEEDS:-42 100 2026}"
ANET_SEEDS="${ANET_SEEDS:-42 100}"
REFIT_CLUSTERS="${REFIT_CLUSTERS:-0}"

CH_E2_CFG="configs/charades/ncps_r01_e2_train_sub_ep50_s30_k256.py"
CH_E4_CFG="configs/charades/ncps_r01_e4_full_ep50_s30_k256.py"
ANET_E4_CFG="configs/activitynet/ncps_r01_anet_e4_full_ep50_s30_k64.py"

if [ "$DATASET" != "all" ] && [ "$DATASET" != "charades" ] && [ "$DATASET" != "activitynet" ]; then
  echo "ERROR: Invalid DATASET='$DATASET' (expected all | charades | activitynet)" >&2
  exit 1
fi

echo "=== [NCPS-VTG-R01] DATASET=$DATASET | OUT_ROOT=$OUT_ROOT | GPU_CH=$GPU_CH | GPU_ANET=$GPU_ANET ==="

if [ "$REFIT_CLUSTERS" = "1" ]; then
  echo "=== Stage 0: Re-fitting train-only K-Means clusters ==="
  CUDA_VISIBLE_DEVICES="$GPU_CH" "$PYTHON" -Bu tools/fit_p0_clusters.py
fi

if [ "$DATASET" = "all" ] || [ "$DATASET" = "charades" ]; then
  echo "=== Stage 1: Train Charades E2 (train_sub, seed 42, 50 ep) ==="
  CUDA_VISIBLE_DEVICES="$GPU_CH" "$PYTHON" -Bu tools/launch.py \
    --config "$CH_E2_CFG" \
    --work_dir "$OUT_ROOT/ch_e2_s42" \
    --seed 42 --amp fp16

  echo "=== Stage 2: Eval Charades E2 s42 on dev_rf ==="
  CUDA_VISIBLE_DEVICES="$GPU_CH" "$PYTHON" -Bu tools/eval_ncps.py \
    --config "$CH_E2_CFG" \
    --checkpoint "$OUT_ROOT/ch_e2_s42/epoch_50.pth" \
    --split_path data/charades/charades_sta_dev_rf.jsonl \
    --out "$OUT_ROOT/eval_dev_ch_e2_s42"

  echo "=== Stage 3: Train NCPSSemanticHead & fit 6-dim calibration from scratch ==="
  "$PYTHON" -Bu tools/train_semantic_head.py \
    --train_jsonl data/charades/charades_sta_train_sub.jsonl \
    --dev_predictions "$OUT_ROOT/eval_dev_ch_e2_s42/predictions.json" \
    --features_dir features/Charades \
    --out_dir "$OUT_ROOT/semantic_head" \
    --seed 42

  echo "=== Stage 4 & 5: Train Charades E4 K256 (100% train, 50 ep) & single-checkpoint test eval ==="
  for S in $CHARADES_SEEDS; do
    echo "--- Charades E4 s${S}: train ---"
    CUDA_VISIBLE_DEVICES="$GPU_CH" "$PYTHON" -Bu tools/launch.py \
      --config "$CH_E4_CFG" \
      --work_dir "$OUT_ROOT/ch_e4_k256_s${S}" \
      --seed "$S" --amp fp16

    echo "--- Charades E4 s${S}: bundle single model.pth & eval test_rf (mode=enable, FP32) ---"
    CUDA_VISIBLE_DEVICES="$GPU_CH" "$PYTHON" -Bu tools/r01_eval_integrated.py \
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

  echo "=== Charades Summary ==="
  "$PYTHON" -Bu - "$OUT_ROOT" "$CHARADES_SEEDS" <<'PYEOF'
import json, sys
from pathlib import Path
import numpy as np

out_root = Path(sys.argv[1])
seeds = sys.argv[2].split()
keys = ("Acc", "R1@0.3", "R1@0.5", "R1@0.7", "mIoU")
summary = {"dataset": "Charades-STA-RF", "seeds": seeds, "per_seed": {}, "mean": {}}
for variant in ("base", "single"):
    rows = []
    for s in seeds:
        m = json.loads((out_root / f"integrated_charades_s{s}" / "metrics.json").read_text())
        vals = {k: float(m[variant][k]) for k in keys}
        summary["per_seed"].setdefault(s, {})[variant] = vals
        rows.append([vals[k] for k in keys])
    mean_vals = np.mean(rows, axis=0)
    summary["mean"][variant] = {k: float(mean_vals[i]) for i, k in enumerate(keys)}
    print(f"[Charades {variant:6s} mean] " + " | ".join(f"{k}={summary['mean'][variant][k]:.4f}" for k in keys))
(out_root / "summary_charades.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
PYEOF
fi

if [ "$DATASET" = "all" ] || [ "$DATASET" = "activitynet" ]; then
  echo "=== Stage 6: Train ActivityNet-RF E4 K64 (100% train, 50 ep) & eval (head OFF) ==="
  for S in $ANET_SEEDS; do
    echo "--- ActivityNet E4 K64 s${S}: train ---"
    CUDA_VISIBLE_DEVICES="$GPU_ANET" "$PYTHON" -Bu tools/launch.py \
      --config "$ANET_E4_CFG" \
      --work_dir "$OUT_ROOT/anet_e4_k64_s${S}" \
      --seed "$S" --amp fp16

    echo "--- ActivityNet E4 K64 s${S}: eval test_rf (mode=disable, FP32) ---"
    CUDA_VISIBLE_DEVICES="$GPU_ANET" "$PYTHON" -Bu tools/r01_eval_integrated.py \
      --mode disable \
      --config "$ANET_E4_CFG" \
      --base_checkpoint "$OUT_ROOT/anet_e4_k64_s${S}/epoch_50.pth" \
      --source_manifest "$OUT_ROOT/anet_e4_k64_s${S}/run_manifest.json" \
      --split_path data/activitynet/activitynet_test_rf.jsonl \
      --seed "$S" \
      --out "$OUT_ROOT/eval_test_anet_s${S}"
  done

  echo "=== ActivityNet Summary ==="
  "$PYTHON" -Bu - "$OUT_ROOT" "$ANET_SEEDS" <<'PYEOF'
import json, sys
from pathlib import Path
import numpy as np

out_root = Path(sys.argv[1])
seeds = sys.argv[2].split()
keys = ("Acc", "R1@0.3", "R1@0.5", "R1@0.7", "mIoU")
summary = {"dataset": "ActivityNet-RF", "seeds": seeds, "per_seed": {}, "mean": {}}
rows = []
for s in seeds:
    m = json.loads((out_root / f"eval_test_anet_s{s}" / "metrics.json").read_text())
    vals = {k: float(m["base"][k]) for k in keys}
    summary["per_seed"][s] = vals
    rows.append([vals[k] for k in keys])
mean_vals = np.mean(rows, axis=0)
summary["mean"] = {k: float(mean_vals[i]) for i, k in enumerate(keys)}
print("[ActivityNet base mean] " + " | ".join(f"{k}={summary['mean'][k]:.4f}" for k in keys))
(out_root / "summary_activitynet.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
PYEOF
fi

echo "=== [NCPS-VTG-R01] DATASET=$DATASET COMPLETE -> $OUT_ROOT ==="
