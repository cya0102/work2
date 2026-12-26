# NCPS-VTG: Negative-video Candidate Peak Supervision for CausalVTG

`NCPS-VTG` is the clean, verified Module 1 workspace built on top of `CausalVTG-main` for open-set Video Temporal Grounding (Charades-STA RF).

Reference directories `/data/chenyuan/videogrounding/work2/CausalVTG-main` and `/data/chenyuan/videogrounding/work2/WGV-VTG` are strictly **read-only**.

## Summary of Changes vs `CausalVTG-main`

| Item | Area | Change |
| --- | --- | --- |
| 01 | Regression masking | `BundleLoss.loss_reg` intersects `positive_reg_mask` with valid pyramid mask `pymid_msk` and `has_answer`, preventing invalid boundary padding points at `stride=4/8` from leaking into `loss_reg`. Zero-positive batches return finite `0.0` (gradient-connected). |
| 02 | Batch/padding/order invariance | `CausalAdapter`, `ConvPyramid`, and `ConvHead` apply explicit validity masks with FP32 autocast guards (`_fp32_autocast_guard`) and `masked_mean_pool`, ensuring invariance across lengths, batch sizes, padding, and order. |
| 03 | Unified decode & evaluation | `decode_candidates_unified` serves as the single decoding path shared by `NewVTG` (`mode="val"`) and `tools/eval_ncps.py`, exposing `top1_span`, `top1_cand_idx`, `n_valid_cands`, `g_logit`, `p_logit`, and `gp_logit`. |
| 04 | Open-set evaluation | `datasets/eval/openset_eval.py` enforces strict `score >= threshold` acceptance, deterministic video-grouped 5-fold splits (`assign_video_folds`), `dev@TPR80`, `OOF@TPR80`, `OOF@FPR{alpha}` (with `strict_budget` tie handling), `OOF@bestPair`, `eval_frozen_threshold`, and shared-word proxy probes. |
| 05 | `no_answer` decoupling | `no_answer` status is decoupled from legacy dummy `relevant_windows=[[0.0, 0.001]]`; mutating negative dummy windows to `[[12.3, 19.7]]` or `[]` yields bit-exact targets, losses, and eval metrics. |
| 06 | Data & cluster provenance | Strict `train_sub` / `dev_rf` / `test_rf` video disjointness (0 pairwise overlap) and `train_sub`-only K-Means clusters (4,802 videos, 11,160 queries): `charades_sta_train_sub.jsonl` (`8d86f9cc30eb03bf`), `cluster_videoclip_256.npz` (`5d2e17d1efa681d7`), `cluster_llama_text_256.npz` (`6118c1e0c37a4753`). |
| 07 | Safe launcher & manifest | `tools/launch.py` refuses to overwrite an existing `--work_dir` without `--resume`, supports `--max_epochs`, and writes `run_manifest.json` and `neg_trace.jsonl`. |
| 15 | `L_peak` (`NCPS`) | `compute_negative_peak_loss` supervises the peak valid candidate logit on conflict-filtered negative videos (`shift` + `hard`, weighted `0.5`/`0.5`). `lambda=0` guarantees exact parity with `enable_neg_peak=False`; `lambda>0` updates `class_head`/`pyramid`/`adapter` with strictly zero gradient on `coord_head`, `coef`, and `contrastive_head`. |
| 16 | Negative trace diagnostics | `model.last_neg_meta` and `model.loss.last_peak_diag` record conflict-blocking counts, duplicate rates, winning pyramid scales, `p_neg` quantiles (`p50`, `p90`, `max`), and active/total pair counts. |
| 17–19 | Calibration & paired matrix | Standardized $\lambda$ calibration (`tools/calibrate_lambda.py`), unified checkpoint eval (`tools/eval_ncps.py`), and paired 35-epoch comparison (`tools/compare_matrix.py`) across `B0` (baseline) and `M3` (`L_peak`) on seeds `{42, 100, 2026}`. |
| 22 | Control ablation | `neg_peak_mode='all_valid_mean'` (`configs/charades/ncps_allvalid_ep35.py`) averages `softplus` over all valid negative candidates as a post-gate control against peak-only supervision. |
| 23–24 | Verification & audit | 9-gate automated suite (`tools/test_ncps_suite.py`) and read-only WGV `s100` discrepancy auditor (`tools/explain_wgv_s100_diff.py`). |

### Explicitly Retired (Not Present in `NCPS-VTG`)

- Hyperbolic / Lorentz geometry and `HyperbolicAdamW`
- `HCEM` / `WindowGroundedHCEM` / `IntegralSpanRoIExtractor`
- Frozen post-hoc verifier stage (`run_wgv_confirm.py`)

## Directory Layout

```text
NCPS-VTG/
├── configs/charades/
│   ├── ncps_baseline_ep35.py     # B0: clean baseline (enable_neg_peak=False, loss_peak_weight=0.0)
│   ├── ncps_lpeak_ep35.py        # M3: L_peak (mode='peak', calibrate lambda before formal matrix)
│   └── ncps_allvalid_ep35.py     # Item 22 control (mode='all_valid_mean')
├── data/charades/
│   ├── charades_sta_train_sub.jsonl
│   ├── charades_sta_dev_rf.jsonl
│   ├── charades_sta_test_rf.jsonl
│   └── clusters_train_sub/
│       ├── cluster_videoclip_256.npz
│       └── cluster_llama_text_256.npz
├── datasets/
│   ├── new_grounding.py
│   └── eval/
│       ├── evaluation.py
│       └── openset_eval.py
├── models/
│   ├── blocks.py
│   ├── CausalAdapter.py
│   ├── generator.py
│   ├── loss.py                   # BundleLoss with valid-mask reg + L_peak
│   ├── ncps.py                   # Unified pool/conflict/decode/L_peak helpers
│   └── new_vtg.py                # NewVTG with class-only negative pass & last_neg_meta
└── tools/
    ├── launch.py                 # Safe trainer launcher (no-overwrite guard, manifest, neg_trace)
    ├── eval_ncps.py              # Unified evaluator (--save_thresholds / --apply_thresholds)
    ├── calibrate_lambda.py       # Short-run lambda calibration helper
    ├── compare_matrix.py         # Paired B0 vs M3 comparison & bootstrap summary
    ├── test_ncps_suite.py        # 9-gate automated verification suite (01-07, 15, 16)
    └── explain_wgv_s100_diff.py  # Read-only WGV-VTG s100 Pre@0.5/0.7 discrepancy audit
```

## Key Commands

All commands assume:

```bash
cd /data/chenyuan/videogrounding/work2/NCPS-VTG
PY=/data/chenyuan/environments/causalvtg/bin/python
```

### 1. Run the 9-Gate Verification Suite

```bash
# Pre-smoke (fresh deterministic model)
CUDA_VISIBLE_DEVICES=1 $PY tools/test_ncps_suite.py

# Subset or post-smoke (with trained checkpoint, manifest, and trace)
CUDA_VISIBLE_DEVICES=1 $PY tools/test_ncps_suite.py \
  --gates 01 02 03 04 05 06 07 15 16 \
  --checkpoint work_dirs/ncps_lpeak_s42/epoch_35.pth \
  --manifest work_dirs/ncps_lpeak_s42/run_manifest.json \
  --neg_trace work_dirs/ncps_lpeak_s42/neg_trace.jsonl
```

### 2. Read-Only WGV-VTG `s100` Discrepancy Audit

```bash
CUDA_VISIBLE_DEVICES=1 $PY tools/explain_wgv_s100_diff.py \
  --out work_dirs/audits/wgv_s100_diff.json
```

### 3. $\lambda$ Calibration (`tools/calibrate_lambda.py`)

```bash
CUDA_VISIBLE_DEVICES=1 $PY tools/calibrate_lambda.py \
  --config configs/charades/ncps_lpeak_ep35.py \
  --work_dir work_dirs/calib_lambda
```

### 4. Formal 6-Run Paired 35-Epoch Matrix (`B0` vs `M3`, seeds `{42, 100, 2026}`, GPU 1)

```bash
for SEED in 42 100 2026; do
  # B0: clean baseline
  CUDA_VISIBLE_DEVICES=1 $PY tools/launch.py \
    --config configs/charades/ncps_baseline_ep35.py \
    --seed $SEED \
    --work_dir work_dirs/matrix_b0_s${SEED}

  CUDA_VISIBLE_DEVICES=1 $PY tools/eval_ncps.py \
    --config configs/charades/ncps_baseline_ep35.py \
    --checkpoint work_dirs/matrix_b0_s${SEED}/epoch_35.pth \
    --split_path data/charades/charades_sta_dev_rf.jsonl \
    --save_thresholds work_dirs/matrix_b0_s${SEED}/dev_thresholds.json \
    --out work_dirs/matrix_b0_s${SEED}/eval_dev.json \
    --batch_size 64

  # M3: L_peak (mode='peak')
  CUDA_VISIBLE_DEVICES=1 $PY tools/launch.py \
    --config configs/charades/ncps_lpeak_ep35.py \
    --seed $SEED \
    --work_dir work_dirs/matrix_m3_s${SEED}

  CUDA_VISIBLE_DEVICES=1 $PY tools/eval_ncps.py \
    --config configs/charades/ncps_lpeak_ep35.py \
    --checkpoint work_dirs/matrix_m3_s${SEED}/epoch_35.pth \
    --split_path data/charades/charades_sta_dev_rf.jsonl \
    --save_thresholds work_dirs/matrix_m3_s${SEED}/dev_thresholds.json \
    --out work_dirs/matrix_m3_s${SEED}/eval_dev.json \
    --batch_size 64
done

# Paired comparison summary
$PY tools/compare_matrix.py \
  --b0 work_dirs/matrix_b0_s42/eval_dev.json work_dirs/matrix_b0_s100/eval_dev.json work_dirs/matrix_b0_s2026/eval_dev.json \
  --m3 work_dirs/matrix_m3_s42/eval_dev.json work_dirs/matrix_m3_s100/eval_dev.json work_dirs/matrix_m3_s2026/eval_dev.json \
  --out work_dirs/matrix_compare_dev.json
```

Apply frozen dev thresholds to `test_rf` only after locking hyperparameters:

```bash
CUDA_VISIBLE_DEVICES=1 $PY tools/eval_ncps.py \
  --config configs/charades/ncps_lpeak_ep35.py \
  --checkpoint work_dirs/matrix_m3_s42/epoch_35.pth \
  --split_path data/charades/charades_sta_test_rf.jsonl \
  --apply_thresholds work_dirs/matrix_m3_s42/dev_thresholds.json \
  --out work_dirs/matrix_m3_s42/eval_test.json \
  --batch_size 64
```

### 5. Post-Gate Item 22 Control (`mode='all_valid_mean'`)

```bash
CUDA_VISIBLE_DEVICES=1 $PY tools/launch.py \
  --config configs/charades/ncps_allvalid_ep35.py \
  --seed 42 \
  --work_dir work_dirs/ctrl_allvalid_s42

CUDA_VISIBLE_DEVICES=1 $PY tools/eval_ncps.py \
  --config configs/charades/ncps_allvalid_ep35.py \
  --checkpoint work_dirs/ctrl_allvalid_s42/epoch_35.pth \
  --split_path data/charades/charades_sta_dev_rf.jsonl \
  --out work_dirs/ctrl_allvalid_s42/eval_dev.json \
  --batch_size 64
```
