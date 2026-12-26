# NCPS-VTG Supervisor QA Audit & Sign-Off Report

- **Date**: 2026-12-25
- **Repository**: `/data/chenyuan/videogrounding/work2/NCPS-VTG` (`mlvc107` / host `ping501g`)
- **Python**: `/data/chenyuan/environments/causalvtg/bin/python` (PyTorch `2.2.1+cu118`, `nncore 0.4.4`, `numpy 1.26.1`)
- **Status**: **GO FOR FORMAL 35-EPOCH RUNS** (9/9 pre-smoke gates PASS, 5/5 real-artifact gates PASS, $\lambda$ calibrated and locked, 1-epoch smoke + eval + compare PASS)

---

## 1. Static & Structural Audit

- **Zero dead hyperbolic/HCEM code in active NCPS-VTG code**:
  - `grep -rnE "hcem|lorentz|HyperbolicAdamW|hyperbolic|poincare|mobius|expmap|logmap" --include="*.py" .` returned only:
    - `models/ncps.py:3` (explanatory docstring noting zero hyperbolic/Lorentz/HCEM dependencies).
    - `tools/explain_wgv_s100_diff.py:40` (isolated read-only subprocess importing `WGV-VTG`'s `models.hcem.decode_and_clip_spans` strictly for the historical `s100` audit).
  - No `hcem.py`, `lorentz.py`, or `HyperbolicAdamW` exists in `NCPS-VTG`.
- **Reference repos strictly untouched**:
  - `/data/chenyuan/videogrounding/work2/CausalVTG-main`: no files modified (`find ... -mmin -60` empty).
  - `/data/chenyuan/videogrounding/work2/WGV-VTG`: no files modified (`find ... -mmin -60` empty).
- **Clean diff vs `CausalVTG-main/models`**:
  - Modified: `__init__.py`, `blocks.py`, `CausalAdapter.py`, `loss.py`, `new_vtg.py`; added: `ncps.py`; untouched: `generator.py`.
- **`nncore` hook & `EvalHook` key compatibility**:
  - `Engine.register_hook(hook, before=None, overwrite=True, **kwargs)` accepts `Hook` instances directly; `tools/launch.py` registers `NegTraceHook(trace_path)` cleanly.
  - All `EvalHook` keys match `datasets/eval/openset_eval.py:eval_openset_brief`. Moved FPR metric `dev@TPR80_g_FPR80` from `high_keys` to `low_keys` in all three `configs/charades/ncps_*.py` configs (lower FPR is better).
- **Critical multi-GPU device-order catch**:
  - On `mlvc107`, default CUDA ordering (`FASTEST_FIRST`) maps `CUDA_VISIBLE_DEVICES=1` to **NVIDIA TITAN RTX** (`nvidia-smi` GPU 0).
  - `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1` correctly maps logical device 0 to **NVIDIA GeForce RTX 3090** (`nvidia-smi` GPU 1).
  - Both GPUs were completely idle (0% util; 98 MiB / 15 MiB) during calibration and smoke runs. All formal run commands in Section 6 enforce `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1`.

---

## 2. Bugs Found & Fixed During QA Audit

All issues were clean, minimal, surgical fixes (re-verified end-to-end):

1. **`models/loss.py` (`SampledNCELoss.forward`) — NaN gradient poisoning from `LogSoftmaxBackward0`** *(caught by Gate 15)*:
   - `i_sim + torch.where(loss_msk > 0, 0.0, -inf)` followed by `F.log_softmax(j_sim, dim=1)[pos_clip, batch_inds]` allowed all-`-inf` padded/masked columns to enter `LogSoftmaxBackward0`, producing **NaN gradients in 72/72 parameters** even while `loss_sal` value itself remained finite (`0.043237`).
   - **Fix**: `i_sim = i_sim.masked_fill(loss_msk <= 0, float("-inf"))`, initialize `loss = (video_emb.sum() + query_emb.sum()) * 0.0`, and select only valid/active rows (`row_valid`, `j_sim_sel = i_sim.t()[pos_clip]` + `col_valid`) **before** calling `F.log_softmax`.
2. **`models/CausalAdapter.py` (`CausalAdapter.forward`) — Eval-mode EMA buffer mutation** *(caught by Gates 01 & 02)*:
   - `if mode == "train":` updated `video_memory`/`query_memory` EMA buffers in-place even when `model.eval()` was set, breaking deterministic eval-mode invariance (`loss_diff=2.012e-05`, `grad_diff=8.461e-05`).
   - **Fix**: Guard with `if mode == "train" and self.training:`. Subsequent Gate 01/02 loss and grad diffs dropped to **`0.00e+00`**.
3. **`models/ncps.py` (`compute_negative_peak_loss`) — Asymmetric tied-peak subgradient** *(caught by Gate 15)*:
   - PyTorch `.max(dim=1)` placed 100% of the subgradient on the first tied index (`[0.8808, 0.0, 0.0, 0.0]`).
   - **Fix**: Forward value remains exact `p_max`, backward distributes gradient uniformly across all valid tied maxima via `tie_w = is_max.float() / is_max.float().sum(dim=1, keepdim=True).clamp(min=1.0)`.
4. **`datasets/eval/openset_eval.py` (`calibrate_fpr_threshold` & `build_shared_word_proxy_mask`)** *(caught by Gate 04)*:
   - Changed `if strict_budget ...:` to `while strict_budget ...:` (with `break` on `nextafter` fallback) so ties at the quantile boundary strictly enforce empirical calibration FPR `<= alpha`.
   - Used `r.get('qid', i)` defensively in `build_shared_word_proxy_mask`.
5. **`configs/charades/ncps_{baseline,lpeak,allvalid}_ep35.py`**:
   - Locked calibrated `loss_peak_weight=0.1` in `ncps_lpeak_ep35.py` and `ncps_allvalid_ep35.py` (with justification comment).
   - Moved `dev@TPR80_g_FPR80` from `high_keys` to `low_keys`.
6. **`tools/test_ncps_suite.py` (test-harness fixes)**:
   - Used `isinstance(v, DataContainer)` instead of `hasattr(v, "data")` (which mistakenly sliced raw `torch.Tensor` `no_answer` from `[B]` to scalar).
   - Passed output directory (not `.json` path) to `eval_ncps.py --out` in Gate 03.
   - Added `qid` to synthetic `proxy_rows` in Gate 04.
   - Seeded `random.seed(args.seed)` per variant in Gate 05 before dataset read (since `bind_saliency` samples `pos_clip` for positive items).
   - Updated Gate 07 to check actual richer manifest schema (`config_path` + `config_sha256` + `source_sha256s` + `data_sha256s` + `checkpoints` + `status`).
   - Flattened nested `neg_meta` / `peak_diag` dicts in Gate 16 when reading `neg_trace.jsonl`.

---

## 3. Gate-by-Gate Verification Table

| Item / Gate | Status | Measured Evidence |
| --- | --- | --- |
| **01** (Invalid candidate isolation / loss mask) | **PASS** (fresh + real) | `raw_invalid_hits=0 leak_diff=0.0e+00 syn_loss_diff=0.00e+00 real=(T=29 vs 32 loss_diff=0.00e+00 grad_diff=0.00e+00) zero_pos_reg=0.0(grad_ok)` |
| **02** (Batch-padding forward/loss/grad invariance) | **PASS** (fresh + real) | Fresh: `lens=10 max_fw_diff=3.25e-06 loss_grad_diff=0.00e+00 train_finite=OK`; Real `smoke_m_s42`: `max_fw_diff=2.86e-06 loss_grad_diff=0.00e+00` |
| **03** (Unified decoding & `eval_ncps.py` parity) | **PASS** (fresh + real) | Fresh: `n=64 max_span_d=0.0e+00 max_iou_d=1.4e-17 max_g_d=0.0e+00 max_p_d=0.0e+00`; Real `smoke_m_s42`: all `0.0e+00`; Real `smoke_b_s42`: `max_iou_d=2.2e-16`, rest `0.0e+00` |
| **04** (Open-set eval math, folds, `strict_budget`) | **PASS** | `ge_thresh=OK fold_iso=OK strict_budget_ties=OK empty_pos_neg=OK proxy=OK unified=OK` |
| **05** (`no_answer` decoupling & degenerate batches) | **PASS** | `targets/loss/eval=BIT_EXACT(0.001 vs 12.3-19.7 vs []) degen_batches=FINITE` |
| **06** (Split integrity & video disjointness) | **PASS** | `train=4802v/11160q dev=534v/2488q test=1035v/3720q vid_ov=0 sha256=OK shared_norm_queries(tr-dev=375, tr-test=499, dev-test=189)` |
| **07** (No-overwrite guard & `run_manifest.json`) | **PASS** (fresh + real) | `no_overwrite_rc=1 manifest_keys=17 src=35 data=4 ckpts=1` |
| **15** (`L_peak` exact semantics & gradient isolation) | **PASS** | `lam0_loss_d=0.0e+00 lam0_grad_d=0.0e+00 iso=OK invalid_1e6=OK zero_valid=OK all_conflict=0.0 tie_split=OK all_valid_mean=OK` |
| **16** (Trace diagnostics & $\lambda$ calibration) | **PASS** (fresh + real) | `fields=16/16 in_mem=OK jsonl_lines=175`; calibrated `loss_peak_weight=0.1` (`coord_head` grad `0.0` FP32 & AMP) |
| **17–19** (Paired comparison / bootstrap / matrix CLI) | **PASS** (verified on smoke) | `tools/compare_matrix.py` ran cleanly (2000× video-clustered & query-grouped bootstrap, `0` degenerate resamples) |
| **22** (`all_valid_mean` control config) | **READY** | `configs/charades/ncps_allvalid_ep35.py` matches `ncps_lpeak_ep35.py` except `neg_peak_mode='all_valid_mean'`; locked `loss_peak_weight=0.1` |
| **23** (Frozen-threshold `test_rf` eval CLI) | **READY** | `tools/eval_ncps.py` supports `--save_thresholds` and `--apply_thresholds` |
| **24** (Static audit & clean reference repos) | **PASS** | Zero dead hyperbolic/HCEM code; `CausalVTG-main` & `WGV-VTG` untouched |

---

## 4. Item 03: Read-Only WGV-VTG `s100` Discrepancy Audit

Artifact: `work_dirs/audit_wgv_s100_diff.json` (read-only FP32 eval of `WGV-VTG/work_dirs/clean_bb35_s100/epoch_35.pth`, `total=2488, pos=1244`).

| Eval Path | Pre@0.5 | Pre@0.7 |
| --- | --- | --- |
| `metrics.json` (ep35) | `69.53%` | `50.72%` |
| `eval_with_round` (`u=0.1`) | `69.53%` (`865/1244`) | `50.72%` (`631/1244`) |
| `eval_no_round` | `69.69%` (`867/1244`) | `50.64%` (`630/1244`) |
| `confirm_recomputed` | `69.61%` (`866/1244`) | `50.40%` (`627/1244`) |
| `confirm_saved` (`s42 A0`) | `69.61%` (`866/1244`) | `50.40%` (`627/1244`) |

- Top-1 candidate index mismatch (`eval` vs `confirm`): **`all=0, pos=0`**.
- Saved vs recomputed `confirm`: `idx_diff=0, max_span_diff=7.629e-06`.
- Total hit-status flips between `eval_with_round` and `confirm_saved`: **9 samples**:
  - **`unit_round_0.1` (6 samples)**: `YV521:489`, `GIC6A:729`, `X42YA:4189`, `NTW37:10120`, `HYR9Q:10252`, `PVVQS:11553` (rounding + boundary threshold edge).
  - **`decode_clip(clamp_order_or_valid_len)` (3 samples)**: `29T54:8396`, `NTW37:10118`, `NTW37:10119` (clamping to integer valid length vs raw video duration).

---

## 5. Item 16: $\lambda$ Calibration Summary

Artifact: `work_dirs/lambda_calibration.json` (`16` batches × `64`, `seed=42`, `configs/charades/ncps_lpeak_ep35.py`).

| Precision | `coord_head` peak grad | `ratio_peak_over_cls` (mean / med / p90) | Raw $\lambda$ (15%–20%) | Snapped $\lambda$ |
| --- | --- | --- | --- | --- |
| **FP32** | `0.0` (verified) | `2.1991 / 2.1934 / 2.2470` | `0.0684 – 0.0912` (mid `0.0798`) | **`0.1`** |
| **AMP fp16** | `0.0` (verified) | `2.2366 / 2.2400 / 2.2726` | `0.0670 – 0.0893` (mid `0.0781`) | **`0.1`** |

- Both precisions agree within `~1.7%` with zero degeneracy/explosion and exact `0.0` gradient leakage into `coord_head`.
- Locked `loss_peak_weight=0.1` (~22% effective gradient ratio relative to `L_cls`) in both `configs/charades/ncps_lpeak_ep35.py` and `configs/charades/ncps_allvalid_ep35.py`.

---

## 6. 1-Epoch Smoke Verification *(SMOKE-ONLY — NOT Formal 35-Epoch Results!)*

> **WARNING**: The numbers below are strictly from 1-epoch (`--max_epochs 1`, `seed=42`) pipeline smoke tests to verify end-to-end training, manifest hashing, trace logging, evaluation, and paired bootstrap tooling. They MUST NOT be reported or interpreted as model performance results.

- **Training runs** (`~162–175 ms/it`, `~39–48 s/epoch`, AMP `fp16`, scale steady at `65536.0000`, zero NaN/Inf):
  - `work_dirs/smoke_b_s42`: `loss` `0.3370 -> 0.2647`, `grad_norm` `1.1800 -> 0.2597`, `9271 MiB`, `run_manifest.json` (`35` source + `4` data + `1` ckpt SHA256s), `neg_trace.jsonl` (`175` lines).
  - `work_dirs/smoke_m_s42`: `loss` `0.3954 -> 0.2967`, `loss_peak` `0.0581 -> 0.0267`, `grad_norm` `1.3992 -> 0.2701`, `11149 MiB`, `run_manifest.json` (`35` source + `4` data + `1` ckpt SHA256s), `neg_trace.jsonl` (`175/175` `peak_diag` records, `min_n_active=48`, `max_n_active=128`; `win_scale_counts` shifted from `{'1':92,'2':27,'4':5,'8':4}` at iter 1 to `{'1':0,'2':35,'4':1,'8':12}` at iter 175).
  - Note: Validation was skipped during `--max_epochs 1` because `validation=dict(interval=35)`.
- **Smoke evaluation** (`tools/eval_ncps.py`, FP32, `2488` dev rows):
  - `smoke_eval_b_s42` (`gp`): `AUROC=0.4950`, `Pre@0.5=0.2926`, `OOF@FPR15 E2E@0.5=0.0426`, `FPR=0.1487`.
  - `smoke_eval_m_s42` (`gp`): `AUROC=0.4969`, `Pre@0.5=0.1744`, `OOF@FPR15 E2E@0.5=0.0322`, `FPR=0.1495` (compare_matrix) / `0.1503` (eval_ncps).
- **Smoke comparison** (`work_dirs/smoke_compare/deliverable_table.md`, 2000× bootstrap, `0` degenerate):
  - `M3-B0 OOF_E2E50`: `-1.05 pp` (`video CI [-2.54, +0.56]`, `p=0.2450`; `query CI [-2.41, +0.46]`, `p=0.1960`).

---

## 7. Formal 35-Epoch Runbook (Copy-Pasteable Commands — RTX 3090 Only)

All commands enforce `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1` (explicitly selects **NVIDIA GeForce RTX 3090**, never GPU 0 TITAN RTX).

```bash
cd /data/chenyuan/videogrounding/work2/NCPS-VTG
PY=/data/chenyuan/environments/causalvtg/bin/python
GPU="CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1"

# 1. Verify RTX 3090 binding first
env $GPU $PY -c "import torch; print(torch.cuda.get_device_name(0))"

# 2. Core 6-run paired 35-epoch matrix: B0 (baseline) & M3 (L_peak), seeds {42, 100, 2026}
for SEED in 42 100 2026; do
  PYTHONPATH=. env $GPU $PY -u tools/launch.py \
    --config configs/charades/ncps_baseline_ep35.py \
    --work_dir work_dirs/formal_b0_s${SEED} \
    --seed ${SEED}

  PYTHONPATH=. env $GPU $PY -u tools/launch.py \
    --config configs/charades/ncps_lpeak_ep35.py \
    --work_dir work_dirs/formal_m3_s${SEED} \
    --seed ${SEED}
done

# 3. Item 22 control: B2 (all_valid_mean), seeds {42, 100, 2026}
for SEED in 42 100 2026; do
  PYTHONPATH=. env $GPU $PY -u tools/launch.py \
    --config configs/charades/ncps_allvalid_ep35.py \
    --work_dir work_dirs/formal_b2_allvalid_s${SEED} \
    --seed ${SEED}
done

# 4. Unified FP32 evaluation on dev_rf (saving frozen thresholds for Item 23 test_rf)
for SEED in 42 100 2026; do
  PYTHONPATH=. env $GPU $PY -u tools/eval_ncps.py \
    --config configs/charades/ncps_baseline_ep35.py \
    --checkpoint work_dirs/formal_b0_s${SEED}/epoch_35.pth \
    --split_path data/charades/charades_sta_dev_rf.jsonl \
    --save_thresholds work_dirs/formal_eval_dev_b0_s${SEED}/thresholds.json \
    --strict_budget \
    --out work_dirs/formal_eval_dev_b0_s${SEED}

  PYTHONPATH=. env $GPU $PY -u tools/eval_ncps.py \
    --config configs/charades/ncps_lpeak_ep35.py \
    --checkpoint work_dirs/formal_m3_s${SEED}/epoch_35.pth \
    --split_path data/charades/charades_sta_dev_rf.jsonl \
    --save_thresholds work_dirs/formal_eval_dev_m3_s${SEED}/thresholds.json \
    --strict_budget \
    --out work_dirs/formal_eval_dev_m3_s${SEED}

  PYTHONPATH=. env $GPU $PY -u tools/eval_ncps.py \
    --config configs/charades/ncps_allvalid_ep35.py \
    --checkpoint work_dirs/formal_b2_allvalid_s${SEED}/epoch_35.pth \
    --split_path data/charades/charades_sta_dev_rf.jsonl \
    --save_thresholds work_dirs/formal_eval_dev_b2_s${SEED}/thresholds.json \
    --strict_budget \
    --out work_dirs/formal_eval_dev_b2_s${SEED}
done

# 5. Paired cluster bootstrap comparison on dev_rf (B0, B2, M3 across 3 seeds)
PYTHONPATH=. CUDA_VISIBLE_DEVICES="" $PY -u tools/compare_matrix.py \
  --B0 work_dirs/formal_eval_dev_b0_s42/predictions.json work_dirs/formal_eval_dev_b0_s100/predictions.json work_dirs/formal_eval_dev_b0_s2026/predictions.json \
  --B2 work_dirs/formal_eval_dev_b2_s42/predictions.json work_dirs/formal_eval_dev_b2_s100/predictions.json work_dirs/formal_eval_dev_b2_s2026/predictions.json \
  --M3 work_dirs/formal_eval_dev_m3_s42/predictions.json work_dirs/formal_eval_dev_m3_s100/predictions.json work_dirs/formal_eval_dev_m3_s2026/predictions.json \
  --seeds 42 100 2026 \
  --n_boot 2000 \
  --strict_budget \
  --out work_dirs/formal_compare_dev

# 6. Item 23: SINGLE locked evaluation on test_rf using frozen dev thresholds (run ONLY after locking decision on dev_rf!)
for SEED in 42 100 2026; do
  PYTHONPATH=. env $GPU $PY -u tools/eval_ncps.py \
    --config configs/charades/ncps_baseline_ep35.py \
    --checkpoint work_dirs/formal_b0_s${SEED}/epoch_35.pth \
    --split_path data/charades/charades_sta_test_rf.jsonl \
    --apply_thresholds work_dirs/formal_eval_dev_b0_s${SEED}/thresholds.json \
    --strict_budget \
    --out work_dirs/formal_eval_test_b0_s${SEED}

  PYTHONPATH=. env $GPU $PY -u tools/eval_ncps.py \
    --config configs/charades/ncps_lpeak_ep35.py \
    --checkpoint work_dirs/formal_m3_s${SEED}/epoch_35.pth \
    --split_path data/charades/charades_sta_test_rf.jsonl \
    --apply_thresholds work_dirs/formal_eval_dev_m3_s${SEED}/thresholds.json \
    --strict_budget \
    --out work_dirs/formal_eval_test_m3_s${SEED}

  PYTHONPATH=. env $GPU $PY -u tools/eval_ncps.py \
    --config configs/charades/ncps_allvalid_ep35.py \
    --checkpoint work_dirs/formal_b2_allvalid_s${SEED}/epoch_35.pth \
    --split_path data/charades/charades_sta_test_rf.jsonl \
    --apply_thresholds work_dirs/formal_eval_dev_b2_s${SEED}/thresholds.json \
    --strict_budget \
    --out work_dirs/formal_eval_test_b2_s${SEED}
done

PYTHONPATH=. CUDA_VISIBLE_DEVICES="" $PY -u tools/compare_matrix.py \
  --B0 work_dirs/formal_eval_test_b0_s42/predictions.json work_dirs/formal_eval_test_b0_s100/predictions.json work_dirs/formal_eval_test_b0_s2026/predictions.json \
  --B2 work_dirs/formal_eval_test_b2_s42/predictions.json work_dirs/formal_eval_test_b2_s100/predictions.json work_dirs/formal_eval_test_b2_s2026/predictions.json \
  --M3 work_dirs/formal_eval_test_m3_s42/predictions.json work_dirs/formal_eval_test_m3_s100/predictions.json work_dirs/formal_eval_test_m3_s2026/predictions.json \
  --seeds 42 100 2026 \
  --n_boot 2000 \
  --strict_budget \
  --out work_dirs/formal_compare_test
```
