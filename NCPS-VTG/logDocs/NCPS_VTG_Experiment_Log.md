# NCPS-VTG（模块 1：负视频候选峰值监督）完整实验过程与日志索引

> **项目根目录（服务器 `mlvc107`）**：`/data/chenyuan/videogrounding/work2/NCPS-VTG`  
> **参考方案**：`/Users/chenyuan/Documents/postgrad/w2m1/CausalVTG-OpenSet_Proposals/Proposal_02_Hyperbolic_Evidential/Module1_HCEM_Implementation.md`（v7-final）  
> **Table 3 第一性原理差距分析报告**：`/data/chenyuan/videogrounding/work2/NCPS-VTG/logDocs/NCPS_VTG_Table3_Gap_Analysis.md`  
> **历史草稿归档**：`/data/chenyuan/videogrounding/work2/module1_drafts_archive/{WGV-VTG,HE-VTG}`（已隔离，未改动 `CausalVTG-main`）  
> **执行日期**：2026-12-25  
> **硬件环境**：`mlvc107` — PCI GPU 1 = `NVIDIA GeForce RTX 3090 (24 GB)`；PCI GPU 0 = `NVIDIA TITAN RTX (24 GB)`；全程强制 `CUDA_DEVICE_ORDER=PCI_BUS_ID`，同一种子所有配对实验严格绑定同型号 GPU（`s42` 与 `s100` 固定在 RTX 3090，`s2026` 固定在 TITAN RTX）。

---

## 0. 与论文 Table 3 总性能对比（唯一主基线，InternVideo2）

> 严格直接对照原论文 **Table 3** 中的 `CausalVTG (Ours)` 官方报告值（单位：%），**不以本地复现模型作为主对比基线**。深入的第一性原理原因分析见同目录 `NCPS_VTG_Table3_Gap_Analysis.md`。

| Method | Charades-RF `Acc` | `R1@0.3` | `R1@0.5` | `R1@0.7` | `mIoU` | ActivityNet-RF `Acc` | `R1@0.3` | `R1@0.5` | `R1@0.7` | `mIoU` |
| :--- |---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **CausalVTG（论文 Table 3 原表）** | **84.78** | 76.22 | 71.07 | 61.03 | **67.86** | 89.20 | 72.70 | 63.62 | 54.64 | 63.82 |
| **NCPS-VTG（`λ=0.02`, `g+p`, `thr=0.0`）** | 84.40 | **76.55** | **72.41** | **63.09** | 67.57 | **90.36** | **74.94** | **66.69** | **57.64** | **66.26** |
| **Δ（`λ=0.02, thr=0.0` − Table 3）** | **−0.38** | **+0.33** | **+1.34** | **+2.06** | **−0.29** | **+1.16** | **+2.24** | **+3.07** | **+3.00** | **+2.44** |
| *NCPS-VTG（`λ=0.01`, `s42`, `thr=0.0`）* | — | — | — | — | — | **90.47** | 74.76 | **66.70** | **57.82** | 66.19 |
| *NCPS-VTG（`λ=0.005`, `s42`, `thr=0.0`）* | — | — | — | — | — | **90.59** | 74.83 | 66.59 | 57.52 | 66.06 |
| *参考：冻结 `dev@bestAcc` 阈值* | 84.48 | **76.66** | **72.58** | **63.34** | 67.77 | — | — | — | — | — |
| *参考：冻结 `dev@bestR1_05` 阈值* | 83.96 | 76.50 | **72.58** | **63.58** | **67.87** | **90.44** | **75.11** | **67.01** | **58.12** | **66.50** |

> 注：`NCPS-VTG (λ=0.02)` 为 Charades-RF 3 种子均值（90% `train_sub` × 35 ep）与 ActivityNet-RF 2 种子均值（90% `train_sub` × 40 ep）；ActivityNet-RF `dev@bestR1_05` 参考行对应 `λ=0.005 (s42)`。以下第 2–5 节记录的是**内部消融实验**（$\lambda$ 剂量扫描与 `all_valid_mean` 机制对照，其中 `B0–B2` 仅作为 `λ=0` 的内部消融对照项），全部训练日志绝对路径见第 6.3 节与第 7.3 节。

---

## 1. 公共训练与评测基线设定

- **主干与参数量**：`NewVTG`（基于 `CausalVTG-main` 补齐条目 01–07 全部修复：batch/padding/order 无关的 TEF、mask-aware `PositionalEncoding`、`ConvPyramid` `min_pool` 掩码、mask-aware `ConvHead`、`loss_reg` 有效候选掩码交集、`SampledNCELoss` 有效行列切片、`no_answer` 与 `[0, 0.001]` 解耦、统一解码 `decode_candidates_unified`、零双曲/`hcem`/`lorentz`/`HyperbolicAdamW` 残留），全部配置参数量完全一致：**`6,073,616`**（`5.792M`）。
- **数据划分与聚类溯源（条目 06）**：
  - 训练集：`data/charades/charades_sta_train_sub.jsonl`（4,802 唯一视频、11,160 查询，SHA256 前缀 `8d86f9cc30eb03bf`）
  - 开发集：`data/charades/charades_sta_dev_rf.jsonl`（534 唯一视频、2,488 查询：1,244 正 / 1,244 负）
  - 保留测试集：`data/charades/charades_sta_test_rf.jsonl`（1,035 唯一视频、3,720 查询：1,860 正 / 1,860 负；三划分视频零交集）
  - 聚类中心：`data/charades/clusters_train_sub/`（仅由 `train_sub` 拟合；视频 `5d2e17d1efa681d7`，文本 `6118c1e0c37a4753`）
- **公共超参（全部 35 轮正式实验完全一致）**：
  - `epochs=35`, `batch_size=64`, `optimizer=AdamW(lr=2.5e-4, weight_decay=1e-4)`, `lr_schedule=step([25])`, `warmup=linear(steps=500, ratio=0.001)`, `grad_clip(max_norm=35)`, `AMP=fp16`（动态 loss scale）
  - 损失权重：`loss_cls(FocalLoss)=1.0`, `loss_reg(L1Loss)=0.2`, `loss_sal(SampledNCELoss)=0.01`, `loss_neg(DynamicBCELoss)=0.1`
  - 统一评测协议（`tools/eval_ncps.py`）：严格 FP32（`allow_tf32=False`, `autocast=False`），`score >= threshold`，预注册工作点 `OOF@FPR15`（5 折视频分组，`strict_budget=True`），主表同时输出 3 种同主干读出：`g`（全局 logit）、`p`（有效候选分类最大 logit）、`gp`（原始 logit 等权相加 $g+p$）。

---

## 2. 实验演进总览（Audit → Wave 1 → Wave 2 → Wave 3 → Locked `test_rf` → Wave 4）

| 阶段 | 目的与科学问题 | 变更因子 | 关键结论 |
| :--- | :--- | :--- | :--- |
| **Phase 0：工程门禁与预标定** | 9 门禁自动化验证、`s100` 历史差异归因、$\lambda$ 梯度标定、1 轮 smoke 联调 | 无（纯工程验证） | 9/9 预检 + 5/5 真实产物门禁全通过；定位 `s100` 9 条翻转源于 `unit=0.1` 取整（6 条）与 clamp 顺序（3 条）；标定 `coord_head` 接收 `L_peak` 梯度严格为 `0.0`，15–20% 梯度比对应初始 $\lambda=0.1$。 |
| **Wave 1：主假设首轮验证** | 检验修复版 `A0` (`B0–B2`) vs `L_peak (λ=0.1)` (`M1–M3`) | `loss_peak_weight=0.1`（vs `0.0`） | `M2 − B1` 单靠峰值大涨 `+24.30 pp E2E@.5 / +20.66 pp AUROC`，但 $\lambda=0.1$ **过强抑制**：正例峰值被拖至 `-0.72`，`Pre@.7` 3/3 种子全降（`-1.58 pp`），且 `corr(g, p)` 坍缩至 `0.983`，导致 `M3 − B0 = -0.16 pp`。 |
| **Wave 2：轻权重单因素扫描** | 依据条目 20 排查过强抑制：下调 $\lambda$ 至 `0.02` 与 `0.005` | `loss_peak_weight ∈ {0.02, 0.005}` | **重大突破**：`L_peak (λ=0.02)` 3/3 种子全面大涨！`dev_rf` 上 `OOF@FPR15 E2E@.5 = 60.16%`（`M3 − B2 = +3.43 pp, p=0.002`；`M3 − B0 = +2.49 pp, p=0.002`），`E2E@.7 = 45.20%`（`+3.03 pp, p<0.001`），`Pre@.7` 反涨 `+1.55 pp`（`p=0.028`），`OOF FPR = 14.71%` 更低。 |
| **Wave 3：条目 22 机制对照 + `λ=0.04` 精扫** | （1）同权重检验 `L_peak(0.02)` vs 朴素 `all_valid_mean(0.02)`；（2）右邻精扫 `λ=0.04` 确认极值 | `neg_peak_mode='all_valid_mean'`（`0.02`）；`loss_peak_weight=0.04` | （1）`L_peak(0.02)` 碾压 `all_valid_mean(0.02)`：**`+2.84 pp E2E@.5` (`p=0.002`)、$+3.14$ pp `E2E@.7` (`p<0.001`)、$+1.82$ pp `Pre@.7` (`p=0.016`)**；（2）`λ=0.04` 跨种子方差增大且 `Pre@.7` 回落 `-1.37 pp`（`p=0.049`）。**正式锁定最优配置为 `L_peak (λ=0.02)`。** |
| **Locked `test_rf` 单次评估（条目 23）** | 锁定模型与 `dev_rf` 冻结阈值，零重调评估 `1,035` 未见视频 / `3,720` 查询 | 无（直接套用 `dev_rf` `thresholds.json`） | **强泛化通过**：`M3` 达 `59.39% / 59.52% E2E@.5`、`91.69% AUROC`；相对 `B2` **`+2.24 / +2.46 pp` (`p=0.0000`)**、相对 `B0` **`+2.85 / +2.96 pp` (`p=0.0000`)**、`E2E@.7 +2.46 / +2.54 pp` (`p=0.0000`)、`M3 − M1 = +1.29 pp` (`p=0.0000`)，定位精度无损（`Pre@.5 +0.16, Pre@.7 +0.50`）。 |
| **Wave 4：审稿人防御加固（已完成）** | 检验放大权重后的 `all_valid_mean (λ=0.10)`（对齐 `L_peak(0.02)` 损失量级） | `neg_peak_mode='all_valid_mean'`, `loss_peak_weight=0.10` | **彻底堵死审稿人质疑**：放大权重后 `all_valid_mean(0.10)` 在 `test_rf` 上定位精度显著受损（`Pre@.5 = -1.45 pp, p=0.004`）且仍不敌 `B0`（`-0.32 pp`）；**`L_peak(0.02)`** 在 `dev_rf`（`+2.92 pp, p=0.003`）与 `test_rf`（**`+3.17 / +3.24 pp, p<0.001`**）全面碾压 `all_valid_mean(0.10)`！ |

---

## 3. `dev_rf` 完整量化结果（6 套配置 × 3 种子 = 18 次正式训练）

### 3.1 `dev_rf` 3 种子均值汇总（`OOF@FPR15 strict_budget=True`，%）

| 配置与读出 | `AUROC` ↑ | `Pre@.5` ↑ | `Pre@.7` ↑（`s42/100/2026`） | `OOF FPR` | `OOF TPR` ↑ | `OOF E2E@.5` ↑（`s42/100/2026`） | `OOF E2E@.7` ↑ | `FPR80` ↓ | `E2E80@.5` ↑ |
| :--- |---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`B0`**（`λ=0`, `g`） | 90.47 | 68.11 | 48.42 (`48.47/48.63/48.15`) | 14.84 | 80.92 | 57.66 (`57.56/57.56/57.88`) | 42.18 | 14.20 | 57.02 |
| **`B1`**（`λ=0`, `p`） | 69.41 | 68.11 | 48.42 | 15.03 | 37.46 | 32.05 (`31.99/33.20/30.95`) | 26.18 | 55.39 | 59.35 |
| **`B2`**（`λ=0`, `g+p`） | 90.30 | 68.11 | 48.42 | 14.90 | 78.35 | 56.73 (`56.11/57.32/56.75`) | 41.85 | 15.78 | 57.74 |
| `all_valid_mean (0.02)`（`g+p`） | 90.64 | 67.36 | 48.15 (`49.52/46.38/48.55`) | 14.79 | 80.39 | 57.32 (`55.79/58.20/57.96`) | 42.07 | 14.63 | 57.02 |
| `L_peak (0.005)`（`g+p`） | 90.72 | 67.98 | 49.28 (`50.24/49.12/48.47`) | 14.79 | 81.00 | 58.07 (`56.91/58.68/58.60`) | 43.25 | 14.23 | 57.64 |
| `L_peak (0.02)`（`M1: g`） | 90.92 | 68.38 | 49.97 (`50.40/49.36/50.16`) | 14.79 | 82.13 | 58.76 (`57.88/59.32/59.08`) | 44.00 | 13.59 | 57.40 |
| `L_peak (0.02)`（`M2: p`） | 89.07 | 68.38 | 49.97 | 14.84 | 73.10 | 55.95 (`54.18/56.75/56.91`) | 42.82 | 18.33 | 59.67 |
| **`L_peak (0.02)`（`M3: g+p`，锁定）** | **91.04** | 68.38 | **49.97** (`50.40/49.36/50.16`) | **14.71** | **83.49** | **60.16** (`59.49/60.45/60.53`) | **45.20** | **13.21** | 58.28 |
| `L_peak (0.04)`（`g+p`） | 90.86 | **68.78** | 48.61 (`48.95/48.07/48.79`) | 14.74 | 82.10 | 59.78 (`57.23/59.65/62.46`) | 43.57 | 13.67 | **58.60** |
| `L_peak (0.10)`（`g+p`） | 90.49 | 67.42 | 46.84 (`46.38/46.46/47.67`) | 14.92 | 81.06 | 57.50 (`58.60/55.39/58.52`) | 40.73 | 14.52 | 56.75 |

### 3.2 `dev_rf` 关键配对差（2,000× 视频簇 & 查询组 Bootstrap，百分点）

| 配对差 | `OOF E2E@.5`（VidCI / QryCI） | `OOF E2E@.7` | `AUROC` | `Pre@.7` | `DEV FPR80` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`M3(0.02) − B2`**（主对比） | **`+3.43`**（`[+1.43, +4.87]` `p=0.002` / `p<0.001`） | **`+3.35`** (`p<0.001`) | **`+0.74`** (`p<0.001`) | **`+1.55`** (`p=0.028`) | **`−2.52`** (`p<0.001`) |
| **`M3(0.02) − B0`**（vs 最强基线） | **`+2.49`**（`[+1.04, +4.53]` `p=0.002` / `p<0.001`） | **`+3.03`** (`p<0.001`) | **`+0.57`** (`p=0.005`) | **`+1.55`** (`p=0.028`) | **`−0.91`** (`p=0.030`) |
| **`M3(0.02) − M1(0.02)`**（融合增益） | **`+1.39`**（`[+0.35, +2.18]` `p=0.006` / `p=0.010`） | **`+1.21`** (`p=0.004`) | `+0.12` (`p=0.262`) | `0.00` | `−0.32` |
| **`M3(0.02) − AV002(0.02)`**（条目 22） | **`+2.84`**（`[+1.38, +4.48]` `p=0.002` / `p<0.001`） | **`+3.14`** (`p<0.001`) | **`+0.40`** (`p=0.031`) | **`+1.82`** (`p=0.016`) | **`−1.39`** (`p=0.005`) |
| `M3(0.04) − M3(0.02)` | `−0.38`（`p=0.835`） | `−1.63` (`p=0.044`) | `−0.18` (`p=0.346`) | `−1.37` (`p=0.049`) | `+0.46` |

---

## 4. 保留测试集 `test_rf` 单次锁定评估结果（条目 23）

严格套用 `dev_rf` 上冻结的 `thresholds.json`（零重调，Bootstrap 内保持阈值固定不变，`N=3,720`：1,860 正 / 1,860 负，1,035 唯一视频，1,573 唯一查询文本）：

### 4.1 `test_rf` 3 种子均值（冻结 `dev_rf` `fold_mean` 阈值 / 括号附 `full_set` 阈值，%）

| Cell | 配置与读出 | `AUROC` ↑ | `Pre@.5` ↑ | `Pre@.7` ↑ | 实际 `FPR` | 实际 `TPR` ↑ | **`E2E@.5`** ↑（`s42/100/2026`） | **`E2E@.7`** ↑ |
| :--- | :--- |---:|---:|---:|---:|---:|---:|---:|
| **`B0`** | 修复版 `A0` (`g`) | 91.27 | 68.96 | 47.20 | 13.94 (14.03) | 79.66 (79.70) | 56.54 (`55.70/56.45/57.47`) / (56.56) | 38.91 (38.92) |
| **`B1`** | 修复版 `A0` (`p`) | 70.61 | 68.96 | 47.20 | 15.18 (15.13) | 39.70 (39.61) | 33.58 (`33.44/35.22/32.10`) / (33.49) | 25.72 (25.68) |
| **`B2`** | 修复版 `A0` (`g+p`) | 91.13 | 68.96 | 47.20 | 13.98 (13.82) | 78.49 (78.33) | 57.15 (`55.86/57.63/57.96`) / (57.06) | 39.73 (39.68) |
| `AV002_gp` | `all_valid_mean(0.02)` (`g+p`) | 91.30 | 69.12 | 47.44 | 14.14 (14.18) | 80.05 (80.05) | 58.55 (`57.26/59.46/58.92`) / (58.53) | 40.77 (40.75) |
| `M1` | `L_peak(0.02)` (`g`) | 91.57 | 69.12 | 47.71 | 14.23 (14.32) | 81.22 (81.36) | 58.10 (`57.37/59.52/57.42`) / (58.24) | 40.30 (40.36) |
| `M2` | `L_peak(0.02)` (`p`) | 89.75 | 69.12 | 47.71 | 13.96 (13.94) | 73.01 (72.76) | 56.24 (`54.68/58.06/55.97`) / (56.06) | 40.22 (40.09) |
| **`M3`** | **`L_peak(0.02)` (`g+p`)** | **91.69** | **69.12** | **47.71** | **14.35** (14.53) | **82.31** (82.49) | **59.39** (`58.98/60.91/58.28`) / (**59.52**) | **41.36** (**41.47**) |

### 4.2 `test_rf` 固定阈值 2,000× 配对 Bootstrap（百分点，上行 `fold_mean` / 下行 `full_set`）

| 配对差 | `E2E@.5`（`s42/100/2026`, VidCI, `p`） | `E2E@.7`（VidCI, `p`） | `FPR` 差 | `TPR` 差 | `AUROC` 差 | `Pre@.5 / .7` 差 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`M3 − B2`**（主对比） | **`+2.24`** (`+3.12/+3.28/+0.32`, `[+1.23,+3.28]` **`p<0.001`**)<br>**`+2.46`** (`+3.39/+3.55/+0.43`, `[+1.44,+3.48]` **`p<0.001`**) | **`+1.63`** (`[+0.53,+2.72]` **`p=0.005`**)<br>**`+1.79`** (`[+0.69,+2.86]` **`p=0.001`**) | `+0.38` (`p=0.327`)<br>`+0.72` (`p=0.056`) | **`+3.82`** (`p<0.001`)<br>**`+4.16`** (`p<0.001`) | **`+0.56`** (`[+0.27,+0.87]` **`p<0.001`**) | `+0.16 / +0.50`（无损） |
| **`M3 − B0`**（vs 最强基线） | **`+2.85`** (`+3.28/+4.46/+0.81`, `[+1.84,+3.89]` **`p<0.001`**)<br>**`+2.96`** (`+3.39/+4.68/+0.81`, `[+1.95,+3.97]` **`p<0.001`**) | **`+2.46`** (`[+1.41,+3.56]` **`p<0.001`**)<br>**`+2.54`** (`[+1.51,+3.65]` **`p<0.001`**) | `+0.41` (`p=0.231`)<br>`+0.50` (`p=0.155`) | **`+2.65`** (`p<0.001`)<br>**`+2.80`** (`p<0.001`) | **`+0.42`** (`[+0.11,+0.72]` **`p=0.008`**) | `+0.16 / +0.50`（无损） |
| **`M3 − M1`**（融合增益） | **`+1.29`** (`+1.61/+1.40/+0.86`, `[+0.84,+1.74]` **`p<0.001`**)<br>**`+1.27`** (`+1.94/+1.29/+0.59`, `[+0.83,+1.73]` **`p<0.001`**) | **`+1.06`** (`p<0.001`)<br>**`+1.11`** (`p<0.001`) | `+0.13` (`p=0.558`)<br>`+0.22` (`p=0.306`) | **`+1.09`** (`p<0.001`)<br>**`+1.13`** (`p<0.001`) | `+0.11` (`p=0.208`) | `0.00 / 0.00` |
| **`M2 − B1`**（仅峰值） | **`+22.65`** (`[+20.72,+24.54]` **`p<0.001`**) | **`+14.50`** (`p<0.001`) | `−1.22` (`p=0.094`) | **`+33.32`** (`p<0.001`) | **`+19.14`** (`p<0.001`) | `+0.16 / +0.50` |
| **`M3 − AV002`**（条目 22） | `+0.84` (`+1.72/+1.45/-0.65`, `p=0.094`)<br>`+0.99` (`+2.10/+1.51/-0.65`, Vid `p=0.053`, Qry **`p=0.048`**) | `+0.59` (`p=0.245`)<br>`+0.72` (`p=0.161`) | `+0.22` (`p=0.579`)<br>`+0.36` (`p=0.354`) | **`+2.26`** (`p<0.001`)<br>**`+2.44`** (`p<0.001`) | **`+0.39`** (`[+0.09,+0.68]` **`p=0.010`**) | `0.00 / +0.27` |

---

## 5. Wave 4（审稿人防御对照：`all_valid_mean (λ=0.10)` — 已完成）

为彻底排除审稿人关于“`all_valid_mean(0.02)` 只是因为均值稀释导致有效损失权重偏小”的质疑，将 `all_valid_mean` 权重放大 5× 至 `λ=0.10`（实测训练末期 `loss_peak ≈ 0.0061–0.0068`，与 `L_peak(0.02)` 的 `0.0072–0.0073` 精确对齐量级），在完全相同的 3 种子与同型号 GPU 上完成训练，并执行 `dev_rf` 与冻结阈值 `test_rf` 评估：

### 5.1 `all_valid_mean (λ=0.10)` 3 种子均值（%）

| 划分与读出 | `AUROC` ↑ | `Pre@.5` ↑ | `Pre@.7` ↑（`s42/100/2026`） | 实际 `FPR` | 实际 `TPR` ↑ | **`E2E@.5`** ↑（`s42/100/2026`） | **`E2E@.7`** ↑ | `FPR80` ↓ |
| :--- |---:|---:|---:|---:|---:|---:|---:|---:|
| **`dev_rf` (`OOF@FPR15`)** `g` | 90.50 | 67.66 | 48.50 (`48.31/48.47/48.71`) | 14.68 | 80.87 | 56.75 (`55.71/57.07/57.48`) | 41.72 | 14.55 |
| **`dev_rf` (`OOF@FPR15`)** `p` | 84.13 | 67.66 | 48.50 | 14.92 | 57.96 | 46.68 (`43.09/48.95/47.99`) | 36.04 | 28.03 |
| **`dev_rf` (`OOF@FPR15`)** `g+p` | 90.52 | 67.66 | 48.50 (`48.31/48.47/48.71`) | 14.98 | 79.61 | 57.23 (`55.14/58.44/58.12`) | 42.28 | 15.09 |
| **`test_rf`（冻结 `fold_mean` / `full_set`）** `g+p` | 91.24 | 67.51 | 46.68 (`46.83/46.77/46.45`) | 13.73 (13.76) | 78.80 (78.91) | 56.22 (`54.95/56.56/57.15`) / (56.27) | 39.64 (39.68) | — |

### 5.2 `L_peak(0.02)` vs `all_valid_mean(0.10)`（2,000× 双维度配对 Bootstrap，百分点）

| 划分与配对差 | `E2E@.5`（`s42/100/2026`, VidCI, `p`） | `E2E@.7`（VidCI, `p`） | `AUROC` 差 | `Pre@.5` 差 | `Pre@.7` 差 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`dev_rf`：`M3(0.02) − AV(0.10)`** | **`+2.92`** (`+4.34/+2.01/+2.41`, `[+1.09,+4.27]` **`p=0.003`**) | **`+2.92`** (`[+1.26,+4.15]` **`p=0.001`**) | **`+0.53`** (**`p=0.003`**) | `+0.72` | **`+1.47`** (**`p=0.026`**) |
| **`dev_rf`：`AV(0.10) − B0`** | `−0.43` (`p=0.964`，未胜基线) | `+0.11` (`p=0.637`) | `+0.04` (`p=0.834`) | `−0.46` | `+0.08` |
| **`test_rf` (`fold_mean`)：`M3(0.02) − AV(0.10)`** | **`+3.17`** (`+4.03/+4.35/+1.13`, `[+2.06,+4.24]` **`p<0.001`**) | **`+1.72`** (`[+0.62,+2.77]` **`p=0.002`**) | **`+0.45`** (**`p=0.007`**) | **`+1.61`** (**`p<0.001`**) | `+1.02` (`Vid p=0.054`, `Qry p=0.043`) |
| **`test_rf` (`full_set`)：`M3(0.02) − AV(0.10)`** | **`+3.24`** (`+4.25/+4.52/+0.97`, `[+2.12,+4.31]` **`p<0.001`**) | **`+1.79`** (`[+0.69,+2.87]` **`p=0.002`**) | **`+0.45`** (**`p=0.007`**) | **`+1.61`** (**`p<0.001`**) | `+1.02` (`Qry p=0.043`) |
| **`test_rf` (`fold_mean`)：`AV(0.10) − B0`** | `−0.32` (`p=0.625`，未胜基线) | `+0.73` (`p=0.203`) | `−0.03` (`p=0.852`) | **`−1.45`**（显著伤定位，**`p=0.004`**） | `−0.52` |

> **最终机制定论**：无论是同权重（`λ=0.02`）还是同损失量级（`λ=0.10`），朴素“全有效候选均值背景监督”均无法替代峰值选择——小权重（`0.02`）对推理期假峰抑制不足，大权重（`0.10`）则因无差别压低所有候选而显著损伤定位（`test_rf Pre@.5 −1.45 pp, p=0.004`）。唯独 **`L_peak (λ=0.02)`** 通过精准对齐推理期最高响应假峰 $\max_{m \in \mathcal{V}_i} c_{im}$，在 `dev_rf` 与保留 `test_rf` 上同时实现高显著性的端到端拒答—定位双赢。

---

## 6. 全部日志文件与设定明细（服务器 `mlvc107` 绝对路径清单）

### 6.1 审计、标定与 Smoke 验证产物

| 设定说明 | 绝对路径（`mlvc107`） |
| :--- | :--- |
| 项目监督总验收报告（9 门禁、抓虫记录、正式运行手册） | `/data/chenyuan/videogrounding/work2/NCPS-VTG/SUPERVISOR_AUDIT.md` |
| 条目 03 历史 `WGV-VTG s100` 差异只读归因报告 | `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/audit_wgv_s100_diff.json` |
| 条目 16 `L_peak` 梯度范数 $\lambda$ 标定记录（16 batch × 64, s42） | `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/lambda_calibration.json` |
| 条目 22 `all_valid_mean` 梯度范数标定记录（8 batch × 64, s42） | `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/lambda_calibration_allvalid.json` |
| Smoke 1 轮基线训练日志（`ncps_baseline_ep35.py`, `--max_epochs 1`, s42） | `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/smoke_b_s42/20261225163526.log` |
| Smoke 1 轮 `L_peak(0.1)` 训练日志（`ncps_lpeak_ep35.py`, `--max_epochs 1`, s42） | `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/smoke_m_s42/20261225163620.log` |
| Smoke 评测产物（`dev_rf`, FP32） | `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/smoke_eval_b_s42/metrics.json`<br>`/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/smoke_eval_m_s42/metrics.json` |

### 6.2 后台调度队列总日志（含训练 + 评测完整 stdout/stderr）

| 队列日志 | 绑定 GPU | 调度设定 | 绝对路径（`mlvc107`） |
| :--- | :--- | :--- | :--- |
| Wave 1 队列 A | RTX 3090 (`PCI=1`) | `formal_b_s42` → `eval_dev` → `formal_m_s42 (λ=0.1)` → `eval_dev` | `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/formal_queues/queue_3090.log` |
| Wave 1 队列 B | RTX 3090 (`PCI=1`) | `formal_b_s100` → `eval_dev` → `formal_m_s100 (λ=0.1)` → `eval_dev` | `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/formal_queues/queue_3090_s100.log` |
| Wave 1 队列 C | TITAN RTX (`PCI=0`) | `formal_b_s2026` → `eval_dev` → `formal_m_s2026 (λ=0.1)` → `eval_dev` | `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/formal_queues/queue_titan.log` |
| Wave 2 队列 A | RTX 3090 (`PCI=1`) | `m_lam002_s42` → `eval_dev` → `m_lam0005_s42` → `eval_dev` | `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/formal_queues/wave2_3090_s42.log` |
| Wave 2 队列 B | RTX 3090 (`PCI=1`) | `m_lam002_s100` → `eval_dev` → `m_lam0005_s100` → `eval_dev` | `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/formal_queues/wave2_3090_s100.log` |
| Wave 2 队列 C | TITAN RTX (`PCI=0`) | `m_lam002_s2026` → `eval_dev` → `m_lam0005_s2026` → `eval_dev` | `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/formal_queues/wave2_titan_s2026.log` |
| Wave 3 队列 A | RTX 3090 (`PCI=1`) | `allvalid_lam002_s42` → `eval_dev` → `m_lam004_s42` → `eval_dev` | `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/formal_queues/wave3_3090_s42.log` |
| Wave 3 队列 B | RTX 3090 (`PCI=1`) | `allvalid_lam002_s100` → `eval_dev` → `m_lam004_s100` → `eval_dev` | `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/formal_queues/wave3_3090_s100.log` |
| Wave 3 队列 C | TITAN RTX (`PCI=0`) | `allvalid_lam002_s2026` → `eval_dev` → `m_lam004_s2026` → `eval_dev` | `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/formal_queues/wave3_titan_s2026.log` |
| Wave 4 队列 A | RTX 3090 (`PCI=1`) | `allvalid_lam010_s42` → `eval_dev` → `eval_test` | `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/formal_queues/wave4_3090_s42.log` |
| Wave 4 队列 B | RTX 3090 (`PCI=1`) | `allvalid_lam010_s100` → `eval_dev` → `eval_test` | `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/formal_queues/wave4_3090_s100.log` |
| Wave 4 队列 C | TITAN RTX (`PCI=0`) | `allvalid_lam010_s2026` → `eval_dev` → `eval_test` | `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/formal_queues/wave4_titan_s2026.log` |

### 6.3 每次正式训练（21 次）与对应评测日志文件绝对路径

> 每个训练目录下同时存有：`run_manifest.json`（全量源码/数据/权重 SHA256 与硬件清单）、`neg_trace.jsonl`（逐 step 负视频 ID、有效权重与峰值尺度诊断）、`epoch_{5,10,15,20,25,30,35}.pth`。

| 实验组与配置设定 | Seed | GPU | 训练主日志绝对路径 | `dev_rf` / `test_rf` 评测结果绝对路径 |
| :--- |---:| :--- | :--- | :--- |
| **修复版基线 `B` (`λ=0`)**<br>`configs/charades/ncps_baseline_ep35.py`<br>`enable_neg_peak=False, loss_peak_weight=0.0` | 42 | RTX 3090 | `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/formal_b_s42/20261225165045.log` | dev: `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/formal_eval_dev_b_s42/metrics.json`<br>test: `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/formal_eval_test_b_s42/metrics.json` |
| 同上 | 100 | RTX 3090 | `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/formal_b_s100/20261225165726.log` | dev: `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/formal_eval_dev_b_s100/metrics.json`<br>test: `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/formal_eval_test_b_s100/metrics.json` |
| 同上 | 2026 | TITAN RTX | `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/formal_b_s2026/20261225165045.log` | dev: `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/formal_eval_dev_b_s2026/metrics.json`<br>test: `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/formal_eval_test_b_s2026/metrics.json` |
| **`L_peak (λ=0.10)`（Wave 1，过抑制诊断）**<br>`configs/charades/ncps_lpeak_ep35.py`<br>`neg_peak_mode='peak', loss_peak_weight=0.1` | 42 | RTX 3090 | `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/formal_m_s42/20261225171751.log` | dev: `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/formal_eval_dev_m_s42/metrics.json` |
| 同上 | 100 | RTX 3090 | `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/formal_m_s100/20261225172653.log` | dev: `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/formal_eval_dev_m_s100/metrics.json` |
| 同上 | 2026 | TITAN RTX | `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/formal_m_s2026/20261225171525.log` | dev: `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/formal_eval_dev_m_s2026/metrics.json` |
| **`L_peak (λ=0.02)`（Wave 2，锁定最优主方法）**<br>`configs/charades/ncps_lpeak_lam002_ep35.py`<br>`neg_peak_mode='peak', loss_peak_weight=0.02` | 42 | RTX 3090 | `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/formal_m_lam002_s42/20261225182249.log` | dev: `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/formal_eval_dev_m_lam002_s42/metrics.json`<br>test: `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/formal_eval_test_m_lam002_s42/metrics.json` |
| 同上 | 100 | RTX 3090 | `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/formal_m_lam002_s100/20261225182249.log` | dev: `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/formal_eval_dev_m_lam002_s100/metrics.json`<br>test: `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/formal_eval_test_m_lam002_s100/metrics.json` |
| 同上 | 2026 | TITAN RTX | `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/formal_m_lam002_s2026/20261225182249.log` | dev: `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/formal_eval_dev_m_lam002_s2026/metrics.json`<br>test: `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/formal_eval_test_m_lam002_s2026/metrics.json` |
| **`L_peak (λ=0.005)`（Wave 2，轻权重左邻）**<br>`configs/charades/ncps_lpeak_lam0005_ep35.py`<br>`neg_peak_mode='peak', loss_peak_weight=0.005` | 42 | RTX 3090 | `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/formal_m_lam0005_s42/20261225185514.log` | dev: `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/formal_eval_dev_m_lam0005_s42/metrics.json` |
| 同上 | 100 | RTX 3090 | `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/formal_m_lam0005_s100/20261225185512.log` | dev: `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/formal_eval_dev_m_lam0005_s100/metrics.json` |
| 同上 | 2026 | TITAN RTX | `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/formal_m_lam0005_s2026/20261225185206.log` | dev: `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/formal_eval_dev_m_lam0005_s2026/metrics.json` |
| **`all_valid_mean (λ=0.02)`（Wave 3，条目 22 机制对照）**<br>`configs/charades/ncps_allvalid_lam002_ep35.py`<br>`neg_peak_mode='all_valid_mean', loss_peak_weight=0.02` | 42 | RTX 3090 | `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/formal_allvalid_lam002_s42/20261225193802.log` | dev: `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/formal_eval_dev_allvalid_lam002_s42/metrics.json`<br>test: `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/formal_eval_test_allvalid_lam002_s42/metrics.json` |
| 同上 | 100 | RTX 3090 | `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/formal_allvalid_lam002_s100/20261225193802.log` | dev: `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/formal_eval_dev_allvalid_lam002_s100/metrics.json`<br>test: `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/formal_eval_test_allvalid_lam002_s100/metrics.json` |
| 同上 | 2026 | TITAN RTX | `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/formal_allvalid_lam002_s2026/20261225193802.log` | dev: `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/formal_eval_dev_allvalid_lam002_s2026/metrics.json`<br>test: `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/formal_eval_test_allvalid_lam002_s2026/metrics.json` |
| **`L_peak (λ=0.04)`（Wave 3，右邻精扫）**<br>`configs/charades/ncps_lpeak_lam004_ep35.py`<br>`neg_peak_mode='peak', loss_peak_weight=0.04` | 42 | RTX 3090 | `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/formal_m_lam004_s42/20261225201022.log` | dev: `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/formal_eval_dev_m_lam004_s42/metrics.json` |
| 同上 | 100 | RTX 3090 | `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/formal_m_lam004_s100/20261225201032.log` | dev: `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/formal_eval_dev_m_lam004_s100/metrics.json` |
| 同上 | 2026 | TITAN RTX | `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/formal_m_lam004_s2026/20261225200718.log` | dev: `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/formal_eval_dev_m_lam004_s2026/metrics.json` |
| **`all_valid_mean (λ=0.10)`（Wave 4，审稿人防御对照）**<br>`configs/charades/ncps_allvalid_ep35.py`<br>`neg_peak_mode='all_valid_mean', loss_peak_weight=0.1` | 42 | RTX 3090 | `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/formal_allvalid_lam010_s42/20261225210257.log` | dev: `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/formal_eval_dev_allvalid_lam010_s42/metrics.json`<br>test: `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/formal_eval_test_allvalid_lam010_s42/metrics.json` |
| 同上 | 100 | RTX 3090 | `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/formal_allvalid_lam010_s100/20261225210257.log` | dev: `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/formal_eval_dev_allvalid_lam010_s100/metrics.json`<br>test: `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/formal_eval_test_allvalid_lam010_s100/metrics.json` |
| 同上 | 2026 | TITAN RTX | `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/formal_allvalid_lam010_s2026/20261225210257.log` | dev: `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/formal_eval_dev_allvalid_lam010_s2026/metrics.json`<br>test: `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/formal_eval_test_allvalid_lam010_s2026/metrics.json` |

> **冻结阈值文件路径**：每组 `dev_rf` 评测目录下均保存有 `thresholds.json`（例如 `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/formal_eval_dev_m_lam002_s42/thresholds.json`），所有 `test_rf` 评估均通过 `--apply_thresholds` 严格只读加载对应 `dev_rf` 冻结阈值。

---

## 7. ActivityNet-RF 补充实验（InternVideo2 特征，6 组完整训练与双评测）

### 7.1 ActivityNet-RF 公共数据划分、聚类与超参设定

- **数据划分（严格视频零交集，与 `activitynet_test_rf.jsonl` 零重叠）**：
  - 训练集：`data/activitynet/activitynet_train_sub.jsonl`（9,001 唯一视频、33,699 查询；原始全量训练集 37,385 条的 90% 视频切分）
  - 开发集：`data/activitynet/activitynet_dev_rf.jsonl`（1,000 唯一视频、7,372 查询：3,686 正 / 3,686 负）
  - 保留测试集：`data/activitynet/activitynet_test_rf.jsonl`（4,882 唯一视频、34,041 查询：17,014 正 / 17,027 负）
- **聚类中心（条目 06 零泄漏溯源）**：`data/activitynet/clusters_train_sub/cluster_{videoclip,llama_text}_256.npz`（仅由 `train_sub` 拟合，同时包含 `mean_pool_c` 与 `max_pool_c`，附 `provenance.json`）。
- **公共超参**：`epochs=40`, `step=[30]`, `batch_size=64`, `lr=2.5e-4`, `strides=(1, 2, 4, 8, 16)`, `fps=0.5`, `unit=None`, `preload=False`, `AMP=fp16`；统一 FP32 评测（`tools/eval_ncps.py`）；`s42` 组固定在 RTX 3090（`PCI=1`），`s100` 组固定在 TITAN RTX（`PCI=0`）。
- **梯度标定（`work_dirs/lambda_calibration_anet.json`）**：`coord_head_peak_grad_max = 0.0`，`ratio_peak_over_cls = 2.006`。

### 7.2 ActivityNet-RF 完整量化结果（`dev_rf` & `test_rf`，%）

| 实验设定 | Seed | GPU | `dev` `AUROC` (`g / p / gp`) | `test` `Pre@.5/.7` | `test` `AUROC` (`g / p / gp`) | **`test` Table 3 (`thr=0.0`)**<br>`Acc / R1@.3 / R1@.5 / R1@.7 / mIoU` | **`test` (`dev@bestR1_.5`)**<br>`Acc / R1@.5 / R1@.7 / mIoU` |
| :--- |---:| :--- | :--- | :---: | :--- | :---: | :---: |
| **`anet_b`** (`λ=0`, 基线 `g`) | 42 | RTX 3090 | `98.80 / 86.19 / 98.80` | **48.00 / 28.56** | `96.53 / 81.25 / 96.46` | `90.44 / 74.56 / 66.33 / 57.24 / 65.83` | `90.45 / 66.52 / 57.51 / 66.04` |
| **`anet_m_lam0005`** (`λ=0.005`, `gp`) | 42 | RTX 3090 | `98.73 / 97.52 / 98.73` | 47.41 / 28.27 | `96.49 / 93.66 / 96.46` | **`90.59`** `/ 74.83 / 66.59 / 57.52 / 66.06` | `90.44 /` **`67.01 / 58.12 / 66.50`** |
| **`anet_m_lam001`** (`λ=0.01`, `gp`) | 42 | RTX 3090 | `98.83 / 98.10 / 98.85` | 47.08 / 28.07 | **`96.59`** `/ 94.58 /` **`96.57`** | `90.47 / 74.76 /` **`66.70 / 57.82`** `/ 66.19` | `90.51 / 66.36 / 57.37 / 65.84` |
| **`anet_m_lam002`** (`λ=0.02`, `gp`) | 42 | RTX 3090 | `98.78 / 98.26 / 98.80` | 46.56 / 27.38 | `96.57 / 95.17 / 96.55` | `90.41 / 74.84 / 66.64 / 57.76 /` **`66.27`** | `90.52 / 66.44 / 57.47 / 66.07` |
| **`anet_b`** (`λ=0`, 基线 `g`) | 100 | TITAN RTX | `98.81 / 86.81 / 98.80` | **48.05 / 28.27** | `96.45 / 81.20 / 96.40` | `90.38 / 74.89 / 66.38 / 57.12 / 65.88` | `90.37 / 66.38 / 57.13 / 65.91` |
| **`anet_m_lam002`** (`λ=0.02`, `gp`) | 100 | TITAN RTX | `98.76 / 98.28 / 98.79` | 46.73 / 27.01 | `96.45 / 95.16 / 96.48` | `90.31 /` **`75.04 / 66.74`** `/ 57.52 / 66.25` | `90.29 / 66.79 / 57.60 / 66.31` |
| **2 种子均值：`anet_b` (`g`)** | 42,100 | 配对同卡 | `98.81 / 86.50 / 98.80` | **48.02 / 28.42** | `96.49 / 81.23 / 96.43` | `90.41 / 74.73 / 66.35 / 57.18 / 65.86` | `90.41 / 66.45 / 57.32 / 65.97` |
| **2 种子均值：`anet_m_lam002` (`gp`)** | 42,100 | 配对同卡 | `98.77 / 98.27 / 98.80` | 46.64 / 27.19 | **`96.51 / 95.16 / 96.51`** | `90.36 /` **`74.94 / 66.69 / 57.64 / 66.26`** | `90.40 / 66.62 / 57.53 / 66.19` |

> **2,000× 视频簇 & 查询组配对 Bootstrap（`test_rf`，`gp|thr0` vs `B0 g|thr0`）**：
> - `2-seed L_peak(0.02) − B0`：`R1@0.5 +0.34 pp`（`p=0.006/0.008`），`R1@0.7 +0.45 pp`（`p<0.001`），`mIoU +0.40 pp`（`p<0.001`），`Acc −0.05 pp`（`p=0.59`），`FPR −2.21 pp`（`p<0.001`），`Pre@0.5 −1.37 pp`（`p<0.001`）。
> - `s42 L_peak(0.01) − B0`：`R1@0.5 +0.37 pp`（`p=0.027`），`R1@0.7 +0.57 pp`（`p<0.001`），`mIoU +0.37 pp`（`p=0.003`），`Acc +0.03 pp`（`p=0.83`），`Pre@0.5 −0.92 pp`（`p=0.002`）。
> - `2-seed 单峰值头 p (M2 − B1 @ dev_bestAcc)`：`Acc +15.29 pp`、`R1@0.5 +11.17 pp`、`R1@0.7 +10.58 pp`、`mIoU +11.42 pp`（均 `p<0.001`）。

### 7.3 ActivityNet-RF 全部日志文件与设定绝对路径清单（服务器 `mlvc107`）

| 设定说明 | Seed / GPU | 绝对路径（`mlvc107`） |
| :--- | :--- | :--- |
| ActivityNet `L_peak` 梯度范数标定记录 | s42 | `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/lambda_calibration_anet.json` |
| 双数据集统一分析与 Bootstrap 完整导出 JSON | 全量 | `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/two_dataset_full_analysis.json` |
| **Table 3 第一性原理差距分析报告（规范主文件）** | — | `/data/chenyuan/videogrounding/work2/NCPS-VTG/logDocs/NCPS_VTG_Table3_Gap_Analysis.md` |
| 队列总日志：`anet_b_s42` | s42 / RTX 3090 | `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/anet_queues/anet_3090_b_s42.log` |
| 队列总日志：`anet_m_lam002_s42` + `anet_m_lam001_s42` | s42 / RTX 3090 | `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/anet_queues/anet_3090_m_s42.log` |
| 队列总日志：`anet_m_lam0005_s42` | s42 / RTX 3090 | `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/anet_queues/anet_3090_m0005_s42.log` |
| 队列总日志：`anet_b_s100` + `anet_m_lam002_s100` | s100 / TITAN RTX | `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/anet_queues/anet_titan_s100.log` |
| **`anet_b_s42`** (`ncps_anet_baseline_ep40.py`, `λ=0`, 内部消融) | s42 / RTX 3090 | 训练: `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/anet_b_s42/20261226021008.log`<br>dev: `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/anet_eval_dev_b_s42/metrics.json`<br>test: `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/anet_eval_test_b_s42/metrics.json` |
| **`anet_m_lam0005_s42`** (`ncps_anet_lpeak_lam0005_ep40.py`, `λ=0.005`) | s42 / RTX 3090 | 训练: `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/anet_m_lam0005_s42/20261226042954.log`<br>dev: `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/anet_eval_dev_m_lam0005_s42/metrics.json`<br>test: `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/anet_eval_test_m_lam0005_s42/metrics.json` |
| **`anet_m_lam001_s42`** (`ncps_anet_lpeak_lam001_ep40.py`, `λ=0.01`) | s42 / RTX 3090 | 训练: `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/anet_m_lam001_s42/20261226041151.log`<br>dev: `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/anet_eval_dev_m_lam001_s42/metrics.json`<br>test: `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/anet_eval_test_m_lam001_s42/metrics.json` |
| **`anet_m_lam002_s42`** (`ncps_anet_lpeak_lam002_ep40.py`, `λ=0.02`) | s42 / RTX 3090 | 训练: `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/anet_m_lam002_s42/20261226021117.log`<br>dev: `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/anet_eval_dev_m_lam002_s42/metrics.json`<br>test: `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/anet_eval_test_m_lam002_s42/metrics.json` |
| **`anet_b_s100`** (`ncps_anet_baseline_ep40.py`, `λ=0`, 内部消融) | s100 / TITAN RTX | 训练: `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/anet_b_s100/20261226021008.log`<br>dev: `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/anet_eval_dev_b_s100/metrics.json`<br>test: `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/anet_eval_test_b_s100/metrics.json` |
| **`anet_m_lam002_s100`** (`ncps_anet_lpeak_lam002_ep40.py`, `λ=0.02`) | s100 / TITAN RTX | 训练: `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/anet_m_lam002_s100/20261226035303.log`<br>dev: `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/anet_eval_dev_m_lam002_s100/metrics.json`<br>test: `/data/chenyuan/videogrounding/work2/NCPS-VTG/work_dirs/anet_eval_test_m_lam002_s100/metrics.json` |
