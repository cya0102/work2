# NCPS-VTG-R01（单模型 NCPS + 片段语义拒答头）

本目录是 **R01 单模型 NCPS + 片段语义拒答头** 的独立、干净代码包，包含完整从头训练、语义头训练、校准拟合、单检查点打包与严格 FP32 评测所需的全部代码、配置与数据划分，不含任何历史草稿或旧权重。

- **部署形态**：**1 个 NCPS 检查点（`model.pth`，`strict=True` 加载）、1 次主干前向（`mode="test"`）、1 个时间窗**。
- **按数据集开关部署**：
  - **Charades-STA-RF**：开启 `NCPSSemanticHead`（`thr = 0.6`）。
  - **ActivityNet-RF**：关闭 `NCPSSemanticHead`（保持 E4 K64 纯主干零回归）。

## 目录结构

```text
NCPS-VTG-R01/
├── configs/
│   ├── charades/
│   │   ├── ncps_r01_e2_train_sub_ep50_s30_k256.py   # 阶段 1：90% train_sub 主干（用于拟合校准）
│   │   └── ncps_r01_e4_full_ep50_s30_k256.py        # 阶段 4：100% full train 主干（K=256）
│   └── activitynet/
│       └── ncps_r01_anet_e4_full_ep50_s30_k64.py    # 阶段 6：100% full train 主干（K=64）
├── data/
│   ├── charades/                                    # train_sub / dev_rf / test_rf / full_train + 零泄漏 K-Means 聚类
│   └── activitynet/                                 # train_sub / dev_rf / test_rf / full_train + 零泄漏 K-Means 聚类
├── datasets/                                        # NewGrounding（含 provide_semantic_raw 旁路）与评测工具
├── features -> /data/chenyuan/videogrounding/VGDataset/CausalVTG_features
├── models/                                          # NewVTG + NCPSSemanticHead + CausalAdapter + BundleLoss
├── scripts/
│   └── run_from_scratch.sh                          # 一键完整从头训练与评测脚本
├── tools/
│   ├── launch.py                                    # 主干训练入口（含 manifest / neg_trace）
│   ├── eval_ncps.py                                 # 开发集/基线 FP32 评测入口
│   ├── train_semantic_head.py                       # 语义拒答头训练 + 6 维校准拟合（输出 head.pt / cal.json）
│   ├── r01_eval_integrated.py                       # 单检查点打包 + 严格 FP32 单次前向评测
│   ├── fit_p0_clusters.py                           # （可选）重新拟合训练集 K-Means 聚类中心
│   └── test_r01_semantic_head.py                    # 自包含单元测试（无需预训练权重）
└── README.md
```

## 环境要求

- Python 环境：`/data/chenyuan/environments/causalvtg/bin/python`（PyTorch 2.2.1+cu118, NumPy, scikit-learn, nncore）。
- 特征路径：`features/` 符号链接指向 `/data/chenyuan/videogrounding/VGDataset/CausalVTG_features`。
- GPU：单卡 24 GB（RTX 3090 / TITAN RTX）即可运行全部训练与评测。

## 快速开始

### 1. 运行自包含单元测试（无需任何预训练权重）

```bash
cd /data/chenyuan/videogrounding/work2/NCPS-VTG-R01
/data/chenyuan/environments/causalvtg/bin/python -B tools/test_r01_semantic_head.py
```

### 2. 一键从头完整训练与评测

```bash
cd /data/chenyuan/videogrounding/work2/NCPS-VTG-R01
bash scripts/run_from_scratch.sh
```

常用环境变量覆盖：

```bash
# 仅跑单个种子或指定 GPU / 输出目录
GPU_CH=1 GPU_ANET=0 OUT_ROOT=work_dirs/r01_run1 \
CHARADES_SEEDS="42 100 2026" ANET_SEEDS="42 100" \
REFIT_CLUSTERS=0 \
bash scripts/run_from_scratch.sh
```

### 3. 分阶段手动命令

1. **训练 Charades E2（`train_sub`, `s42`, 50ep）**
   ```bash
   CUDA_VISIBLE_DEVICES=1 /data/chenyuan/environments/causalvtg/bin/python -B tools/launch.py \
     --config configs/charades/ncps_r01_e2_train_sub_ep50_s30_k256.py \
     --work_dir work_dirs/r01_scratch/ch_e2_s42 --seed 42 --amp fp16
   ```
2. **评测 Charades E2 `s42` 开发集（生成校准所需 `predictions.json`）**
   ```bash
   CUDA_VISIBLE_DEVICES=1 /data/chenyuan/environments/causalvtg/bin/python -B tools/eval_ncps.py \
     --config configs/charades/ncps_r01_e2_train_sub_ep50_s30_k256.py \
     --checkpoint work_dirs/r01_scratch/ch_e2_s42/epoch_50.pth \
     --split_path data/charades/charades_sta_dev_rf.jsonl \
     --out work_dirs/r01_scratch/eval_dev_ch_e2_s42
   ```
3. **从头训练 `NCPSSemanticHead` 并拟合冻结 6 维校准（`head.pt` + `cal.json`）**
   ```bash
   /data/chenyuan/environments/causalvtg/bin/python -B tools/train_semantic_head.py \
     --train_jsonl data/charades/charades_sta_train_sub.jsonl \
     --dev_predictions work_dirs/r01_scratch/eval_dev_ch_e2_s42/predictions.json \
     --features_dir features/Charades \
     --out_dir work_dirs/r01_scratch/semantic_head --seed 42
   ```
4. **训练 Charades E4 K256（100% 全量训练集，50ep，`s42/s100/s2026`）并打包评测**
   ```bash
   for S in 42 100 2026; do
     CUDA_VISIBLE_DEVICES=1 /data/chenyuan/environments/causalvtg/bin/python -B tools/launch.py \
       --config configs/charades/ncps_r01_e4_full_ep50_s30_k256.py \
       --work_dir work_dirs/r01_scratch/ch_e4_k256_s${S} --seed $S --amp fp16
     CUDA_VISIBLE_DEVICES=1 /data/chenyuan/environments/causalvtg/bin/python -B tools/r01_eval_integrated.py \
       --mode enable \
       --config configs/charades/ncps_r01_e4_full_ep50_s30_k256.py \
       --base_checkpoint work_dirs/r01_scratch/ch_e4_k256_s${S}/epoch_50.pth \
       --head_pt work_dirs/r01_scratch/semantic_head/head.pt \
       --cal_json work_dirs/r01_scratch/semantic_head/cal.json \
       --source_manifest work_dirs/r01_scratch/ch_e4_k256_s${S}/run_manifest.json \
       --split_path data/charades/charades_sta_test_rf.jsonl \
       --upstream_gt data/charades/charades_sta_test_rf.jsonl \
       --seed $S --out work_dirs/r01_scratch/integrated_charades_s${S}
   done
   ```
5. **训练 ActivityNet-RF E4 K64（开关关闭，`s42/s100`）并评测**
   ```bash
   for S in 42 100; do
     CUDA_VISIBLE_DEVICES=0 /data/chenyuan/environments/causalvtg/bin/python -B tools/launch.py \
       --config configs/activitynet/ncps_r01_anet_e4_full_ep50_s30_k64.py \
       --work_dir work_dirs/r01_scratch/anet_e4_k64_s${S} --seed $S --amp fp16
     CUDA_VISIBLE_DEVICES=0 /data/chenyuan/environments/causalvtg/bin/python -B tools/r01_eval_integrated.py \
       --mode disable \
       --config configs/activitynet/ncps_r01_anet_e4_full_ep50_s30_k64.py \
       --base_checkpoint work_dirs/r01_scratch/anet_e4_k64_s${S}/epoch_50.pth \
       --source_manifest work_dirs/r01_scratch/anet_e4_k64_s${S}/run_manifest.json \
       --split_path data/activitynet/activitynet_test_rf.jsonl \
       --seed $S --out work_dirs/r01_scratch/eval_test_anet_s${S}
   done
   ```

## 参考目标指标（此前 R01 实测，%）

| 数据集 | 口径 | Acc | R1@0.3 | R1@0.5 | R1@0.7 | mIoU |
|---|---|---:|---:|---:|---:|---:|
| **Charades-STA-RF** | 论文 CausalVTG Table 3 | 84.78 | 76.22 | 71.07 | 61.03 | 67.86 |
| **Charades-STA-RF** | R01 单模型（3 种子均值，`thr=0.6`） | **86.34** | **78.59** | **74.80** | **65.78** | **69.95** |
| **ActivityNet-RF** | 论文 CausalVTG Table 3 | 89.20 | 72.70 | 63.62 | 54.64 | 63.82 |
| **ActivityNet-RF** | E4 K64（2 种子均值，开关关闭） | **90.64** | **75.33** | **67.26** | **58.30** | **66.69** |

> 备注：上述 Charades 指标使用固定 `semantic_logit >= 0.6`。若严格遵守 P0 的 `FPR <= 0.15` 预算（使用 E2 `s42` 冻结阈值），参考结果为 `Acc 87.76 / R1@0.3 78.99 / R1@0.5 74.76 / R1@0.7 65.01 / mIoU 69.59`。
