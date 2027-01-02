# PSV-module（模块 1）交付文档 — 供模块 2 新会话衔接

> 本文档是 **模块 1：PSV（Peak Suppression and Semantic Verification，原开发代号 `NCPS-VTG-R01`）** 的正式交付与衔接说明书。开启新会话开发模块 2 时，请先阅读本文档，以保证代码接口、评测口径、基线数字与实验纪律完全一致。

---

## 1. 项目与交付概览

| 项目 | 信息 |
| :--- | :--- |
| **模块名称** | **PSV（Peak Suppression and Semantic Verification）**（原代号 `NCPS-VTG-R01`） |
| **项目根目录** | `/data/chenyuan/videogrounding/work2/PSV-module` |
| **Git 仓库 / 基线 Commit** | `git@github.com:cya0102/work2.git`（分支 `main`，基线 commit `29be0e2`） |
| **特征软链** | `features -> /data/chenyuan/videogrounding/VGDataset/CausalVTG_features` |
| **Python 环境** | `/data/chenyuan/environments/causalvtg/bin/python`（PyTorch 2.2.1+cu118, NumPy, scikit-learn, nncore） |
| **GPU 硬件** | GPU 0: TITAN RTX (24 GB) / GPU 1: RTX 3090 (24 GB) |
| **本地 Proposal 文档** | `/Users/chenyuan/Documents/postgrad/w2m1/CausalVTG-OpenSet_Proposals/Proposal_02_Hyperbolic_Evidential/NCPS_Proposal.md` |
| **历史实验与日志归档** | `/data/chenyuan/videogrounding/work2/module1_drafts_archive/NCPS-VTG/`（已清理旧权重，`695M`，含完整 `logDocs/` 31 个文件与 `experiment_results/` 指标摘要） |
| **最终交付形态** | **双数据集统一架构**：1 个检查点 `model.pth`（`strict=True` 加载）、1 次前向（`mode="test"`）、1 个预测时间窗 |

> **重要说明（权威口径）**：旧版 `README.md` 仍保留早期开发阶段“Charades 开语义头 `thr=0.6` / ActivityNet 关语义头”的说明。**最终统一交付口径以本文档与 `work_dirs/r01_scratch/final_unified_s7_*/` 为准**：两个数据集均**统一开启 `NCPSSemanticHead`**，并使用零测试集调参的期望得分贝叶斯阈值 $\theta = \log(1 / \mu_{\text{dev}})$。

---

## 2. 模块 1（PSV）核心机制总览

PSV 在 `CausalVTG` 基线（`CausalAdapter + ConvPyramid + class_head/coord_head + global_head`）上引入两部分机制，**不改动主干生成的 Top-1 预测时间窗 `[t_s, t_e]`**：

### 2.1 训练期：负视频候选峰值监督（NCPS）
- **实现文件**：`models/ncps.py`, `models/new_vtg.py`, `models/loss.py`
- **负视频对构造（每批 `2B` 对）**：
  - 循环移位负视频：$j_i^{(s)} = (i+1) \bmod B$
  - 批内难负视频：基于查询向量平均池化的余弦相似度，屏蔽冲突后取最大相似度视频 $j_i^{(h)}$
- **查询冲突表掩码**：按规范化查询文本索引训练集正视频关系生成有向冲突矩阵 $C_{i,j} \in \{0,1\}$；同一视频或已知正视频置 $C_{i,j}=1$，对应负对有效掩码为 $0$，避免误压正样本。
- **仅分类头前向（保护边界回归）**：负视频对只走 `NewVTG._run_pyramid_class_only`，跳过 `coord_head` 与 `coef`，因此峰值损失对边界回归头的梯度严格为 `0`。
- **最大候选峰 + FP32 Softplus 损失**：屏蔽 padding 位置，取有效候选最大值 $p_r^- = \max_{m \in \mathcal{V}_r} c_{r,m}^-$（并列最高采用固定对称权重 $\alpha_{r,m}$ 均分次梯度），在 FP32 下计算：
  $$\mathcal{L}_{\text{peak}} = \frac{\sum_{r \in \mathcal{A}} \gamma_r \log(1 + \exp(\tilde{p}_r^-))}{\sum_{r \in \mathcal{A}} \gamma_r}, \qquad \mathcal{L} = \mathcal{L}_{\text{cls}} + \mathcal{L}_{\text{reg}} + \mathcal{L}_{\text{sal}} + \mathcal{L}_{\text{neg}} + \lambda_{\text{peak}}\mathcal{L}_{\text{peak}}$$
  其中默认 $\gamma_r = 0.5$，$\lambda_{\text{peak}} = 0.02$。

### 2.2 推理期：冻结片段语义校验头 + 贝叶斯期望得分阈值
- **实现文件**：`models/ncps_semantic_head.py`, `tools/train_semantic_head.py`, `tools/r01_eval_integrated.py`
- **原始特征旁路（`provide_semantic_raw=True`）**：直接复用数据加载阶段读取的未参与主干适配的 InternVideo2 原始特征：
  - 视觉侧：逐帧 $L_2$ 归一化特征 $\hat{\mathbf{h}}_t$（768 维）；训练正样本按帧区间与 GT 时间窗的重叠长度加权平均（异常反序窗交换、零重叠回退最近帧）。
  - 文本侧：归一化前词特征拼接 $\mathbf{u}_{\text{raw}} = [\mathbf{w}_L;\ \frac{1}{L-1}\sum_{l=2}^L \mathbf{w}_l]$（8192 维）。
- **对比投影头训练后冻结**：仅在 `train_sub` 正样本上用训练集 z-score 标准化并截断至 `[-6, 6]`，单层线性投影至 384 维（视觉 Dropout `0.40`，文本 Dropout `0.60`），对称 InfoNCE（`scale=18.0`, 16 epochs, `bs=512`, `AdamW lr=2.5e-4, wd=0.03`），完成后冻结。
- **6 维校准特征**：提取帧级相似度曲线（`scale=18.0`）的 4 项统计量——均值 $e_0$、补零 `k=5` 滑动平均最大值 $e_1$、有效帧投影求和再算余弦相似度 $e_2$、最大值 $e_3$，与主干融合分数 $\mathrm{gp}_i = g_i + \max_{m \in \mathcal{V}_i} c_{i,m}$ 拼接为：
  $$\mathbf{x}_i = [\mathrm{gp}_i,\ \mathrm{clip}(\mathrm{gp}_i, -1, 1),\ e_{i,0},\ e_{i,1},\ e_{i,2},\ e_{i,3}]$$
- **概率校准与零测试集调参阈值**：在独立开发集 `dev_rf` 上拟合 `StandardScaler + L2 LogisticRegression(C=0.1)` 输出校准 logit $z_i$；按接受期望得分 $\pi_i \mu_{\text{dev}}$ 与拒答期望得分 $1-\pi_i$ 平衡，直接确定阈值：
  $$\theta = \log\!\left(\frac{1}{\mu_{\text{dev}}}\right)$$
- **单检查点打包**：视觉/文本标准化统计量、投影权重、逻辑回归参数及 `threshold` 全部作为 buffer 写入同一个 `model.pth`。

---

## 3. 最终实测基准性能（模块 2 对比基准）

> 所有 PSV 数值均来自服务器磁盘实测 FP32 评估产物，无任何测试集调参。`mIoU` 采用两个数据集统一的开放集评测口径（与 CausalVTG Table 3 一致）。

### 3.1 Charades-STA-RF（`n_rows=3720`, `μ_dev=0.5797`, `θ=0.5452`）

| 方法 / 配置 | Acc | R1@0.3 | R1@0.5 | R1@0.7 | mIoU | AUROC | CR | PosIoU | FPR | TPR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| CausalVTG (Table 3) | 84.78 | 76.22 | 71.07 | 61.03 | 67.86 | — | — | — | — | — |
| PSV 纯主干 `s7` (`gp >= 0`) | 85.56 | 77.90 | 73.58 | 64.35 | 68.69 | 0.9244 | 42.58 | 26.10 | 0.1484 | 0.8597 |
| **PSV 统一单模型 `s7`（交付基线）** | **86.77** | **79.46** | **75.40** | **66.64** | **70.64** | **0.9471** | **45.54** | **25.10** | **0.0892** | **0.8247** |
| PSV 纯主干 5-seed mean (`gp >= 0`) | 85.35 | 77.15 | 72.93 | 63.56 | 68.14 | 0.9240 | 42.30 | 25.84 | 0.1540 | 0.8611 |
| **PSV 统一单模型 5-seed mean** | **86.72** | **78.84** | **74.84** | **65.99** | **70.24** | **0.9459** | **45.37** | **24.87** | **0.0926** | **0.8269** |

- 实测核验（`final_unified_s7_charades/forward_count.json`）：`n_batches=59`, `model=adapter=pyramid=semantic_head=59`, `single_forward_per_batch=true`。
- `final_unified_s7_charades/metrics.json` 接受/拒答计数：`n_accept=1700, n_reject=2020, n_pos_rej=326, n_neg_acc=166`（vs 纯主干 `n_pos_rej=261, n_neg_acc=276`）。

### 3.2 ActivityNet-RF（`n_rows=34041`, `μ_dev=0.4500`, `θ=0.7986`）

| 方法 / 配置 | Acc | R1@0.3 | R1@0.5 | R1@0.7 | mIoU | AUROC | CR | PosIoU | FPR | TPR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| CausalVTG (Table 3) | 89.20 | 72.70 | 63.62 | 54.64 | 63.82 | — | — | — | — | — |
| PSV 纯主干 `s7` (`gp >= 0`) | 90.80 | 75.34 | 67.08 | 57.89 | 66.59 | 0.9672 | 45.02 | 21.57 | 0.0999 | 0.9160 |
| **PSV 统一单模型 `s7`（交付基线）** | **91.76** | **75.64** | **67.14** | **57.70** | **66.67** | **0.9741** | **44.60** | **22.07** | **0.1083** | **0.9436** |
| PSV 纯主干 5-seed mean (`gp >= 0`) | 90.73 | 75.28 | 67.13 | 58.12 | 66.63 | 0.9669 | 44.95 | 21.68 | 0.1013 | 0.9160 |
| **PSV 统一单模型 5-seed mean** | **91.76** | **75.60** | **67.21** | **57.96** | **66.72** | **0.9740** | **44.54** | **22.18** | **0.1096** | **0.9447** |

- 实测核验（`final_unified_s7_activitynet/forward_count.json`）：`n_batches=532`, `model=adapter=pyramid=semantic_head=532`, `single_forward_per_batch=true`。
- `final_unified_s7_activitynet/metrics.json` 接受/拒答计数：`n_accept=17898, n_reject=16143, n_pos_rej=960, n_neg_acc=1844`（vs 纯主干 `n_pos_rej=1430, n_neg_acc=1701`）。
- 5 种子诊断参考（仅分析，不作选参）：在 ActivityNet 上匹配纯主干 FPR（`0.1013`）时，PSV `mIoU=67.00, Acc=91.82`；说明语义头确实提供了正向拒答排序增益（AUROC `0.9669 -> 0.9740`）。

### 3.3 已冻结的 6 维校准参数（`cal_bayes.json`）

- **Charades (`semantic_head/cal_bayes.json`)**: `threshold=0.5452021665112187`, `bias=-0.28276504864184776`, `weight=[0.8541, 0.5456, 0.0520, 0.3440, -0.0329, 1.2795]`
- **ActivityNet (`semantic_head_anet/cal_bayes.json`)**: `threshold=0.7985773005665271`, `bias=-0.4022071658249628`, `weight=[1.9971, 0.2883, 0.6248, 0.3524, 0.5343, 1.3160]`

---

## 4. 代码结构、关键产物与核心接口（模块 2 接入点）

### 4.1 代码目录树
```text
/data/chenyuan/videogrounding/work2/PSV-module/
├── configs/
│   ├── charades/
│   │   ├── ncps_r01_e2_train_sub_ep50_s30_k256.py    # 90% train_sub（用于拟合校准与 dev_rf 评测）
│   │   └── ncps_r01_e4_full_ep50_s30_k256.py         # 100% full train（K=256, 50ep, step=[30]）
│   └── activitynet/
│       ├── ncps_r01_anet_e3_train_sub_ep50_s30_k64.py # 90% train_sub
│       └── ncps_r01_anet_e4_full_ep50_s30_k64.py     # 100% full train（K=64, 50ep, step=[30]）
├── data/                                             # charades / activitynet 的 jsonl 划分与零泄漏 K-Means 聚类
├── datasets/
│   ├── new_grounding.py                              # NewGrounding 数据集（支持 provide_semantic_raw 旁路）
│   └── eval/{evaluation.py,openset_eval.py,utils.py} # 开放集与定位评测工具
├── features -> /data/chenyuan/videogrounding/VGDataset/CausalVTG_features
├── models/
│   ├── CausalAdapter.py                              # 跨模态适配器 + FrontDoorEncoder
│   ├── blocks.py                                     # MaskedDownsampleStage / ConvPyramid / AdaPooling / ConvHead
│   ├── generator.py                                  # 点/候选生成器
│   ├── ncps.py                                       # NCPS 负视频构造、冲突掩码与最大候选峰工具
│   ├── ncps_semantic_head.py                         # NCPSSemanticHead（冻结对比投影 + 6 维校准）
│   ├── new_vtg.py                                    # NewVTG 主模型（核心接入点）
│   └── loss.py                                       # SampledNCELoss / BundleLoss（含 loss_peak）
├── scripts/                                          # 从头训练与多卡补跑脚本
└── tools/
    ├── launch.py                                     # 主干训练入口（含 manifest / neg_trace）
    ├── eval_ncps.py                                  # 纯主干 FP32 评测入口
    ├── train_semantic_head.py                        # 语义头训练 + 6 维逻辑回归校准
    ├── r01_eval_integrated.py                        # 单检查点打包 + 严格 FP32 单次前向评测
    ├── analyze_unified_r01.py                        # 5 种子统一汇总与贝叶斯阈值诊断
    ├── fit_p0_clusters.py                            # 训练集 K-Means 聚类（已改为相对路径）
    └── test_r01_semantic_head.py                     # 自包含单元测试（无需权重）
```

### 4.2 `work_dirs/r01_scratch/` 关键产物索引（均被 `.gitignore` 忽略，本地保留）
- **最终交付单检查点（推荐模块 2 直接加载或对比）**：
  - `work_dirs/r01_scratch/final_unified_s7_charades/{model.pth,config.py,metrics.json,forward_count.json,manifest.json,predictions.jsonl,upstream.json}`（`model.pth` `37M`）
  - `work_dirs/r01_scratch/final_unified_s7_activitynet/{model.pth,config.py,metrics.json,forward_count.json,manifest.json,predictions.jsonl}`（`model.pth` `39M`）
- **5 种子主干权重**（`s7, s42, s100, s123, s2026`）：
  - Charades: `work_dirs/r01_scratch/ch_e4_k256_s{7,42,100,123,2026}/epoch_50.pth`
  - ActivityNet: `work_dirs/r01_scratch/anet_e4_k64_s{7,42,100,123,2026}/epoch_50.pth`
- **90% `train_sub` 主干与 dev_rf 预测**（零泄漏校准拟合源）：
  - `ch_e2_s42/`, `ch_e2_s2026/`, `eval_dev_ch_e2_s42/`, `eval_dev_ch_e2_s2026/`
  - `eval_dev_anet_e3_s42/predictions.json`（已从旧目录拷贝并校验 SHA-256，本目录完全独立）
- **冻结语义头与校准参数**：
  - `work_dirs/r01_scratch/semantic_head/{head.pt,cal.json,cal_bayes.json,dev.npz,dev_cv_summary.json}`
  - `work_dirs/r01_scratch/semantic_head_anet/{head.pt,cal.json,cal_bayes.json,dev.npz,dev_cv_summary.json}`
- **汇总表**：`work_dirs/r01_scratch/summary_unified_r01_5seed.json`（以及 `summary_5seed_all.json`, `summary_charades.json`, `summary_activitynet.json`）

### 4.3 核心类与模块 2 推荐扩展钩子
- **`models/new_vtg.py::NewVTG`**
  - `__init__(..., semantic_head_cfg=None)`：可选挂载 `self.semantic_head`。
  - `_run_pyramid_heads(self, video_emb, video_msk)`：完整金字塔 + `class_head` + `coord_head`（**定位/边界改进建议接入此处或 `ConvPyramid` / `coord_head` / 后处理**）。
  - `_run_pyramid_class_only(self, video_emb, video_msk)`：NCPS 负视频专用只分类路径（若模块 2 修改金字塔结构，务必同步保持两条路径兼容，并验证 `coord_head` 不收 `L_peak` 梯度）。
  - `forward(self, data, mode="test")`：推理务必走 `mode="test"`；第 315–333 行挂载 `self.semantic_head`。
- **`models/loss.py::BundleLoss`**
  - `loss_cls`, `loss_reg`, `loss_sal`, `loss_neg`, `loss_peak`（`FocalLoss 1.0`, `L1Loss 0.2`, `SampledNCELoss 0.01`, `DynamicBCELoss 0.1`, `loss_peak 0.02`）。新增训练损失可在此处并入并注册配置。
- **`models/CausalAdapter.py::CausalAdapter`**：`forward(..., return_prefusion=False)`。
- **`models/blocks.py::ConvPyramid / AdaPooling / ConvHead`**：带 mask 的多尺度下采样金字塔与检测头。
- **`models/ncps_semantic_head.py::NCPSSemanticHead`**：`load_from_offline(head_pt_path, cal_json_path)`、`forward(video_raw, video_msk, text_stat, gp_logit)`。
- **`datasets/new_grounding.py::NewGrounding`**：开启 `provide_semantic_raw=True` 时额外返回原始视觉与文本统计量供 `NCPSSemanticHead` 使用。

---

## 5. 常用验证与复现命令

```bash
cd /data/chenyuan/videogrounding/work2/PSV-module
PY=/data/chenyuan/environments/causalvtg/bin/python

# 1. 自包含单元测试（无需权重）
$PY -B tools/test_r01_semantic_head.py

# 2. 复现 5 种子统一汇总与贝叶斯阈值诊断
$PY tools/analyze_unified_r01.py

# 3. 训练主干（示例：Charades E4 s7）
CUDA_VISIBLE_DEVICES=1 $PY -Bu tools/launch.py \
  --config configs/charades/ncps_r01_e4_full_ep50_s30_k256.py \
  --work_dir work_dirs/r01_scratch/ch_e4_k256_s7 \
  --seed 7 --amp fp16

# 4. 评测 dev_rf（用于零泄漏校准拟合）
CUDA_VISIBLE_DEVICES=1 $PY -Bu tools/eval_ncps.py \
  --config configs/charades/ncps_r01_e2_train_sub_ep50_s30_k256.py \
  --checkpoint work_dirs/r01_scratch/ch_e2_s42/epoch_50.pth \
  --split_path data/charades/charades_sta_dev_rf.jsonl \
  --out work_dirs/r01_scratch/eval_dev_ch_e2_s42

# 5. 训练语义拒答头并拟合校准（ActivityNet 请加 --fps 0.5 --device cuda 并指定 --video_dir/--text_dir 或 --features_dir）
$PY -Bu tools/train_semantic_head.py \
  --train_jsonl data/charades/charades_sta_train_sub.jsonl \
  --dev_predictions work_dirs/r01_scratch/eval_dev_ch_e2_s42/predictions.json \
  --features_dir features/Charades \
  --out_dir work_dirs/r01_scratch/semantic_head

# 6. 单检查点打包 + 严格 FP32 单次前向评测（mode=enable）
CUDA_VISIBLE_DEVICES=1 $PY -Bu tools/r01_eval_integrated.py \
  --mode enable \
  --config configs/charades/ncps_r01_e4_full_ep50_s30_k256.py \
  --base_checkpoint work_dirs/r01_scratch/ch_e4_k256_s7/epoch_50.pth \
  --split_path data/charades/charades_sta_test_rf.jsonl \
  --head_pt work_dirs/r01_scratch/semantic_head/head.pt \
  --cal_json work_dirs/r01_scratch/semantic_head/cal_bayes.json \
  --out work_dirs/r01_scratch/final_unified_s7_charades
```

---

## 6. 给模块 2（新会话）的诊断结论、实验协议与避坑指南

### 6.1 性能现状与模块 2 提点方向
- **PSV 已解决的问题**：负视频局部假峰抑制 + 独立原始特征语义校验，把拒答 AUROC 推高至 Charades **`0.9459`**（`+0.0219`）、ActivityNet **`0.9740`**（`+0.0071`），同时 `s7` 在两个数据集上全面超越 `CausalVTG Table 3`（Charades `mIoU +2.78`, `Acc +1.99`；ActivityNet `mIoU +2.85`, `Acc +2.56`）。
- **尚未解决的瓶颈（模块 2 重点）**：PSV **没有修改任何预测时间窗**，目前开放集总指标的剩余天花板主要卡在**正样本定位质量**（尤其 ActivityNet 的 `mean_pos_IoU ≈ 0.45–0.46`, `R1@0.7 ≈ 57.7%–58.0%`, `PosIoU ≈ 22.1`）。
  - **双重收益机制**：模块 2 若能提升正样本定位 IoU（`R1@0.5 / R1@0.7`、`mean_pos_IoU`），不仅直接抬高 `PosIoU` 与 `mIoU`，还会增大 $\mu_{\text{dev}}$、自然降低贝叶斯阈值 $\theta = \log(1/\mu_{\text{dev}})$，从而同时减少正样本误拒、进一步放大开放集 `Acc` 和 `mIoU` 的增益。
- **历史探索参考（避免重复踩坑）**：归档目录 `/data/chenyuan/videogrounding/work2/module1_drafts_archive/NCPS-VTG/logDocs/` 保存了此前 P1 / P2 Round 1–6 的完整方案与独立评审报告（如 `NCPS_VTG_P2_Round*_Independent_Review.md`），设计模块 2 时可直接查阅哪些后处理/边界精修假设已经验证无效。

### 6.2 必须遵守的 5 条工程与评测红线
1. **严格单次前向**：评测务必使用 `NewVTG.forward(..., mode="test")`（注意 `mode="eval"` 会触发负分支导致每批跑 3 次主干），并核验 `forward_count.json` 中 `single_forward_per_batch: true`。
2. **零测试集泄漏**：聚类、语义头、校准器与阈值 $\theta$ **只能使用 `train_sub` / `full_train` / `dev_rf`**，禁止用 `test_rf` 选阈值或调超参；任何方案改动后均须用 **同一种子 + 同一统一规则** 同时报 Charades-STA-RF 与 ActivityNet-RF。
3. **ActivityNet 数据细节**：ActivityNet 特征采样率是 **`fps=0.5`**（每帧 2 秒，与 Charades `fps=1` 不同），且 `activitynet_train_sub.jsonl` 存在 4 条异常 GT 时间窗（`end <= start`）；`train_semantic_head.py` 已做窗端点交换/截断和最近帧回退处理。
4. **评估与对齐**：模块 2 修改模型或引入新头时，先在 `dev_rf` 上完成消融，再按 `s7` 快速对比、核心结论跑满 `5-seed (s7, s42, s100, s123, s2026)`，并始终以 `PSV 统一单模型` 和 `CausalVTG Table 3` 作为双基准。
5. **Git 大文件规范**：仓库根目录 `.gitignore` 已忽略 `PSV-module/work_dirs/`、`neg_trace.jsonl`、`*.pth/*.pt/*.npz` 等大文件（GitHub 单文件上限 100MB）。新代码与小体积配置/文档可直接提交，权重与缓存务必放在 `work_dirs/` 下。

### 6.3 新会话开场建议
开启新会话后，可以直接发送：
> 请先通过 `ssh mlvc107` 阅读 `/data/chenyuan/videogrounding/work2/PSV-module/DELIVERY_HANDOFF.md`，在此基础上我们开始设计和实现模块 2：……
