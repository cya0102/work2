# 模块二方案二（Plan 02）：检测对齐的一维连续边界分布与双分支质量隔离头（DABD）

> **副标题**：*Detection-Aligned Boundary Distribution with Gradient-Isolated Quality Estimation for Open-Set Video Temporal Grounding*
>
> **目标代码库（严格只读基线）**：`/data/chenyuan/videogrounding/work2/PSV-module`
> **本文档路径**：`/data/chenyuan/videogrounding/work2/plans/Plan_02_Detection_Aligned_Boundary_Distribution.md`
> **运行环境约束**：`/data/chenyuan/environments/causalvtg/bin/python`（`torch==2.2.1+cu118`, `torchvision==0.17.1+cu118`, `scipy==1.16.3`, `scikit-learn==1.4.1.post1`, `nncore==0.4.4`, `numpy`；**零自定义 CUDA 编译、零 `einops`/`timm`/`mmcv`/`DeformableAttn` 依赖**）
> **硬件预算**：单卡 TITAN RTX (24 GB) / RTX 3090 (24 GB)

---

## 1. 方案概览与核心亮点

### 1.1 一句话定位

在不破坏 `PSV-module` 单次前向契约、贝叶斯拒答框架与 NCPS 负视频梯度隔离的前提下，针对 `BundleLoss` 中**硬二值中心采样（`sample_radius=1.5`）+ 朴素 `L1Loss(0.2)` 点回归 + 分类/定位完全解耦**三大结构性病灶，从 **2024–2025 目标检测顶会（ICLR 2025 Spotlight、CVPR 2025、NeurIPS 2024、CVPR 2024）** 跨领域重构出一套纯 PyTorch 2.2.1 实现的 **DABD（Detection-Aligned Boundary Distribution）** 定位与质量对齐模块。

### 1.2 四大核心组件总览

| 组件 | 英文缩写 | 解决的核心痛点 | 关键原创改造 |
| :--- | :--- | :--- | :--- |
| **1. 非均匀正半轴边界分布与单遍头内残差精修** | `NUBD-1D` + `IHDR-1D` | 朴素 `exp(coord_head) * coef` 点回归无法刻画模糊起止边界（尤其 ActivityNet `fps=0.5` 即 2s/帧）；`L1Loss(0.2)` 对 tIoU 失感 | 舍弃 2D DETR 的对称负半轴，构建 strictly positive 非均匀几何支撑集 $\mathbf{w}\in\mathbb{R}_{\ge 0}^{K+1}$ 并耦合可学习 `coef[i]`；用纯 PyTorch `gather+lerp` 边界特征采样完成**单遍**两步残差分布精修 |
| **1b. 尺度均衡显著性门控（可消融开关）** | `SalGate-1D` | 多尺度金字塔（stride 1..16）存在长短事件尺度偏置与背景干扰 | 直接适配 `Salience DETR` `MaskPredictor`（局部分支 + **掩码全局均值池化**分支）仅调制定位分布头输入特征（**严格不进入负分支**），可选跨层均衡 `BCE` 辅助监督 |
| **2. 一维动态任务对齐分配与异常 GT 清洗** | `DTA-1D` | 硬二值 `sample_radius=1.5` 对长短事件存在尺度偏置，且对 `tIoU=0.25` 与 `tIoU=0.85` 候选赋予相同 `1.0` 目标 | `torch.no_grad()` 内基于 $s^\alpha \cdot \text{tIoU}_{1D}^\beta$ 的双视图（O2M `top-k` + O2O `top-1`）软分配 + `EpochSyncHook` 驱动早期预热；显式清洗 `activitynet_train_sub.jsonl` 已核验的 4 条 `end <= start` 异常标注 |
| **3. 分布式细粒度与匹配度感知联合损失** | `FGL-1D` + `tGIoU-1D` + `DDF-1D` + `MAL-1D` | 早期/低 IoU 样本梯度消失或被过度压制；单一 L1 在大误差和边界尾部缺乏尺度不变性 | 以 IoU 加权单峰分布焦损 `FGL-1D` + 闭式 `1 - tGIoU_1D` + 步间自蒸馏 `DDF-1D` 取代裸 L1；用 `MAL-1D`（目标 $y=\tilde{t}^\gamma$，正权重恒为 `1`）解决低质量匹配优化坍塌 |
| **4. 零泄漏隔离质量校准头** | `ISO-LQE-1D` | 若直接把定位分布特征加到 `class_head` 上，会导致 NCPS `loss_peak` 梯度污染定位头，或产生正负分支训练-推理不一致 | 保留 `class_head` 单独走 `_run_pyramid_class_only`（**`loss_peak` 对所有定位参数梯度严格为 0**）；独立 `LQE1D` 仅读取 **detached** 边界分布统计量（top-$k$ 概率/均值/熵/方差）预测 $\hat{q}\approx\text{tIoU}$，并以**非正惩罚项** $\alpha_q \log \hat{q} \le 0$ 修正排序 |

### 1.3 相对于现有 `PSV-module` 基线的核心差异与轻量化指标

| 维度 | `PSV-module`（当前基线） | `PSV + DABD`（本方案） |
| :--- | :--- | :--- |
| 候选分配 | 硬二值中心采样 `sample_radius=1.5`（静态） | `DTA-1D` 动态任务对齐软目标（`no_grad`）+ 早期预热保护 |
| 分类监督 | `FocalLoss(1.0)`，目标 $c_{\text{tgt}}\in\{0,1\}$ | `MAL-1D(1.0)`，目标 $y_m = \tilde{t}_m^\gamma \in [0,1]$（保留 `loss_peak` 纯净） |
| 边界表示 | 点回归 `exp(coord_head) * coef[i]`（2 维） | 正半轴非均匀离散分布 `K+1=17` bin/侧（34 维）+ `IHDR-1D` 单遍精修 |
| 边界损失 | 裸 `L1Loss(0.2)` | `FGL-1D` + `1 - tGIoU_1D` + `DDF-1D` 自蒸馏 + 可选轻量 `L1` 锚定 |
| 推理 Top-1 排序 | 仅 `class_head` logit `c_raw` | `c_raw + α_q * log(q_lqe)`（`q_lqe ∈ (0,1]`，严格单调不抬高负视频峰值） |
| `loss_peak` 梯度隔离 | `coord_head` / `coef` 无梯度 | `BoundaryDistHead1D` / `coef` / `LQE1D` 均**不进入**负分支，严格零梯度 |
| 前向次数（`mode="test"`） | 1 次（`single_forward_per_batch=true`） | **严格 1 次**（`single_forward_per_batch=true`） |
| 额外参数量（实测代码核算） | 基准（`coord_head`: `198,402` 参数） | **`BoundaryDistHead1D` `270,340` + `IsolatedLQE1D` `5,185`（+ 可选 `ScaleAwareSalienceGate1D` `19,585`）→ 净增 `+77,123` / `+96,708` 参数（`< 1.0%`）** |
| 显存与耗时增量 | `B=64`，24GB GPU | **显存 `< +0.5 GB`，单 epoch 训练耗时 `< +8%`** |

### 1.4 严格基准对照锚点（引自 `PSV-module/DELIVERY_HANDOFF.md`）

| 数据集 | 配置 | Acc | R1@0.3 | R1@0.5 | R1@0.7 | mIoU | AUROC | PosIoU | $\mu_{\text{dev}}$ / $\theta$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Charades-STA-RF** (`n_rows=3720`) | CausalVTG Table 3 | 84.78 | — | — | — | 67.86 | — | — | — |
| Charades-STA-RF | PSV 纯主干 `s7` (`gp >= 0`) | 85.56 | 77.90 | 73.58 | 64.35 | 68.69 | 0.9244 | 26.10 | — |
| Charades-STA-RF | **PSV 统一单模型 `s7`** | **86.77** | **79.46** | **75.40** | **66.64** | **70.64** | **0.9471** | **25.10** | `0.5797 / 0.5452` |
| Charades-STA-RF | **PSV 统一单模型 5-seed mean** | **86.72** | **78.84** | **74.84** | **65.99** | **70.24** | **0.9459** | **24.87** | `0.5797 / 0.5452` |
| **ActivityNet-RF** (`n_rows=34041`) | CausalVTG Table 3 | 89.20 | — | — | — | 63.82 | — | — | — |
| ActivityNet-RF | PSV 纯主干 `s7` (`gp >= 0`) | 90.80 | 75.34 | 67.08 | 57.89 | 66.59 | 0.9672 | 21.57 | — |
| ActivityNet-RF | **PSV 统一单模型 `s7`** | **91.76** | **75.64** | **67.14** | **57.70** | **66.67** | **0.9741** | **22.07** | `0.4500 / 0.7986` |
| ActivityNet-RF | **PSV 统一单模型 5-seed mean** | **91.76** | **75.60** | **67.21** | **57.96** | **66.72** | **0.9740** | **22.18** | `0.4500 / 0.7986` |

> **关键观察**：ActivityNet `PosIoU ≈ 22.1` 折算至正样本子集（约占 `~48%` 比例，参考 `μ_dev = 0.4500`）即 **`mean_pos_IoU ≈ 0.45–0.46`**、`R1@0.7 ≈ 57.7%–58.0%`，这正是本方案的主攻天花板。

---

## 2. 跨领域顶会/顶刊论文与官方代码库溯源表

> **合规核验声明**：以下 **5 篇核心论文**全部为 **2024–2025 年已正式录用/发表**的 **2D 目标检测** 顶会论文，**零**视频时序定位/Moment Retrieval/TSG/TAL 论文，**零** SSM/Mamba/光谱/小波/音频/保形预测/证据深度学习/注意力汇聚/最优传输/双曲嵌入论文，**零**未录用 arXiv 预印本，**零** 2020–2023 经典方法充当核心论文。每篇官方 GitHub 仓库及核心类/函数均已直接通过 HTTP 拉取源码核验。

| # | 论文完整标题与作者 | 录用会议与年份 | 原始领域 | 论文官方链接 | 已核验官方 GitHub 仓库 | 已核验源码文件与核心类/函数 | 借用的原机制 → 本方案的 1D 转化改造 |
| :---: | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1** | **D-FINE: Redefine Regression Task of DETRs as Fine-grained Distribution Refinement**<br>Yansong Peng, Hebei Li, Peixi Wu, Yueyi Zhang, Xiaoyan Sun, Feng Wu | **ICLR 2025 Spotlight** | 实时 2D 目标检测（DETR） | [OpenReview](https://openreview.net/forum?id=WlRaSm4Eyd) | [Peterande/D-FINE](https://github.com/Peterande/D-FINE) | `src/zoo/dfine/dfine_decoder.py`: `Integral`, `LQE`, `TransformerDecoder.forward`<br>`src/zoo/dfine/dfine_criterion.py`: `DFINECriterion.loss_local`, `unimodal_distribution_focal_loss`<br>`src/zoo/dfine/dfine_utils.py`: `weighting_function`, `translate_gt`, `distance2bbox`, `bbox2distance` | 非均匀权重函数 `W(n)` + `Integral` 期望解码 + IoU 加权 `UDFL (FGL)` + 层间 KL 自蒸馏 `DDF` + 分布式 `LQE`（top-$k$+均值）<br>→ 转化为 **正半轴单边非均匀分布 `NUBD-1D`** + 单遍头内 `IHDR-1D` + **带熵/标准差且 `detach` 隔离的 `ISO-LQE-1D`** |
| **2** | **DEIM: DETR with Improved Matching for Fast Convergence**<br>Shihua Huang, Zhichao Lu, Xiaodong Cun, Yongjun Yu, Xiao Zhou, Xi Shen | **CVPR 2025** | 实时 2D 目标检测（DETR） | [CVF OpenAccess](https://openaccess.thecvf.com/content/CVPR2025/html/Huang_DEIM_DETR_with_Improved_Matching_for_Fast_Convergence_CVPR_2025_paper.html) | [Intellindust-AI-Lab/DEIM](https://github.com/Intellindust-AI-Lab/DEIM) | `engine/deim/deim_criterion.py`: `DEIMCriterion.loss_labels_mal`, `DEIMCriterion.loss_local` | Matchability-Aware Loss（`MAL`）：目标 $y=\text{IoU}^\gamma$，权重 $w=\alpha \hat{p}^\gamma(1-t)+t$（使用二值匹配指示 $t$ 代替连续 IoU 权重），解决低质量正样本在训练早期被抑制的问题<br>→ 转化为 **`MAL-1D`**，结合 `DTA-1D` 软分配驱动 `class_head` 对齐定位质量 |
| **3** | **YOLOv10: Real-Time End-to-End Object Detection**<br>Ao Wang, Hui Chen, Lihao Liu, Kai Chen, Zijia Lin, Jungong Han, Guiguang Ding | **NeurIPS 2024** | 实时 2D 密集目标检测（YOLO） | [NeurIPS 2024](https://proceedings.neurips.cc) / [arXiv:2405.14458](https://arxiv.org/abs/2405.14458) | [THU-MIG/yolov10](https://github.com/THU-MIG/yolov10) | `ultralytics/utils/loss.py`: `v10DetectLoss`, `BboxLoss`<br>`ultralytics/utils/tal.py`: `TaskAlignedAssigner.get_box_metrics`, `select_topk_candidates` | 一致性双标签分配（O2M `tal_topk=10` + O2O `tal_topk=1`）与任务对齐度度量 $s^\alpha \cdot u^\beta$ 及其归一化软目标 $\tilde{t}$<br>→ 转化为 **`DTA-1D`**（单头内并行 O2M 密集定位监督 + O2O 峰值对齐强化），无需双倍预测头开销 |
| **4** | **RT-DETR: DETRs Beat YOLOs on Real-time Object Detection**<br>Yian Zhao, Wenyu Lv, Shangliang Xu, Jinman Wei, Guanzhong Wang, Qingqing Dang, Yi Liu, Jie Chen | **CVPR 2024** | 实时 2D 目标检测（DETR） | [CVF OpenAccess](https://openaccess.thecvf.com/content/CVPR2024/html/Zhao_DETRs_Beat_YOLOs_on_Real-time_Object_Detection_CVPR_2024_paper.html) | [lyuwenyu/RT-DETR](https://github.com/lyuwenyu/RT-DETR) | `rtdetr_pytorch/src/zoo/rtdetr/rtdetr_criterion.py`: `loss_labels_vfl`<br>`rtdetr_pytorch/src/zoo/rtdetr/rtdetr_decoder.py`: `RTDETRTransformer._get_encoder_input` (`enc_score_head`, `topk`) | IoU-Aware 质量监督（`VFL` 基线对比项）与单次前向候选筛选时的分类-定位一致性思想<br>→ 在消融矩阵中作为 `VFL-1D vs MAL-1D` 直接对照，并指导 `decode_candidates_unified` 单遍 Top-1 选择对齐 |
| **5** | **Salience DETR: Enhancing Detection Transformer with Hierarchical Salience Filtering Refinement**<br>Xiuquan Hou, Meiqin Liu, Senlin Zhang, Ping Wei, Badong Chen | **CVPR 2024** | 2D 密集/多尺度目标检测（DETR） | [CVF OpenAccess](https://openaccess.thecvf.com/content/CVPR2024/html/Hou_Salience_DETR_Enhancing_Detection_Transformer_with_Hierarchical_Salience_Filtering_Refinement_CVPR_2024_paper.html) | [xiuqhou/Salience-DETR](https://github.com/xiuqhou/Salience-DETR) | `models/bricks/salience_transformer.py`: `MaskPredictor`（L16–41）, `SalienceTransformer.forward` | 局部+全局上下文拼接的前景显著性预测 `MaskPredictor`（`split(z_local, z_global)` → 全局均值拼接）及对金字塔尺度偏置的诊断<br>→ 实质性移植为纯 PyTorch **`ScaleAwareSalienceGate1D`**（改为 **`masked_mean_pool`** 保障 padding 不变，仅调制正分支定位头输入特征并配可选层级均衡 `BCE` 辅助监督，消融开关 `use_sal_gate`） |

> **历史脉络说明**：D-FINE 的 `unimodal_distribution_focal_loss` 与 YOLOv10 的 `TaskAlignedAssigner` / `BboxLoss._df_loss` 分别在 2024–2025 年实现了对早期离散分布与任务对齐思路的本质升级（非均匀曲率权重、解耦自蒸馏、匹配度感知损失 `MAL`、双视图一致分配）。本方案核心设计完全锚定于上述 **2024–2025 顶会工作**。

---

## 3. 故事线与科学问题二

### 3.1 科学问题二：开放集语义拒答已趋饱和后，定位精度的“分类-边界失配”瓶颈

模块一（PSV）通过负视频局部假峰抑制（`loss_peak`）与冻结原始特征的 6 维逻辑校准语义头（`NCPSSemanticHead`），将开放集拒答 `AUROC` 推高至 Charades **`0.9459`**（5-seed mean，相对纯主干 `+0.0219`）与 ActivityNet **`0.9740`**（`+0.0071`），**拒答排序本身已接近饱和**。然而，PSV **完全没有修改任何预测时间窗**：

- 在 Charades-STA-RF 上，`s7` 的 `R1@0.7 = 66.64%`、`PosIoU = 25.10`；
- 在 ActivityNet-RF 上，`s7` 的 `R1@0.7 = 57.70%`、`PosIoU = 22.07`，折算到正样本集合 **`mean_pos_IoU ≈ 0.45–0.46`**。

由此引出**科学问题二（Scientific Problem 2）**：

> **在单次前向、强负样本峰值抑制的开放集金字塔定位框架中，为什么模型能够准确判断“视频里有没有该查询”（AUROC 0.946 / 0.974），却难以在“有查询的正视频”中稳定选中并精准回归出高 tIoU 时间窗？**

### 3.2 技术难点

1. **分类与回归的双重失配（Classification-Localization Misalignment）**：
   `NewVTG` 的 `class_head` 与 `coord_head` 仅共享 `ConvPyramid` 特征，损失端 `FocalLoss(1.0)` 与 `L1Loss(0.2)` 互不知晓对方预测质量；推理时 `decode_candidates_unified` 仅按 `class_head` 原始 logit 排序选取 `Top-1`。高分类分数的时间窗往往是语义最显著的**片段核心**而非**完整起止边界**，导致选中的 `top1_cand_idx` 并非最优 tIoU 候选。
2. **点回归在低帧率模糊边界上的表达坍塌**：
   `coord_head(...).exp() * self.coef[i]` 输出的是狄拉克单点估计。对于 ActivityNet（`fps=0.5`，每帧覆盖 **2 秒**）中普遍存在的渐变起止、长动作（几十至数百秒），以及存在少量标注歧义/异常的边界，`L1Loss` 迫使网络输出条件中位数，既无法表达边界不确定性，也无法在训练中利用**IoU 敏感梯度**与**边缘局部视觉特征**进行精修。
3. **硬二值中心采样的尺度偏置（Scale Bias）**：
   `BundleLoss.get_target_single` 使用固定 `sample_radius=1.5` 与 `reg_range`，对 Charades（`strides=(1,2,4,8)`, 短动作多）与 ActivityNet（`strides=(1,2,4,8,16)`, 长短跨度极宽）施加同等二值标签 `c_tgt ∈ {0, 1}`，既压制了中心之外但高 tIoU 的候选，又对低 tIoU 中心点给予过度自信的 `1.0` 正标签。
4. **NCPS 负视频梯度隔离约束（最棘手的系统难点）**：
   常规目标检测（D-FINE / YOLOv10 / RT-DETR）中可以任意将边界分布统计量 `LQE(dist)` 直接相加到分类头 `cls_logit` 上，因为检测数据集没有“整图负样本局部假峰抑制损失” `loss_peak`。但在 `PSV-module` 中，`_run_pyramid_class_only` 强制要求负视频不经过 `coord_head` / `coef`：**如果分类-定位强耦合破坏了这一隔离，`loss_peak` 会向边界分布头回传有害梯度（逼迫模型在负视频上把分布拉平/推向极端），同时带来正负分支 logit 尺度漂移！**

### 3.3 动机二：从“静态单点回归”转向“检测对齐的分布-质量双隔离范式”

- **为什么历史 P2 Round 1–6 的冻结后处理精修全部失败？**
  此前的 P2 Round 1–6 在冻结主干预测窗上尝试固定比例扩缩（±5% / ±10% / ±20%）等无特征后处理，之所以失效，是因为**定位误差是非均匀、样本相关的（部分事件过短、部分过长、部分整体偏移，且 `top1_cand_idx` 本身选错）**。静态后处理无法区分“边界不确定”与“选错了金字塔候选”，更无法获得端到端 `tIoU` 梯度反馈。
- **为什么选择 2024–2025 目标检测跨领域范式？**
  现代单阶段/DETR 检测器（D-FINE、DEIM、YOLOv10、RT-DETR、Salience DETR）正好在过去两年彻底攻克了**“单次前向下的分类-定位失配、模糊边界概率建模、以及低质量正样本优化坍塌”**三个同构问题，且全部可在纯 PyTorch 2.2.1 算子上零 CUDA 依赖复现。

### 3.4 与 PSV 贝叶斯阈值 $\theta = \log(1/\mu_{\text{dev}})$ 的双重收益闭环

`PSV-module` 交付的 `NCPSSemanticHead` 采用**零测试集调参**的期望得分贝叶斯阈值：
$$\theta = \log\!\left(\frac{1}{\mu_{\text{dev}}}\right), \qquad \mu_{\text{dev}} = \mathbb{E}_{(v,q)\in \text{dev\_rf}^+}\!\left[\text{tIoU}_{1D}(\hat{b}_1, b_{\text{gt}})\right]$$

当 `DABD` 在端到端训练中同时提升 **边界回归精度（`R1@0.7`↑）** 与 **Top-1 候选排序精度（选对高 IoU 窗口）** 时，会触发一个严格的数学双重收益闭环：

```mermaid
flowchart LR
    A["DABD 训练阶段\nNUBD-1D + IHDR-1D\nDTA-1D + MAL-1D + FGL-1D/tGIoU-1D"] --> B["正样本定位质量提升\nmean_pos_IoU ↑\nR1@0.5 / R1@0.7 ↑"]
    B --> C["直接收益 #1\nPosIoU ↑, mIoU ↑"]
    B --> D["验证集期望正样本 IoU\nμ_dev ↑"]
    D --> E["贝叶斯最优阈值自动下降\nθ = log(1 / μ_dev) ↓"]
    E --> F["直接收益 #2\n正样本误拒 n_pos_rej ↓\nTPR ↑, 开放集 Acc ↑, mIoU 二次 ↑"]
    G["ISO-LQE-1D 非正惩罚\nα_q · log(q_lqe) ≤ 0"] --> B
    G --> H["副收益（若开启 joint_rank）\n负视频分布平坦 → 额外压低 p_logit\nAUROC 维持或微升"]
```

**定量直觉（灵敏度估算）**：
以 ActivityNet 为例，当前 $\mu_{\text{dev}} = 0.4500 \Rightarrow \theta = \ln(1/0.4500) = 0.7986$。
- 若 `mean_pos_IoU` 提升 `+0.03`（`+3.0 pts`）至 `0.4800`，则 $\theta$ 自动由 **`0.7986` 降至 `0.7340`**（降幅 `0.0646`）；
- 若提升 `+0.05` 至 `0.5000`，则 $\theta$ 自动由 **`0.7986` 降至 `0.6931`**（降幅 `0.1055`）。
由于 $\text{d}\theta / \text{d}\mu_{\text{dev}} = -1/\mu_{\text{dev}}$，**正样本 IoU 越低的数据集（恰恰是 ActivityNet，`-2.22/unit` vs Charades `-1.73/unit`），阈值下降与开放集增益的杠杆系数越大！** 这一理论特性使 DABD 与 PSV 形成了高度互补的闭环叙事。

---

## 4. 方法设计与严格数学推导

### 4.1 为何朴素 2D → 1D 移植会失败？

在给出公式之前，先显式指出三个直接照搬 2D DETR/YOLO 代码会引发的失败模式：

1. **D-FINE 的对称支撑集 `[-U_2, +U_2]` 在锚点金字塔上浪费一半容量**：
   D-FINE 预测相对**初始提议框边缘**的有符号微调量，需要正负双边 bin；而 `PSV-module` 无初始提议框，`PointGenerator` 仅提供 `[t_m, r_min, r_max, s_m]`，有效正样本恒满足 $d_s = t_m - t_s \ge 0,\; d_e = t_e - t_m \ge 0$。若照搬对称网格，有效分辨率直接减半。
2. **D-FINE 的固定 `reg_max/reg_scale` 无法覆盖跨帧率/跨尺度长视频尾部分布**：
   Charades（`fps=1`, `strides=(1,2,4,8)`）与 ActivityNet（`fps=0.5`, `strides=(1,2,4,8,16)`）的归一化偏移 $r = d / s_m$ 横跨 `[0.0, 20+]`。均匀网格在近端分辨率不足，在远端截断长动作。
3. **2D 检测器直接将 `LQE` 与 `cls` 相加破坏 NCPS 梯度隔离**：
   如第 3.2 节所述，直接 `s = cls_head(e) + LQE(dist)` 会让负视频 `loss_peak` 反向传播至定位头，造成训练崩溃或正负分支前向不一致。

---

### 4.2 组件一：正半轴非均匀边界分布（`NUBD-1D`）与单遍头内残差精修（`IHDR-1D`）

#### (1) 非均匀正半轴支撑网格 $\mathbf{w}$

设离散 bin 索引 $k \in \{0, 1, \dots, K\}$（默认 $K=16$，每侧 $K+1=17$ 个 bin，两侧共 `34` 通道）。定义严格单调递增、近端致密远端延展的支撑向量 $\mathbf{w} = [w_0, w_1, \dots, w_K]^\top \in \mathbb{R}_{\ge 0}^{K+1}$：
$$w_0 = 0, \qquad w_k = R_{\max} \cdot \frac{\rho^{k / K} - 1}{\rho - 1} \quad (k = 1, \dots, K)$$
其中默认 $R_{\max} = 24.0$（归一化 stride 单位），曲率参数 $\rho = 16.0$（可配置；当 $\rho \to 1^+$ 时退化为均匀网格）。

**数值覆盖核验（$K=16, R_{\max}=24, \rho=16$）**：
- 近端分辨率：$w_1 \approx 0.30,\; w_2 \approx 0.66,\; w_4 \approx 1.60$（在 `stride=1` 上提供 **0.3 帧级别**的亚帧精确定位；对 ActivityNet `fps=0.5` 即 **0.6 秒**精度，远优于硬帧对齐！）；
- 中段覆盖：$w_8 \approx 4.80,\; w_{12} \approx 11.20$；
- 远端上限：在 `coef[i] = 1.0` 时，Charades 顶层 `stride=8` 覆盖 $24 \times 8 = 192$ 帧（**192 秒**）；ActivityNet 顶层 `stride=16` 覆盖 $24 \times 16 = 384$ 帧（**768 秒**），覆盖 >99.9% 训练与验证视频！且保留 `PSV-module` 原有的每层可学习正缩放系数 $c_\ell = \text{softplus}(\tilde{c}_\ell) + \epsilon_c$（或兼容 `self.coef[i].clamp(min=1e-3)`，初始化使得初始值为 `1.0`），确保极端超长视频也可自适应缩放。

#### (2) 期望解码（`NonUniformIntegral1D`，FP32 安全）

对于金字塔第 $\ell$ 层的第 $m$ 个候选位置，边界分布 logits 为 $\mathbf{z}_m = (\mathbf{z}_{m,s}, \mathbf{z}_{m,e}) \in \mathbb{R}^{2 \times (K+1)}$。在 `_fp32_autocast_guard` 下计算：
$$p_{m,\text{side}}(k) = \frac{\exp(z_{m,\text{side},k} - \max_j z_{m,\text{side},j})}{\sum_{j=0}^{K}\exp(z_{m,\text{side},j} - \max_{j'} z_{m,\text{side},j'})}, \qquad \hat{r}_{m,\text{side}} = c_{\ell(m)} \sum_{k=0}^{K} p_{m,\text{side}}(k)\, w_k$$
解码后的帧坐标为：
$$\hat{t}_{m,s} = t_m - \hat{r}_{m,s} \cdot s_m, \qquad \hat{t}_{m,e} = t_m + \hat{r}_{m,e} \cdot s_m$$
其中 $t_m = \text{point}[m, 0]$，$s_m = \text{point}[m, 3]$。**输出 `out_coord [B, M, 2]` 与原 `PSV-module` 完全同构（严格非负、保持 `s <= e`）！**

#### (3) 单遍头内两步残差分布精修（`IHDR-1D`，纯 PyTorch `gather + lerp`）

不同于 D-FINE 依赖 6 层 Transformer Decoder 与 `MSDeformableAttention` CUDA 核，我们在金字塔头内部执行一次**轻量单遍**边界感知精修：

1. **Step 0（粗分布预测）**：复用与 `ConvHead` 同构的 mask-aware 1D 卷积产生初始分布 logits：
   $$\mathbf{z}^{(0)}_\ell = \text{ConvHead}_{\text{mask}}(\mathbf{E}_\ell, \mathbf{m}_\ell) \in \mathbb{R}^{B \times L_\ell \times 2(K+1)}$$
   并按上式得到粗期望偏移 $(\hat{r}_s^{(0)}, \hat{r}_e^{(0)})$（**执行 `.detach()` 阻断坐标采样梯度震荡**）。
2. **Boundary Context Gathering（严格 padding 不变！）**：
   计算该层局部坐标系下的连续边界索引（`idx_0 = [0, 1, ..., L_l - 1]`）：
   $$u_s = \text{clamp}\big(\text{idx} - \hat{r}_s^{(0)} / c_\ell \cdot c_\ell,\; 0,\; L_{\text{valid},i} - 1\big) = \text{clamp}\big(\text{idx} - \hat{r}_s^{(0)},\; 0,\; L_{\text{valid},i} - 1\big)$$
   $$u_e = \text{clamp}\big(\text{idx} + \hat{r}_e^{(0)},\; 0,\; L_{\text{valid},i} - 1\big)$$
   注意：`u_s, u_e` 是**按 stride 缩放后的局部索引**（因为 `point` 跨度为 `s_m`，偏移量 $\hat{r}_s^{(0)} \cdot s_m$ 除以步长 $s_m$ 正好就是局部索引偏移 $\hat{r}_s^{(0)}$！）。
   设 $L_{\text{valid},i} = \max(\sum_j m_{\ell,i,j}, 1)$，通过纯 PyTorch `floor / ceil / gather / lerp` 从投影特征 $\mathbf{H}_\ell = W_{\text{proj}}\mathbf{E}_\ell \in \mathbb{R}^{B \times L_\ell \times d_b}$（降维 $d_b = 64$ 节省计算）插值提取：
   $$\mathbf{h}_{\text{left}} = \text{lerp}_{1D}(\mathbf{H}_\ell, u_s), \qquad \mathbf{h}_{\text{right}} = \text{lerp}_{1D}(\mathbf{H}_\ell, u_e)$$
   并在每步乘以当前层有效掩码 $m_{\ell,i,j} \in \{0,1\}$。由于 `u_s, u_e` 被严格钳制到 `[0, L_valid_i - 1]`，**无论 batch 右侧补多少 padding 帧，每个有效位置采样到的 $(\mathbf{h}_{\text{left}}, \mathbf{h}_{\text{right}})$ 在浮点误差内严格不变！**
3. **Step 1（残差分布精修，零初始化输出层）**：
   $$\Delta \mathbf{z}_\ell = \text{MLP}_{\text{ref}}\big([\mathbf{H}_\ell,\; \mathbf{h}_{\text{left}},\; \mathbf{h}_{\text{right}},\; \mathbf{p}_{\text{stat}}^{(0)}]\big) \cdot \mathbf{m}_\ell, \qquad \mathbf{z}^{(1)}_\ell = \mathbf{z}^{(0)}_\ell + \Delta \mathbf{z}_\ell$$
   其中 $\mathbf{p}_{\text{stat}}^{(0)} \in \mathbb{R}^{2 \times 4}$ 为粗分布的轻量统计摘要（每侧 `[mean, std, entropy, max_p]`，detach 输入）。**`MLP_ref` 最后一层权重与偏置全零初始化**，保证训练第 0 步与 Step 0 完全等价、收敛极其平滑！

---

### 4.3 组件二：一维动态任务对齐分配（`DTA-1D`）与异常 GT 清洗

#### (1) ActivityNet 异常 GT 清洗（基于真实数据核验）

我们在 `mlvc107` 上实测核验 `activitynet_train_sub.jsonl`（共 `33,699` 条）存在且仅存在 **4 条** `end <= start` 异常标注（`charades_sta_train_sub.jsonl` `11,160` 条与 `activitynet_dev_rf.jsonl` `7,372` 条均为 **0 条**）：
- 零长度窗口（2 条）：`qid=6675: [34.77, 34.77] (dur=66.22)`，`qid=23233: [4.97, 4.97] (dur=9.57)`
- 倒置窗口（2 条）：`qid=28610: [61.29, 60.71] (dur=115.64)`，`qid=28719: [173.44, 150.31] (dur=231.25)`

**严格数学清洗函数 `sanitize_gt_windows_1d(gt_bnd, valid_len_frames, eps=1e-4)`**（在 `get_target` 内、乘 `fps_i` 之后执行）：
1. 过滤非有限值：`valid = torch.isfinite(gt_bnd).all(dim=-1)`；
2. 端点保序交换：`s = torch.minimum(g0, g1)`, `e = torch.maximum(g0, g1)`（修复 `28610` 与 `28719`）；
3. 钳制至有效视频帧范围 `[0, valid_len_frames]`：`s, e = clamp(0, valid_len_i)`；
4. 剔除退化零长度窗：`keep = (e - s) > eps`（过滤 `6675` 与 `23233`；若某正样本剔除后无合法 GT，则将其定位损失掩码置 0，仅记日志 `n_dropped_degen_gt`，避免 `tIoU` / `GIoU` / `translate_gt` 产生 `NaN` 或 `0/0`！）。
   *(注：我们在第 6 节消融中同时预留 `min_width=0.5` 帧扩窗回退选项进行敏感性对比。)*

#### (2) 一维 Task-Aligned 度量与双视图（O2M + O2O）软分配

在 `with torch.no_grad():` 块内，给定当前样本的合法 GT 窗口 $\{g_j\}_{j=1}^{G}$、预测概率 $\hat{p}_m = \sigma(c_{\text{raw}}(m))$ 与 Step-1 预测窗口 $\hat{b}_m = (\hat{t}_{m,s}, \hat{t}_{m,e})$：

1. **几何候选域 $\Omega_j$（兼顾长短尺度）**：
   一个有效候选 $m$（`pymid_msk[m] == 1`）进入 GT $j$ 的候选池需满足：
   - 落在 GT 区间内部（`t_m ∈ [s_j, e_j]`），**且**满足金字塔回归范围约束或被中心先验兜底（防止极短事件在低层 `reg_range` 外丢失全部正样本：若 `cls_msk ∩ reg_msk` 为空，自动回退为距离 GT 中心最近的 `1` 个有效候选！）。
2. **对齐度量（参考 YOLOv10 `TaskAlignedAssigner`）**：
   $$u_{m,j} = \text{tIoU}_{1D}(\hat{b}_m, g_j) = \frac{\max(0, \min(\hat{t}_{m,e}, e_j) - \max(\hat{t}_{m,s}, s_j))}{\max\big(\max(\hat{t}_{m,e}, e_j) - \min(\hat{t}_{m,s}, s_j),\; \epsilon\big)} \in [0, 1]$$
   $$a_{m,j} = \hat{p}_m^{\alpha} \cdot u_{m,j}^{\beta} \quad (\text{默认 }\alpha = 0.5,\; \beta = 6.0)$$
   *训练早期预热保护（Epoch 0–5）*：初期 $\hat{b}_m$ 近似随机初始化可能导致 $u_{m,j}\approx 0$，造成 `topk` 退化。引入线性衰减的几何中心先验偏置：
   $$a_{m,j}^{\text{eff}}(\tau) = (1 - \lambda_{\text{warm}}(\tau))\, a_{m,j} + \lambda_{\text{warm}}(\tau)\, \exp\!\left(-\frac{(t_m - c_j)^2}{2 (0.5 L_j)^2}\right), \quad \lambda_{\text{warm}}(\tau) = \max\!\left(0,\; 1 - \frac{\tau}{T_{\text{warm}}}\right)$$
   其中 $T_{\text{warm}} = 5$ epoch，第 5 个 epoch 后完全切换至纯预测任务对齐度量 $a_{m,j}$。
3. **O2M（`tal_topk = 9`）与 O2O（`tal_topk = 1`）双视图分配**：
   - `O2M` 掩码 $M^{\text{o2m}}_{m,j}$：每个 GT 在 $\Omega_j$ 内选 $a_{m,j}^{\text{eff}}$ 最高的 $K_{\text{tal}}=9$ 个候选（若候选数 $<9$ 则全取）；同一候选若被多个 GT 选中，归属 `u_{m,j}` 最大的 GT（与 YOLOv10 `select_highest_overlaps` 一致）。
   - `O2O` 掩码 $M^{\text{o2o}}_{m,j}$：每个 GT 仅取 $a_{m,j}^{\text{eff}}$ 最高的 **`1` 个**候选，用于额外峰值对齐加权 $w_m^{\text{o2o}} = 1 + \kappa_{\text{o2o}} \mathbf{1}[m \in M^{\text{o2o}}]$（默认 $\kappa_{\text{o2o}} = 0.5$），不增加任何额外网络头！
4. **归一化软目标 $\tilde{t}_m$**：
   $$\tilde{t}_{m,j} = a_{m,j} \cdot \frac{\max_{m' \in M^{\text{o2m}}_{\cdot,j}} u_{m',j}}{\max_{m' \in M^{\text{o2m}}_{\cdot,j}} a_{m',j} + \epsilon}, \qquad \tilde{t}_m = \text{clamp}\big(\tilde{t}_{m,j^*(m)},\; 0,\; 1\big)$$
   非正样本位置 $\tilde{t}_m = 0$。

---

### 4.4 组件三：联合优化目标与 FP16/FP32 数值稳定性

所有新损失均在 `with _fp32_autocast_guard(...)` 下以 **FP32** 计算，严格规避 FP16 下 `cross_entropy`、`log_softmax`、`KL` 与 `pow` 的下溢/NaN 风险。

#### (1) `MAL-1D`（Matchability-Aware Classification Loss，源自 DEIM CVPR 2025）与 `nncore FocalLoss` 梯度标定

> **关键对齐事实（已直接核验 `nncore.nn.losses.focal_loss` 源码）**：`PSV-module` 中 `FocalLoss(alpha=-1, gamma=2.0, loss_weight=1.0)` 的 `alpha=-1` 表示**不施加 `alpha_t` 不平衡加权**（`p_t = p*y + (1-p)*(1-y)`，`loss = (1 - p_t)^gamma * BCE`）。因此若照搬 2D 检测常用的 `alpha_mal = 0.25`，会把所有背景候选强压 4 倍，破坏与既有 `loss_peak_weight=0.02` 的相对尺度平衡。

据此，本方案**显式锁定超参**：**`alpha_mal = 1.0`、`gamma = 2.0`**（严格对齐 `nncore FocalLoss(alpha=-1, gamma=2.0)` 的 `1:1` 负/正基底比例！）。设正样本二值指示 $b_m \in \{0, 1\}$（由 `DTA-1D` `O2M` 给出），软目标 $\tilde{t}_m \in [0, 1]$，脱敏预测概率 $\bar{p}_m = \sigma(c_{\text{raw}}(m)).\text{detach}()$：
$$y_m = \begin{cases} \text{clamp}(\tilde{t}_m, \epsilon_y, 1.0)^{\gamma}, & b_m = 1 \\ 0, & b_m = 0 \end{cases}, \qquad w_m^{\text{MAL}} = \alpha_{\text{mal}}\, \bar{p}_m^{\gamma} (1 - b_m) + b_m \cdot w_m^{\text{o2o}}, \quad \alpha_{\text{mal}} = 1.0,\; \gamma = 2.0$$
$$\mathcal{L}_{\text{MAL}} = \frac{1}{\max(\sum_m m_{\text{valid},m} \cdot \mathbb{I}[\text{has\_ans}],\; 1.0)} \sum_{m} m_{\text{valid},m} \cdot w_m^{\text{MAL}} \cdot \text{BCEWithLogits}\big(c_{\text{raw}}(m),\, y_m\big)$$

**`loss_mal_weight` 与 `loss_peak_weight` 16-Batch 梯度标定规程**（沿用 `PSV-module` `e4` 配置文件既有标定规范）：
- **负样本侧**：`MAL-1D(alpha_mal=1.0, gamma=2.0)` 与 `nncore FocalLoss(alpha=-1, gamma=2.0)` 数学同阶（仅 `p_det` 阻断调制因子反向梯度）。
- **正样本侧**：`MAL-1D` 移除了 `(1 - p)^gamma` 调制（正样本权重恒为 `w_o2o ≥ 1.0`），因此正样本梯度幅值可能高于 `FocalLoss`。
- **实测标定步骤**：正式训练前在 GPU 上抽取 **16 个随机 batch（`seed=42`，FP32 + AMP FP16 各跑一次）**，分别计算：
  $$r_{\text{cls}} = \frac{\mathbb{E}\big[\|\nabla_{\theta_{\text{cls}}} \mathcal{L}_{\text{MAL}}\|_2\big]}{\mathbb{E}\big[\|\nabla_{\theta_{\text{cls}}} \mathcal{L}_{\text{Focal}}\|_2\big]}, \qquad r_{\text{peak/mal}} = \frac{\mathbb{E}\big[\|\nabla_{\theta_{\text{cls}}} \mathcal{L}_{\text{peak}}^{\text{raw}}\|_2\big]}{\mathbb{E}\big[\|\nabla_{\theta_{\text{cls}}} \mathcal{L}_{\text{MAL}}\|_2\big]}$$
  1. 以 `loss_mal_weight = round(1.0 / r_cls, 2)`（钳制至 `[0.25, 1.0]`；若 `r_cls ≈ 1.0` 则保持 `1.0`）将分类梯度量级锚定到 `PSV` 基线；
  2. 核验 `loss_peak_weight * r_peak/mal` 是否落入 `PSV e4` 基线的有效占比区间（参考 `PSV` `charades` 实测 `r_peak/cls = 2.199 (FP32) / 2.237 (AMP)`，按当前 `loss_peak_weight = 0.02` 得有效占比 `~0.044`）；若偏离超过 `±30%`，按比例同步微调 `loss_peak_weight`（严禁碰 `test_rf`）。
- *(数值护栏：`y_m` 计算 `pow(gamma)` 前 `clamp(min=0.0)`，全程 FP32；无答案样本 `has_answer=False` 严格乘 0；若在消融中对比 RT-DETR `VFL-1D`，只需将正样本权重 `b_m * w_o2o` 替换为 `y_m * w_o2o` 即可一键切换！)*

#### (2) `FGL-1D`（IoU 加权单峰分布焦损，源自 D-FINE ICLR 2025）

对于每个 `O2M` 正样本的真实归一化偏移 $r^* = d^* / (s_m \cdot c_{\ell(m)}.\text{detach}())$，通过非均匀二分查找映射到相邻 bin $(l, l+1)$：
$$w_L = \frac{w_{l+1} - r^*}{w_{l+1} - w_l + \epsilon}, \qquad w_R = 1 - w_L \qquad (\text{越界则钳制至 } [0, K])$$
$$\mathcal{L}_{\text{FGL}}(m) = \bar{u}_m \cdot \sum_{\text{side}\in\{s,e\}} \Big[ w_L \cdot \text{CE}(\mathbf{z}^{(1)}_{m,\text{side}}, l) + w_R \cdot \text{CE}(\mathbf{z}^{(1)}_{m,\text{side}}, l+1) \Big]$$
其中 $\bar{u}_m = \text{clamp}(u_m.\text{detach}(),\; \text{min}=0.1)$（加入 `0.1` 下界防止初期极低 IoU 正样本失去边界分布梯度！）。

#### (3) `tGIoU-1D`（闭式一维广义 IoU 损失，补充非重叠远距梯度）

对 `O2M` 正样本（Step-0 与 Step-1 均可监督，主权重放在 Step-1）：
$$\text{encl}_m = \max(\hat{t}_{m,e}, e^*) - \min(\hat{t}_{m,s}, s^*), \qquad \text{tGIoU}_{1D} = \text{tIoU}_{1D} - \frac{\text{encl}_m - \text{union}_m}{\max(\text{encl}_m, \epsilon)} \in [-1, 1]$$
$$\mathcal{L}_{\text{tGIoU}} = \frac{\sum_{m\in\text{pos}} w_m^{\text{o2o}} \tilde{t}_m \cdot (1 - \text{tGIoU}_{1D}(\hat{b}_m^{(1)}, g^*))}{\max(\sum_{m\in\text{pos}} w_m^{\text{o2o}} \tilde{t}_m,\; 1.0)}$$
*(当 $\hat{b}_m^{(1)}$ 与 GT 完全不相交时，$\text{tIoU}=0$，但 $\text{tGIoU}$ 仍提供单调向 GT 靠拢的强梯度；注意在归一化分母处加 `clamp(min=1.0)`，且 `no_pos` 批次返回 `out_coord.sum() * 0.0` 以防 DDP/反向图断连。)*

#### (4) `DDF-1D`（Step-1 → Step-0 解耦分布自蒸馏，源自 D-FINE GO-LSD）

以最终精修分布 $\mathbf{z}^{(1)}.\text{detach}()$ 为教师、粗分布 $\mathbf{z}^{(0)}$ 为学生，温度 $T = 5.0$：
$$\mathcal{L}_{\text{DDF}} = \frac{1}{N_{\text{pos}} + \epsilon} \sum_{m\in\text{pos}} \bar{u}_m \cdot T^2 \sum_{\text{side}\in\{s,e\}} D_{\text{KL}}\!\left(\text{softmax}\!\Big(\frac{\mathbf{z}^{(1)}_{m,\text{side}}.\text{detach}()}{T}\Big) \,\Big\|\, \text{softmax}\!\Big(\frac{\mathbf{z}^{(0)}_{m,\text{side}}}{T}\Big)\right)$$
并在 Step-0 同步保留轻量 `0.5 * FGL-1D(z^(0))` + `0.5 * tGIoU-1D(b^(0))`，确保特征采样输入 $\hat{r}^{(0)}$ 自身收敛准确。

#### (5) `ISO-LQE-1D`（零泄漏隔离质量校准头）

对于每个候选位置 $m$，从**已 detach** 的 Step-1 边界分布概率 $\bar{\mathbf{p}}_m = \text{softmax}(\mathbf{z}^{(1)}_m).\text{detach}() \in \Delta^K \times \Delta^K$ 提取 `14` 维分布确定性特征：
- 每侧取 Top-$k$ 最大概率（$k=4$）：$\text{top}_k(\bar{\mathbf{p}}_{m,\text{side}}) \in \mathbb{R}^4$
- Top-$k$ 均值：$\mu_{\text{top}} \in \mathbb{R}^1$
- 归一化香农熵：$\tilde{H} = -\frac{\sum_k \bar{p}_k \log(\bar{p}_k + 10^{-8})}{\log(K+1)} \in [0, 1]$
- 分布标准差（反映单峰锐度）：$\tilde{\sigma} = \sqrt{\sum_k \bar{p}_k (w_k - \hat{\mu}_w)^2 + 10^{-6}} / R_{\max} \in [0, 1]$

拼接得 $\mathbf{f}^{\text{stat}}_m \in \mathbb{R}^{14}$，送入极轻量 2 层 MLP（参数量约 `5.2K`）：
$$q_{\text{logit}}(m) = \text{MLP}_{\text{lqe}}(\mathbf{f}^{\text{stat}}_m), \qquad \hat{q}_m = \sigma\big(q_{\text{logit}}(m)\big) \in (0, 1)$$
**独立质量监督损失（仅正视频，仅更新 `MLP_lqe`；提供 `pos_only` vs `pos_plus_hard_bg` 显式消融开关）**：
- **为何必须区分 `pos_only` 与 `pos_plus_hard_bg`？**
  在 `DABD` 中，`FGL-1D`、`tGIoU-1D` 与 `DDF-1D` 均只在 `O2M` 正样本（$b_m = 1$）上监督 `BoundaryDistHead1D`；**背景位置（$b_m = 0$）从未接受过任何分布回归梯度**，因此其分布概率 $\bar{\mathbf{p}}_m$ 可能因卷积偏置漂移而呈现“随机尖锐”或“随机平坦”。若默认强行把所有背景位置或难背景作为目标 `0.0` 送入 `LQE1D`，可能让 `LQE1D` 拟合到无意义的背景初始化噪声，或者反向扰乱真正的高/低 IoU 正样本校准曲线。
- **两种模式定义（`lqe_bg_mode`）**：
  1. **`pos_only`（默认更稳健）**：仅在 `O2M` 正样本集合 $\mathcal{P} = \{m \mid b_m = 1 \land m_{\text{valid},m}=1\}$ 上训练 `BCEWithLogits(q_logit, u_m.detach())`，使 $\hat{q}_m$ 成为严格无偏的条件期望估计 $\mathbb{E}[\text{tIoU}_{1D} \mid \mathbf{f}^{\text{stat}}_m, \text{fg}]$；
  2. **`pos_plus_hard_bg`（显式消融项 `A5b`）**：在 $\mathcal{P}$ 之外，额外为每个正视频选取 `c_raw` 最高的 $K_{\text{bg}} = 3$ 个有效背景候选（$b_m = 0$），赋予目标 `0.0`（权重可设为 `0.5`），检验“抑制高分背景假峰”是否优于纯无偏 IoU 校准：
$$\mathcal{L}_{\text{lqe}} = \frac{\sum_{m \in \mathcal{M}_{\text{lqe}}} w_m^{\text{lqe}} \cdot \text{BCEWithLogits}\big(q_{\text{logit}}(m),\; y_m^{\text{lqe}}\big)}{\max(\sum_{m \in \mathcal{M}_{\text{lqe}}} w_m^{\text{lqe}},\; 1.0)}, \quad y_m^{\text{lqe}} = \begin{cases} u_m.\text{detach}(), & m \in \mathcal{P} \\ 0, & m \in \mathcal{H}_{\text{bg}} \end{cases}$$

**推理时非正单调校准排序分数**：
$$c_{\text{rank}}(m) = c_{\text{raw}}(m) + \alpha_q \cdot \log\!\big(\text{clamp}(\hat{q}_m,\; 10^{-4},\; 1.0)\big) \quad (\text{默认 }\alpha_q = 0.5)$$
**关键数学性质**：
1. $\hat{q}_m \in (0, 1] \implies \alpha_q \log \hat{q}_m \le 0$：质量校准项**永远不会抬高任何候选的 logit**！对于负视频，若其分布平坦/高熵（$\hat{q}_m \ll 1$），$c_{\text{rank}}(m)$ 反而被额外压低。
2. 等价于概率空间的几何加权：$\sigma(c_{\text{rank}}) \approx \text{odds}^{-1}(\text{odds}(c_{\text{raw}}) \cdot \hat{q}^{\alpha_q})$，直接压制“高分类分但边界模糊”的偏移假峰。
3. **`p_logit` 出口解耦选项**：在 `decode_candidates_unified` 中支持 `p_logit_mode ∈ {"raw_cls", "joint_rank"}`——两者均使用 $c_{\text{rank}}$ 选出最优 `top1_cand_idx` 与 `top1_span`；`dev_rf` 上直接消融对比 `p_logit = max(c_raw)`（零分布尺度变化）与 `p_logit = max(c_rank)`（负视频额外压峰）。

#### (6) 总损失汇总（完全兼容 `PSV-module` 既有损失项）

$$\mathcal{L}_{\text{total}} = \underbrace{\lambda_{\text{mal}} \mathcal{L}_{\text{MAL}}}_{\text{标定后 }\le 1.0} + \underbrace{\lambda_{\text{fgl}} \mathcal{L}_{\text{FGL}}}_{0.25} + \underbrace{\lambda_{\text{giou}} \mathcal{L}_{\text{tGIoU}}}_{0.4} + \underbrace{\lambda_{\text{ddf}} \mathcal{L}_{\text{DDF}}}_{0.1} + \underbrace{\lambda_{\text{lqe}} \mathcal{L}_{\text{lqe}}}_{0.2} + \underbrace{\lambda_{\text{sg}} \mathcal{L}_{\text{sal\_gate}}}_{0.0\text{ 或 }0.1} + \underbrace{\lambda_{\text{sal}} \mathcal{L}_{\text{sal}}}_{0.01} + \underbrace{\lambda_{\text{neg}} \mathcal{L}_{\text{neg}}}_{0.1} + \underbrace{\lambda_{\text{peak}} \mathcal{L}_{\text{peak}}}_{0.02\text{ (可重标定)}}$$
*(保留可选 `λ_l1 = 0.0` 或 `0.05` 用于消融对比；`λ_sg` 仅在 `use_sal_gate=True` 时启用；`λ_sal`, `λ_neg`, `λ_peak` 默认与现有 `PSV-module` e4 配置保持 100% 一致，其中 `λ_mal` 与 `λ_peak` 按第 4.4(1) 节 16-batch 规程核验！)*

---

## 5. 参考代码剖析与 `PSV-module` 精准工程接入方案

### 5.1 官方顶会源码核心逻辑摘录（已核验）

1. **D-FINE（ICLR 2025）`Integral` 与 `LQE`**（`Peterande/D-FINE/src/zoo/dfine/dfine_decoder.py` L274–313）：
   ```python
   class Integral(nn.Module):
       def forward(self, x, project):
           shape = x.shape
           x = F.softmax(x.reshape(-1, self.reg_max + 1), dim=1)
           x = F.linear(x, project.to(x.device)).reshape(-1, 4)
           return x.reshape(list(shape[:-1]) + [-1])

   class LQE(nn.Module):
       def forward(self, scores, pred_corners):
           B, L, _ = pred_corners.size()
           prob = F.softmax(pred_corners.reshape(B, L, 4, self.reg_max + 1), dim=-1)
           prob_topk, _ = prob.topk(self.k, dim=-1)
           stat = torch.cat([prob_topk, prob_topk.mean(dim=-1, keepdim=True)], dim=-1)
           quality_score = self.reg_conf(stat.reshape(B, L, -1))
           return scores + quality_score  # <-- 直接相加！在 PSV 中会破坏 NCPS 隔离，本方案改造为 ISO-LQE-1D
   ```
2. **D-FINE（ICLR 2025）`unimodal_distribution_focal_loss`**（`dfine_criterion.py` L498–519）：
   ```python
   dis_left = label.long()
   dis_right = dis_left + 1
   loss = (F.cross_entropy(pred, dis_left, reduction="none") * weight_left.reshape(-1)
         + F.cross_entropy(pred, dis_right, reduction="none") * weight_right.reshape(-1))
   if weight is not None:
       loss = loss * weight.float()
   ```
3. **DEIM（CVPR 2025）`loss_labels_mal`**（`Intellindust-AI-Lab/DEIM/engine/deim/deim_criterion.py` L133–143）：
   ```python
   pred_score = F.sigmoid(src_logits).detach()
   target_score = target_score.pow(self.gamma)
   weight = self.mal_alpha * pred_score.pow(self.gamma) * (1 - target) + target
   loss = F.binary_cross_entropy_with_logits(src_logits, target_score, weight=weight, reduction='none')
   ```
4. **YOLOv10（NeurIPS 2024）`TaskAlignedAssigner.get_box_metrics`**（`THU-MIG/yolov10/ultralytics/utils/tal.py` L112–130）：
   ```python
   overlaps[mask_gt] = self.iou_calculation(gt_boxes, pd_boxes)
   align_metric = bbox_scores.pow(self.alpha) * overlaps.pow(self.beta)
   # 归一化软目标
   norm_align_metric = (align_metric * pos_overlaps / (pos_align_metrics + self.eps)).amax(-2).unsqueeze(-1)
   target_scores = target_scores * norm_align_metric
   ```
5. **RT-DETR（CVPR 2024）`loss_labels_vfl`**（`lyuwenyu/RT-DETR/rtdetr_pytorch/src/zoo/rtdetr/rtdetr_criterion.py` L129–136）：
   ```python
   weight = self.alpha * pred_score.pow(self.gamma) * (1 - target) + target_score  # 与 MAL 核心差异：此处为 target_score 而非二值 target
   loss = F.binary_cross_entropy_with_logits(src_logits, target_score, weight=weight, reduction='none')
   ```
6. **Salience DETR（CVPR 2024）`MaskPredictor`**（`xiuqhou/Salience-DETR/models/bricks/salience_transformer.py` L16–41）：
   ```python
   def forward(self, x):
       z = self.layer1(x)
       z_local, z_global = torch.split(z, self.h_dim // 2, dim=-1)
       z_global = z_global.mean(dim=1, keepdim=True).expand(-1, z_local.shape[1], -1)  # <-- 1D 变长 batch 须改为 masked_mean_pool
       z = torch.cat([z_local, z_global], dim=-1)
       return self.layer2(z)
   ```

### 5.2 纯 PyTorch 2.2.1 完整适配模块代码（新增 `models/dabd.py`）

> 零外部依赖：仅导入 `math`, `torch`, `torch.nn`, `torch.nn.functional` 与 `nncore.nn.MODELS`。

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from nncore.nn import MODELS


def build_positive_nonuniform_bins(reg_max: int = 16, r_max: float = 24.0, curvature: float = 16.0) -> torch.Tensor:
    """Strictly positive monotone non-uniform support w in [0, r_max], shape [reg_max + 1]."""
    k = torch.arange(reg_max + 1, dtype=torch.float32) / float(reg_max)
    if abs(curvature - 1.0) < 1e-6:
        return r_max * k
    return r_max * (torch.pow(torch.tensor(curvature, dtype=torch.float32), k) - 1.0) / (curvature - 1.0)


def translate_gt_1d(gt_offset: torch.Tensor, bins: torch.Tensor, eps: float = 1e-6):
    """Map continuous non-negative normalized offsets [...] to adjacent bin indices & linear weights."""
    reg_max = bins.numel() - 1
    orig_shape = gt_offset.shape
    g = gt_offset.reshape(-1).clamp(min=float(bins[0].item()), max=float(bins[-1].item()) - eps)
    # searchsorted returns first index where bins[idx] >= g
    idx_r = torch.searchsorted(bins, g, right=False).clamp(min=1, max=reg_max)
    idx_l = idx_r - 1
    wl_val = bins[idx_l]
    wr_val = bins[idx_r]
    w_right = ((g - wl_val) / (wr_val - wl_val).clamp(min=eps)).clamp(0.0, 1.0)
    w_left = 1.0 - w_right
    return idx_l.reshape(orig_shape), w_left.reshape(orig_shape), w_right.reshape(orig_shape)


def temporal_iou_giou_1d(pred: torch.Tensor, gt: torch.Tensor, eps: float = 1e-6):
    """Closed-form 1D tIoU and tGIoU on [..., 2] spans (start, end)."""
    ps, pe = pred[..., 0], pred[..., 1]
    gs, ge = gt[..., 0], gt[..., 1]
    inter = (torch.minimum(pe, ge) - torch.maximum(ps, gs)).clamp(min=0.0)
    area_p = (pe - ps).clamp(min=0.0)
    area_g = (ge - gs).clamp(min=0.0)
    union = (area_p + area_g - inter).clamp(min=eps)
    iou = inter / union
    encl = (torch.maximum(pe, ge) - torch.minimum(ps, gs)).clamp(min=eps)
    giou = iou - (encl - union) / encl
    return iou, giou


def sanitize_gt_windows_1d(gt_bnd: torch.Tensor, valid_len_frames: float, eps: float = 1e-4) -> torch.Tensor:
    """Swap reversed intervals, clamp to [0, valid_len], and drop zero/degenerate windows."""
    if gt_bnd.numel() == 0:
        return gt_bnd.new_zeros((0, 2))
    finite = torch.isfinite(gt_bnd).all(dim=-1)
    g = gt_bnd[finite]
    if g.numel() == 0:
        return gt_bnd.new_zeros((0, 2))
    s = torch.minimum(g[:, 0], g[:, 1]).clamp(min=0.0, max=float(valid_len_frames))
    e = torch.maximum(g[:, 0], g[:, 1]).clamp(min=0.0, max=float(valid_len_frames))
    keep = (e - s) > eps
    return torch.stack((s[keep], e[keep]), dim=-1)


def _sample_1d_linear_masked(feat: torch.Tensor, pos: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Padding-invariant 1D linear feature gathering.
    feat: [B, L, C], pos: [B, L] continuous local indices, mask: [B, L] (1=valid, 0=pad).
    """
    b, l, c = feat.shape
    valid_len = mask.sum(dim=1, keepdim=True).clamp(min=1).to(dtype=pos.dtype)  # [B, 1]
    pos_c = torch.minimum(pos.clamp(min=0.0), (valid_len - 1.0).clamp(min=0.0))
    idx_l = torch.floor(pos_c).long().clamp(min=0, max=l - 1)
    idx_r = (idx_l + 1).clamp(max=l - 1)
    # Never cross into padded right-side frame
    max_idx = (mask.sum(dim=1, keepdim=True).clamp(min=1) - 1).long()
    idx_r = torch.minimum(idx_r, max_idx)
    alpha = (pos_c - idx_l.to(pos_c.dtype)).unsqueeze(-1)
    f_l = torch.gather(feat, 1, idx_l.unsqueeze(-1).expand(b, l, c))
    f_r = torch.gather(feat, 1, idx_r.unsqueeze(-1).expand(b, l, c))
    out = f_l * (1.0 - alpha) + f_r * alpha
    return out * mask.to(dtype=feat.dtype).unsqueeze(-1)


def compute_dist_stats_1d(probs: torch.Tensor, bins: torch.Tensor, topk: int = 4) -> torch.Tensor:
    """Extract per-side distribution certainty stats: [B, M, 2, topk + 3] -> flattened [B, M, 2*(topk+3)]."""
    k_bins = probs.size(-1)
    p = probs.clamp(min=1e-7)
    p = p / p.sum(dim=-1, keepdim=True)
    ptk, _ = p.topk(min(topk, k_bins), dim=-1)
    if ptk.size(-1) < topk:
        pad = ptk.new_zeros(*ptk.shape[:-1], topk - ptk.size(-1))
        ptk = torch.cat([ptk, pad], dim=-1)
    mean_tk = ptk.mean(dim=-1, keepdim=True)
    entropy = -(p * p.log()).sum(dim=-1, keepdim=True) / math.log(max(k_bins, 2))
    mu = (p * bins).sum(dim=-1, keepdim=True)
    r_max = bins[-1].clamp(min=1e-6)
    std = ((p * (bins - mu).pow(2)).sum(dim=-1, keepdim=True).clamp(min=1e-8)).sqrt() / r_max
    return torch.cat([ptk, mean_tk, entropy, std], dim=-1).flatten(-2)


@MODELS.register()
class BoundaryDistHead1D(nn.Module):
    """Mask-aware non-uniform 1D boundary distribution head with single-pass IHDR-1D refinement."""

    def __init__(self, dims: int, reg_max: int = 16, r_max: float = 24.0, curvature: float = 16.0,
                 kernel_size: int = 3, refine_dim: int = 64, use_ihdr: bool = True):
        super().__init__()
        self.reg_max = int(reg_max)
        self.num_bins = self.reg_max + 1
        self.use_ihdr = bool(use_ihdr)
        out_ch = 2 * self.num_bins
        pad = kernel_size // 2

        self.conv1 = nn.Conv1d(dims, dims, kernel_size, padding=pad)
        self.act = nn.ReLU(inplace=False)
        self.conv2 = nn.Conv1d(dims, out_ch, kernel_size, padding=pad)

        bins = build_positive_nonuniform_bins(self.reg_max, r_max=r_max, curvature=curvature)
        self.register_buffer("bins", bins, persistent=True)

        if self.use_ihdr:
            self.feat_proj = nn.Linear(dims, refine_dim)
            # [h_center, h_left, h_right, coarse_stats(2*(4+3)=14)]
            self.refine_mlp = nn.Sequential(
                nn.Linear(3 * refine_dim + 14, refine_dim * 2),
                nn.ReLU(inplace=False),
                nn.Linear(refine_dim * 2, out_ch),
            )
            # Zero-init residual so step 0 == coarse prediction identically
            nn.init.zeros_(self.refine_mlp[-1].weight)
            nn.init.zeros_(self.refine_mlp[-1].bias)

    def _integral(self, logits: torch.Tensor, scale: torch.Tensor) -> tuple:
        b, l, _ = logits.shape
        dl = logits.view(b, l, 2, self.num_bins)
        probs = F.softmax(dl, dim=-1)
        exp_r = (probs * self.bins.to(dtype=probs.dtype, device=probs.device)).sum(dim=-1)
        return exp_r * scale.clamp(min=1e-3), probs

    def forward_level(self, x: torch.Tensor, mask: torch.Tensor, scale: torch.Tensor):
        m = mask.to(dtype=x.dtype).unsqueeze(-1)
        xm = x * m
        h = self.act(self.conv1(xm.transpose(-1, -2)).transpose(-1, -2)) * m
        z0 = self.conv2(h.transpose(-1, -2)).transpose(-1, -2) * m
        r0, p0 = self._integral(z0, scale)

        if not self.use_ihdr:
            return r0, z0.view(x.size(0), x.size(1), 2, self.num_bins), z0.view(x.size(0), x.size(1), 2, self.num_bins), r0

        # Detached coarse local-index offsets (divide by scale? No! point offset in stride units is r0)
        b, l, _ = x.shape
        idx = torch.arange(l, device=x.device, dtype=x.dtype).unsqueeze(0).expand(b, l)
        pos_l = idx - r0[:, :, 0].detach()
        pos_r = idx + r0[:, :, 1].detach()

        hf = self.feat_proj(h) * m
        h_left = _sample_1d_linear_masked(hf, pos_l, mask)
        h_right = _sample_1d_linear_masked(hf, pos_r, mask)
        bins_dev = self.bins.to(dtype=x.dtype, device=x.device)
        stat0 = compute_dist_stats_1d(p0.detach(), bins_dev, topk=4)

        delta = self.refine_mlp(torch.cat([hf, h_left, h_right, stat0], dim=-1)) * m
        z1 = (z0 + delta) * m
        r1, _ = self._integral(z1, scale)
        return (
            r1,
            z1.view(b, l, 2, self.num_bins),
            z0.view(b, l, 2, self.num_bins),
            r0,
        )


@MODELS.register()
class IsolatedLQE1D(nn.Module):
    """Detached boundary-distribution quality estimator (~5.2K params). Never enters NCPS neg pass."""

    def __init__(self, topk: int = 4, hidden_dim: int = 64):
        super().__init__()
        self.topk = int(topk)
        in_dim = 2 * (self.topk + 3)
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=False),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=False),
            nn.Linear(hidden_dim, 1),
        )
        # Initialize bias so initial q_prob ≈ 0.5 (smooth early ranking)
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, dist_logits: torch.Tensor, bins: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(dist_logits.detach().float(), dim=-1)
        bins_f = bins.detach().float().to(device=probs.device)
        stat = compute_dist_stats_1d(probs, bins_f, topk=self.topk)
        q_logit = self.mlp(stat)
        return q_logit * mask.to(dtype=q_logit.dtype).unsqueeze(-1)


@MODELS.register()
class ScaleAwareSalienceGate1D(nn.Module):
    """Padding-invariant 1D adaptation of Salience DETR's MaskPredictor (CVPR 2024).
    Modulates positive-branch localization features only; never enters NCPS negative pass.
    """

    def __init__(self, in_dim: int, h_dim: int = 64):
        super().__init__()
        assert h_dim % 4 == 0
        self.h_dim = int(h_dim)
        self.layer1 = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, self.h_dim),
            nn.GELU(),
        )
        self.layer2 = nn.Sequential(
            nn.Linear(self.h_dim, self.h_dim // 2),
            nn.GELU(),
            nn.Linear(self.h_dim // 2, self.h_dim // 4),
            nn.GELU(),
            nn.Linear(self.h_dim // 4, 1),
        )
        # Zero-init last layer so initial gate = 0.5 + sigmoid(0) = 1.0 (exact neutral scaling)
        nn.init.zeros_(self.layer2[-1].weight)
        nn.init.zeros_(self.layer2[-1].bias)

    def forward(self, x: torch.Tensor, mask: torch.Tensor):
        m = mask.to(dtype=x.dtype).unsqueeze(-1)
        z = self.layer1(x * m) * m
        z_local, z_global = torch.split(z, self.h_dim // 2, dim=-1)
        denom = m.sum(dim=1, keepdim=True).clamp(min=1.0)
        z_glob_pool = (z_global * m).sum(dim=1, keepdim=True) / denom
        z_cat = torch.cat([z_local, z_glob_pool.expand(-1, x.size(1), -1)], dim=-1) * m
        sal_logit = self.layer2(z_cat) * m  # [B, L, 1]
        x_mod = x * (0.5 + sal_logit.sigmoid()) * m  # init: sal_logit=0 -> multiplier=1.0 exactly!
        return x_mod, sal_logit


class TaskAlignedAssigner1D:
    """Pure-PyTorch 1D dual-view (O2M + O2O) task-aligned assigner inspired by YOLOv10 (NeurIPS 2024)."""

    def __init__(self, alpha: float = 0.5, beta: float = 6.0, tal_topk: int = 9,
                 warmup_epochs: int = 5, o2o_boost: float = 0.5, eps: float = 1e-6):
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.tal_topk = int(tal_topk)
        self.warmup_epochs = int(warmup_epochs)
        self.o2o_boost = float(o2o_boost)
        self.eps = float(eps)

    @torch.no_grad()
    def assign_single(self, point: torch.Tensor, valid_msk: torch.Tensor, pred_cls_logits: torch.Tensor,
                      pred_coord: torch.Tensor, gt_bnd_frames: torch.Tensor, valid_len_frames: float,
                      epoch: int = 0):
        """Returns dict of detached targets for one sample across M pyramid candidates."""
        device = point.device
        num_pts = point.size(0)
        zero_f = point.new_zeros((num_pts,), dtype=torch.float32)
        zero_b = point.new_zeros((num_pts,), dtype=torch.bool)
        zero_r = point.new_zeros((num_pts, 2), dtype=torch.float32)
        zero_gt = point.new_zeros((num_pts, 2), dtype=torch.float32)

        vm = valid_msk.bool()
        gt_clean = sanitize_gt_windows_1d(gt_bnd_frames.float(), valid_len_frames)
        if gt_clean.size(0) == 0 or (not vm.any()):
            return dict(pos_mask=zero_b, o2o_mask=zero_b, soft_tgt=zero_f, iou_tgt=zero_f,
                        reg_tgt=zero_r, gt_span=zero_gt, n_gt=0)

        pts_pos = point[:, 0].float()
        pts_rmin = point[:, 1].float()
        pts_rmax = point[:, 2].float()
        pts_str = point[:, 3].float().clamp(min=self.eps)
        num_gts = gt_clean.size(0)

        # Candidate spans & true 1D tIoU: [M, G]
        pred_s = (pts_pos - pred_coord[:, 0].float() * pts_str).clamp(0.0, float(valid_len_frames))
        pred_e = (pts_pos + pred_coord[:, 1].float() * pts_str).clamp(0.0, float(valid_len_frames))
        pred_span = torch.stack((torch.minimum(pred_s, pred_e), torch.maximum(pred_s, pred_e)), dim=-1)
        ious, _ = temporal_iou_giou_1d(pred_span[:, None, :], gt_clean[None, :, :], eps=self.eps)
        ious = ious.clamp(0.0, 1.0)

        # Geometric pool: interior points + pyramid reg_range, with nearest-center fallback per GT
        dist_s = pts_pos[:, None] - gt_clean[None, :, 0]
        dist_e = gt_clean[None, :, 1] - pts_pos[:, None]
        r_all = torch.stack((dist_s, dist_e), dim=-1)  # [M, G, 2]
        in_gt = r_all.min(dim=-1).values >= 0.0
        reg_dist = r_all.max(dim=-1).values
        in_range = (reg_dist >= pts_rmin[:, None]) & (reg_dist <= pts_rmax[:, None])
        pool = vm[:, None] & in_gt & in_range

        gt_center = 0.5 * (gt_clean[:, 0] + gt_clean[:, 1])
        gt_len = (gt_clean[:, 1] - gt_clean[:, 0]).clamp(min=1.0)
        for j in range(num_gts):
            if not pool[:, j].any():
                # Fallback to nearest valid bin to GT center (prevents starving very short ANet events)
                dist_c = (pts_pos - gt_center[j]).abs().masked_fill(~vm, float("inf"))
                pool[dist_c.argmin(), j] = True

        # Task-aligned metric with linear epoch warmup from Gaussian center prior
        p_prob = pred_cls_logits.float().sigmoid().clamp(self.eps, 1.0).unsqueeze(-1)  # [M, 1]
        align = p_prob.pow(self.alpha) * ious.pow(self.beta)
        lam_warm = max(0.0, 1.0 - float(epoch) / float(max(self.warmup_epochs, 1)))
        center_prior = torch.exp(-0.5 * ((pts_pos[:, None] - gt_center[None, :]) / (0.5 * gt_len[None, :])).pow(2))
        align_eff = ((1.0 - lam_warm) * align + lam_warm * center_prior) * pool.float()

        # O2M top-k & O2O top-1 selection per GT
        k_o2m = min(self.tal_topk, num_pts)
        o2m = torch.zeros_like(pool, dtype=torch.bool)
        o2o = torch.zeros_like(pool, dtype=torch.bool)
        for j in range(num_gts):
            valid_j = pool[:, j]
            n_vj = int(valid_j.sum().item())
            if n_vj == 0:
                continue
            vals = align_eff[:, j].masked_fill(~valid_j, -1.0)
            kk = min(k_o2m, n_vj)
            top_idx = torch.topk(vals, kk, largest=True).indices
            o2m[top_idx, j] = True
            o2o[top_idx[0], j] = True

        # Tie-break multi-GT overlaps by highest tIoU (YOLOv10 select_highest_overlaps)
        ious_masked = ious.masked_fill(~o2m, -1.0)
        best_iou, best_gt = ious_masked.max(dim=1)
        pos_mask = o2m.any(dim=1)
        o2o_mask = o2o[torch.arange(num_pts, device=device), best_gt] & pos_mask

        # Normalized soft target per GT
        soft_mat = torch.zeros_like(align)
        for j in range(num_gts):
            mj = o2m[:, j]
            if mj.any():
                max_iou_j = ious[mj, j].max()
                max_a_j = align[mj, j].max()
                if max_a_j > self.eps:
                    soft_mat[mj, j] = align[mj, j] * (max_iou_j / (max_a_j + self.eps))
                else:
                    soft_mat[mj, j] = ious[mj, j]
        ar = torch.arange(num_pts, device=device)
        soft_tgt = torch.where(pos_mask, soft_mat[ar, best_gt].clamp(0.0, 1.0), zero_f)
        iou_tgt = torch.where(pos_mask, best_iou.clamp(0.0, 1.0), zero_f)
        reg_tgt = torch.where(pos_mask[:, None], (r_all[ar, best_gt] / pts_str[:, None]).clamp(min=0.0), zero_r)
        gt_span = torch.where(pos_mask[:, None], gt_clean[best_gt], zero_gt)

        return dict(pos_mask=pos_mask, o2o_mask=o2o_mask, soft_tgt=soft_tgt,
                    iou_tgt=iou_tgt, reg_tgt=reg_tgt, gt_span=gt_span, n_gt=num_gts)


def compute_mal_loss_1d(cls_logits: torch.Tensor, valid_mask: torch.Tensor, pos_mask: torch.Tensor,
                        soft_tgt: torch.Tensor, o2o_mask: torch.Tensor, alpha_mal: float = 1.0,
                        gamma: float = 2.0, o2o_boost: float = 0.5, mode: str = "mal") -> torch.Tensor:
    """FP32 Matchability-Aware Loss (DEIM CVPR 2025), aligned to nncore FocalLoss(alpha=-1, gamma=2.0).
    Set mode='vfl' for RT-DETR CVPR 2024 ablation baseline.
    """
    logits = cls_logits.float().squeeze(-1)  # [B, M]
    vm = valid_mask.float()
    b_pos = (pos_mask.bool() & valid_mask.bool()).float()
    t_soft = soft_tgt.float().clamp(0.0, 1.0) * b_pos
    y_tgt = t_soft.pow(gamma) if mode == "mal" else t_soft
    p_det = logits.sigmoid().detach()
    w_o2o = 1.0 + o2o_boost * (o2o_mask.bool() & valid_mask.bool()).float()
    pos_w = (b_pos if mode == "mal" else y_tgt) * w_o2o
    weight = (alpha_mal * p_det.pow(gamma) * (1.0 - b_pos) + pos_w) * vm
    loss = F.binary_cross_entropy_with_logits(logits, y_tgt, reduction="none") * weight
    return loss.sum() / vm.sum().clamp(min=1.0)


def compute_fgl_loss_1d(dist_logits: torch.Tensor, bins: torch.Tensor, reg_tgt: torch.Tensor,
                        level_scales: torch.Tensor, pos_mask: torch.Tensor, iou_tgt: torch.Tensor,
                        min_iou_w: float = 0.1) -> torch.Tensor:
    """FP32 IoU-weighted Unimodal Distribution Focal Loss (D-FINE ICLR 2025) over 1D positive bins.
    dist_logits: [B, M, 2, K+1], level_scales: [M] detached positive coef per candidate.
    """
    pm = pos_mask.bool()
    if not pm.any():
        return dist_logits.float().sum() * 0.0
    logits_p = dist_logits.float()[pm]  # [N_pos, 2, K+1]
    bins_f = bins.float().to(device=logits_p.device)
    scale_p = level_scales.float().detach()[None, :, None].expand_as(reg_tgt)[pm].clamp(min=1e-3)
    target_r = reg_tgt.float()[pm] / scale_p  # [N_pos, 2]
    idx_l, wl, wr = translate_gt_1d(target_r, bins_f)
    idx_r = (idx_l + 1).clamp(max=bins_f.numel() - 1)
    flat_logits = logits_p.reshape(-1, bins_f.numel())
    ce_l = F.cross_entropy(flat_logits, idx_l.reshape(-1), reduction="none") * wl.reshape(-1)
    ce_r = F.cross_entropy(flat_logits, idx_r.reshape(-1), reduction="none") * wr.reshape(-1)
    per_cand = (ce_l + ce_r).view(-1, 2).sum(dim=-1)
    w_iou = iou_tgt.float().detach()[pm].clamp(min=min_iou_w)
    return (per_cand * w_iou).sum() / w_iou.sum().clamp(min=1.0)


def compute_tgiou_loss_1d(point: torch.Tensor, pred_coord: torch.Tensor, gt_span: torch.Tensor,
                          pos_mask: torch.Tensor, soft_tgt: torch.Tensor, o2o_mask: torch.Tensor,
                          o2o_boost: float = 0.5, eps: float = 1e-6) -> torch.Tensor:
    """FP32 closed-form 1D tGIoU loss with O2O peak-alignment boost."""
    pm = pos_mask.bool()
    if not pm.any():
        return pred_coord.float().sum() * 0.0
    pts_pos = point[:, 0].float()[None, :].expand(pred_coord.size(0), -1)[pm]
    pts_str = point[:, 3].float()[None, :].expand(pred_coord.size(0), -1)[pm].clamp(min=eps)
    oc = pred_coord.float()[pm]
    pred_s = pts_pos - oc[:, 0] * pts_str
    pred_e = pts_pos + oc[:, 1] * pts_str
    pred_span = torch.stack((pred_s, pred_e), dim=-1)
    _, giou = temporal_iou_giou_1d(pred_span, gt_span.float()[pm], eps=eps)
    w = soft_tgt.float().detach()[pm].clamp(min=0.1) * (1.0 + o2o_boost * o2o_mask.bool()[pm].float())
    return (w * (1.0 - giou)).sum() / w.sum().clamp(min=1.0)


def compute_ddf_loss_1d(student_logits: torch.Tensor, teacher_logits: torch.Tensor,
                        pos_mask: torch.Tensor, iou_tgt: torch.Tensor,
                        temp: float = 5.0, min_iou_w: float = 0.1) -> torch.Tensor:
    """FP32 Decoupled Distillation Focal KL loss (Step-1 -> Step-0, D-FINE GO-LSD)."""
    pm = pos_mask.bool()
    if not pm.any():
        return student_logits.float().sum() * 0.0
    zs = student_logits.float()[pm].reshape(-1, student_logits.size(-1))
    zt = teacher_logits.float().detach()[pm].reshape(-1, teacher_logits.size(-1))
    kl = F.kl_div(F.log_softmax(zs / temp, dim=-1), F.softmax(zt / temp, dim=-1), reduction="none").sum(dim=-1)
    kl_cand = kl.view(-1, 2).sum(dim=-1) * (temp ** 2)
    w_iou = iou_tgt.float().detach()[pm].clamp(min=min_iou_w)
    return (kl_cand * w_iou).sum() / w_iou.sum().clamp(min=1.0)


def compute_lqe_loss_1d(q_logits: torch.Tensor, cls_logits: torch.Tensor, valid_mask: torch.Tensor,
                        pos_mask: torch.Tensor, iou_tgt: torch.Tensor,
                        bg_mode: str = "pos_only", hard_bg_k: int = 3, bg_weight: float = 0.5) -> torch.Tensor:
    """FP32 Isolated LQE supervision with explicit pos_only vs pos_plus_hard_bg ablation toggle."""
    ql = q_logits.float().squeeze(-1)  # [B, M]
    vm = valid_mask.bool()
    pm = pos_mask.bool() & vm
    if bg_mode not in ("pos_only", "pos_plus_hard_bg"):
        raise ValueError(f"Unsupported lqe bg_mode: {bg_mode!r}")

    sel_w = pm.float()
    tgt = iou_tgt.float().detach().clamp(0.0, 1.0) * pm.float()

    if bg_mode == "pos_plus_hard_bg":
        bg_cand = vm & (~pm)
        cl_det = cls_logits.float().detach().squeeze(-1).masked_fill(~bg_cand, float("-inf"))
        for i in range(ql.size(0)):
            n_bg = int(bg_cand[i].sum().item())
            if n_bg > 0:
                kk = min(hard_bg_k, n_bg)
                idx_bg = torch.topk(cl_det[i], kk, largest=True).indices
                sel_w[i, idx_bg] = float(bg_weight)

    if sel_w.sum() <= 0:
        return ql.sum() * 0.0
    loss = F.binary_cross_entropy_with_logits(ql, tgt, reduction="none") * sel_w
    return loss.sum() / sel_w.sum().clamp(min=1.0)


def compute_sal_gate_loss_1d(sal_logits: torch.Tensor, valid_mask: torch.Tensor, pos_mask: torch.Tensor,
                             pyd_shapes: list) -> torch.Tensor:
    """Optional level-balanced BCE auxiliary loss for ScaleAwareSalienceGate1D (counters scale bias)."""
    sl = sal_logits.float().squeeze(-1)
    vm = valid_mask.bool()
    pm = (pos_mask.bool() & vm).float()
    sl_lvls = sl.split(pyd_shapes, dim=1)
    vm_lvls = vm.float().split(pyd_shapes, dim=1)
    pm_lvls = pm.split(pyd_shapes, dim=1)
    losses = []
    for s_l, v_l, p_l in zip(sl_lvls, vm_lvls, pm_lvls):
        denom = v_l.sum().clamp(min=1.0)
        if denom > 0 and v_l.any():
            losses.append((F.binary_cross_entropy_with_logits(s_l, p_l, reduction="none") * v_l).sum() / denom)
    return torch.stack(losses).mean() if losses else sl.sum() * 0.0
```

#### `EpochSyncHook`（`tools/launch.py` 新增 7 行，驱动 `DTA-1D` 预热进度）

```python
class EpochSyncHook(Hook):
    """Syncs engine.epoch into model.loss before every training epoch (all DDP ranks)."""

    def before_train_epoch(self, engine):
        model = engine.model.module if hasattr(engine.model, 'module') else engine.model
        loss_mod = getattr(model, 'loss', None)
        if loss_mod is not None and hasattr(loss_mod, 'set_epoch'):
            loss_mod.set_epoch(int(engine.epoch))
```
*(注册位置：`tools/launch.py` L306 之后、`if comm.is_main_process()` **之外**调用 `if is_train: engine.register_hook(EpochSyncHook())`，保证单卡与 DDP 所有进程同步！)*

### 5.3 精确挂载点与改动最小化清单（实施时写入新分支/目录，绝不改动原 `PSV-module/`）

| 文件（基于 `PSV-module` 复制到独立实验目录） | 精确行号 | 改动内容（向后兼容开关 `use_dabd=False`） | 是否影响负分支 |
| :--- | :---: | :--- | :---: |
| `models/dabd.py` *(新增)* | — | 注册 `BoundaryDistHead1D`、`IsolatedLQE1D`、`ScaleAwareSalienceGate1D`、`TaskAlignedAssigner1D`、`compute_{mal,fgl,tgiou,ddf,lqe,sal_gate}_loss_1d`、`build_positive_nonuniform_bins`、`translate_gt_1d`、`temporal_iou_giou_1d`、`sanitize_gt_windows_1d` | 否 |
| `tools/launch.py` | L169 后, L306 后 | 新增 `EpochSyncHook(Hook)`，在 `if is_train:` 下（**`comm.is_main_process()` 外**）执行 `engine.register_hook(EpochSyncHook())` | 否 |
| `models/new_vtg.py` | L57–63 | 新增可选 `dist_head_cfg`（替代 `coord_head`）、`lqe_head_cfg`、`sal_gate_cfg`（可选 `ScaleAwareSalienceGate1D`）、`lqe_alpha=0.5`、`p_logit_mode="raw_cls"` | 否 |
| `models/new_vtg.py` | L87–102 (`_run_pyramid_heads`) | 在 `_fp32_autocast_guard` 内：若开启 `sal_gate` 则仅调制 `dist_head` 输入 `e_loc, s_sal = self.sal_gate(e.float(), m)`；调用 `dist_head.forward_level` 得 `out_coord`, `out_dist`, `out_dist0`, `out_coord0`；调用 `lqe_head` 得 `out_q_logit` 及 `out_rank_logit = out_class + lqe_alpha * F.logsigmoid(out_q_logit).clamp(min=-9.2103)` | 否 |
| `models/new_vtg.py` | **L104–109 (`_run_pyramid_class_only`)** | **严格保持零改动！** 仅执行 `self.pyramid` + `self.class_head`（`dist_head`/`coef`/`lqe_head`/`sal_gate` 根本不被调用！） | **严格隔离** |
| `models/new_vtg.py` | L240–248, L261–273 | 训练时将 `out_dist`, `out_dist0`, `out_coord0`, `out_q_logit`, `out_sal_gate`, `dist_bins`, `level_scales`, `pyd_shapes` 传入 `data`；推理时将 `rank_logits=out_rank_logit`、`p_logit_mode` 传入 `decode_candidates_unified` | 否 |
| `models/ncps.py` | L238–392 (`decode_candidates_unified`) | 新增可选参数 `rank_logits: Optional[Tensor] = None`, `p_logit_mode: str = "raw_cls"`；当 `rank_logits` 传入时，排序与 `top1_cand_idx` 用 `rank_logits`，`p_logit` 由 `p_logit_mode` 决定（默认 `raw_cls` 或消融 `joint_rank`） | 否 |
| `models/loss.py` | L73–250 (`BundleLoss`) | 新增 `self.cur_epoch = 0` + `def set_epoch(self, epoch: int): self.cur_epoch = int(epoch)`；新增可选 `loss_dabd_cfg`（控制 `DTA-1D`, `MAL-1D` [`alpha_mal=1.0, gamma=2.0`], `FGL-1D`, `tGIoU-1D`, `DDF-1D`, `LQE` [`bg_mode`], `sal_gate`, `warmup_epochs=5`, `tal_topk=9`）；`loss_peak`（L209–231）**保持零改动！** | **`loss_peak` 零改动** |

### 5.4 双数据集张量形状追踪（`B=64`, `hidden_dims=256`, `K=16`）

| 张量 | Charades-STA-RF（`fps=1`, `strides=(1,2,4,8)`, 例 `T=64`） | ActivityNet-RF（`fps=0.5`, `strides=(1,2,4,8,16)`, 例 `T=192`） | Dtype（训练） |
| :--- | :---: | :---: | :---: |
| `video_emb` / `video_msk` | `[64, 64, 256]` / `[64, 64]` | `[64, 192, 256]` / `[64, 192]` | FP32/FP16 / int64 |
| `pymid` 各层长度 | `[64, 32, 16, 8]` → `M = 120` | `[192, 96, 48, 24, 12]` → `M = 372` | FP32 |
| `point` | `[120, 4]` | `[372, 4]` | FP32 |
| `out_class` (`c_raw`) | `[64, 120, 1]` | `[64, 372, 1]` | FP32 |
| `out_dist` / `out_dist0` | `[64, 120, 2, 17]` | `[64, 372, 2, 17]` | FP32 |
| `out_coord` / `out_coord0` | `[64, 120, 2]` | `[64, 372, 2]` | FP32 |
| `out_q_logit` / `out_sal_gate` | `[64, 120, 1]` / `[64, 120, 1]`（若启用） | `[64, 372, 1]` / `[64, 372, 1]`（若启用） | FP32 |
| `out_rank_logit` | `[64, 120, 1]` | `[64, 372, 1]` | FP32 |
| 负分支 `neg_cls_logits` | `[128, 120]`（**无 dist/coord/lqe/sal_gate**） | `[128, 372]`（**无 dist/coord/lqe/sal_gate**） | FP32 |

*(注：Charades 极端短/长视频或 ActivityNet 超长视频同样满足 `size >= s` 动态跳层，与 `ConvPyramid` L59–60 与 `PointGenerator` L63 完全兼容。)*

### 5.5 Batch-Padding 不变性证明

1. `BoundaryDistHead1D.conv1 / conv2` 前后显式乘 `m = mask.unsqueeze(-1)`（与原 `ConvHead` L102–110 一致）。
2. `IHDR-1D` 的 `_sample_1d_linear_masked` 将插值连续位置钳制到 `[0, valid_len_i - 1]`，且 `idx_r <= valid_len_i - 1`，随后乘 `m`——**右侧任何 padding 帧数值（即使填 `+1e9`）完全不进入任何有效帧的前向特征与反向梯度**。
3. `IsolatedLQE1D` 为纯逐位置 MLP（无跨帧卷积/BN/全局归一化），输出乘 `m`。
4. `DTA-1D`、`MAL-1D`、`FGL-1D`、`tGIoU-1D`、`DDF-1D` 与 `LQE` 损失全部显式乘以 `pymid_msk` 与 `has_answer`。

### 5.6 五条非协商红线逐条核验矩阵

| # | 红线要求 | 本方案保障机制 | 核验方式 |
| :---: | :--- | :--- | :--- |
| **1** | **严格单次前向**（`mode="test"`） | `DABD` 全部位于金字塔头内部，`IHDR-1D` 单遍执行；`adapter`/`pyramid`/`semantic_head` 仍各运行 1 次 | 评测输出 `forward_count.json` 断言 `single_forward_per_batch: true` |
| **2** | **零测试集泄漏** | 超参（`reg_max`, `tal_topk`, `lqe_alpha`, `p_logit_mode`）与校准阈值 $\theta$ 仅在 `train_sub` / `dev_rf` 上确定，严禁碰 `test_rf` | 配置文件 + 日志审计 |
| **3** | **NCPS 梯度隔离** | `_run_pyramid_class_only` 零改动；`dist_head`/`coef`/`lqe_head` 不在负分支计算图中；`DTA-1D` 在 `no_grad()` 内；`LQE` 读取 `dist_logits.detach()` | 自动化 autograd 单元测试断言 `loss_peak.backward()` 后所有定位/LQE 参数 `.grad is None` |
| **4** | **双数据集统一 & Padding 不变性** | Charades (`fps=1, strides=(1,2,4,8)`) 与 ActivityNet (`fps=0.5, strides=(1,2,4,8,16)`) 共用**同一套超参**（`K=16, R_max=24, ρ=16, tal_topk=9`）；显式掩码钳制 | 单测向右侧追加随机噪声 padding 帧，断言有效输出最大绝对误差 `< 1e-5` |
| **5** | **纯 PyTorch 2.2.1 & 原目录只读** | 仅用 `torch`, `nn`, `F` + `nncore`；绝不修改 `/data/chenyuan/videogrounding/work2/PSV-module/` | 实现置于独立目录（如 `work2/PSV-DABD/`），执行 `git status` / mtime 校验 |

---

## 6. 实验协议、消融矩阵、预期收益与风险预案

### 6.1 实施前必过单元测试（CPU/单 GPU，耗时 `< 30 秒`）

1. **`test_ncps_zero_grad`**：构造随机 batch（含正负分支与 `pymid_msk`），仅执行 `output["loss_peak"].backward()`，断言：
   - `model.dist_head.parameters()` 全部 `p.grad is None`；
   - `model.coef.grad is None`；
   - `model.lqe_head.parameters()` 全部 `p.grad is None`；
   - `model.class_head` 与 `model.pyramid` 有非零有限梯度。
2. **`test_lqe_no_grad_to_dist`**：仅执行 `output["loss_lqe"].backward()`，断言 `dist_head` / `pyramid` / `class_head` 全部 `p.grad is None`，仅 `lqe_head` 有梯度。
3. **`test_padding_invariance`**：在 `eval()` 模式下分别运行无 padding `[1, T, 768]` 与右侧追加 `37` 帧随机大噪声的 padded `[1, T+37, 768]`，断言有效位置 `out_coord`, `out_dist`, `out_q_logit`, `out_rank_logit` 最大绝对误差 `< 1e-5`。
4. **`test_anet_anomalous_gt`**：直接喂入 4 条实测异常 GT（`[34.77, 34.77]`, `[4.97, 4.97]`, `[61.29, 60.71]`, `[173.44, 150.31]`），断言 `loss` 与所有梯度严格有限（零 `NaN`/`Inf`）。
5. **`test_fp16_amp_stability`**：在 `torch.cuda.amp.autocast(dtype=torch.float16)` 下跑 20 个随机 step，断言 `loss_mal`, `loss_fgl`, `loss_giou`, `loss_ddf`, `loss_lqe`, `loss_peak` 与梯度均无 `NaN`/`Inf`。
6. **`test_single_forward` & `test_epoch_sync_hook`**：以 `mode="test"` 统计 hook 调用次数，确认 `model=adapter=pyramid=semantic_head=1`；模拟 `engine.epoch=0 -> 5` 调用 `EpochSyncHook.before_train_epoch`，断言 `loss.cur_epoch` 精确更新且 `DTA-1D` 的 `lam_warm` 从 `1.0` 线性衰减至 `0.0`。

> **修订后已完成的 `mlvc107` 全量源码级冒烟核验（`/data/chenyuan/environments/causalvtg/bin/python`，含 `ScaleAwareSalienceGate1D`、`TaskAlignedAssigner1D`、全部 6 个损失与 `EpochSyncHook`）**：
> - **参数实测**：`dhead=270,340`, `lqe=5,185`, `sgate=19,585`（相对基线 `coord_head=198,402` 净增 `+77,123` / 含 `sgate` `+96,708`）。
> - **Padding 不变性**（追加 `+1e6` 垃圾帧）：`sgate_feat=0.0`, `sgate_logit=0.0`, `r1=9.54e-7`，且 `sgate` 零初始化严格满足乘子 `= 1.0`。
> - **异常 GT + 全损失前/反向（FP32）**：混入零长/倒置/截断 GT 后 `n_pos=[0, 0, 6, 10]`, `n_o2o=[0, 0, 1, 2]`；`mal=0.3196`, `vfl=0.2528`, `fgl=5.5364`, `giou=0.6786`, `ddf=0.0`, `lqe_pos=0.6931`, `lqe_bg=0.6931`, `sg=0.6931`，联合反向全部有限 **PASS**。
> - **隔离与同步检查**：`loss_peak` 对 `dhead/coef/lqe/sgate` 零梯度 **PASS**；`loss_lqe` 对 `dhead/sgate` 零梯度 **PASS**；`EpochSyncHook` 同步 **PASS**；**CUDA FP16 AMP 全损失前向 `total=2.1831` 有限 PASS**。

### 6.2 `dev_rf` 逐项消融矩阵（先在 `s7` 快速验证，核心结论跑满 5-seed）

| 实验 ID | 变更项 | 对照科学假设 | Charades-`dev_rf` | ANet-`dev_rf` |
| :---: | :--- | :--- | :---: | :---: |
| **A0** | 原 `PSV-module` 基线（复现） | 零回归基准锚点 | `s7` | `s7` |
| **A1** | A0 + `NUBD-1D` + `FGL-1D` + `tGIoU-1D`（保留原 `sample_radius=1.5` & `FocalLoss`） | 检验分布边界回归相对点 `L1Loss(0.2)` 的纯定位增益 | `s7` | `s7` |
| **A2** | A1 + `IHDR-1D` + `DDF-1D` | 检验单遍边界特征采样残差精修与自蒸馏收益 | `s7` | `s7` |
| **A3** | A2 + `DTA-1D` + `VFL-1D`（RT-DETR CVPR 2024 对照） | 检验动态任务对齐分配 + 经典 IoU-aware VFL | `s7` | `s7` |
| **A4** | A2 + `DTA-1D` + **`MAL-1D`**（DEIM CVPR 2025，`alpha_mal=1.0, gamma=2.0`） | 核心对比：`MAL-1D` 是否优于 `VFL-1D`（低质量正样本防坍塌） | `s7` | `s7` |
| **A4s** | A4 + **`ScaleAwareSalienceGate1D`**（Salience DETR CVPR 2024，`λ_sg=0.1`） | 检验掩码全局-局部显著性门控是否进一步缓解多尺度偏置 | `s7` | `s7` |
| **A5** | A4（或 A4s）+ **`ISO-LQE-1D`**（`bg_mode="pos_only"`, `p_logit_mode="raw_cls"`） | 检验纯无偏分布确定性重排序对 `top1_cand_idx` 与 `R1@0.7` 的增益 | `s7` | `s7` |
| **A5b** | A5 切换 `bg_mode="pos_plus_hard_bg"`（`hard_bg_k=3, bg_weight=0.5`） | 检验加入未受回归监督的难背景 `0.0` 目标是有益抑噪还是引入噪声 | `s7` | `s7` |
| **A6** | A5/A5b 胜出项切换 `p_logit_mode="joint_rank"` | 检验负视频非正惩罚 $\alpha_q \log \hat{q} \le 0$ 是否进一步抬高 `AUROC` | `s7` | `s7` |
| **A7** | 最优配置去掉异常 GT 交换（仅滤除）vs `min_width=0.5` 扩窗 | ActivityNet 4 条异常 GT 策略敏感性 | — | `s7` |
| **Final** | 胜出统一配置（双数据集完全相同超参） | **核心交付：`s7, s42, s100, s123, s2026` 5-seed 完整训练 + 重拟合 `NCPSSemanticHead` + $\theta = \log(1/\mu_{\text{dev}})$** | **5-seed** | **5-seed** |

### 6.3 24GB 显存、参数量与训练时长估算

| 指标 | Charades（`B=64`, 50 epochs） | ActivityNet（`B=64`, 50 epochs） |
| :--- | :---: | :---: |
| 新增可学习参数（`mlvc107` 实测） | `dhead` `270,340` − 原 `coord_head` `198,402` + `lqe` `5,185`（+ 可选 `sgate` `19,585`）= **净增 `+77,123` / `+96,708` 参数** | 同左（总增量 `< 1.0%`） |
| 分布张量额外显存（FP32） | `[64, 120, 2, 17]` ≈ `1.0 MB`（前向+梯度 `< 0.1 GB`） | `[64, 372, 2, 17]` ≈ `3.2 MB`（前向+梯度 `< 0.4 GB`） |
| 单卡峰值显存估算（24GB） | `< 5.5 GB`（TITAN RTX / 3090 余量充裕） | `< 9.5 GB`（余量充裕） |
| 相对原 PSV 单 epoch 耗时 | 约 `+4% ~ +7%` | 约 `+5% ~ +8%` |

### 6.4 预期收益（保守务实区间）

- **主攻指标（正样本定位）**：预期 ActivityNet `mean_pos_IoU` **`+0.015 ~ +0.035`**，`R1@0.7` **`+1.2 ~ +3.0 pts`**，`PosIoU` **`+0.8 ~ +1.8 pts`**；Charades `R1@0.7` **`+0.8 ~ +2.2 pts`**，`PosIoU` **`+0.5 ~ +1.4 pts`**。
- **贝叶斯双重闭环收益**：随 $\mu_{\text{dev}}$ 抬升，$\theta = \log(1/\mu_{\text{dev}})$ 自然下降，预计两个数据集开放集 **`mIoU` 合计提升 `+1.0 ~ +2.5 pts`**、**`Acc` 提升 `+0.4 ~ +1.2 pts`**，同时拒答 **`AUROC` 维持在 Charades `≥ 0.945`、ActivityNet `≥ 0.973`**（`joint_rank` 下有望微升）。

### 6.5 诚实风险评估与降级回退预案

| 风险 / 潜在失败模式 | 预警信号（`dev_rf` 监控） | 根因诊断 | 确定性回退 / 止损措施 |
| :--- | :--- | :--- | :--- |
| **1. `DTA-1D` 早期分配坍塌** | Epoch 5–10 正样本召回率骤降、`loss_fgl` 波动剧烈 | 早期 `tIoU` 过低导致 $\beta=6.0$ 过度偏向个别噪声点 | 将 `T_warm` 由 `5` 延至 `10` epoch，或下调 $\beta: 6.0 \to 4.0$；若仍不稳，保留 `sample_radius=1.5` 与 `DTA-1D` 取并集 |
| **2. `MAL-1D` 与 `loss_peak` 尺度失衡** | 负视频 `AUROC` 相对基线下降 `> 0.005` | `MAL` 软目标压低了正样本 `c_raw` logit 均值，使 `p_logit` 动态范围变窄 | 在 `loss_peak` 上按 `ratio_peak/cls` 自动重标定 `loss_peak_weight`（沿用 `e4` 标定法），或切换到 `VFL-1D` / `alpha_mal=0.5` |
| **3. `NUBD-1D` 远端长动作截断** | ActivityNet 超长事件（`> 300s`）`R1@0.7` 退步 | `R_max=24.0` 在个别中层 stride 不够覆盖 | 提升 `R_max` 至 `32.0` 或开启每层独立正缩放 `softplus(c_l)` |
| **4. `IHDR-1D` 在 Charades 短视频上过拟合** | `dev_rf` 指标低于 Step 0（A2 < A1） | 1D 边界采样 MLP 增加自由度，Charades `train_sub` 仅 11K | 关闭 `use_ihdr=False`（保留纯 `NUBD-1D + FGL-1D + tGIoU-1D`），保持零冗余 |
| **5. 落入 P2 Round 1–6 失效陷阱** | 尝试通过 `lqe_alpha` 或 `round_unit` 过度拟合 `dev_rf` | 演变为无特征/弱特征后处理调参 | **硬纪律**：`lqe_alpha` 仅从离散集合 `{0.0, 0.25, 0.5, 1.0}` 在 `dev_rf` 粗选并**双数据集统一**；所有增益必须来自端到端特征与定位头升级，不依赖后处理微调 |
| **6. 若整体训练增益未达预期** | A5 `s7` 在任一数据集 `PosIoU` 退步 `> 0.2` 或 `AUROC` 退步 `> 0.005` | 目标冲突或超参失配 | 立即保留 `A1/A2` 最简洁子集作为定位底座，不强行堆叠无效组件 |
