# 模块二（Module 2）四份候选方案独立可行性与创新性严格评审报告

> **评审角色**：Independent Feasibility & Novelty Reviewer（严格对抗式审计，零橡皮图章）  
> **审计对象**：`/data/chenyuan/videogrounding/work2/plans/Plan_01..04_*.md`  
> **基线参照（只读）**：`/data/chenyuan/videogrounding/work2/PSV-module/`（已核实零修改）  
> **实测环境**：`mlvc107` · `/data/chenyuan/environments/causalvtg/bin/python` · `torch==2.2.1+cu118` · `cuda==11.8` · 已安装额外包仅 `['scipy', 'numpy']`（无 `einops`, `mamba_ssm`, `causal_conv1d`, `flash_attn`, `timm`, `pywt`, `transformers`, `cvxpylayers`）

---

## 1. 评审结论总览（含 Round-2 复审终裁）

> **最新终裁（Round-2 复审）**：四份方案已逐项闭环 Round-1 全部缺陷并经 `mlvc107` 实测验证，**4/4 全部通过（`PASS`）**！详见 [第 6 节 Round-2 复审验证报告](#6-round-2-复审验证报告re-audit-verification)。

### 1.1 Round-2 终审评分与裁决总表

| 排名 | 方案代号 | 主攻位置 | 合规硬门槛 | 创新性 (25%) | 故事与 PSV 协同 (20%) | 数学严谨性 (20%) | 工程可行性 (15%) | 提点潜力 (20%) | **R1 → R2 总分** | **Round-2 终裁** |
| :-: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Top-1** | **Plan 01 (`SWDP`)** | `self.pyramid` + 隔离突变边界头 | **PASS** | 9.2 | 8.6 | **9.2** | **9.2** | 8.8 | `8.90` → **`9.00`** | **`PASS`** |
| **Top-2** | **Plan 02 (`DABD`)** | `coord_head` → 分布式头 + `BundleLoss` 分配/损失 | **PASS** | **8.7** | 9.0 | **8.6** | **8.7** | 9.0 | `8.51` → **`8.80`** | **`PASS`** |
| **Top-3** | **Plan 04 (`SDRC-Adapter`)** | `self.adapter` + `self.pooling` | **PASS** | 8.8 | 8.9 | **8.5** | **8.8** | 8.2 | `8.41` → **`8.64`** | **`PASS`** |
| **Top-4** | **Plan 03 (`AURG`)** | 异方差尺度头 + IoU 质量头 + 决策校准层 | **PASS** | 8.6 | 9.4 | **8.6** | **8.5** | 7.9 | `8.19` → **`8.61`** | **`PASS`** |

### 1.2 Round-1 初审历史基线（留档追溯）

| 排名 | 方案代号 | 主攻位置 | 合规硬门槛 | 创新性 (25%) | 故事与 PSV 协同 (20%) | 数学严谨性 (20%) | 工程可行性 (15%) | 提点潜力 (20%) | **R1 总分** | **R1 裁决** |
| :-: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Top-1** | **Plan 01 (`SWDP`)** | `self.pyramid` + 隔离突变边界头 | **PASS** | 9.2 | 8.6 | 9.0 | 8.8 | 8.8 | **8.90** | **`PASS`** *(含 2 项实施前小补齐)* |
| **Top-2** | **Plan 02 (`DABD`)** | `coord_head` → 分布式头 + `BundleLoss` 分配/损失 | **PASS** | 8.5 | 9.0 | 8.2 | 7.6 | 9.0 | **8.51** | **`REVISE`** *(2 项主要 + 3 项中/轻微)* |
| **Top-3** | **Plan 04 (`SDRC-Adapter`)** | `self.adapter` + `self.pooling` | **PASS** | 8.8 | 8.9 | 8.3 | 7.5 | 8.2 | **8.41** | **`REVISE`** *(1 项严重 bug + 4 项中/轻微)* |
| **Top-4** | **Plan 03 (`AURG`)** | 异方差尺度头 + IoU 质量头 + 决策校准层 | **PASS** | 8.6 | 9.4 | 7.4 | 7.3 | 7.9 | **8.19** | **`REVISE`** *(1 项理论严重 bug + 4 项主要/中)* |

> **核心结论**：
> 1. **文献与代码库真实性全部过关**：全部 **20 篇核心论文**均经独立检索确认存在、作者/会议/年份/奖项（含 NeurIPS 2025 Best Paper、ICLR 2025 Oral/Spotlight、ICLR 2026 Poster）真实准确，**20/20 官方 GitHub 仓库均返回 HTTP 200**，**零视频定位（VG/VMR/TSG）论文、Plan 02 零 TAL 论文、跨方案零重复**。
> 2. **四份方案嵌入式核心 PyTorch 代码均在 `mlvc107` 真实 CUDA GPU 上通过严格冒烟测试**（零禁用导入、`fp16 autocast` 前反向 `T=1..195` 无 NaN/Inf、全零掩码无 NaN、批次填充误差 `< 1e-6`）。
> 3. **严格对抗审计仍捕获到多处实质性工程/统计/接口缺陷**（如 Plan 04 的 **`last_roles_cal` 推理静默回退 Bug**、Plan 03 的 **CRC 可交换性违规与 `gn_prec_inv` 跨划分矛盾**、Plan 02 的 **`nncore FocalLoss(alpha=-1)` 误判与 `MAL-1D` 归一化量纲未钉死**、Plan 02/03 均遗漏 **`tools/launch.py` `epoch` 传递钩子**）。因此仅 **`Plan 01 (SWDP)` 获批 `PASS`**，其余三份给出 **`REVISE`** 及精确可执行的修正清单。

---

## 2. 跨方案文献查重与独立在线核验总表（20 篇）

### 2.1 核验结果摘要
- **重复性检查**：**0 篇完全重复、0 个仓库重复、0 对近重复论文**。
  - *轻微作者交叉提示（非违规）*：**Songlin Yang** 为 Plan 01 `Gated Delta Networks`（ICLR 2025，线性递推/SSM，仓库 `NVlabs/GatedDeltaNet`）第一作者，亦为 Plan 04 `Gated Attention for LLMs`（NeurIPS 2025 Best Paper，Post-SDPA Softmax 门控，仓库 `qiuzh20/gated_attention`）合作作者。两篇论文研究对象、机理、代码库与年份完全独立，不构成重叠。
- **发表年份检查**：20 篇全部在 **2024–2026** 正式录用/发表于顶会（注：3 篇早期 arXiv 预印本年份在 2022–2023，但正式录用会议均在 2024 年：`CRC` arXiv:2208.02814 → ICLR 2024 Spotlight；`TIC-TAC` arXiv:2310.18953 → ICML 2024；`Troika` arXiv:2303.15230 → CVPR 2024，**完全合规**）。
- **领域排他性检查**：**0 篇**来自 Video Grounding / Moment Retrieval / Temporal Sentence Grounding；`Plan 02` 全部 5 篇均为 **2D 目标检测**，**0 篇** Temporal Action Localization。
- **GitHub 仓库 HTTP 探活**：**20/20 返回 `HTTP 200`**。

### 2.2 全量 20 篇核验明细表

| 所属方案 | # | 论文简称 | 声称会议/年份 | 独立核验结果 | arXiv / OpenReview 核验 | GitHub HTTP | 原领域 | 合规 |
| :---: | :-: | :--- | :--- | :--- | :--- | :---: | :--- | :---: |
| **Plan 01** | 1 | `TimeMixer` (Wang et al.) | ICLR 2024 | **已确认** | OpenReview `7oLshfEIC2` (200) | `kwuking/TimeMixer` (200) | 时间序列预测 | PASS |
| **Plan 01** | 2 | `FilterNet` (Yi et al.) | NeurIPS 2024 | **已确认** | arXiv:2411.01623 / NeurIPS 37 | `aikunyi/FilterNet` (200) | 时间序列/频谱滤波 | PASS |
| **Plan 01** | 3 | `WTConv` (Finder et al.) | ECCV 2024 | **已确认** | arXiv:2407.05848 / ECVA | `BGU-CS-VIL/WTConv` (200) | 小波卷积/信号处理 | PASS |
| **Plan 01** | 4 | `Mamba-2 / SSD` (Dao & Gu) | ICML 2024 | **已确认** | PMLR v235 | `state-spaces/mamba` (200) | SSM | PASS |
| **Plan 01** | 5 | `Gated DeltaNet` (Yang et al.) | ICLR 2025 | **已确认** | arXiv:2412.06464 / ICLR 2025 | `NVlabs/GatedDeltaNet` (200) | 线性递推/SSM | PASS |
| **Plan 02** | 6 | `D-FINE` (Peng et al.) | ICLR 2025 Spotlight | **已确认 (Spotlight)** | OpenReview `WlRaSm4Eyd` (200) | `Peterande/D-FINE` (200) | 2D 目标检测 (DETR) | PASS |
| **Plan 02** | 7 | `DEIM` (Huang et al.) | CVPR 2025 | **已确认** | CVF OpenAccess CVPR 2025 | `Intellindust-AI-Lab/DEIM` (200) | 2D 目标检测 (DETR) | PASS |
| **Plan 02** | 8 | `YOLOv10` (Wang et al.) | NeurIPS 2024 | **已确认** | arXiv:2405.14458 / NeurIPS 2024 | `THU-MIG/yolov10` (200) | 2D 密集检测 (YOLO) | PASS |
| **Plan 02** | 9 | `RT-DETR` (Zhao et al.) | CVPR 2024 | **已确认** | CVF OpenAccess CVPR 2024 | `lyuwenyu/RT-DETR` (200) | 2D 目标检测 (DETR) | PASS |
| **Plan 02** | 10 | `Salience DETR` (Hou et al.) | CVPR 2024 | **已确认** *(引用偏装饰)* | CVF OpenAccess CVPR 2024 | `xiuqhou/Salience-DETR` (200) | 2D 目标检测 (DETR) | PASS |
| **Plan 03** | 11 | `TIC-TAC` (Shukla et al.) | ICML 2024 | **已确认** *(arXiv 2310)* | OpenReview `zdNTiTs5gU` (200) | `vita-epfl/TIC-TAC` (200) | 异方差回归/UQ | PASS |
| **Plan 03** | 12 | `CRC` (Angelopoulos et al.) | ICLR 2024 Spotlight | **已确认 (Spotlight)** *(arXiv 2208)* | OpenReview `kJ41Z9J3Wy` (200) | `aangelopoulos/conformal-risk` (200) | 共形风险控制 | PASS |
| **Plan 03** | 13 | `ACP-GN` (Tailor et al.) | ICLR 2025 | **已确认** | OpenReview `vcX0k4rGTt` / 2507.20272 | `Qualcomm-AI-research/newton-influence-conformal` (200) | 事后共形回归 | PASS |
| **Plan 03** | 14 | `CRT` (Yeh et al.) | NeurIPS 2025 | **已确认** | OpenReview `iOMnn1hSBO` / 2510.08748 | `chrisyeh96/conformal-risk-training` (200) | 端到端共形风险训练 | PASS |
| **Plan 03** | 15 | `Know When to Abstain` (Heng & Soh) | ICLR 2026 Poster | **已确认 (Poster)** | OpenReview `Hkg4TI9xl` / 2505.15008 | `clear-nus/sc-likelihood-ratios` (200) | 选择性预测 | PASS |
| **Plan 04** | 16 | `Gated Attention` (Qiu et al.) | NeurIPS 2025 Best Paper | **已确认 (Best Paper Oral)** | arXiv:2505.06708 / NeurIPS 2025 | `qiuzh20/gated_attention` (200) | LLM 注意力机制 | PASS |
| **Plan 04** | 17 | `Diff Transformer` (Ye et al.) | ICLR 2025 Oral | **已确认 (Oral)** | arXiv:2410.05258 / ICLR 2025 | `microsoft/unilm` Diff-Transformer (200) | LLM 注意力去噪 | PASS |
| **Plan 04** | 18 | `VisAttnSink` (Kang et al.) | ICLR 2025 | **已确认** | OpenReview `7uDI7w5RQA` / 2503.03321 | `seilk/VisAttnSink` (200) | LMM 视觉注意力汇 | PASS |
| **Plan 04** | 19 | `PAI` (Liu et al.) | ECCV 2024 | **已确认** | arXiv:2407.21771 / ECVA | `LALBJ/PAI` (200) | LVLM 幻觉缓解 | PASS |
| **Plan 04** | 20 | `Troika` (Huang et al.) | CVPR 2024 | **已确认** *(arXiv 2303)* | arXiv:2303.15230 / CVF 2024 | `bighuang624/Troika` (200) | 组合式零样本学习 | PASS |

---

## 3. `PSV-module` 源码、数据与 GPU 实测核验（共同基准）

### 3.1 真实代码库与数据统计核验
| 核验项 | `mlvc107` 实测真值 | 与各方案声明对比 |
| :--- | :--- | :--- |
| **主干可训练参数量** | Charades: **`6,073,616`** (`adapter=4,884,744`, `pyramid=791,040`, `class_head=197,633`, `coord_head=198,402`, `pooling=256`)<br>ActivityNet: **`6,600,977`** (`pyramid=1,318,400`) | Plan 01/02/04 **精确匹配** |
| **统一 `model.pth` 总元素数** | Charades: **`9,664,038`** (`semantic_head=3,459,349` + `backbone=6,204,689` 含 EMA)<br>ActivityNet: **`10,093,095`** (`semantic_head=3,459,349` + `backbone=6,633,746`) | Plan 03 §6.4 写 `~9.3M`（低估约 `0.36M–0.79M`，且混用冻结语义头与可训练主干口径） |
| **`nncore FocalLoss` 实现** | **`FocalLoss(alpha=-1, gamma=2.0, reduction='mean', loss_weight=1.0)`**（**无 `alpha=0.25` 加权！**） | **Plan 02 §4.4(1) 未对齐此事实** |
| **`tools/launch.py` 是否透传 `epoch`** | **否**（`data` 与 `BundleLoss.forward(data, output)` 均未包含 `epoch` 字段） | **Plan 02 & Plan 03 均遗漏 `epoch` 钩子设计** |
| **数据集时长上限 & 异常 GT** | Charades: `train dur_max=194.33s` (`T≈194`), `test dur_max=72.04s`, 异常 `0`<br>ActivityNet (`fps=0.5`): `train_sub dur_max=344.46s` (`T≈172`), `test dur_max=360.42s` (`T≈180`), `train_sub` 异常 **`4` 条** (`6675, 23233, 28610, 28719`) | **Plan 04 §5.4/§6.1 误写 ActivityNet `T≤350` 帧**（将秒数当帧数，实际约 `180` 帧） |
| **行号钩子核验** | `new_vtg.py` (351 行), `CausalAdapter.py` (302 行), `blocks.py` (111 行), `loss.py` (250 行) 所有关键行号 | **全部 4 份方案引用行号 100% 精准对应源码** |

### 3.2 `mlvc107` 真实 CUDA GPU 代码冒烟测试结果
直接在 `torch==2.2.1+cu118` GPU 上提取并执行四份方案 §5.2 完整适配代码块（含禁用依赖扫描、`fp16 autocast` 前反向 `T ∈ {1, 2, 15, 23, 195}`、全零掩码样本反向、`+1e6` 垃圾右填充不变性验证）：

| 方案 | 禁用依赖导入 | `fp16` 前反向 (`T=1..195`) | 全零掩码反向有限 | 批次填充最大误差 | 实测新增/模块参数量 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Plan 01 (`SWDP`)** | `[]` | **PASS**（含 `T=257`） | **True** | **`7.15e-07`** | `pyr+head = 1,789,509` (ANet, 与文档精确一致) |
| **Plan 02 (`DABD`)** | `[]` | **PASS** | **True** | **`0.00e+00`** | `dh=270,340, lqe=5,185` (与文档精确一致) |
| **Plan 03 (`AURG`)** | `[]` | **PASS** | **True** *(前向有限)* | **`0.00e+00`** | `sh=198,442, ih=100,353` (合计 `298,795`, 一致) |
| **Plan 04 (`SDRC`)** | `[]` | **PASS** | **True** | **`4.77e-07`** | `sink=515, attn=263,748, er=481,989, rp=2,564` (一致) |

### 3.3 对照 P2 Round 1–6 历史教训
`NCPS_VTG_P2_Round6_Independent_Review.md` 已证伪“冻结主干 + 局部帧/固定百分比扩缩边界后处理”（D4−D1 净 mIoU `+0.00606 pp` 跨零，`≤2s` 误差组净亏 `-0.00707`）。
- **Plans 01, 02, 04** 均为**端到端特征/头/损失重构**，完全规避了 P2 后处理死胡同；
- **Plan 03** 的 `Lap-MBR` 虽基于样本级不确定性非对称求积（而非固定百分比），但仍属于冻结边界局部重选范畴，**风险较高**；建议严格遵循 Plan 03 自设的 `use_mbr=False` 止损开关。

---

## 4. 逐方案深度审计、六维评分与缺陷清单

### 4.1 Plan 01：`SWDP`（谱小波解耦与双向门控差分状态空间金字塔）

- **六维评分**：
  - 合规性（硬门槛）：**`PASS`**
  - 创新性：**`9.2 / 10`**（纯 PyTorch 精确分块 WY Gated Delta + 内生双向创新能量 + 规范长度 $N_{\text{fft}}=256$ 物理频率条件谱滤波 + 无 `pywt` 掩码正交 Haar 小波，原创融合度极高）
  - 故事性与 PSV 协同：**`8.6 / 10`**（直击 ActivityNet `fps=0.5` 与跨尺度隔离瓶颈，与 PSV 贝叶斯阈值闭环逻辑自洽）
  - 理论与数学严谨性：**`9.0 / 10`**（Theorem 1 填充不变性、奇偶长度 `_safe_upsample_2x`、指数钳位 `[-50,0]` 与 `beta*0.99` 单位下三角良态保护扎实）
  - 工程与代码可行性：**`8.8 / 10`**（§5.2 完整给出端到端模块并在 GPU 上一次通过 `T=1..195` & `T=257` & 全零掩码 & `7.15e-7` 填充误差）
  - 提点潜力：**`8.8 / 10`**（同时改善跨尺度语义建模、物理帧率对齐与起止突变边界回归，`tGIoU` 直接对齐 `R1@0.7`）
  - **加权总分**：**`8.90 / 10`** → **裁决：`PASS`**

- **主要优点**：
  1. 唯一一套**从输入滤波到金字塔输出头均给出完整可运行 PyTorch 2.2.1 代码**且实测零 Bug 的方案。
  2. 双数据集物理尺度显式统一（`f_phys = k*fps/(N_fft*0.5)`，`dt_phys = stride/fps`），理论优雅。
  3. 明确区分共享金字塔（收 `loss_peak`）与隔离定位分支 `ChangePointBoundaryHead` / `coef` / `aux_cpd`（严格零 `loss_peak` 梯度），风险 disclosure 诚实透明。

- **实施前须顺手补齐的小瑕疵（不阻塞 `PASS`）**：
  1. **[Minor — 文档遗漏]**：§5.3 `NewVTG.forward` 仅写出 `shift_v` 传递 `query_cond=shift_q_bar, fps_t=fps_t`，**漏写 `hard_v` (`hard_q_bar`)**，编码时两支负分支必须同步传入。
  2. **[Minor — 代码待补]**：§4.7 定义了 `loss_giou` 与 `loss_cpd`，但 §5.2 未粘贴它们的 Python 实现函数，实施时需补全并显式覆盖 ActivityNet 4 条 `end <= start` 异常 GT 过滤。
  3. **[Minor — 边界条件]**：`n_fft=256` 覆盖当前全部视频（`max T=194.3 / 180.2`），若未来引入 `T > 256` 长视频，动态升档为 `512` 会破坏跨越 `256` 边界的两批间填充不变性（需记录文档备注）。
  4. **[Note — 吞吐监控]**：`torch.linalg.solve_triangular` 在老卡 `TITAN RTX` 上的实际 epoch 耗时需在 Stage 1 首轮实测确认；如增幅 `>40%`，按文档 Risk 4 回退为仅在 `s>=4` 启用 `BiGatedDeltaBlock`。

---

### 4.2 Plan 02：`DABD`（检测对齐的一维连续边界分布与双分支质量隔离头）

- **六维评分**：
  - 合规性（硬门槛）：**`PASS`**
  - 创新性：**`8.5 / 10`**（正半轴非均匀支撑集 `NUBD-1D` + 纯 PyTorch `gather+lerp` 单遍 `IHDR-1D` + `ISO-LQE-1D` 非正单调惩罚，1D 检测化改造非常聪明）
  - 故事性与 PSV 协同：**`9.0 / 10`**（直接切中“分类-定位失配 + 硬中心采样 + 裸 L1 点回归”三大实证病灶，且参数净增仅 `+77K`）
  - 理论与数学严谨性：**`8.2 / 10`**（存在 `MAL-1D` 归一化口径与 `ISO-LQE-1D` 背景目标歧义两处隐患）
  - 工程与代码可行性：**`7.6 / 10`**（`BoundaryDistHead1D` 与 `IsolatedLQE1D` 实测零 Bug，但缺少 `epoch` 传递钩子与分配器/损失完整代码）
  - 提点潜力：**`9.0 / 10`**（检测界 ICLR 2025 Spotlight + CVPR 2025 经大规模验证的分布回归与 `MAL`，最有可能显著推高 `R1@0.7` 与 `mean_pos_IoU`）
  - **加权总分**：**`8.51 / 10`** → **裁决：`REVISE`**

- **必须修订的缺陷清单（Actionable Defects）**：
  1. **[Major — `MAL-1D` 损失归一化与 `FocalLoss` 基线误判]**：`PSV-module` 中 `nncore` 的 `FocalLoss` 实际为 **`alpha=-1, gamma=2.0`**（无 `alpha=0.25` 加权），而 Plan 02 §4.4(1) 未钉死 `alpha_mal`（含糊写 "`0.25 或 1.0`"），且用 `sum(valid_mask)` 归一化（`120–372×` 大于 `DEIM` 原版 `num_boxes`）。**要求**：明确固定 `alpha_mal` 数值、对齐 `DEIM` 正样本数或有效掩码归一化公式，并给出相对于基线 `loss_cls` 与 `loss_peak=0.02` 的量纲标定/梯度比检查规则。
  2. **[Major — 缺失 `epoch` 预热透传钩子]**：§4.3(2) `DTA-1D` 需要 `epoch`（`tau`）做 0–5 epoch 线性预热衰减，但 `tools/launch.py` 目前不向 `data` 或 `BundleLoss.forward` 传 `epoch`。**要求**：在 §5.3 补充 `tools/launch.py` hook 或 `BundleLoss` 内持久化 step-counter/epoch setter。
  3. **[Moderate — 缺失核心 assigner/loss 参考代码]**：§5.2 未给出 `DTA-1D`（含 `select_highest_overlaps` 与空候选中心兜底）、`MAL-1D`、`FGL-1D`、`DDF-1D` 的纯 PyTorch 代码，无法在实施前开展单元核验。**要求**：补全上述函数代码并纳入 `test_dabd`。
  4. **[Moderate — `Salience DETR` 引用偏装饰]**：论文 #5 `Salience DETR` (CVPR 2024) 仅用于口头论证“去掉僵化 `sample_radius=1.5`”，未实际借鉴其 `MaskPredictor` 或尺度无关显著性监督。**要求**：要么设计轻量尺度平衡权重并说明出处，要么降级标注为“动机参考”并核查是否需补强核心机制引用。
  5. **[Minor — `ISO-LQE-1D` 背景目标歧义]**：背景位置在 `dist_head` 上**零回归监督**，却让 `ISO-LQE-1D` 在背景位置以 `0.0` 为目标拟合其 `detach` 分布统计量，存在背景分布锐化坍塌风险。**要求**：在消融矩阵增加 `pos-only` vs `pos+hard-bg` 对照并强制监控背景 `q_lqe` 分布直方图与 `AUROC`。

---

### 4.3 Plan 04：`SDRC-Adapter`（无汇差分角色感知跨模态适配器）

- **六维评分**：
  - 合规性（硬门槛）：**`PASS`**
  - 创新性：**`8.8 / 10`**（将 NeurIPS 2025 Best Paper 门控 + ICLR 2025 Oral 差分注意力 + 可微 `VisAttnSink` 重分配 + `Troika` 3 角色解耦及 GT 时序方差自发分化融合进单层适配器，概念极其锐利）
  - 故事性与 PSV 协同：**`8.9 / 10`**（对 `CausalAdapter.py` 源码审计最扎实，甚至精准定位了 `self_attn1` 废弃与 `CrossAttention` 掩码忽略两处历史卫生缺陷）
  - 理论与数学严谨性：**`8.3 / 10`**（对 `PAI` 的单前向压缩稍显简化；`EventRoleDecompCMT` 缺全零掩码显式行保护）
  - 工程与代码可行性：**`7.5 / 10`**（**发现 1 项严重推理静默回退 Bug** + 缺胶水层 `SDRCDecoderLayer` / `SDRCCausalAdapter` 代码 + ActivityNet 帧数单位笔误）
  - 提点潜力：**`8.2 / 10`**（对长视频背景干扰与复杂查询有明确收益，但 `coord_head` 与 `ConvPyramid` 未直接升级，边界精修杠杆略低于 Plan 01/02）
  - **加权总分**：**`8.41 / 10`** → **裁决：`REVISE`**

- **必须修订的缺陷清单（Actionable Defects）**：
  1. **[CRITICAL — `last_roles_cal` 静默推理失效 Bug！]**：§5.3 第 1 行明确要求 **“仅当 `mode == "train"` 时写入 `self.last_aux_cache` 与 `self.last_roles_cal`”**。若按此实现，在 **`mode == "test"` 与 `mode == "eval"`** 时 `self.last_roles_cal` 始终为 **`None`**，导致 `RoleAwareAdaPooling` **在评测/测试期静默退化为普通 `AdaPooling`、完全丢弃已学到的角色分支（严重 Train-Test Mismatch）**！**修复**：仅在 NCPS 负调用 `mode is None` 时跳过写入；所有正分支调用（`mode in ("train", "val", "eval", "test")`）均须写入 `self.last_roles_cal`（而 `last_aux_cache` 仅 `mode == "train"` 写入）。
  2. **[Moderate — 缺少 `SDRCDecoderLayer`、`SDRCCausalAdapter` 与 `loss_sdrc_aux` 完整代码]**：§5.2 仅给出了 4 个子模块，未给出 `SDRCDecoderLayer`（pre-norm/post-norm 位置、`DropPath`、`v_aug` vs `v_pre` 与 `PAI-ModEq` 残差连线）及 `loss_sdrc_aux` 的实现代码。**要求**：补全并纳入端到端前向测试。
  3. **[Minor — ActivityNet 最大帧长单位错误]**：§5.4 与 §6.1 将 ActivityNet `T_max` 写为 **`T ≤ 350`** 帧，混淆了秒数（`dur_max = 344.46s`）与 `fps=0.5` 下的真实帧数（**`T_max ≈ 172–180` 帧**）。虽然这让显存估算更保守（实际 `3×` 自注意力矩阵更小，约 `0.40 GB`），仍需修正为准确帧数。
  4. **[Minor — 全零 `q_mask` 防护一致性]**：`EventRoleDecompCMT.forward` 未像 `GatedMultiheadDiffAttn` 那样显式加 `row_valid = (q_mask.sum(dim=1) > 0)` 掩码回退（虽然有限 `-1e9` 实测未产生 NaN，但代码风格不一致）。
  5. **[Minor — `PAI-ModEq` 声称边界校准]**：`PAI` (ECCV 2024) 原版为推理期双路 CFG + 注意力缩放，方案中改为 2 个 256 维可学习向量残差转向（`512` 参数），需诚实表述为“启发式单前向轻量近似”而非等价迁移。

---

### 4.4 Plan 03：`AURG`（不确定性感知与风险自适应定位决策框架）

- **六维评分**：
  - 合规性（硬门槛）：**`PASS`**
  - 创新性：**`8.6 / 10`**（率先引入 ICLR 2026 `SC-LR` 与 NeurIPS 2025 `CRT` 到开放集 VTG，`TIC` 局部曲率差分替代 `vmap(hessian)` 极具工程巧思）
  - 故事性与 PSV 协同：**`9.4 / 10`**（**全场最高协同度！** 直指 PSV 常数 $\mu_{\text{dev}}$ → 样本自适应 $\hat{\mu}_i$ 的贝叶斯效用闭环，理论叙事极其完整）
  - 理论与数学严谨性：**`7.4 / 10`**（**捕获 CRC 可交换性违规**、`gn_prec_inv` 跨划分矛盾、`Q-DeltaMDS` 省去对数行列式项、`loss_tail_crt` 不相交零梯度等问题）
  - 工程与代码可行性：**`7.3 / 10`**（仅 1 段代码块，缺 `loss_lap`/`loss_tail_crt`/`TempMargin`/`Q-DeltaMDS`/`AURGSemanticCalibrator` 实现与 `epoch` 传递钩子）
  - 提点潜力：**`7.9 / 10`**（决策侧收益扎实，但定位侧相对 Plan 01/02 手段较温和，且 `Lap-MBR` 面临 P2 Round 1–6 的先验低收益警示）
  - **加权总分**：**`8.19 / 10`** → **裁决：`REVISE`**

- **必须修订的缺陷清单（Actionable Defects）**：
  1. **[CRITICAL — CRC 有限样本可交换性保证违规！]**：§4.5(3)–(4) 在**同一个 `dev_rf`** 上先拟合 `Q-DeltaMDS`（两套 9×9 `LedoitWolf` 协方差 ≈ 180 参数）、`LR_pi`（11 参数）、`LR_mu`（6 参数）、`kappa_ep`、`tau_cal`，**再直接用同一份 `dev_rf` 分数调用 `crc_get_lhat_bad_accept`**。这违反了 Angelopoulos et al. (ICLR 2024 Spotlight, Theorem 1) 的可交换性前提，**不能声称严格保证 $\mathbb{E}[L_{n+1}^{\text{BA}}(\hat{\lambda}_{\text{CRC}})] \le \alpha$**。**要求**：改为严格**折外交叉共形（OOF CV scores）**或将 `dev_rf` 按视频互斥拆分为 `cal_fit` 与 `cal_crc` 两份，同时显式声明 `train_sub (90%) -> full_train (100%)` 潜在分布微偏移边界。
  2. **[Major — `gn_prec_inv` 拟合来源前后矛盾 & 跨划分潜空间失配]**：§5.3 写 `gn_prec_inv` 拟合于 `train_sub`，§6.5 R3 又写使用 `full_train` 末层杠杆。**要求**：明确规定 `gn_prec_inv` **必须与当前权重一一绑定**（`dev_rf` 校准用 `train_sub` 权重的 `train_sub` 统计量；最终 `full_train` 检查点必须用自身权重在 `full_train` 上重算并写入对应 `model.pth`）。
  3. **[Major — 缺失 `epoch` 传递钩子 & `loss_tail_crt` 不相交零梯度]**：(a) §4.2(4) `beta: 1.0 -> 0.5` 退火与 R4 `loss_tail` 预热均需 `epoch` 参数，须补充 `tools/launch.py` 钩子；(b) `IoU^diff` 在预测窗与 GT 不相交时梯度恒为 `0`，应说明依赖 `loss_reg` 先拉近重叠或改用 `tGIoU` 平滑替代。
  4. **[Moderate — 数学与参数表述瑕疵]**：(a) §4.5(2) `Q-DeltaMDS` 省略了 $\frac{1}{2}$ 与 Gaussian log-determinant $\frac{1}{2}\log(|\Sigma_{\mathcal{B}}|/|\Sigma_{\mathcal{G}}|)$，需如实标注为“二次马氏距离差特征”而非严格 LLR；(b) §4.5(4) 视频簇级 CRC 按视频等权平均，而评测 `mIoU` 按查询等权，需注明差异；(c) §6.4 写 `PSV-module ~9.3M` 参数不准确，应明确区分可训练主干（`6.07M / 6.60M`）与冻结语义头（`3.46M`），统一 ckpt 总量 `9.66M / 10.09M`；(d) `laplace_expected_iou_and_mbr` 代码为单样本标量接口，与 §6.4 所称“批量 49 点并行”措辞略有出入。
  5. **[Moderate — 示例代码完整度偏低]**：全文仅 1 个代码块，缺 `AURGBundleLoss`、`TempMargin`、`Q-DeltaMDS` 与 `AURGSemanticCalibrator` 代码。**要求**：补齐以便实施前做完整单元验证。

---

## 5. 推荐执行顺序与正交叠加策略

### 5.1 单方案主线推进（严格不贪多、逐一证实）
1. **第一顺位（立即可启动）：`Plan 01 (SWDP)`** — 唯一 `PASS` 方案；在独立克隆目录（绝不动 `PSV-module/`）顺手补齐 `hard_v` 传参、`loss_giou`/`loss_cpd` 代码，先跑 `dev_rf` 消融 `B0 → A1 → A2 → A3 → A4` 与 `s7` 吞吐监控。
2. **第二顺位（修订后立即跟进）：`Plan 02 (DABD)`** — 修复 `MAL-1D` 归一化/alpha、`epoch` 钩子与补齐 `DTA-1D/MAL-1D/FGL-1D` 代码后，在独立分支与 `SWDP` 进行同口径 `dev_rf` / `s7` 公平 PK。
3. **第三顺位（修订后备选）：`Plan 04 (SDRC-Adapter)`** — 修复 **`last_roles_cal` 推理置空 Bug** 及补全胶水代码后，验证跨模态去汇与 3 角色解耦的独立定位增益。
4. **第四顺位（修订后作决策层收口）：`Plan 03 (AURG)`** — 修复 **CRC 折外可交换性** 与 `gn_prec_inv` 绑定规则后，重点验证其**自适应 $\hat{\mu}_i$ 校准器**（谨慎对待 `Lap-MBR`）。

### 5.2 正交消融叠加蓝图（*仅在单方案各自验证有效后才做组合消融，严禁未验证先堆叠！*）

注意到四份方案在 `NewVTG` 中的挂载位置**几乎完全正交**：

```text
[CausalAdapter + AdaPooling]  ← Plan 04 (SDRC-Adapter)   [上游跨模态融合]
            ↓
[ConvPyramid]                 ← Plan 01 (SWDP)           [中游多尺度时序动力学]
            ↓
[coord_head + BundleLoss]     ← Plan 02 (DABD)           [下游分布式边界头与对齐损失]
            ↓
[NCPSSemanticHead / 决策层]   ← Plan 03 (Ada-Bayes-CRC)  [终端样本自适应风险拒答]
```

**推荐科研主线**：
- 以 **`Plan 01 (SWDP)`** 或 **`Plan 02 (DABD)`** 竞选核心模块 2（主定位突破），视 `s7` 实测胜出者跑满 5-seed；
- 若单模块有效，**仅叠加 1 个正交组件作消融验证**：首选 **`Plan 01 (SWDP) + Plan 02 (DABD 精简定位头 NUBD+FGL+tGIoU)`**，最后在终局统一评测时独立消融 **`Plan 03` 的自适应决策层 (`Ada-Bayes-CRC`, 关 `Lap-MBR`)**，形成故事极致聚焦、组件零冗余的顶会投稿结构。

---

## 6. Round-2 复审验证报告（Re-Audit Verification）

> **复审方式**：直接拉取 `mlvc107:/data/chenyuan/videogrounding/work2/plans/Plan_01..04_*.md` 修订版与 Round-1 逐行 `diff -u` 审计（diff 行数：Plan 01 `147`、Plan 02 `462`、Plan 03 `1,087`、Plan 04 `366`），并对**所有** Python 代码块执行 `ast.parse`（含 `dedent` 嵌套摘录）、禁用依赖正则扫描、以及 `mlvc107` 真实 CUDA GPU（`torch==2.2.1+cu118`）实测冒烟验证。

### 6.1 全局复审检查结果
- **文献与查重回归检查**：四份修订版未新增/替换任何核心论文或仓库，**20 篇 2024–2026 顶会文献保持 0 重复、0 VG/VMR/TSG、0 TAL**。
- **AST 与禁用依赖扫描**：
  - `Plan 01`: `6` 代码块，`dedent AST errors = []`，`banned = []`
  - `Plan 02`: `8` 代码块，`dedent AST errors = []`，`banned = []`
  - `Plan 03`: `2` 代码块，`AST errors = []`，`banned = []`
  - `Plan 04`: `6` 代码块，`AST errors = []`，`banned = []`
- **基线只读检查**：`git status --short PSV-module/` 仍仅有既有未追踪文件 `?? PSV-module/DELIVERY_HANDOFF.md`，**零修改**。

### 6.2 逐项缺陷闭环核验表（Round-1 Defect → Round-2 Evidence）

| 方案 | Round-1 缺陷 | 修订实查与 `mlvc107` 实测证据 | 核验状态 |
| :--- | :--- | :--- | :---: |
| **Plan 01 (`SWDP`)** | Minor 1: 漏写 `hard_v` (`hard_q_bar`) 负分支调用 | §5.3 已补齐对称调用，且正确传入 `fps_t[shift_idx]` 与 `fps_t[topk_inds]` | **已闭环** |
| **Plan 01 (`SWDP`)** | Minor 2: 缺 `loss_giou`/`loss_cpd` Python 代码 | §5.2 已新增 `compute_temporal_giou_loss` 与 `compute_soft_cpd_loss`（过滤 `end <= start`）；GPU 实测 `giou=0.3250, cpd=0.6715`, 梯度全部有限 | **已闭环** |
| **Plan 01 (`SWDP`)** | Minor 3: `n_fft` 运行时升档风险 | 已改为固定 `n_fft=256` 并在 `T > self.n_fft` 时抛 `ValueError`；GPU 实测 **`raised_T257=True`** | **已闭环** |
| **Plan 02 (`DABD`)** | Major 1: `FocalLoss(alpha=-1)` 误判与 `MAL-1D` 归一化未钉死 | §4.4(1) 已显式锁定 `alpha_mal=1.0, gamma=2.0` 对齐 `nncore FocalLoss(alpha=-1, gamma=2.0)`，并补全 16-batch `r_cls` / `r_peak/mal` 梯度标定规程 | **已闭环** |
| **Plan 02 (`DABD`)** | Major 2: 缺 `epoch` 透传钩子 | 已补齐 `EpochSyncHook(Hook)` 并明确要求注册在 `if comm.is_main_process()` **之外**以同步所有 DDP rank | **已闭环** |
| **Plan 02 (`DABD`)** | Moderate 3: 缺 `DTA-1D`/`MAL-1D`/`FGL-1D`/`DDF-1D` 代码 | §5.2 已完整补齐 `TaskAlignedAssigner1D` 及全部 6 个损失函数；GPU 实测异常 GT `anom_n_pos=0, ok_n_pos=7`, `mal=0.4836, vfl=0.2926, lqe_pos=0.8524, lqe_bg=0.9237, sg=0.6931` | **已闭环** |
| **Plan 02 (`DABD`)** | Moderate 4: `Salience DETR` 引用偏装饰 | 已实质移植为纯 PyTorch `ScaleAwareSalienceGate1D`（`masked_mean_pool` + 零初始化恒等乘子 `1.0`）+ `compute_sal_gate_loss_1d`；GPU 实测 **`sgate_neutral_init=True`** | **已闭环** |
| **Plan 02 (`DABD`)** | Minor 5: `ISO-LQE-1D` 背景目标歧义 | 已新增 `bg_mode ∈ {"pos_only", "pos_plus_hard_bg"}`（默认 `pos_only`），消融矩阵增设 `A5` vs `A5b` | **已闭环** |
| **Plan 04 (`SDRC`)** | **CRITICAL 1**: `last_roles_cal` 仅在 `mode=="train"` 写入 | §5.2/§5.3 已改为 **`if mode is not None: self.last_roles_cal = roles_cal`**（`last_aux_cache` 仍仅 `train` 写）；GPU 实测 **`neg_mode_None_safe=True, test_rc_set=True, test_aux_none=True, test_pool_diff=1.3111`** | **已闭环** |
| **Plan 04 (`SDRC`)** | Moderate 2: 缺胶水层与辅助损失代码 | 已补齐 `PureDropPath`, `SDRCDecoderLayer`, `SDRCCausalAdapter`, `compute_sdrc_aux_loss`；GPU 实测 `tem_is_SDRC=SDRCDecoderLayer, l_aux=0.1071`, 异常 GT 与全零 `q_mask` 梯度全部有限 | **已闭环** |
| **Plan 04 (`SDRC`)** | Minor 3: ActivityNet `T_max` 单位错误 (`350`) | §5.4/§6.1 已更正为 `T≤180` 帧（`dur_max=344.46s @ 0.5 fps ≈ 172` 帧），显存估算同步修正为 `3–6 GB` | **已闭环** |
| **Plan 04 (`SDRC`)** | Minor 4: 全零 `q_mask` `row_valid` 保护 | `EventRoleDecompCMT` 与 `RoleAwareAdaPooling` 均已补齐显式 `row_valid` 行保护；实测 **`all_zero_qmask_anom_gt_grad_finite=True`** | **已闭环** |
| **Plan 04 (`SDRC`)** | Minor 5: `PAI-ModEq` 声称边界 | 全文已诚实标注为“受 `PAI` 启发的单前向轻量启发式残差（非双前向 CFG 数学等价替代）” | **已闭环** |
| **Plan 03 (`AURG`)** | **CRITICAL 1**: CRC 复用 `dev_rf` 违反可交换性 | §4.5(3) 已改为视频分组互斥双切分 `dev_fit`（60% 拟合）与 `dev_cal`（40% 独立 CRC），并诚实标注 `train_sub→full_train` 偏移边界 | **已闭环** |
| **Plan 03 (`AURG`)** | Major 2: `gn_prec_inv` 跨划分矛盾 | 已统一规定按检查点自身训练隐空间重算 `gn_prec_inv` + 中位数归一化 `gn_ref_med` 并写入各自 `model.pth` | **已闭环** |
| **Plan 03 (`AURG`)** | Major 3: 缺 `epoch` 钩子 & `IoU^diff` 不相交零梯度 | 已补齐 `AURGScheduleHook`（GPU 实测 `beta=[1.00,0.75,0.50,0.50], tw=[0.000,0.000,0.010,0.050]`）；并将 `loss_tail_crt` 替换为 `temporal_giou_1d`（GPU 实测不相交区间 `[1,2]` vs `[5,6]` 反向梯度 **`(-0.1600, -0.1600)` 严格拉向 GT**） | **已闭环** |
| **Plan 03 (`AURG`)** | Moderate 4: `Q-DeltaMDS` 漏 `1/2`+`slogdet` / 参数量口径 / 向量化 | 已实现精确高斯 LLR `QDeltaMDSLLR`（`0.5*(ld_diff - qg + qb)`）、三种 CRC 加权模式（`query_iid`/`vid_equal`/`vid_size_norm`）、向量化 `laplace_expected_iou_and_mbr_batch`（默认 `use_mbr=False`），并将基线参数量修正为 `9.66M / 10.09M`；GPU 全部通过 | **已闭环** |
| **Plan 03 (`AURG`)** | Moderate 5: 缺完整代码 | 已补齐 `compute_temp_margin`, `QDeltaMDSLLR`, `AURGSemanticCalibrator`, `AURGBundleLoss`, `AURGScheduleHook` 并通过全部 GPU 测试 | **已闭环** |

### 6.3 实施期残余注意事项（不阻塞 `PASS`）
1. **Plan 02 (`TaskAlignedAssigner1D`)**：含逐样本/逐 GT Python 循环与 `.item()` 同步，训练启动后留意 DataLoader/loss 端 CPU 耗时占比（如明显拖慢吞吐，可改为批内张量向量化）。
2. **Plan 03 (`AURG`)**：(a) `AURGScheduleHook` 注册在 `tools/launch.py` 时务必与 Plan 02 一致，放在 **`if comm.is_main_process()` 之外**以保障 DDP 全卡同步；(b) `vid_size_norm` 模式下 `crc_get_lhat_bad_accept(..., alpha)` 直接控制 $\mathbb{E}[\tilde{L}_v] \le \alpha$，对应查询等权风险上界为 $\alpha \cdot m_{\max}/\bar{m}$（调用时若以查询风险 $\alpha_{\text{query}}$ 为目标，须传入 $\alpha_{\text{grp}} = \alpha_{\text{query}} \cdot \bar{m}/m_{\max}$）。
3. **Plan 04 (`SDRC-Adapter`)**：配置 `SDRCCausalAdapter` 时务必显式传 **`tem_cfg=None`**（避免 `super().__init__` 预分配冗余 `TransformerDecoderLayer` 权重再被覆盖）。
4. **Plan 01 (`SWDP`)**：首轮训练监控 `torch.linalg.solve_triangular` 在 `TITAN RTX` 上的每 epoch 耗时；若增幅 `>40%`，按预案回退为仅在 `s>=4` 启用 `BiGatedDeltaBlock`。

