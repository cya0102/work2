# 模块二方案一（Plan 01）：谱小波解耦与双向门控差分状态空间金字塔（SWDP）

> **模块代号**：`SWDP`（**S**pectral-**W**avelet **D**ecomposed **D**elta **P**yramid）  
> **目标文档路径**：`/data/chenyuan/videogrounding/work2/plans/Plan_01_SSM_Spectral_Temporal_Dynamics.md`  
> **前置基线**：`PSV-module`（`/data/chenyuan/videogrounding/work2/PSV-module`，**严禁修改**）  
> **运行环境约束**：`torch==2.2.1+cu118`、`torchvision==0.17.1+cu118`、`numpy`、`scipy==1.16.3`、`scikit-learn==1.4.1.post1`、`nncore==0.4.4`（**无** `einops` / `mamba-ssm` / `causal-conv1d` / `flash-attn` / `timm` / `pywt`）  
> **硬件预算**：单卡 24 GB VRAM（GPU 0 TITAN RTX / GPU 1 RTX 3090）  
> **方案定位**：纯粹跨领域迁移（时间序列预测 × 频谱/小波信号处理 × 选择性状态空间/线性递推），零视频定位领域依赖、零自定义 CUDA/Triton 编译、100% 纯 PyTorch 2.2.1 实现。

---

## 1. 方案概览与核心亮点

### 1.1 一句话总结
针对 `PSV-module` 中 `ConvPyramid` 各尺度分支完全孤立、步长卷积引发高低频混叠、以及局部卷积感受野难以刻画长程事件起止突变（尤其在 ActivityNet `fps=0.5` 低帧率下 1 帧误差即 2 秒偏移）的三大结构性瓶颈，本方案提出**谱小波解耦与双向门控差分状态空间金字塔（SWDP）**：在**单次前向**与**严格批次填充不变性（batch-padding invariance）**约束下，联合引入固定规范长度 $N_{\text{fft}}=256$ 的物理频率条件谱整形、纯 PyTorch 闭式正交 Haar 小波级联解耦、双向分块 WY 门控 Delta 规则递推（及其内生突变创新能量）以及奇偶长度安全的双向趋势-细节跨尺度混合，并通过**梯度完全隔离的定位专用残差边界头**配合 1D Temporal GIoU 与软突变对齐损失直接抬升正样本定位 IoU，进而通过降低 PSV 贝叶斯阈值 $\theta = \log(1/\mu_{\text{dev}})$ 撬动开放集双重收益。

### 1.2 核心技术创新亮点（相对基线与朴素移植）

| 亮点维度 | 现有 `PSV-module` / 朴素跨领域移植的缺陷 | `SWDP` 的原创机制与工程收益 |
| :--- | :--- | :--- |
| **跨尺度结构** | `ConvPyramid` 每个尺度 `s` 都从 `x_clean` 重新执行独立 `MaskedDownsampleStage`，尺度间**零信息交换** | **共享级联小波主干 + 双向趋势-细节混合**（`DecompCrossScaleMixer`）：自底向上传递高频边界细节，自顶向下回注长程语义包络，且采用基于各自有效长度 `len_l[i]` 的边界复制上采样，奇偶长度下仍**零泄漏** |
| **频域滤波与双帧率统一** | 朴素 `FilterNet` / `rfft` 直接在批次 `T_max` 上做 FFT，右填充阶跃导致全序列吉布斯振铃泄漏；且不区分 `fps=1.0` 与 `fps=0.5` | **规范长度 $N_{\text{fft}}=256$ 物理频率查询条件复数滤波**（`MaskedSpectralFilter`）：所有视频统一在 $N_{\text{fft}}=256$（覆盖 Charades 最大 194.3 帧与 ActivityNet 最大 172.2 帧）上计算 `rfft`，**实测批次填充误差严格为 `0.0`**；以物理频率 $\omega_k^{\text{phys}} = \frac{k \cdot \text{fps}}{N_{\text{fft}}}$ (Hz) 与查询摘要 `q_bar` 动态生成复数软阈值滤波核，双数据集共用同一套权重 |
| **长程动态与边界突变** | 朴素 Mamba-2 衰减门控均匀遗忘，且官方代码依赖 `mamba-ssm`/`einops`/`triton` 且仅单向因果 | **纯 PyTorch 双向分块 WY 门控 Delta 递推**（`BiGatedDeltaBlock`）：在 $T \le 256$ 下以 $C=16$ 分块 + `torch.linalg.solve_triangular` 实现精确等效递推（**实测与逐步递推最大误差 `1.79e-7`**），按物理步长 $\Delta t_{\text{phys}} = s_\ell / \text{fps}$ 缩放衰减门控；正向/反向填充误差实测为 **`0.0` / `1.34e-7`**，并直接输出双向**创新残差能量**（action onset/offset 的内生突变信号） |
| **NCPS 梯度隔离** | 直接把新分支塞进共享金字塔与检测头容易让 `loss_peak` 反向污染定位回归参数 | **双路径严格解耦**：`class_head` 与 `_run_pyramid_class_only` 仅消费共享语义金字塔 `H_l`；新增 `ChangePointBoundaryHead`（含零初始化残差与辅助突变头 `aux_cpd_head`）仅在 `_run_pyramid_heads` 中调用，确保 `coord_head`、`coef` 及定位专用分支对 `loss_peak` 的梯度**严格为 `0.0`** |
| **轻量级与可部署性** | 大核卷积或二次复杂度注意力显存开销陡增 | Charades（`S=4`）金字塔与新增边界分支合计参数量 `791,040 -> 1,249,763`（`+459K`，仅 `+1.75 MB` FP32 权重）；ActivityNet（`S=5`）`1,318,400 -> 1,591,107`（`+273K`，仅 `+1.04 MB` FP32 权重），24 GB 显存富余充裕 |

---

## 2. 跨领域顶会/顶刊论文与官方代码库溯源表

> **严格准入审查**：下表全部 **5 篇核心文献**均为 **2024–2025 年**已正式录用/发表于 **ICLR / NeurIPS / ECCV / ICML** 的跨领域工作，覆盖时间序列预测、频谱/小波信号处理、选择性状态空间与线性递推模型。**不包含**任何视频定位/时刻检索论文、2D/3D 检测头、共形/证据不确定性、Attention-Sink/差分注意力、最优传输/双曲嵌入或未录用 arXiv 预印本；所有 GitHub 仓库与类名均经真实抓取核验。

| # | 论文标题与作者 | 核验会议/年份 | 原领域 | 论文链接 | 官方 GitHub 仓库与核验文件/类 | 借鉴机制 → 本方案原创改造 |
| :-: | :--- | :---: | :--- | :--- | :--- | :--- |
| 1 | **TimeMixer: Decomposable Multiscale Mixing for Time Series Forecasting**<br>Shiyu Wang, Haixu Wu, Xiaoming Shi, Tengge Hu, Huakun Luo, Lintao Ma, James Y. Zhang, Jun Zhou | **ICLR 2024** | 时间序列预测 | [OpenReview](https://openreview.net/forum?id=7oLshfEIC2) | [`kwuking/TimeMixer`](https://github.com/kwuking/TimeMixer)<br>核验文件：`models/TimeMixer.py`<br>核验类：`DFT_series_decomp`, `MultiScaleSeasonMixing`, `MultiScaleTrendMixing`, `PastDecomposableMixing` | 借鉴**趋势/周期分解 + 自底向上细节混合 + 自顶向下趋势混合**范式；**改造**：摒弃其固定长度 `nn.Linear(L_i, L_{i+1})`（变长视频不可用），改造成掩码精确的小波级联与奇偶安全边界复制混合 `DecompCrossScaleMixer` |
| 2 | **FilterNet: Harnessing Frequency Filters for Time Series Forecasting**<br>Kun Yi, Jingru Fei, Qi Zhang, Hui He, Shufeng Hao, Defu Lian, Wei Fan | **NeurIPS 2024** | 时间序列预测 / 频谱信号处理 | [arXiv:2411.01623](https://arxiv.org/abs/2411.01623)<br>（NeurIPS 2024 录用论文集） | [`aikunyi/FilterNet`](https://github.com/aikunyi/FilterNet)<br>核验文件：`models/PaiFilter.py`（`circular_convolution`）、`models/TexFilter.py`（`texfilter`, `F.softshrink`） | 借鉴**复数频域 MLP 整形与 `F.softshrink` 稀疏去噪**；**改造**：解决直接对 padded batch 做 `rfft` 导致的阶跃频谱泄漏，提出固定规范 $N_{\text{fft}}=256$、查询条件 `q_bar` 与物理频率 $\omega_k^{\text{phys}}$（Hz）联合驱动的 `MaskedSpectralFilter` |
| 3 | **Wavelet Convolutions for Large Receptive Fields (WTConv)**<br>Shahaf E. Finder, Roy Amoyal, Eran Treister, Oren Freifeld | **ECCV 2024** | 信号处理（小波多分辨率分析） | [arXiv:2407.05848](https://arxiv.org/abs/2407.05848)<br>（ECVA Proceedings） | [`BGU-CS-VIL/WTConv`](https://github.com/BGU-CS-VIL/WTConv)<br>核验文件：`wtconv/wtconv2d.py`（`WTConv2d`, `_ScaleModule`）、`wtconv/util/wavelet.py`（`create_1d_wavelet_filter`, `wavelet_1d_transform`, `inverse_1d_wavelet_transform`） | 借鉴**多级正交小波分解以对数级参数扩张感受野**思想；**改造**：移除未安装的 `pywt` 依赖，以纯 PyTorch 闭式 Haar 滤波器 buffer + `min_pool` 严格掩码构建 1D `HaarWaveletStage`，显式保留高频细节子带 `D_l` 供边界突变头使用 |
| 4 | **Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality (Mamba-2 / SSD)**<br>Tri Dao, Albert Gu | **ICML 2024**<br>PMLR v235, pp. 10041–10071 | 选择性状态空间模型（SSM） | [PMLR v235](https://proceedings.mlr.press/v235/dao24a.html) | [`state-spaces/mamba`](https://github.com/state-spaces/mamba)<br>核验文件：`mamba_ssm/modules/ssd_minimal.py`（`segsum`, `ssd_minimal_discrete`） | 借鉴**数值稳定的 `segsum` 累积衰减构造与块内/块间分解框架**；**改造**：去除 `einops` 与 `triton` 依赖，将单向均匀标量衰减推广为带物理步长缩放 $\Delta t_{\text{phys}} = s_\ell / \text{fps}$ 的双向掩码精确分块衰减机制 |
| 5 | **Gated Delta Networks: Improving Mamba2 with Delta Rule**<br>Songlin Yang, Jan Kautz, Ali Hatamizadeh | **ICLR 2025** | 线性递推 / 状态空间模型 | [arXiv:2412.06464](https://arxiv.org/abs/2412.06464)<br>（ICLR 2025 OpenReview） | [`NVlabs/GatedDeltaNet`](https://github.com/NVlabs/GatedDeltaNet)<br>核验文件：`lit_gpt/gated_delta_net.py`（`GatedDeltaNet`, `use_mamba_gate`, `b_proj`, `qk_norm`）、`lit_gpt/gated_delta_rule_ops/chunk.py`（`fwd_prepare_du_kernel`） | 借鉴**遗忘门控（快速全局擦除）与 Delta 预测误差更新规则（精准覆写）的互补性**；**改造**：将 Triton 因果内核重写为纯 PyTorch 分块 WY 精确解（`torch.linalg.solve_triangular`）与双向扫描，并创新性地将 Delta 预测创新量 $\|\tilde{u}_t\|_2$ 显式转化为事件起止突变能量特征 |

> **依赖净化核查**：上述官方仓库中 `WTConv` 使用 `pywt`、`mamba` 使用 `einops`/`triton`、`GatedDeltaNet` 使用 `einops`/`fla`/`triton`。本方案第 5.2 节的适配实现已**100% 剔除全部非安装依赖**，仅调用 `math`, `torch`, `torch.nn`, `torch.nn.functional`, `torch.fft`, `torch.linalg.solve_triangular`。

---

## 3. 故事线与科学问题二

### 3.1 基线诊断：从 PSV 交付数据看剩余天花板

根据 `/data/chenyuan/videogrounding/work2/PSV-module/DELIVERY_HANDOFF.md` 实测汇总，PSV 模块一已基本解决“**拒答判定**”问题，但**未修改任何预测时间窗**：

| 数据集 | 方法 | Acc | R1@0.3 | R1@0.5 | R1@0.7 | mIoU | AUROC | CR | PosIoU |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Charades-STA-RF<br>(`fps=1`, `K=256`, `n=3720`, $\mu_{\text{dev}}=0.5797$, $\theta=0.5452$) | CausalVTG Table 3 | 84.78 | 76.22 | 71.07 | 61.03 | 67.86 | — | — | — |
| | PSV 统一 5-seed mean | 86.72 | 78.84 | 74.84 | 65.99 | 70.24 | 0.9459 | 45.37 | 24.87 |
| | PSV 统一 `s7` | 86.77 | 79.46 | 75.40 | 66.64 | 70.64 | 0.9471 | 45.54 | 25.10 |
| ActivityNet-RF<br>(`fps=0.5`, `K=64`, `n=34041`, $\mu_{\text{dev}}=0.4500$, $\theta=0.7986$) | CausalVTG Table 3 | 89.20 | 72.70 | 63.62 | 54.64 | 63.82 | — | — | — |
| | PSV 统一 5-seed mean | 91.76 | 75.60 | 67.21 | 57.96 | 66.72 | 0.9740 | 44.54 | 22.18 |
| | PSV 统一 `s7` | 91.76 | 75.64 | 67.14 | 57.70 | 66.67 | 0.9741 | 44.60 | 22.07 |

此外，实测数据集序列长度分布揭示了双数据集显著的时序尺度差异：
- **Charades-STA**（`fps=1.0`，每帧 1 s）：`train` (`n=12404`) `T_min=5.5, T_med=30.7, T_p95=44.5, T_max=194.3`；`dev_rf` (`n=2488`) `T_min=8.5, T_med=30.6, T_p95=46.5, T_max=135.8`（异常窗 `0`）。
- **ActivityNet**（`fps=0.5`，每帧 2 s）：`train_sub` (`n=33699`) `T_min=0.8, T_med=62.8, T_p95=112.8, T_max=172.2`（存在 `4` 条 `end <= start` 异常标注窗）；`dev_rf` (`n=7372`) `T_min=1.8, T_med=55.9, T_p95=112.0, T_max=118.5`。

可以看到：ActivityNet 上的 `AUROC` 已高达 **`0.9740`**，但 `mean_pos_IoU` 仍停留在 **`≈ 0.45–0.46`**、`R1@0.7` 仅为 **`57.96%`**、`PosIoU` 仅 **`22.18`**。换言之，开放集总指标的下一个决定性天花板在于**正样本边界定位质量**。

### 3.2 科学问题二（Scientific Problem 2）
> **在多帧率（`fps=1.0` / `0.5`）、变长（`T ∈ [1, 195]`）的开放集视频时序定位任务中，如何以单次前向、严格批次填充不变且不破坏 NCPS 负峰抑制梯度隔离的方式，克服孤立步长卷积金字塔导致的频谱混叠、跨尺度信息断裂与长程起止突变感知迟钝问题，实现高精度正样本边界定位？**

### 3.3 三大技术难点（Technical Challenges）
1. **多尺度隔离与频谱混叠（Scale Isolation & Aliasing）**：`models/blocks.py:58–70` 中 `ConvPyramid` 对每个步长 `s ∈ {1,2,4,8(,16)}` 从 `x_clean` 重新下采样，粗尺度（如 ActivityNet `s=16` 每 bin 覆盖 **32 秒**）无法回传宏观语义约束细尺度候选，细尺度无法向粗尺度输送边界突变；且 `Conv1d(k=2, s=2)` 将低频动作包络与高频镜头抖动直接混叠。
2. **变长双帧率下的频域/递推泄漏（Variable-Length & Dual-FPS Leakage）**：直接将时间序列预测的固定长度 Linear 混合、`rfft` 滤波或因果 SSM 套用于右填充视频批次，会在有效帧末尾制造虚假阶跃（吉布斯振铃）或让填充零污染反向隐状态；同时 `fps=1.0` 与 `fps=0.5` 下相同帧步长对应的物理时间相差 **2 倍**，固定卷积/衰减核难以跨域泛化。
3. **平滑特征与尖锐边界突变的表征冲突（Smooth Semantics vs. Sharp Change-Points）**：`CausalAdapter` 中的交叉注意力与双层 `ConvHead(k=3)`（单尺度局部感受野仅 5 个 bin）天然倾向平滑相邻帧特征，导致起止边界模糊；而传统 SSM 均匀衰减门控缺乏**选择性覆写**机制，在语义跳变点（onset/offset）响应迟钝；同时，历史上 P2 Round 1–6 的冻结后处理边界微调（±5%/10%/20%）已经证伪“脱离特征学习的盲目几何微调”。

### 3.4 动机二与 PSV 贝叶斯阈值的双重收益闭环
如果模块二能够从**特征动力学与边界表征源头**提升正样本定位质量（记 `dev_rf` 上被接受正样本的平均 IoU 为 $\mu_{\text{dev}}$），它将与模块一 PSV 形成严格的数学**双重收益闭环（Dual-Gain Loop）**：

$$\theta = \log\!\left(\frac{1}{\mu_{\text{dev}}}\right), \qquad \frac{\partial \theta}{\partial \mu_{\text{dev}}} = -\frac{1}{\mu_{\text{dev}}} < 0$$

- **一阶直接增益**：更高的正样本 `mean_pos_IoU` 直接抬高开放集 `PosIoU`、`R1@0.5`、`R1@0.7` 以及总体 `mIoU`；
- **二阶阈值放大增益**：由于 PSV 贝叶斯决策规则将接受期望收益 $\pi_i \mu_{\text{dev}}$ 与拒答期望收益 $1-\pi_i$ 平衡，$\mu_{\text{dev}}$ 上升会**自然且无泄漏地压低阈值 $\theta$**！以 ActivityNet 为例，若 $\mu_{\text{dev}}$ 从 `0.450` 提升至 `0.480`（`+0.030`），$\theta$ 将自动从 `0.7986` 下降至 `0.7340`（`-0.0646`），而 Charades 上若 $\mu_{\text{dev}}$ 从 `0.580` 提升至 `0.600`，$\theta$ 将从 `0.5452` 降至 `0.5108`——在**不重调任何测试集超参**的前提下，召回原本处于阈值边缘的高质量正样本（降低 `n_pos_rej`），协同推高 `Acc` 与 `mIoU`！

*(注：若 $\mu_{\text{dev}}$ 上升同时使 $q_{\text{acc}}$ 略微提高，需在 `dev_rf` 上核验 `FPR` 是否仍在可控区间；校准器本身严格只在 `dev_rf` 上拟合。)*

---

## 4. 方法设计与严格数学推导

### 4.1 整体数据流概览

```mermaid
flowchart LR
    V["video_emb [B,T,256] + mask"] --> SPEC["MaskedSpectralFilter<br/>(N_fft=256, phys freq + q_bar)"]
    Q["query_emb [B,Lq,256]"] --> QP["q_bar = masked_mean_pool"]
    QP --> SPEC
    SPEC --> H0["H_0 (s=1)"]
    H0 --> W1["HaarWaveletStage -> (L_1, D_1)"]
    W1 --> H1["H_1 (s=2)"]
    H1 --> WL["... -> (L_{S-1}, D_{S-1})"]
    H0 & H1 & WL --> SSM["BiGatedDeltaBlock<br/>(每尺度: 双向WY Delta + 创新能量 c_l)"]
    SSM --> MIX["DecompCrossScaleMixer<br/>(Detail Bottom-Up + Trend Top-Down)"]
    MIX --> PYR["共享金字塔特征 H_tilde_l"]
    PYR --> CLS["class_head (共享 / class_only 可用)"]
    PYR --> BND["ChangePointBoundaryHead<br/>(仅 _run_pyramid_heads 调用!)"]
    W1 & WL -.->|"D_l 高频细节"| BND
    SSM -.->|"c_l 创新能量"| BND
    BND --> CRD["out_coord + aux_cpd_logits"]
```

### 4.2 符号定义

- 批次大小 $B$，批次最大帧长 $T$，特征维度 $D = 256$；
- 有效帧掩码 $m \in \{0, 1\}^{B \times T}$，视频 $i$ 真实有效长度 $L_i = \sum_{t=0}^{T-1} m_{i,t}$；
- 数据集步长序列 $\mathcal{S} = (s_0, s_1, \dots, s_{S-1})$：Charades $\mathcal{S}=(1,2,4,8)$（$S=4$），ActivityNet $\mathcal{S}=(1,2,4,8,16)$（$S=5$）；
- 物理采样率 $f_i \in \mathbb{R}_{>0}$（Charades $f_i=1.0\text{ Hz}$，ActivityNet $f_i=0.5\text{ Hz}$）；
- 第 $\ell$ 层金字塔的物理时间步长 $\Delta t_{i,\ell} = s_\ell / f_i$（单位：秒/bin）；
- 规范 FFT 长度 $N_{\text{fft}} = 256$（**固定常数上限**：覆盖当前全部视频长度，Charades `train` 最大 `194.3` 帧、ActivityNet `train_sub` 最大 `172.2` / `test_rf` 最大 `180.2` 帧；**严禁在运行时动态回退至 `512`**，否则当批次中出现 $>256$ 帧的视频时会破坏跨批次填充不变性——若未来拓展至更长视频数据集，必须在配置中全局固定 `n_fft=512` 并启用 `assert T <= self.n_fft`）；
- 双向 Delta-SSM 瓶颈维度 $d_{\text{ssm}} = 64$，头数 $H = 4$，单头维度 $d_h = 16$，分块大小 $C = 16$。

### 4.3 模块一：规范长度物理频率条件谱整形（`MaskedSpectralFilter`）

**为什么朴素 `FilterNet` 失效？**  
在右填充批次 $X \in \mathbb{R}^{B \times T \times D}$ 上直接执行 `rfft(X, n=T, dim=1)` 时，对于 $L_i < T$ 的视频，不同批次的 $T$ 会改变频率栅格 $\frac{k}{T}$ 及循环卷积混叠周期，**严重破坏批次填充不变性**；且固定复数核无法区分 $f=1.0\text{ Hz}$ 与 $f=0.5\text{ Hz}$ 下的物理运动频率，也忽略了文本查询意图。

**数学定义（FP32 下运行）**：  
设清洗后输入 $\tilde{X} = X \odot m \in \mathbb{R}^{B \times T \times D}$，查询摘要 $\bar{q} = \mathrm{MaskedMeanPool}(Q, m_q) \in \mathbb{R}^{B \times D}$。先经瓶颈投影 $Z = W_{\text{in}} \tilde{X} \odot m \in \mathbb{R}^{B \times T \times d_f}$（$d_f = 64$），再在**与批次 $T$ 无关的规范长度 $N_{\text{fft}}=256$** 上执行正交实数 FFT：
$$\hat{Z} = \mathrm{rfft}(Z,\ n=N_{\text{fft}},\ \text{dim}=1,\ \text{norm}=\text{"ortho"}) \in \mathbb{C}^{B \times K \times d_f}, \qquad K = \frac{N_{\text{fft}}}{2} + 1 = 129.$$

**定理 1（规范长度 FFT 填充不变性）**：若批次中 $T \le N_{\text{fft}}$ 且所有填充位满足 $Z_{i,t} = 0$（$t \ge L_i$），则对任意两种不同批次填充长度 $T_1, T_2 \le N_{\text{fft}}$，视频 $i$ 经 `rfft(..., n=N_fft)` 与 `irfft(..., n=N_fft)[:, :L_i]` 后的输出**逐位相等**（仅相差浮点舍入误差，实测 max diff = **`0.0`**）。

为实现双帧率统一与查询引导滤波，对每个频率索引 $k \in \{0, \dots, K-1\}$ 构造归一化频率与物理频率特征：
$$\mathbf{f}_{i,k} = \left[\frac{k}{K-1},\ \min\!\left(\frac{k \cdot f_i}{N_{\text{fft}} \cdot f_{\text{ref}}},\ 1.0\right)\right] \in \mathbb{R}^{2}, \qquad f_{\text{ref}} = 0.5\text{ Hz}.$$
由查询投影 $q'_i = W_q \bar{q}_i \in \mathbb{R}^{d_f}$ 与 $\mathbf{f}_{i,k}$ 拼接输入两层轻量 MLP 生成复数滤波增益 $(R_{i,k}, I_{i,k}) = \mathrm{MLP}([q'_i;\ \mathbf{f}_{i,k}]) \in \mathbb{R}^{2 d_f}$，并引入受 FilterNet `TexFilter` 启发的**复数软阈值稀疏去噪**：
$$\hat{W}_{i,k} = \mathrm{SoftShrink}_{\lambda}(R_{i,k}) + \mathrm{i}\,\mathrm{SoftShrink}_{\lambda}(I_{i,k}), \qquad \lambda = 0.01,$$
其中输出层采用零偏置、小方差初始化以保证训练初期近恒等滤波。经逐频点复数乘法 $\hat{Y} = \hat{Z} \odot (1 + \hat{W})$ 后逆变换并严格掩码：
$$Y = \mathrm{irfft}(\hat{Y},\ n=N_{\text{fft}},\ \text{dim}=1,\ \text{norm}=\text{"ortho"})[:, :T, :] \odot m,$$
$$H_0 = \tilde{X} + \sigma(W_g \tilde{X}) \odot (W_{\text{out}} Y) \odot m.$$

### 4.4 模块二：纯 PyTorch 正交 Haar 小波级联（`HaarWaveletStage`）

**为什么朴素 `WTConv` 失效？**  
官方 `BGU-CS-VIL/WTConv` 依赖未安装的 `pywt`，且对奇数长度张量采用无掩码对称/零填充，会把最后一个有效帧与右侧填充零混合。

**闭式正交滤波器（注册为不可训练 buffer）**：
$$h_{\text{lo}} = \left[\frac{1}{\sqrt{2}},\ \frac{1}{\sqrt{2}}\right], \qquad h_{\text{hi}} = \left[\frac{1}{\sqrt{2}},\ -\frac{1}{\sqrt{2}}\right].$$
给定第 $\ell-1$ 层特征 $H_{\ell-1} \in \mathbb{R}^{B \times T_{\ell-1} \times D}$ 与有效掩码 $m_{\ell-1}$，定义严格双有效 `min_pool` 掩码（与原 `MaskedDownsampleStage` 完全一致）：
$$m_\ell[k] = \mathbb{I}\!\left(m_{\ell-1}[2k] = 1 \;\land\; m_{\ell-1}[2k+1] = 1\right), \qquad k = 0, \dots, \lfloor T_{\ell-1}/2 \rfloor - 1.$$
对干净特征 $\tilde{H}_{\ell-1} = H_{\ell-1} \odot m_{\ell-1}$ 进行无填充 `stride=2, kernel_size=2` 分组 1D 卷积，精确分离出**近似低频趋势 $L_\ell$** 与**高频细节/跳变 $D_\ell$**：
$$L_\ell[k] = \frac{\tilde{H}_{\ell-1}[2k] + \tilde{H}_{\ell-1}[2k+1]}{\sqrt{2}} \cdot m_\ell[k], \qquad D_\ell[k] = \frac{\tilde{H}_{\ell-1}[2k] - \tilde{H}_{\ell-1}[2k+1]}{\sqrt{2}} \cdot m_\ell[k].$$
随后仅用点态 $1\times 1$ 卷积 + `LayerNorm` + `GELU` 更新主干趋势特征（零跨 bin 填充泄漏！）：
$$H_\ell = \mathrm{GELU}\big(\mathrm{LN}(W_{\text{lo}} L_\ell)\big) \odot m_\ell, \qquad \tilde{D}_\ell = \mathrm{LN}(W_{\text{hi}} D_\ell) \odot m_\ell.$$
*(对于最细层 $\ell=0$，无下采样小波细节，定义一阶掩码中心差分 $\tilde{D}_0[t] = \tfrac{1}{2}\big((H_0[t]-H_0[t-1]) m_0[t] m_0[t-1] + (H_0[t+1]-H_0[t]) m_0[t] m_0[t+1]\big)$ 作为物理 1 帧/2 帧边界梯度。)*

**性质**：由于每个有效位置 $k$ 仅依赖完全有效的 $(2k, 2k+1)$，任意批次右填充绝对不会改变任何有效位置的 $(H_\ell, \tilde{D}_\ell)$。同时，能量守恒 $\|L_\ell\|_2^2 + \|D_\ell\|_2^2 = \|\tilde{H}_{\ell-1}\|_2^2$（正交性）保证了多层小波级联的数值条件数恒为 $1$。

### 4.5 模块三：双向分块 WY 门控 Delta 规则递推（`BiGatedDeltaBlock`）

**为什么朴素 Mamba-2 不够？**  
Mamba-2 的标准递推 $S_t = \alpha_t S_{t-1} + v_t k_t^\top$ 仅靠标量衰减 $\alpha_t$ 控制遗忘，属于“粗粒度全局擦除”；当视频从背景突然切换至目标动作（或动作结束切回背景）时，旧语义残影会在状态矩阵 $S_t$ 中缓慢衰减，导致起止边界拖尾。**Gated DeltaNet**（Yang et al., ICLR 2025）引入的 Delta 误差修正规则能够**精确计算状态预测残差并定向覆写**。

**单向门控 Delta 递推方程（每头 $h \in \{1,\dots,H\}$，维度 $d_h=16$，FP32 运行）**：  
由 $H_\ell \in \mathbb{R}^{B \times T_\ell \times D}$ 投影至瓶颈 $d_{\text{ssm}}=H d_h=64$，生成 $(q_t, k_t, v_t)$ 并对 $q_t, k_t$ 执行安全 L2 归一化：
$$\hat{q}_t = \frac{q_t}{\sqrt{\|q_t\|_2^2 + \epsilon}}, \qquad \hat{k}_t = \frac{k_t}{\sqrt{\|k_t\|_2^2 + \epsilon}}, \qquad \epsilon = 10^{-6}.$$
**物理时间校准的衰减门控 $\alpha_t$ 与写入门控 $\beta_t$**：
$$\log \alpha_t = \mathrm{clamp}\!\left(-\exp(A_{\log}) \cdot \mathrm{softplus}(w_g^\top u_t + b_{dt}) \cdot \Delta t_{i,\ell},\; -4.0,\; 0.0\right) \cdot m_\ell[t],$$
$$\beta_t = \sigma(w_\beta^\top u_t + b_\beta) \cdot m_\ell[t].$$
*(关键设计：$\Delta t_{i,\ell} = s_\ell / f_i$ 使 Charades 与 ActivityNet 的每物理秒衰减率完全对齐；钳位 `[-4.0, 0.0]` 确保单步衰减 $\alpha_t \in [e^{-4}, 1]$，块内累积和 $\Gamma \in [-64, 0]$，完全杜绝 FP32 指数下溢。)*

状态转移与预测误差（**innovation**）：
$$\bar{S}_t = \alpha_t S_{t-1}, \qquad \mathbf{e}_t = v_t - \bar{S}_t \hat{k}_t, \qquad \tilde{u}_t = \beta_t \mathbf{e}_t,$$
$$S_t = \bar{S}_t + \tilde{u}_t \hat{k}_t^\top \in \mathbb{R}^{d_h \times d_h}, \qquad y_t = S_t \hat{q}_t \in \mathbb{R}^{d_h}.$$

**纯 PyTorch 精确分块 WY 推导（零 Triton / 零 einops）**：  
将序列按块长 $C=16$ 切分为 $n_c = \lceil T_\ell / C \rceil$ 块（末块零填充且 $\log\alpha=\beta=0$）。在任一分块内部（下标 $t, s \in \{1,\dots,C\}$），定义块内累积对数衰减 $\Gamma_t = \sum_{j=1}^t \log\alpha_j \le 0$ 与 $\gamma_t = \exp(\Gamma_t)$。将递推展开至块初状态 $S_0$：
$$\tilde{u}_t = \beta_t \left(v_t - \gamma_t S_0 \hat{k}_t - \sum_{s=1}^{t-1} \exp(\Gamma_t - \Gamma_s)(\hat{k}_s^\top \hat{k}_t)\,\tilde{u}_s\right).$$
移项得严格单位下三角线性方程组 $(I + M)\tilde{U} = \mathrm{diag}(\beta) V - \mathrm{diag}(\beta \odot \gamma) K S_0^\top$，其中：
$$M_{t,s} = \mathbb{I}(t > s)\cdot \beta_t \exp(\Gamma_t - \Gamma_s)\,(\hat{k}_t^\top \hat{k}_s).$$
记 $A = (I + M)^{-1}$（由 PyTorch 2.2.1 原生 `torch.linalg.solve_triangular(I + M, rhs, upper=False, unitriangular=True)` 一次性批量精确求解），并预计算块内因子：
$$U = A\,\big(\mathrm{diag}(\beta) V\big), \qquad W = A\,\big(\mathrm{diag}(\beta \odot \gamma) K\big).$$
随后仅需对 $n_c$ 个块（Charades `s=1` 最多 `13` 步，`s=8` 仅 `2` 步！）执行轻量块间传播：
1. **块内精确门控创新**：$\tilde{U}_c = U_c - W_c S_{c-1}^\top$；
2. **块内精确输出**：$Y_c = \underbrace{\big(\mathrm{diag}(\gamma_c) Q_c\big) S_{c-1}^\top}_{\text{跨块项 } Y_{\text{inter}}} + \underbrace{\Big(\big(Q_c K_c^\top \odot E_{\le}\big)\tilde{U}_c\Big)}_{\text{块内项 } Y_{\text{intra}}}$，其中 $(E_{\le})_{t,s} = \mathbb{I}(t \ge s)\exp(\Gamma_t - \Gamma_s)$；
3. **块末状态更新**：$S_c = \exp(\Gamma_{c,C}) S_{c-1} + \tilde{U}_c^\top \big(\mathrm{diag}(\exp(\Gamma_{c,C} - \Gamma_c)) K_c\big)$。

**内生边界突变能量（Bidirectional Change-Point Energy）**：  
对同一输入同时运行正向（`fwd`）与整体反转反向（`bwd`）两次分块扫描，并将反向结果再次反转对齐。在任何填充位置，$m_\ell[t]=0 \Rightarrow \log\alpha_t = 0, \beta_t = 0, q_t=k_t=v_t=0$，因此反转后置于序列**前部**的填充零不会产生任何状态积累（$S$ 保持严格为 $0$ 直至首个有效帧即原尾帧到达）。

对双向输出与双向创新向量 $\tilde{u}_t^{\rightarrow}, \tilde{u}_t^{\leftarrow} \in \mathbb{R}^{H \times d_h}$：
- 主干残差更新（供共享金字塔）：
  $$H_\ell^{\text{ssm}} = H_\ell + \gamma_\ell \odot W_{\text{out}}\big([Y_\ell^{\rightarrow};\ Y_\ell^{\leftarrow}]\big) \odot m_\ell,$$
  其中 $\gamma_\ell \in \mathbb{R}^D$ 为可学习 `_ScaleModule`（初始 `0.1`，保证早期训练稳定）。
- **定位专用突变能量** $\mathbf{c}_\ell[t] \in \mathbb{R}^3$（仅送入 `ChangePointBoundaryHead`）：
  $$\mathbf{c}_\ell[t] = \left[\overline{\|\tilde{u}_t^{\rightarrow}\|_2},\; \overline{\|\tilde{u}_t^{\leftarrow}\|_2},\; \overline{\cos(\tilde{u}_t^{\rightarrow}, \tilde{u}_t^{\leftarrow})}\right] \cdot m_\ell[t] \in \mathbb{R}^3,$$
  其中 $\overline{(\cdot)}$ 表示跨 $H$ 头均值。**直觉解释**：在动作内部均质区，前后向状态都能准确预测当前帧，$\|\tilde{u}\|_2$ 极低；在动作起点（onset）与终点（offset），两侧语义突变，前向/后向创新幅值同时尖峰且余弦一致性剧变！

**已验证数值精度（`mlvc107` 实测）**：
- 分块 WY vs 逐步精确递推：`max|Y_seq - Y_chunk| = 1.788e-7`，`max|S_seq - S_chunk| = 1.788e-7`；
- 正向批次填充不变性（`L=23` 单独前向 vs `T=37` 填充批次）：`max_diff = 0.0`；
- 反向批次填充不变性：`max_diff = 1.341e-7`；
- 规范长度 `N_fft=256` 滤波填充不变性：`max_diff = 0.0`。

### 4.6 模块四：奇偶安全双向趋势-细节跨尺度混合（`DecompCrossScaleMixer`）

改编自 `TimeMixer` 的 `PastDecomposableMixing`（Wang et al., ICLR 2024），完全消除时间维固定 `nn.Linear(L_i, L_{i+1})`：

1. **自底向上细节混合（Bottom-Up Detail Mixing，$\ell = 0 \to S-2$）**：  
   将高频边界特征 $\tilde{D}_\ell$ 通过无填充 `avg_pool1d(k=2, s=2)`（**严格配合 `min_pool` 掩码 $m_{\ell+1}$**）下采样后残差注入下一粗尺度：
   $$Z_{\ell+1}^{\text{bu}} = H_{\ell+1}^{\text{ssm}} + \eta_{\ell}^{\text{bu}} \odot \mathrm{FFN}_{\ell}^{\text{bu}}\big(\mathrm{AvgPool}_2(\tilde{D}_\ell)\big) \odot m_{\ell+1}.$$
   *(注：有效长度满足 `min_pool` 规则时，`AvgPool_2` 的每个有效输出 bin 只平均两个有效输入 bin，因此 100% 批次填充不变。)*

2. **自顶向下趋势混合（Top-Down Trend Mixing，$\ell = S-1 \to 1$）**：  
   从最粗尺度 $Z_{S-1}^{\text{td}} = Z_{S-1}^{\text{bu}}$ 出发，向细尺度逐级回注宏观语义包络。**奇偶长度关键修正**：对于视频 $i$，若细层有效长度 $L_{i,\ell-1} = 2k+1$ 为奇数，粗层有效长度 $L_{i,\ell} = k$，朴素 `repeat_interleave(2)` 在索引 $2k$ 处会错误读取到批次中的下一个填充零！为此我们按**各样本自身的粗层有效长度**计算安全索引：
   $$\mathrm{idx}_{i}(j) = \min\!\left(\lfloor j / 2 \rfloor,\; \max(L_{i,\ell} - 1,\; 0)\right), \qquad j = 0, \dots, T_{\ell-1} - 1,$$
   并严格乘以 $m_{\ell-1}$：
   $$\mathrm{Up}_{\text{safe}}(Z_\ell^{\text{td}})_{i,j} = Z_{i,\ell,\mathrm{idx}_i(j)}^{\text{td}} \cdot m_{i,\ell-1,j},$$
   $$Z_{\ell-1}^{\text{td}} = Z_{\ell-1}^{\text{bu}} + \eta_{\ell}^{\text{td}} \odot \mathrm{FFN}_{\ell}^{\text{td}}\big(\mathrm{Up}_{\text{safe}}(Z_\ell^{\text{td}})\big) \odot m_{\ell-1}.$$
   *(当 $L_{i,\ell} = 0$ 时，如 ActivityNet 极短 1 帧视频下采样后有效长度为 0，需额外乘以 `(L_{i,\ell} > 0)` 掩码，确保零污染。)*

### 4.7 模块五：梯度隔离的突变边界头与联合损失（`ChangePointBoundaryHead` + `GIoU/CPD Loss`）

为严守 **NCPS 梯度隔离红线**，`class_head` 与 `_run_pyramid_class_only` **完全保持原有输入签名与结构**，仅读取共享输出金字塔 $\{Z_\ell^{\text{td}}\}$。而 `coord_head` 替换为 `ChangePointBoundaryHead`（**仅在 `_run_pyramid_heads` 中调用**）：

1. **基线回归分支**（保持 `ConvHead(k=3)`）：$o_\ell^{\text{base}} = \mathrm{ConvHead}(Z_\ell^{\text{td}}, m_\ell) \in \mathbb{R}^{B \times T_\ell \times 2}$。
2. **突变残差分支**（零初始化末层，训练第 0 步与基线严格等价）：
   $$g_\ell^{\text{bnd}} = \mathrm{GELU}\big(\mathrm{Conv1d}_{k=3}([W_d \tilde{D}_\ell;\ W_c \mathbf{c}_\ell])\big) \odot m_\ell \in \mathbb{R}^{B \times T_\ell \times 64},$$
   $$\Delta o_\ell = W_{\Delta} g_\ell^{\text{bnd}} \odot m_\ell \in \mathbb{R}^{B \times T_\ell \times 2}, \qquad (W_{\Delta}, b_{\Delta}) \leftarrow \mathbf{0},$$
   $$o_\ell^{\text{coord}} = \exp\!\big(\mathrm{clamp}(o_\ell^{\text{base}} + \Delta o_\ell,\; -10,\; 10)\big) \cdot \mathrm{coef}_\ell.$$
   *(显式 clamp `[-10, 10]` 防止 FP32 `exp()` 在异常梯度初期溢出为 `inf`/`nan`。)*
3. **辅助突变检测头**（同样仅在 `_run_pyramid_heads` 调用）：$p_\ell^{\text{cpd}} = W_{\text{cpd}} g_\ell^{\text{bnd}} \in \mathbb{R}^{B \times T_\ell \times 1}$，预测当前 bin 接近 GT 起点或终点的概率。
4. **定位专用损失并入 `BundleLoss`**（**不改变原有 `get_target` 分配规则！**）：
   - **1D Temporal GIoU Loss**（`loss_giou`，默认权重 `0.15`）：对与 `loss_reg` **完全相同**的 `positive = cls_tgt.bool() & valid & has_answer[:, None]` 候选点，将预测偏移 $(l, r) = \text{out\_coord} \cdot \text{stride}$ 与真值偏移 $(l^*, r^*) = \text{reg\_tgt} \cdot \text{stride}$ 转为区间 $[p-l, p+r]$ 与 $[p-l^*, p+r^*]$：
     $$\mathrm{GIoU}_{1\mathrm{D}} = \frac{\text{inter}}{\text{union} + \epsilon} - \frac{\text{enclose} - \text{union}}{\text{enclose} + \epsilon}, \qquad \mathcal{L}_{\text{giou}} = \frac{1}{|\mathcal{P}|}\sum_{i \in \mathcal{P}} (1 - \mathrm{GIoU}_{1\mathrm{D}}(i)).$$
     *(直接解决 `L1Loss` 对 ActivityNet 长片段 120 s 与短片段 6 s 尺度失衡的问题，直接对齐 `PosIoU` 与 `R1@0.5/0.7`。)*
   - **Soft Change-Point Alignment Loss**（`loss_cpd`，默认权重 `0.05`）：在每个正样本有效金字塔层生成 GT 起点/终点的高斯软标签 $y^{\text{cpd}}_j = \max_{g \in \text{GT}}\big(\exp(-\frac{(p_j - s_g)^2}{2\sigma_s^2}), \exp(-\frac{(p_j - e_g)^2}{2\sigma_s^2})\big)$（$\sigma_s = 1.0 \cdot \text{stride}$；对 `end <= start` 异常窗先过滤或跳过，对齐 `train_semantic_head.py` 的安全逻辑；对 `no_answer` 与无效 bin 权重置 `0`），使用 `BCEWithLogitsLoss`。
   - **总损失**：
     $$\mathcal{L} = 1.0\,\mathcal{L}_{\text{cls}} + 0.2\,\mathcal{L}_{\text{reg}} + \lambda_{\text{giou}}\,\mathcal{L}_{\text{giou}} + \lambda_{\text{cpd}}\,\mathcal{L}_{\text{cpd}} + 0.01\,\mathcal{L}_{\text{sal}} + 0.1\,\mathcal{L}_{\text{neg}} + 0.02\,\mathcal{L}_{\text{peak}}.$$

### 4.8 FP16/FP32 数值稳定性规范

由于 `launch.py` 默认支持 `--amp fp16` 训练、评测严格走 FP32：
- **强制 `_fp32_autocast_guard` 包裹区间**：`MaskedSpectralFilter`（`torch.fft.rfft`/`irfft` 在 cuFFT 下 FP32 最稳且避免半精度复数精度损失）、`BiGatedDeltaBlock`（`exp(Gamma)` 与 `solve_triangular` 在 FP16 下易下溢/病态）、`out_coord` 的 `exp(clamp(..., -10, 10))`、`loss_giou` 与 `loss_cpd` 全部强制在 FP32 执行。
- **三角求逆病态保护**：因 $M$ 为严格下三角矩阵，$I+M$ 的对角线恒为 `1.0`，行列式恒为 `1.0`，但在极端 `k_s · k_t` 同向叠加时（$|M_{t,s}| \le 1$），若以 FP32 存储且 `C=16`，条件数在实测随机/相关向量下保持良态；仍建议对 `b_c` 上限乘以 `0.99`（或保持 `sigmoid` 默认输出）并在单元测试中监控 `torch.isfinite(UW).all()`。
- **除零保护**：所有 L2 归一化与 `std`/能量范数均使用 `torch.sqrt(sum(x^2) + 1e-6)`（而非裸 `F.normalize` 或 `x.norm()` 在零向量处的 NaN 梯度）。

---

## 5. 参考代码剖析与 `PSV-module` 精准工程接入方案

### 5.1 官方参考仓库核心代码剖析（仅作算法对照，含上游依赖标注）

1. **`kwuking/TimeMixer` (`models/TimeMixer.py`)** — *ICLR 2024*（注意其 `Linear(seq_len // r^i, ...)` 依赖固定序列长度）：
   ```python
   # Reference excerpt from kwuking/TimeMixer/models/TimeMixer.py (PastDecomposableMixing)
   for x in x_list:
       season, trend = self.decompsition(x)
       season_list.append(season.permute(0, 2, 1))
       trend_list.append(trend.permute(0, 2, 1))
   # bottom-up season mixing (high -> low) & top-down trend mixing (low -> high)
   out_season_list = self.mixing_multi_scale_season(season_list)
   out_trend_list = self.mixing_multi_scale_trend(trend_list)
   ```
   **改造点**：将 `self.decompsition` 替换为无填充正交 Haar 小波；将 `Linear` 跨时间维重采样替换为掩码精确的 `avg_pool1d`（bottom-up）与按样本有效长度索引的 `Up_safe`（top-down）。

2. **`aikunyi/FilterNet` (`models/PaiFilter.py`, `models/TexFilter.py`)** — *NeurIPS 2024*：
   ```python
   # Reference excerpt from aikunyi/FilterNet/models/TexFilter.py
   x = torch.fft.rfft(x, dim=1, norm='ortho')
   weight = self.texfilter(x)  # complex MLP + F.softshrink(y, lambd=self.sparsity_threshold)
   x = x * weight
   x = torch.fft.irfft(x, n=N, dim=1, norm="ortho")
   ```
   **改造点**：显式指定固定规范长度 `n=N_fft=256` 消除右填充泄漏；用查询向量 `q_bar` 与物理频率 `(k/(K-1), k*fps/(N_fft*0.5))` 联合生成复数权重，并用残差 `(1 + W)` 替换直乘。

3. **`BGU-CS-VIL/WTConv` (`wtconv/util/wavelet.py`, `wtconv/wtconv2d.py`)** — *ECCV 2024*（上游依赖 `pywt`）：
   ```python
   # Reference excerpt from BGU-CS-VIL/WTConv/wtconv/util/wavelet.py
   def wavelet_1d_transform(x, filters):
       b, c, l = x.shape
       pad = (filters.shape[2] // 2 - 1)
       x = F.conv1d(x, filters, stride=2, groups=c, padding=pad)
       return x.reshape(b, c, 2, l // 2)
   ```
   **改造点**：彻底移除 `pywt`，硬编码正交 Haar 滤波器 `[1/√2, 1/√2]` / `[1/√2, -1/√2]`（`kernel_size=2, pad=0`），并绑定 `min_pool` 有效掩码。

4. **`state-spaces/mamba` (`mamba_ssm/modules/ssd_minimal.py`)** — *ICML 2024*（上游依赖 `einops`, `triton`）：
   ```python
   # Reference excerpt from state-spaces/mamba/mamba_ssm/modules/ssd_minimal.py
   L = torch.exp(segsum(A))
   Y_diag = torch.einsum("bclhn,bcshn,bhcls,bcshp->bclhp", C, B, L, X)
   decay_states = torch.exp((A_cumsum[:, :, :, -1:] - A_cumsum))
   states = torch.einsum("bclhn,bhcl,bclhp->bchpn", B, decay_states, X)
   ```
   **改造点**：保留 `Gamma = cumsum(log_alpha)` 的数值稳定差值衰减结构，移除 `einops` 与 `triton`，改为纯 `view`/`matmul` 的双向分块计算。

5. **`NVlabs/GatedDeltaNet` (`lit_gpt/gated_delta_net.py`)** — *ICLR 2025*（上游依赖 `einops`, `fla`, `triton`）：
   ```python
   # Reference excerpt from NVlabs/GatedDeltaNet/lit_gpt/gated_delta_net.py
   gk = -self.A_log.float().exp() * F.softplus(gk + self.dt_bias)
   beta = self.b_proj(hidden_states).float().sigmoid()
   # q, k = l2_norm_fn(q), l2_norm_fn(k)
   # o, recurrent_state = chunk_gated_delta_rule(q, k, v, beta, gk, ...)
   ```
   **改造点**：在 `gk` 中乘入物理时间步长 `dt_phys = stride / fps`；将 Triton 版 `chunk_gated_delta_rule` 重写为纯 PyTorch `torch.linalg.solve_triangular` 精确分块 WY 解，并暴露 `u_tilde` 创新能量作为边界突变线索。

---

### 5.2 纯 PyTorch 2.2.1 完整适配模块代码（零禁止依赖，可独立复制运行）

> 未来实现时建议新建 `/data/chenyuan/videogrounding/work2/PSV-module/models/swdp.py`（当前设计阶段**不创建、不修改** `PSV-module` 中任何文件）。

```python
# models/swdp.py — Pure PyTorch 2.2.1+cu118 (zero einops / mamba-ssm / triton / pywt)
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from nncore.nn import MODELS
from .blocks import ConvHead
from .ncps import _fp32_autocast_guard


def _safe_l2_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x / torch.sqrt(x.pow(2).sum(dim=-1, keepdim=True) + eps)


class _ScaleVec(nn.Module):
    def __init__(self, dims: int, init_scale: float = 0.1):
        super().__init__()
        self.weight = nn.Parameter(torch.full((1, 1, dims), float(init_scale)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.weight


class MaskedSpectralFilter(nn.Module):
    """Canonical-length (N_fft=256) query-conditioned, physical-frequency complex filter."""

    def __init__(self, dims: int = 256, bottleneck: int = 64, n_fft: int = 256,
                 sparsity: float = 0.01, ref_fps: float = 0.5):
        super().__init__()
        self.dims = dims
        self.bottleneck = bottleneck
        self.n_fft = n_fft
        self.sparsity = sparsity
        self.ref_fps = ref_fps

        self.in_proj = nn.Linear(dims, bottleneck)
        self.q_proj = nn.Linear(dims, bottleneck)
        self.freq_mlp = nn.Sequential(
            nn.Linear(bottleneck + 2, bottleneck),
            nn.GELU(),
            nn.Linear(bottleneck, bottleneck * 2),
        )
        nn.init.zeros_(self.freq_mlp[-1].weight)
        nn.init.zeros_(self.freq_mlp[-1].bias)
        self.out_proj = nn.Linear(bottleneck, dims)
        self.gate = nn.Linear(dims, dims)
        self.norm = nn.LayerNorm(dims)

    def forward(self, x: torch.Tensor, mask: torch.Tensor,
                query_cond: torch.Tensor, fps_t: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D], mask: [B, T], query_cond: [B, D], fps_t: [B]
        B, T, _ = x.shape
        m = mask.to(dtype=torch.float32).unsqueeze(-1)
        with _fp32_autocast_guard(x):
            xf = x.float() * m
            qf = query_cond.float()
            # Fixed canonical N_fft guarantees cross-batch padding invariance.
            # Do NOT dynamically bump to 512 at runtime; raise/reconfigure globally for longer datasets.
            if T > self.n_fft:
                raise ValueError(
                    f"Input length T={T} exceeds fixed canonical n_fft={self.n_fft}. "
                    "Set a larger fixed n_fft in config to preserve cross-batch padding invariance."
                )
            n_fft = self.n_fft
            k_bins = n_fft // 2 + 1

            z = self.in_proj(self.norm(xf)) * m  # [B, T, d_f]
            z_fft = torch.fft.rfft(z, n=n_fft, dim=1, norm="ortho")  # [B, K, d_f]

            k_idx = torch.arange(k_bins, device=x.device, dtype=torch.float32)
            f_norm = (k_idx / max(k_bins - 1, 1)).view(1, k_bins, 1).expand(B, -1, -1)
            f_phys = (k_idx.view(1, k_bins, 1) * fps_t.float().view(B, 1, 1)
                      / (n_fft * self.ref_fps)).clamp(max=1.0)
            q_exp = self.q_proj(qf).unsqueeze(1).expand(B, k_bins, -1)

            ri = self.freq_mlp(torch.cat([q_exp, f_norm, f_phys], dim=-1))
            w_r, w_i = ri.chunk(2, dim=-1)
            w_r = F.softshrink(w_r, lambd=self.sparsity)
            w_i = F.softshrink(w_i, lambd=self.sparsity)
            w_c = torch.complex(1.0 + w_r, w_i)

            y = torch.fft.irfft(z_fft * w_c, n=n_fft, dim=1, norm="ortho")[:, :T, :]
            y = self.out_proj(y) * m
            g = torch.sigmoid(self.gate(xf))
            out = (xf + g * y) * m
        return out.to(dtype=x.dtype)


class HaarWaveletStage(nn.Module):
    """Pure-PyTorch orthonormal 1D Haar DWT stage with strict min_pool valid-bin masking."""

    def __init__(self, dims: int):
        super().__init__()
        inv_sqrt2 = 1.0 / math.sqrt(2.0)
        lo = torch.tensor([inv_sqrt2, inv_sqrt2], dtype=torch.float32)
        hi = torch.tensor([inv_sqrt2, -inv_sqrt2], dtype=torch.float32)
        # [2*D, 1, 2] grouped per channel
        filt = torch.stack([lo, hi], dim=0).unsqueeze(1).repeat(dims, 1, 1)
        self.register_buffer("haar_filter", filt, persistent=False)
        self.lo_proj = nn.Conv1d(dims, dims, kernel_size=1)
        self.hi_proj = nn.Conv1d(dims, dims, kernel_size=1)
        self.lo_norm = nn.LayerNorm(dims)
        self.hi_norm = nn.LayerNorm(dims)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor, mask: torch.Tensor):
        B, T, D = x.shape
        m = mask.to(dtype=x.dtype).unsqueeze(-1)
        xc = (x * m).transpose(1, 2)  # [B, D, T]
        filt = self.haar_filter.to(dtype=xc.dtype, device=xc.device)
        coeffs = F.conv1d(xc, filt, stride=2, padding=0, groups=D)  # [B, 2*D, T//2]
        coeffs = coeffs.view(B, D, 2, coeffs.size(-1))
        lo, hi = coeffs[:, :, 0, :], coeffs[:, :, 1, :]  # [B, D, T//2]

        next_mask = (F.avg_pool1d(mask.float(), kernel_size=2, stride=2) >= 1.0 - 1e-6).long()
        nm = next_mask.to(dtype=x.dtype).unsqueeze(-1)
        h_lo = self.act(self.lo_norm(self.lo_proj(lo).transpose(1, 2))) * nm
        h_hi = self.hi_norm(self.hi_proj(hi).transpose(1, 2)) * nm
        return h_lo, h_hi, next_mask


def _chunk_gated_delta_rule_fp32(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    log_alpha: torch.Tensor, beta: torch.Tensor, chunk_size: int = 16
):
    """Exact pure-PyTorch chunkwise WY Gated Delta Rule (all inputs float32).
    q, k, v: [B, H, T, D]; log_alpha, beta: [B, H, T].
    Returns Y: [B, H, T, D], u_tilde (gated innovation): [B, H, T, D].
    """
    B, H, T, D = q.shape
    pad_t = (chunk_size - (T % chunk_size)) % chunk_size
    if pad_t > 0:
        q = F.pad(q, (0, 0, 0, pad_t))
        k = F.pad(k, (0, 0, 0, pad_t))
        v = F.pad(v, (0, 0, 0, pad_t))
        log_alpha = F.pad(log_alpha, (0, pad_t))
        beta = F.pad(beta, (0, pad_t))
    nc = (T + pad_t) // chunk_size
    q_c = q.view(B, H, nc, chunk_size, D)
    k_c = k.view(B, H, nc, chunk_size, D)
    v_c = v.view(B, H, nc, chunk_size, D)
    la_c = log_alpha.view(B, H, nc, chunk_size)
    b_c = beta.view(B, H, nc, chunk_size)

    Gamma = torch.cumsum(la_c, dim=-1)  # <= 0
    gamma = torch.exp(Gamma)
    diff = Gamma.unsqueeze(-1) - Gamma.unsqueeze(-2)
    tril_eq = torch.tril(torch.ones(chunk_size, chunk_size, device=q.device, dtype=torch.bool), 0)
    tril_st = torch.tril(torch.ones(chunk_size, chunk_size, device=q.device, dtype=torch.bool), -1)
    decay_eq = torch.exp(diff.masked_fill(~tril_eq, 0.0).clamp(min=-50.0, max=0.0)) * tril_eq.float()
    decay_st = torch.exp(diff.masked_fill(~tril_st, 0.0).clamp(min=-50.0, max=0.0)) * tril_st.float()

    kk = torch.matmul(k_c, k_c.transpose(-1, -2))
    qk = torch.matmul(q_c, k_c.transpose(-1, -2))
    M = b_c.unsqueeze(-1) * decay_st * kk
    eye = torch.eye(chunk_size, device=q.device, dtype=torch.float32).expand_as(M)
    rhs = torch.cat([b_c.unsqueeze(-1) * v_c, (b_c * gamma).unsqueeze(-1) * k_c], dim=-1)
    UW = torch.linalg.solve_triangular(eye + M, rhs, upper=False, unitriangular=True)
    U, W = UW[..., :D], UW[..., D:]
    qk_dec = qk * decay_eq

    S = torch.zeros(B, H, D, D, device=q.device, dtype=torch.float32)
    ys, us = [], []
    for c in range(nc):
        u_tilde = U[:, :, c] - torch.matmul(W[:, :, c], S.transpose(-1, -2))
        y_inter = torch.matmul(gamma[:, :, c].unsqueeze(-1) * q_c[:, :, c], S.transpose(-1, -2))
        y_intra = torch.matmul(qk_dec[:, :, c], u_tilde)
        ys.append(y_inter + y_intra)
        us.append(u_tilde)
        g_end = Gamma[:, :, c, -1:]
        tail_dec = torch.exp((g_end - Gamma[:, :, c]).clamp(min=-50.0, max=0.0)).unsqueeze(-1)
        S = torch.exp(g_end.clamp(min=-50.0, max=0.0)).unsqueeze(-1) * S + torch.matmul(
            u_tilde.transpose(-1, -2), tail_dec * k_c[:, :, c]
        )
    return torch.cat(ys, dim=2)[:, :, :T], torch.cat(us, dim=2)[:, :, :T]


class _DeltaScanDir(nn.Module):
    def __init__(self, d_ssm: int = 64, num_heads: int = 4, chunk_size: int = 16):
        super().__init__()
        self.H = num_heads
        self.d_h = d_ssm // num_heads
        self.chunk_size = chunk_size
        self.qkv = nn.Linear(d_ssm, 3 * d_ssm, bias=False)
        self.g_proj = nn.Linear(d_ssm, num_heads, bias=True)
        self.b_proj = nn.Linear(d_ssm, num_heads, bias=True)
        A = torch.empty(num_heads, dtype=torch.float32).uniform_(0.5, 4.0)
        self.A_log = nn.Parameter(torch.log(A))
        dt = torch.exp(torch.linspace(math.log(0.05), math.log(0.5), num_heads))
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        self.dt_bias = nn.Parameter(inv_dt)

    def forward(self, u: torch.Tensor, mask: torch.Tensor, dt_phys: torch.Tensor):
        B, T, _ = u.shape
        q, k, v = self.qkv(u).chunk(3, dim=-1)
        q = _safe_l2_norm(q.view(B, T, self.H, self.d_h).transpose(1, 2))
        k = _safe_l2_norm(k.view(B, T, self.H, self.d_h).transpose(1, 2))
        v = v.view(B, T, self.H, self.d_h).transpose(1, 2)
        m4 = mask.float().view(B, 1, T, 1)
        m3 = mask.float().view(B, 1, T)

        dt_scale = dt_phys.float().view(B, 1, 1)
        raw_g = self.g_proj(u).transpose(1, 2)  # [B, H, T]
        la = (-self.A_log.float().exp().view(1, self.H, 1)
              * F.softplus(raw_g + self.dt_bias.float().view(1, self.H, 1))
              * dt_scale).clamp(min=-4.0, max=0.0) * m3
        beta = (torch.sigmoid(self.b_proj(u).transpose(1, 2)) * 0.99) * m3
        y, u_t = _chunk_gated_delta_rule_fp32(q * m4, k * m4, v * m4, la, beta, self.chunk_size)
        return y, u_t


class BiGatedDeltaBlock(nn.Module):
    """Bidirectional physics-scaled Gated Delta-SSM with innovation energy output."""

    def __init__(self, dims: int = 256, d_ssm: int = 64, num_heads: int = 4, chunk_size: int = 16):
        super().__init__()
        self.norm = nn.LayerNorm(dims)
        self.in_proj = nn.Linear(dims, d_ssm)
        self.fwd = _DeltaScanDir(d_ssm, num_heads, chunk_size)
        self.bwd = _DeltaScanDir(d_ssm, num_heads, chunk_size)
        self.out_proj = nn.Linear(2 * d_ssm, dims)
        self.out_norm = nn.LayerNorm(dims)
        self.scale = _ScaleVec(dims, init_scale=0.1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor, dt_phys: torch.Tensor):
        B, T, _ = x.shape
        m = mask.float().unsqueeze(-1)
        with _fp32_autocast_guard(x):
            u = F.silu(self.in_proj(self.norm(x.float()))) * m
            y_f, e_f = self.fwd(u, mask, dt_phys)
            y_b, e_b = self.bwd(u.flip(1), mask.flip(1), dt_phys)
            y_b, e_b = y_b.flip(2), e_b.flip(2)

            yf = y_f.transpose(1, 2).reshape(B, T, -1)
            yb = y_b.transpose(1, 2).reshape(B, T, -1)
            res = self.out_norm(self.out_proj(torch.cat([yf, yb], dim=-1)))
            out = (x.float() + self.scale(res)) * m

            # Change-point innovation energy [B, T, 3]
            nf = torch.sqrt(e_f.pow(2).sum(dim=-1) + 1e-6)  # [B, H, T]
            nb = torch.sqrt(e_b.pow(2).sum(dim=-1) + 1e-6)
            cos_fb = (e_f * e_b).sum(dim=-1) / (nf * nb + 1e-6)
            cpd_cue = torch.stack([nf.mean(1), nb.mean(1), cos_fb.mean(1)], dim=-1) * m
        return out.to(dtype=x.dtype), cpd_cue


def _safe_upsample_2x(z_coarse: torch.Tensor, mask_coarse: torch.Tensor,
                      target_len: int, mask_fine: torch.Tensor) -> torch.Tensor:
    """Padding-invariant 2x upsample handling odd valid lengths via per-sample clamp."""
    B, Tc, D = z_coarse.shape
    len_c = mask_coarse.sum(dim=1, keepdim=True).long()  # [B, 1]
    has_c = (len_c > 0).to(dtype=z_coarse.dtype).unsqueeze(-1)
    max_idx = (len_c - 1).clamp(min=0)
    j = torch.arange(target_len, device=z_coarse.device).unsqueeze(0) // 2  # [1, Tf]
    idx = torch.minimum(j, max_idx).unsqueeze(-1).expand(B, target_len, D)
    up = torch.gather(z_coarse, dim=1, index=idx)
    return up * has_c * mask_fine.to(dtype=z_coarse.dtype).unsqueeze(-1)


class DecompCrossScaleMixer(nn.Module):
    """Bidirectional Trend-Detail Mixer (bottom-up Haar detail, top-down macro trend)."""

    def __init__(self, dims: int = 256, num_levels: int = 4, bottleneck: int = 128):
        super().__init__()
        self.num_levels = num_levels
        self.bu_ffns = nn.ModuleList([
            nn.Sequential(nn.Linear(dims, bottleneck), nn.GELU(), nn.Linear(bottleneck, dims))
            for _ in range(num_levels - 1)
        ])
        self.td_ffns = nn.ModuleList([
            nn.Sequential(nn.Linear(dims, bottleneck), nn.GELU(), nn.Linear(bottleneck, dims))
            for _ in range(num_levels - 1)
        ])
        self.bu_scales = nn.ModuleList([_ScaleVec(dims, 0.1) for _ in range(num_levels - 1)])
        self.td_scales = nn.ModuleList([_ScaleVec(dims, 0.1) for _ in range(num_levels - 1)])

    def forward(self, h_list, d_list, m_list):
        S = len(h_list)
        # 1) Bottom-up detail mixing (0 -> S-2)
        z = [h for h in h_list]
        for l in range(S - 1):
            d_down = F.avg_pool1d(d_list[l].transpose(1, 2), kernel_size=2, stride=2).transpose(1, 2)
            nm = m_list[l + 1].to(dtype=z[l + 1].dtype).unsqueeze(-1)
            z[l + 1] = (z[l + 1] + self.bu_scales[l](self.bu_ffns[l](d_down))) * nm
        # 2) Top-down trend mixing (S-1 -> 1)
        for l in range(S - 1, 0, -1):
            has_c = (m_list[l].sum(dim=1, keepdim=True) > 0).to(dtype=z[l - 1].dtype).unsqueeze(-1)
            up = _safe_upsample_2x(z[l], m_list[l], z[l - 1].size(1), m_list[l - 1])
            fm = m_list[l - 1].to(dtype=z[l - 1].dtype).unsqueeze(-1)
            z[l - 1] = (z[l - 1] + self.td_scales[l - 1](self.td_ffns[l - 1](up)) * has_c) * fm
        return z


@MODELS.register()
class SpecWaveDeltaPyramid(nn.Module):
    """Drop-in replacement for ConvPyramid; backward compatible with return_mask=True."""

    def __init__(self, dims, strides, d_ssm=64, num_heads=4, chunk_size=16, n_fft=256):
        super().__init__()
        self.strides = tuple(strides)
        self.S = len(self.strides)
        self.spec_filter = MaskedSpectralFilter(dims=dims, bottleneck=64, n_fft=n_fft)
        self.wave_stages = nn.ModuleList([HaarWaveletStage(dims) for _ in range(self.S - 1)])
        self.delta_blocks = nn.ModuleList([
            BiGatedDeltaBlock(dims, d_ssm=d_ssm, num_heads=num_heads, chunk_size=chunk_size)
            for _ in range(self.S)
        ])
        self.mixer = DecompCrossScaleMixer(dims=dims, num_levels=self.S, bottleneck=128)

    def forward(self, x, mask, return_mask=False, query_cond=None, fps_t=None, return_aux=False):
        B, T, D = x.shape
        if query_cond is None:
            query_cond = x.new_zeros((B, D))
        if fps_t is None:
            fps_t = torch.ones((B,), device=x.device, dtype=torch.float32)

        h0 = self.spec_filter(x, mask, query_cond, fps_t)
        # Level-0 masked central finite difference as fine boundary cue
        m0 = mask.to(dtype=h0.dtype).unsqueeze(-1)
        left = F.pad(h0[:, :-1], (0, 0, 1, 0))
        right = F.pad(h0[:, 1:], (0, 0, 0, 1))
        ml = F.pad(mask[:, :-1], (1, 0)).to(dtype=h0.dtype).unsqueeze(-1)
        mr = F.pad(mask[:, 1:], (0, 1)).to(dtype=h0.dtype).unsqueeze(-1)
        d0 = 0.5 * ((h0 - left) * ml + (right - h0) * mr) * m0

        h_list, d_list, m_list = [h0], [d0], [mask]
        cur_h, cur_m = h0, mask
        for l in range(self.S - 1):
            if cur_h.size(1) < 2:
                break
            cur_h, cur_d, cur_m = self.wave_stages[l](cur_h, cur_m)
            h_list.append(cur_h); d_list.append(cur_d); m_list.append(cur_m)

        ssm_h, cpd_list = [], []
        for l, (hl, ml_i) in enumerate(zip(h_list, m_list)):
            dt_phys = float(self.strides[l]) / fps_t.float().clamp(min=1e-3)
            hs, cpds = self.delta_blocks[l](hl, ml_i, dt_phys)
            ssm_h.append(hs); cpd_list.append(cpds)

        out_h = self.mixer(ssm_h, d_list, m_list)
        if return_aux:
            return out_h, m_list, d_list, cpd_list
        if return_mask:
            return out_h, m_list
        return out_h


@MODELS.register()
class ChangePointBoundaryHead(nn.Module):
    """Localization-only head augmenting ConvHead with zero-init wavelet+delta residual."""

    def __init__(self, dims, out_dims=2, kernal_size=3, cue_dims=64):
        super().__init__()
        self.base_head = ConvHead(dims, out_dims, kernal_size=kernal_size)
        self.edge_proj = nn.Linear(dims, cue_dims // 2)
        self.cpd_proj = nn.Linear(3, cue_dims // 2)
        self.fuse = nn.Sequential(
            nn.Conv1d(cue_dims, cue_dims, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.delta_out = nn.Linear(cue_dims, out_dims)
        nn.init.zeros_(self.delta_out.weight)
        nn.init.zeros_(self.delta_out.bias)
        self.aux_cpd = nn.Linear(cue_dims, 1)

    def forward(self, x, mask=None, detail=None, cpd_cue=None, return_cpd=False):
        base = self.base_head(x, mask)
        if detail is None or cpd_cue is None:
            return (base, None) if return_cpd else base
        m = mask.to(dtype=x.dtype).unsqueeze(-1) if mask is not None else 1.0
        cue = torch.cat([self.edge_proj(detail.to(x.dtype)), self.cpd_proj(cpd_cue.to(x.dtype))], dim=-1) * m
        h = self.fuse(cue.transpose(1, 2)).transpose(1, 2) * m
        out = (base + self.delta_out(h)) * m
        cpd_logit = self.aux_cpd(h) * m
        return (out, cpd_logit) if return_cpd else out


# ---- Concrete BundleLoss additions (pure PyTorch 2.2.1, FP32 stable) ----
def compute_temporal_giou_loss(
    point: torch.Tensor,        # [M, 4]: (p, reg_min, reg_max, stride)
    out_coord: torch.Tensor,    # [B, M, 2]: predicted normalized (l, r) offsets
    reg_tgt: torch.Tensor,      # [B, M, 2]: target normalized (l*, r*) offsets
    positive: torch.Tensor,     # [B, M] bool: cls_tgt.bool() & valid & has_answer[:, None]
    eps: float = 1e-6,
) -> torch.Tensor:
    """1D Temporal GIoU loss on the exact positive mask used by BundleLoss.loss_reg."""
    if not bool(positive.any().item()):
        return out_coord.sum() * 0.0
    p = point[:, 0].float().unsqueeze(0).expand_as(out_coord[..., 0])
    stride = point[:, 3].float().unsqueeze(0).expand_as(out_coord[..., 0])

    pred_l = out_coord[..., 0].float().clamp(min=0.0) * stride
    pred_r = out_coord[..., 1].float().clamp(min=0.0) * stride
    tgt_l = reg_tgt[..., 0].float().clamp(min=0.0) * stride
    tgt_r = reg_tgt[..., 1].float().clamp(min=0.0) * stride

    ps, pe = p - pred_l, p + pred_r
    gs, ge = p - tgt_l, p + tgt_r

    # Guard against degenerate target/pred spans inside positive mask
    valid_pos = positive & (ge > gs + 1e-4)
    if not bool(valid_pos.any().item()):
        return out_coord.sum() * 0.0

    ps, pe = ps[valid_pos], pe[valid_pos]
    gs, ge = gs[valid_pos], ge[valid_pos]

    inter = (torch.minimum(pe, ge) - torch.maximum(ps, gs)).clamp(min=0.0)
    area_p = (pe - ps).clamp(min=0.0)
    area_g = (ge - gs).clamp(min=0.0)
    union = area_p + area_g - inter
    enclose = (torch.maximum(pe, ge) - torch.minimum(ps, gs)).clamp(min=0.0)

    giou = inter / (union + eps) - (enclose - union) / (enclose + eps)
    return (1.0 - giou).mean()


def compute_soft_cpd_loss(
    point: torch.Tensor,          # [M, 4]: (p, reg_min, reg_max, stride)
    out_cpd: torch.Tensor,        # [B, M, 1]: aux change-point logits (from ChangePointBoundaryHead)
    boundary: torch.Tensor,       # [B, G, 2]: GT windows in seconds (may contain inf/nan or end<=start)
    fps_field,                    # Tensor/list/float: per-sample fps
    pymid_msk_cat: torch.Tensor,  # [B, M]: concatenated valid pyramid mask
    has_answer: torch.Tensor,     # [B] bool
    sigma_scale: float = 1.0,
) -> torch.Tensor:
    """Soft Gaussian onset/offset BCE loss; safely skips anomalous end<=start GT windows."""
    B, M, _ = out_cpd.shape
    device = out_cpd.device
    logits = out_cpd.squeeze(-1).float()
    valid_m = pymid_msk_cat.float() * has_answer.to(device=device, dtype=torch.float32).unsqueeze(1)

    if torch.is_tensor(fps_field):
        fps_list = [float(x.item()) for x in fps_field.view(-1)]
    elif isinstance(fps_field, (int, float)):
        fps_list = [float(fps_field)] * B
    else:
        fps_list = [float(x.item()) if torch.is_tensor(x) else float(x) for x in fps_field]

    p = point[:, 0].float()                    # [M]
    sigma = (point[:, 3].float() * sigma_scale).clamp(min=1e-3)  # [M]
    inv_2sig2 = 0.5 / (sigma * sigma)

    targets = logits.new_zeros((B, M))
    row_active = logits.new_zeros((B,))
    for i in range(B):
        if not bool(has_answer[i].item()):
            continue
        bnd_i = boundary[i].float()
        fin = torch.isfinite(bnd_i).all(dim=-1)
        if not bool(fin.any().item()):
            continue
        gt_i = bnd_i[fin] * fps_list[i]  # convert seconds -> frame coords
        # Filter ActivityNet anomalous windows (end <= start)
        good = gt_i[:, 1] > (gt_i[:, 0] + 1e-4)
        if not bool(good.any().item()):
            continue
        gt_i = gt_i[good]  # [G_valid, 2]
        # Gaussian peak at each GT start and end (in frame coords, scaled by bin stride)
        d_s = p.unsqueeze(0) - gt_i[:, 0:1]  # [G_valid, M]
        d_e = p.unsqueeze(0) - gt_i[:, 1:2]
        gauss = torch.maximum(
            torch.exp(-(d_s * d_s) * inv_2sig2.unsqueeze(0)),
            torch.exp(-(d_e * d_e) * inv_2sig2.unsqueeze(0)),
        )
        targets[i] = gauss.amax(dim=0)
        row_active[i] = 1.0

    weight = valid_m * row_active.unsqueeze(1)
    denom = weight.sum()
    if float(denom.item()) <= 0.0:
        return out_cpd.sum() * 0.0
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    return (bce * weight).sum() / denom.clamp(min=1.0)
```

> **工程备注（`n_fft=256` 固定规范长度上限）**：实测 `n_fft=256` 已完整覆盖当前两个数据集的全部视频（Charades `train` 最大 `194.3` 帧，ActivityNet `train_sub` 最大 `172.2` 帧 / `test_rf` 最大 `180.2` 帧）。代码中显式禁止运行时动态回退至 `n_fft=512`，因为一旦某个批次出现 `T > 256` 并触发动态切换，同一视频在不同批次间的 `rfft` 频率栅格将不一致，破坏跨批次填充不变性。若后续拓展至更长视频，须在配置文件中**全局统一**提升固定常数 `n_fft=512`。

### 5.3 `PSV-module` 精准接入点（Exact Hook Points，新分支目录内修改）

| 原文件路径与行号 | 类 / 函数名 | 精确修改说明 |
| :--- | :--- | :--- |
| `models/swdp.py` *(新增)* | `SpecWaveDeltaPyramid`, `ChangePointBoundaryHead` | 完整实现上述纯 PyTorch 2.2.1 模块并在 `MODELS` 注册；在 `models/__init__.py` 导出 |
| `models/new_vtg.py:87–109` | `NewVTG._run_pyramid_heads` & `_run_pyramid_class_only` | `_run_pyramid_heads` 增加可选参数 `query_cond=None, fps_t=None`：调用 `self.pyramid(..., return_aux=True)` 获取 `(pymid, pymid_msk, d_list, cpd_list)`，对 `coord_head` 传入 `detail, cpd_cue, return_cpd=True`，并安全计算 `out_coord.clamp(-10, 10).exp() * self.coef[i]`；**`_run_pyramid_class_only` 仅传 `return_aux=False` 且严禁触碰 `coord_head`/`coef`/`aux_cpd`** |
| `models/new_vtg.py:125–133, 159–191, 224–225` | `NewVTG.forward` | 将 `q_bar = masked_mean_pool(query_emb.float(), query_msk)` 与 `fps_t = torch.tensor(_extract_fps_list(data["fps"], b), ...)` 提前计算并传入 `_run_pyramid_heads`；在 `mode != "test"` 负分支中对称调用：<br>`s_pymid, s_pmsk, s_cls = self._run_pyramid_class_only(shift_v, shift_video_msk, query_cond=shift_q_bar, fps_t=fps_t[shift_idx])`<br>`h_pymid, h_pmsk, h_cls = self._run_pyramid_class_only(hard_v, hard_video_msk, query_cond=hard_q_bar, fps_t=fps_t[topk_inds])`<br>并将 `out_cpd` 存入 `data["out_cpd"]`（仅 `mode != "test"`） |
| `models/loss.py:166–177, 233–250` | `BundleLoss` | 新增 `loss_giou(data, output, cls_tgt, reg_tgt)`（调用 `compute_temporal_giou_loss`，复用 `positive` 掩码，权重 `0.15`）与 `loss_cpd(data, output)`（调用 `compute_soft_cpd_loss`，高斯软边界监督，权重 `0.05`，跳过 `end <= start` 异常 GT 窗）；`get_target` 保持 100% 不动 |
| `configs/{charades,activitynet}/*.py` | `model.pyramid_cfg`, `coord_head_cfg`, `loss_cfg` | 通过配置文件切换：`pyramid_cfg=dict(type='SpecWaveDeltaPyramid')`, `coord_head_cfg=dict(type='ChangePointBoundaryHead')`，新增 `loss_giou_weight=0.15`, `loss_cpd_weight=0.05`；**不破坏旧配置加载 `ConvPyramid`/`ConvHead`** |
| `tools/r01_eval_integrated.py:391–395` | `fwd_counts` hook | **零改动**：`self.pyramid` 仍被调用严格 1 次/批，`single_forward_per_batch=true` 原生兼容 |

### 5.4 双数据集张量形状追踪（Tensor Shape Trace）

| 阶段 / 层级 | Charades-STA（`fps=1.0`, `strides=(1,2,4,8)`, 示例 `B=64, T=64`） | ActivityNet（`fps=0.5`, `strides=(1,2,4,8,16)`, 示例 `B=64, T=128`） |
| :--- | :--- | :--- |
| `CausalAdapter` 输出 `video_emb` | `[64, 64, 256]`（`query_cond`: `[64, 256]`） | `[64, 128, 256]`（`query_cond`: `[64, 256]`） |
| `MaskedSpectralFilter` (`N_fft=256`) | `rfft`: `[64, 129, 64]` → `h0`: `[64, 64, 256]` | `rfft`: `[64, 129, 64]` → `h0`: `[64, 128, 256]` |
| `HaarWaveletStage` 级联 (`h_l`, `d_l`) | `s=1`: `64`, `s=2`: `32`, `s=4`: `16`, `s=8`: `8` | `s=1`: `128`, `s=2`: `64`, `s=4`: `32`, `s=8`: `16`, `s=16`: `8` |
| `BiGatedDeltaBlock` (`C=16`, 块数 `nc`) | `s=1`: `4` 块, `s=2`: `2` 块, `s=4`: `1` 块, `s=8`: `1` 块<br>`cpd_cue`: `[64, T_l, 3]` | `s=1`: `8` 块, `s=2`: `4` 块, `s=4`: `2` 块, `s=8`: `1` 块, `s=16`: `1` 块<br>`cpd_cue`: `[64, T_l, 3]` |
| `DecompCrossScaleMixer` 输出 `out_h` | 4 层拼接总锚点数 `M = 64+32+16+8 = 120` | 5 层拼接总锚点数 `M = 128+64+32+16+8 = 248` |
| `class_head` / `ChangePointBoundaryHead` | `out_class`: `[64, 120, 1]`, `out_coord`: `[64, 120, 2]`, `out_cpd`: `[64, 120, 1]` | `out_class`: `[64, 248, 1]`, `out_coord`: `[64, 248, 2]`, `out_cpd`: `[64, 248, 1]` |
| `NewVTG.forward(..., mode="test")` | 与原 `PSV-module` 输出 dict 键完全一致（含 `semantic_head` 挂载） | 与原 `PSV-module` 输出 dict 键完全一致 |

### 5.5 5 条红线逐项核查表（Redline Compliance Checklist）

| # | 红线要求 | 本方案合规保证与验证方法 |
| :-: | :--- | :--- |
| 1 | **严格单次前向**（`mode="test"`，`single_forward_per_batch=true`） | `SpecWaveDeltaPyramid` 替换 `self.pyramid`，无迭代精修、无二次重编码；评测直接沿用 `tools/r01_eval_integrated.py` hook 核验 `model == adapter == pyramid == semantic_head == n_batches` |
| 2 | **零测试集泄漏** | 结构消融与损失权重仅在 `dev_rf` 完成；语义头/校准器/贝叶斯阈值 $\theta$ 仅在 `train_sub` + `dev_rf` 拟合；`test_rf` 仅作最终一次性冻结评测 |
| 3 | **NCPS 梯度隔离** | `ChangePointBoundaryHead`、`coef` 与 `aux_cpd` 仅在 `_run_pyramid_heads` 调用，**`_run_pyramid_class_only` 严格绕过**；单元测试直接执行 `loss_peak.backward()` 并断言上述所有参数 `.grad is None or norm == 0.0` |
| 4 | **双数据集统一与填充不变性** | Charades `fps=1, (1,2,4,8)` 与 ActivityNet `fps=0.5, (1,2,4,8,16)` 共用完全相同的网络类、物理频率公式与物理衰减公式；固定 `N_fft=256`、`min_pool`、`_safe_upsample_2x` 与零填充 `beta=la=0` 共同保障全链路填充误差 `< 1e-5` |
| 5 | **纯 PyTorch 2.2.1 & 24 GB & 原目录只读** | 全代码零 `einops`/`mamba-ssm`/`causal-conv1d`/`flash-attn`/`timm`/`pywt`；新代码放入独立实验分支或复制副本，**绝不修改** `/data/chenyuan/videogrounding/work2/PSV-module/` |

---

## 6. 实验协议、消融矩阵、预期收益与风险预案

### 6.1 必跑自包含单元测试（训练前 gate）
编写 `tools/test_swdp.py`（无需权重，CPU/GPU 秒级完成）：
1. **分块 WY vs 逐步递推等价性**：随机变长 + 掩码，验证 `max|Y_seq - Y_chunk| < 1e-5`、`max|S_seq - S_chunk| < 1e-5`（双方向）。
2. **端到端批次填充不变性（含奇数长度）**：构造 `B=2` 批次，视频 0 有效长度分别为 `23`（奇数）与 `1`（ActivityNet 极短边界情况），视频 1 为 `195`（Charades 最大值附近），对比单独前向与填充批次输出 `out_class` / `out_coord` / `out_cpd`，断言 `max_diff < 1e-5`。
3. **NCPS 梯度隔离断言**：运行完整 `NewVTG.forward(..., mode="train")`，仅对 `output["loss_peak"].backward()`，断言 `coord_head.*`、`coef` 及 `coord_head.aux_cpd.*` 梯度严格为 `None` 或 `0.0`。
4. **AMP FP16 + FP32 数值健康检查**：执行 5 步混合精度前/反向，验证零 `NaN`/`Inf` 且第 0 步残差输出与裸 `ConvHead` 等价。
5. **单次前向核验**：`mode="test"` 下挂钩确认 `model == adapter == pyramid == semantic_head == 1`。

### 6.2 `dev_rf` 消融矩阵（Charades `s42` 与 ActivityNet `s42` 同步推进）

| 组别 | 模块组合 | 验证目标 |
| :--- | :--- | :--- |
| **B0** | 原 `ConvPyramid` + `ConvHead` + `BundleLoss`（PSV 基线） | 复现对照基准 |
| **A1** | `HaarWaveletStage` + `DecompCrossScaleMixer`（无频域滤波/无 SSM/无新头） | 纯净量化**跨尺度小波解耦混合**增益 |
| **A2** | A1 + `MaskedSpectralFilter`（`N_fft=256`, 物理频率 + 查询条件） | 量化**频谱整形去噪与双帧率对齐**增益（重点对照 `w/o phys_freq`） |
| **A3** | A2 + `BiGatedDeltaBlock`（物理步长 `dt_phys`） | 量化**双向门控 Delta 递推**增益（重点对照 Mamba-2 无 Delta 项 `beta_delta=off` 及单向版本） |
| **A4** | A3 + `ChangePointBoundaryHead` + `loss_giou(0.15)` + `loss_cpd(0.05)`（**完整 SWDP**） | 量化**突变能量边界残差与 GIoU/CPD 联合优化**增益 |
| **A4-noGIoU / A4-noCPD** | 从 A4 分别移除 `loss_giou` 与 `loss_cpd` | 拆解损失项与结构项的各自贡献 |

### 6.3 晋级协议：`dev_rf` → `s7` 快速对比 → 5-seed 终验
- **Stage 1（`dev_rf` 筛选）**：在 `train_sub`（90%）上从头训练 50 epochs（`AdamW lr=2.5e-4, wd=1e-4, step=[30], warmup=500, bs=64, grad_clip=35`），以 `dev_rf` 的 **`mean_pos_IoU`、`R1@0.5`、`R1@0.7`、`mIoU`** 为主判据；同步验证冻结语义头在新 `dev_rf` 预测上重新拟合的 `cal_bayes.json` 中 $\mu_{\text{dev}}$ 是否上升、$\theta$ 是否自然下降。
- **Stage 2（`s7` 单种子对齐）**：在 `full_train` 上用 `s7` 从头训练并按统一单检查点打包（`mode=enable`、`strict FP32`、`single_forward_per_batch=true`）对比 `PSV s7` 与 `CausalVTG Table 3`。
- **Stage 3（5-seed 正式交付）**：核心达标方案跑满 `(s7, s42, s100, s123, s2026)`，汇报 5 种子均值±标准差。

### 6.4 参数量、FLOPs 与 24 GB 显存预算（精确核算）

基于 `D=256, d_ssm=64, H=4, C=16, N_fft=256` 实测计算：

| 数据集 | 模块细分参数量（`SWDP` + `bnd_extra`） | 对比原 `ConvPyramid` | 增量 FP32 权重 | 预计训练显存（`bs=64, amp=fp16`） | 单批前向耗时估算（3090 / TITAN RTX） |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Charades (`S=4`)** | `spec: 128,448` · `haar: 397,824` · `delta: 305,536` · `mix: 397,056` · `bnd_extra: 20,899`<br>**合计：`1,249,763`**（另复用原 `base_head: 198,402`） | `791,040`<br>（`1.58×`） | **`+1.75 MB`** | **`~4.5–6.5 GB`**（含正+2 负分支，远低于 24 GB） | `+1.5 ~ 3.5 ms`（远小于原 `CausalAdapter` 与 DataLoader） |
| **ActivityNet (`S=5`)** | `spec: 128,448` · `haar: 530,432` · `delta: 381,920` · `mix: 529,408` · `bnd_extra: 20,899`<br>**合计：`1,591,107`**（另复用原 `base_head: 198,402`） | `1,318,400`<br>（`1.21×`） | **`+1.04 MB`** | **`~6.0–9.0 GB`**（含正+2 负分支，远低于 24 GB） | `+2.5 ~ 5.0 ms` |

*(估算依据：最大张量 `M` 为 `[B, H, nc, C, C]`，在 ActivityNet `B=64, T=128, H=4, nc=8, C=16` 下仅占 `64 × 4 × 8 × 16 × 16 × 4 bytes ≈ 2.1 MB`！)*

### 6.5 预期收益区间（审慎估计）
- **ActivityNet-RF（核心主战场）**：预计 `mean_pos_IoU` `+1.5 ~ +3.0` pt，`R1@0.5` `+1.0 ~ +2.5` pt，`R1@0.7` `+1.5 ~ +3.0` pt，带动 $\mu_{\text{dev}}$ 上升、`θ` 下移约 `0.03 ~ 0.06`，开放集 `mIoU` 预期 `+1.0 ~ +2.0` pt、`Acc` `+0.3 ~ +0.8` pt。
- **Charades-STA-RF**：由于基线定位已较高，预计 `R1@0.5/0.7` `+0.5 ~ +1.5` pt，`mIoU` `+0.5 ~ +1.3` pt，`Acc` `+0.2 ~ +0.6` pt，同时拒答 AUROC 保持不降（甚至因共享金字塔特征去噪小幅上升）。

### 6.6 诚实风险评估、避坑说明与回退预案

1. **避免重蹈 P2 Round 1–6 覆辙**：历史实验已证实“冻结主干后做几何边界微调”无法修复特征级定位偏差。`SWDP` 为**端到端特征与动力学联合学习**，不使用任何手工边界百分比伸缩。
2. **风险 1：`loss_peak` 与 `BiGatedDeltaBlock` 的多任务冲突**：如果共享金字塔中的 Delta 递推过度偏向负峰抑制导致 `pos_IoU` 增益打折，**回退预案**：将 `delta_blocks` 从共享级联迁出为独立定位分支（仅在 `_run_pyramid_heads` 调用），使 `class_head` 与 `coord_head` 实现更深度的功能解耦。
3. **风险 2：`MaskedSpectralFilter` 过度平滑短动作边界（Charades 5–10 秒短视频）**：若消融 `A2` 导致短片段 `R1@0.7` 下降，**回退预案**：提高 `sparsity` 阈值或将频域残差门控初始化 bias 设为 `-2.0`（初期近直通），仅对低频/中频包络进行轻量整形并保留直通高频残差。
4. **风险 3：`loss_giou` 与 `loss_reg` 权重失衡或异常 GT 窗干扰**：ActivityNet `train_sub` 含 4 条 `end <= start` 异常窗，实现 `loss_cpd` 与 `loss_giou` 时必须显式检查 `gt_end > gt_start + 1e-4` 并掩码跳过；若 `loss_giou` 权重 `0.15` 造成梯度范数过大，按 `0.05 / 0.10 / 0.15` 在 `dev_rf` 网格校准。
5. **风险 4：`solve_triangular` 在 `torch 2.2.1` 老旧卡（TITAN RTX）上的吞吐瓶颈**：若实测单 epoch 耗时增幅 `> 40%`，**回退预案**：仅在最粗 `2`–`3` 层（`s >= 4`，$T_\ell \le 48$）启用 `BiGatedDeltaBlock`（`nc <= 3` 块！），细层 `s=1, 2` 改用轻量深度可分离扩张卷积 + 差分能量，兼顾边界锐度与训练吞吐。
6. **风险 5：$\mu_{\text{dev}}$ 提升带动 `θ` 下降后，若负样本假接受（`FPR`）上升略抵消 `Acc`**：所有主表严格汇报同一套贝叶斯阈值公式结果，并在诊断表同时附带 `matched-FPR` 与 `AUROC` 曲线对比，确保归因透明、绝不在 `test_rf` 回调阈值。
