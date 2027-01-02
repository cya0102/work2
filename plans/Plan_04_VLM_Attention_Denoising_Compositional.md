# 模块二研究方案（Plan 04）：无汇差分角色感知跨模态适配器（`SDRC-Adapter`）

> **方案代号**：`Plan_04_VLM_Attention_Denoising_Compositional`（`SDRC-Adapter` / `DeSink-Role`）  
> **所属阶段**：Work2 模块 2（衔接模块 1 `PSV-module`）  
> **目标文件**：`/data/chenyuan/videogrounding/work2/plans/Plan_04_VLM_Attention_Denoising_Compositional.md`  
> **前置基线（只读）**：`/data/chenyuan/videogrounding/work2/PSV-module`（`DELIVERY_HANDOFF.md` 统一交付口径）  
> **运行环境**：`/data/chenyuan/environments/causalvtg/bin/python`（`torch==2.2.1+cu118`, `nncore==0.4.4`, `numpy`, `scipy`, `scikit-learn`；**零** `einops` / `flash-attn` / `causal-conv1d` / `mamba-ssm` / `timm` / `transformers` 运行时依赖）

---

## 1. 方案概览与核心亮点

### 1.1 方案定位与核心摘要

模块 1（**PSV**: *Peak Suppression and Semantic Verification*）通过训练期负视频候选峰值监督（NCPS）与推理期冻结语义校验头（`NCPSSemanticHead`）+ 零测试集调参贝叶斯阈值 $\theta = \log(1/\mu_{\text{dev}})$，已将开放集拒答排序推至高水位（Charades AUROC `0.9459` / ActivityNet AUROC `0.9740`），但**完全未改动主干预测时间窗**。当前天花板落在**正向定位质量**上，尤其长视频场景 ActivityNet 的 `R1@0.7 ≈ 57.7%`、`mean_pos_IoU ≈ 0.45–0.46`。

本方案从 **LLM/VLM 注意力去噪（Attention Denoising / Sink Suppression）**、**多模态幻觉缓解（Modality Equilibrium）** 与 **组合式零样本学习角色解耦（Compositional Primitive Disentanglement）** 三个非 VTG 顶会源域出发，设计了一个紧凑、可微、严格批填充不变的纯 PyTorch 2.2.1 模块——**无汇差分角色感知跨模态适配器（Sink-Free Differential Role-Aware Cross-Modal Adapter, `SDRC-Adapter`）**。

| 维度 | 核心内容 |
| :--- | :--- |
| **靶向瓶颈** | (1) `CausalAdapter` 中 `CQAttention` + 单层 `TransformerDecoderLayer (tem)` 的标准 Softmax 产生**静态背景视觉注意力汇（Visual Attention Sink）**与**跨模态共模噪声**，模糊动作起止边界；(2) `AdaPooling` 将多词复合查询（Charades `Lq=9~19`、ActivityNet `Lq=12~45`）压缩为单个 `[B,1,256]` 向量，混淆静态实体/场景名词与动态动作/状态变化谓词。 |
| **核心创新（三阶段耦合 + 零额外标注正则）** | **(A) `DiffVAR + GatedDiffAttn`**：可微视觉注意力汇检测与预算重分配 + 跨模态差分注意力 + 依赖查询的 Post-SDPA Sigmoid 输出门控（NeurIPS 2025 Best Paper 机制）；**(B) `PAI-ModEq`**：受 `PAI` 启发的单前向轻量启发式跨模态均衡残差（**非**双前向 CFG 数学等价替代）；**(C) `ER-Decomp + CMT`**：无外部句法解析器的 3 角色（实体场景/动作变化/整体组合）软分解 + 跨模态牵引 + 动作-实体对比差分融合 + 零初始化兼容的 `RoleAwareAdaPooling`；辅以正向专属的 $\mathcal{L}_{\text{orth}} + \mathcal{L}_{\text{role\_sep}} + \mathcal{L}_{\text{sink}}$。 |
| **参数与显存开销（实测校验）** | 基线参数量：Charades `6,073,616` / ActivityNet `6,600,977`。`SDRC-Adapter` **净增 `+486,484`（~0.49M，仅 `+8.01%` / `+7.37%`）**；训练期含 NCPS `3×` adapter 调用，预计峰值显存 `Charades ~2–4 GB` / `ActivityNet ~3–6 GB`（远低于 24 GB TITAN RTX / RTX 3090）。 |
| **五条红线合规性** | 严格单前向测试、零测试集泄漏、NCPS `coord_head` 零峰值梯度隔离、双数据集统一架构（`fps=1` 与 `fps=0.5`）、纯 PyTorch 2.2.1 零编译依赖且**零修改** `PSV-module/`。 |

### 1.2 对标基线指标（权威口径）

| 数据集 | 指标口径 | Acc | R1@0.3 | R1@0.5 | R1@0.7 | mIoU | AUROC | CR | PosIoU | FPR | TPR |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Charades-STA-RF** (`n=3720`, `μ_dev=0.5797`, `θ=0.5452`) | CausalVTG (Table 3) | 84.78 | 76.22 | 71.07 | 61.03 | 67.86 | — | — | — | — | — |
| | PSV 统一 5-seed mean | 86.72 | 78.84 | 74.84 | 65.99 | 70.24 | 0.9459 | 45.37 | 24.87 | 0.0926 | 0.8269 |
| | PSV 统一 `s7` | 86.77 | 79.46 | 75.40 | 66.64 | 70.64 | 0.9471 | 45.54 | 25.10 | 0.0892 | 0.8247 |
| **ActivityNet-RF** (`n=34041`, `μ_dev=0.4500`, `θ=0.7986`) | CausalVTG (Table 3) | 89.20 | 72.70 | 63.62 | 54.64 | 63.82 | — | — | — | — | — |
| | PSV 统一 5-seed mean | 91.76 | 75.60 | 67.21 | 57.96 | 66.72 | 0.9740 | 44.54 | 22.18 | 0.1096 | 0.9447 |
| | PSV 统一 `s7` | 91.76 | 75.64 | 67.14 | 57.70 | 66.67 | 0.9741 | 44.60 | 22.07 | 0.1083 | 0.9436 |

---

## 2. 跨领域顶会/顶刊论文与官方代码库溯源表

> **合规声明**：以下 5 篇核心论文**全部**已核实为 **2024–2025 年**计算机视觉/自然语言处理/机器学习顶级会议正式录用论文（无未录用 arXiv 预印本），**全部**来自 LLM/VLM 注意力去噪、多模态幻觉缓解与组合式零样本图文对齐领域，**零**视频时刻定位（VTG/VMR/TSG）论文、**零** SSM/Mamba/频谱/小波论文、**零**目标检测头论文、**零**保形/证据不确定性论文、**零**最优传输/双曲几何论文。所有 GitHub 仓库与类/函数名均已通过 `raw.githubusercontent.com` 实测拉取核对。

| # | 论文标题与作者 | 已核实会议与年份 | 原始领域 | 论文链接 | 已核实官方 GitHub 及实查文件/类/函数 | 借鉴的核心机制与本方案改造 | 已剥离的不兼容依赖 |
| :---: | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1** | **Gated Attention for Large Language Models: Non-linearity, Sparsity, and Attention-Sink-Free**<br>Zihan Qiu, Zekun Wang, Bo Zheng, Zeyu Huang, Kaiyue Wen, Songlin Yang, Rui Men, Le Yu, Fei Huang, Suozhi Huang, Dayiheng Liu, Jingren Zhou, Junyang Lin (Alibaba Qwen Team 等) | **NeurIPS 2025 Best Paper Award (Oral)**<br>*(核实于官方 Repo README 与 NeurIPS 2025 官方公告)* | LLM 基础架构 / 注意力机制 | [arXiv:2505.06708](https://arxiv.org/abs/2505.06708) | [qiuzh20/gated_attention](https://github.com/qiuzh20/gated_attention)<br>实查：`modeling_qwen3.py::Qwen3Attention` (`headwise_attn_output_gate`, `elementwise_attn_output_gate`, `torch.sigmoid(gate_score)`), `configuration_qwen3.py` | 借鉴 **Post-SDPA 依赖查询的头级/逐元素 Sigmoid 输出门控**（`G1`），在注意力值聚合后、输出投影前施加非线性稀疏门控；**改造**：用于双向跨模态交叉/自注意力，并初始化偏置 `b=+2.0`（$\sigma(2.0)\approx0.88$）保证训练初期平滑兼容，允许无匹配负视频（NCPS）主动关断注意力输出。 | 移除 `transformers`、`Qwen3RotaryEmbedding`、`past_key_value`、`FlashAttention2` 与因果掩码。 |
| **2** | **Differential Transformer**<br>Tianzhu Ye, Li Dong, Yuqing Xia, Yutao Sun, Yi Zhu, Gao Huang, Furu Wei (Microsoft Research & Tsinghua) | **ICLR 2025 Oral**<br>*(核实于 arXiv v2 comment: Accepted as an Oral Presentation at ICLR 2025)* | LLM 长上下文注意力去噪 / 幻觉抑制 | [arXiv:2410.05258](https://arxiv.org/abs/2410.05258) | [microsoft/unilm (Diff-Transformer)](https://github.com/microsoft/unilm/tree/master/Diff-Transformer)<br>实查：`multihead_diffattn.py::MultiheadDiffAttn` (`lambda_init_fn`, `lambda_q1/k1/q2/k2`, `subln`), `rms_norm.py::RMSNorm` | 借鉴**双 Softmax 差分注意力**（$A_1 - \lambda A_2$）消除共模注意力噪声与 `SubLN (RMSNorm)` 稳定量纲；**改造**：针对单层双向跨模态（短查询 `Lq=9~45`）改为逐头自适应 $\lambda^{(h)} \in [0, 1.5]$ 且指数项截断至 `[-4, 4]`、严格 FP32 计算、全零掩码行保护，并与 Post-SDPA 门控与视觉汇抑制融合。 | 彻底移除 `flash_attn`、`apex.normalization.FusedRMSNorm`、`kernel.rotary.apply_rotary_emb` 与因果三角掩码。 |
| **3** | **See What You Are Told: Visual Attention Sink in Large Multimodal Models**<br>Seil Kang, Jinyeong Kim, Junhyeok Kim, Seong Jae Hwang (Yonsei Univ.) | **ICLR 2025**<br>*(核实于官方 Repo README OpenReview 链接与 ICLR 2025 页面)* | LMM/VLM 视觉注意力汇诊断与重分配 | [arXiv:2503.03321](https://arxiv.org/abs/2503.03321)<br>[OpenReview:7uDI7w5RQA](https://openreview.net/forum?id=7uDI7w5RQA) | [seilk/VisAttnSink](https://github.com/seilk/VisAttnSink)<br>实查：`src/logic/logic.py::DimProspector` (`rmsnorm`), `HeadFork`, `VARProcessor` (`attn_redist`) | 借鉴**利用 RMSNorm 异常大激活定位视觉汇 token，并将汇 token 多余的 $(1-\rho)$ 注意力预算按比例重分配至非汇有效视觉 token**；**改造**：将原方法硬编码的 LLaMA 维度索引与不可微硬阈值 `tau=20` 改造为**可学习通道探针 + 样本内有效帧 z-score 标准化 + 可微软概率 $p_t^{\text{sink}}$**，满足严格批填充不变性与端到端反传。 | 彻底移除 `LLaVA` 框架、`MetadataStation`、`copy.deepcopy`、硬编码 `DIM_SINK` 与推理期多头 python `for` 循环。 |
| **4** | **Paying More Attention to Image: A Training-Free Method for Alleviating Hallucination in LVLMs (PAI)**<br>Shi Liu, Kecheng Zheng, Wei Chen (Zhejiang Univ. / Ant Group) | **ECCV 2024**<br>*(核实于官方 Repo README 与 `ecva.net` 论文集)* | LVLM 幻觉缓解 / 模态先验失衡 | [arXiv:2407.21771](https://arxiv.org/abs/2407.21771) | [LALBJ/PAI](https://github.com/LALBJ/PAI)<br>实查：`attention.py::llama_new_forward`（视觉注意力缩放干预；并参阅 `CFG.py` 文本先验对比概念） | 借鉴**对抗“文本惯性（Text Inertia）”、提升视觉证据权重**的直观动机；**诚实说明**：由于红线 1 禁止推理期双路前向 `CFGLogits`，本方案的 `PAI-ModEq`（512 参数）仅是**受 `PAI` 启发的单前向轻量启发式残差转向**（利用 $v_{\text{pre},t}$ 与视频级均值 $\bar{h}_{\text{valid}}$），**并非** `PAI` 双前向 CFG 的数学等价替代。 | 彻底移除 `transformers` 猴子补丁、`model.generate()` 双路 CFG 解码与硬编码 `img_start_idx`。 |
| **5** | **Troika: Multi-Path Cross-Modal Traction for Compositional Zero-Shot Learning**<br>Siteng Huang, Biao Gong, Yutong Feng, Min Zhang, Yiliang Lv, Donglin Wang | **CVPR 2024**<br>*(核实于 arXiv comment: CVPR 2024 与官方 Repo README)* | 组合式零样本图文识别（CZSL） / 原语解耦 | [arXiv:2303.15230](https://arxiv.org/abs/2303.15230) | [bighuang624/Troika](https://github.com/bighuang624/Troika)<br>实查：`code/model/troika.py::Troika`, `Disentangler`, `CrossAttentionLayer`, `MulitHeadAttention` | 借鉴**三路原语解耦**（state/action、object/context、composition）与**跨模态牵引（CMT：`q + λ * CrossAttn(q, v)`）**用视觉上下文校准文本原语表征；**改造**：去除 CLIP 软提示词与外部属性/物体词表监督，直接在预提取 LLaMA 词序列上通过 3 个可学习原型软池化分解角色，并将 `BatchNorm1d` 替换为 `LayerNorm` 以保障批填充不变性与 `b=1` 推理。 | 彻底移除 `load_clip`、`SimpleTokenizer`、`AdaptFormer` 与 **`BatchNorm1d`**（会泄露跨样本统计量！）。 |

---

## 3. 故事线与科学问题二

### 3.1 `PSV-module` 代码级精确诊断（基于实查源码）

在对 `/data/chenyuan/videogrounding/work2/PSV-module/models/` 进行逐行只读审计后，定位到以下 **3 个直接限制正向定位精度与跨模态信噪比的结构性问题**（另记录 2 处代码卫生缺陷，供消融隔离）：

1. **静态背景注意力汇与共模噪声污染（`CausalAdapter.py:36-70, 295-298`）**：
   - `CQAttention`（L36–70）仅使用单个未归一化三线性标量 $S_{t,\ell} = w_C^\top v_t + w_Q^\top q_\ell + (v_t \odot w_{\text{mlu}})^\top q_\ell$，并分别沿词维（`dim=2`）与帧维（`dim=1`）执行标准 Softmax；`tem`（L298，`nncore.nn.TransformerDecoderLayer`，`pre_norm=False`、`order=('cross_att','self_att','ffn')`、`att_dropout=0.0`）同样采用无门控标准 Softmax MHA。
   - 由于 Softmax 强迫概率和恒为 `1`，即使在**不含目标动作的静态背景帧**（如厨房墙壁、空沙发、待机站立人物）或**负视频**（NCPS `shift_v`/`hard_v`）上，模型也被迫将全部注意力质量倾倒到少量高范数/高共现帧（即 *Visual Attention Sink*）或通用停用词（如 `"a person"`, `"the"`）上，导致动作起止帧的特征对比度被平摊模糊。
   - 此外，`CQAttention` 的 `mask_logits`（L13–15）硬编码 `mask_value=-1e30`，在纯 FP32 下安全但若触发 AMP FP16 将溢出为 `-inf` 甚至引发反向 NaN 风险。
2. **多词复合查询坍缩为单向量（`blocks.py:78-87`）**：
   - 实测特征分布：Charades 查询长度 `Lq ∈ [9, 19]`（中位数 `13`），视频长度 `T ∈ [9, 93]`（中位数 `31`）；ActivityNet 查询长度 `Lq ∈ [12, 45]`（中位数 `20`），视频长度 `T ∈ [5, 127+]`（中位数 `59`）。
   - `AdaPooling`（L78–87）仅用单层线性权重 `self.att = nn.Linear(256, 1, bias=False)` 将整句词序列压缩为单个 `[B, 1, 256]` 向量用于 `SampledNCELoss` 与余弦显著性乘子 `out_score`。这迫使同一向量同时编码**全局持续存在的实体/场景**（如 *person, kitchen, cup*）与**仅在 `[t_s, t_e]` 内发生瞬时变化的动作/状态转折**（如 *picks up, closes, begins running*），导致包含正确场景但未发生目标动作的帧同样获得高余弦分数！
3. **跨模态对齐中存在“语言先验/静态场景惯性”**：
   - `CausalAdapter` 输出的 `v_fused` 直接送入 `ConvPyramid`（`strides=(1,2,4,8)` / `(1,2,4,8,16)`）与 `class_head`/`coord_head`。在单层 `tem` 中缺乏视觉证据与跨模态增量之间的均衡控制，使 `coord_head` 难以精准锁定动作起始（onset）与结束（offset）突变点。
4. **代码卫生记录（独立开关，默认不混入核心消融归因）**：
   - `CausalAdapter.py:145`：`FrontDoorEncoder.forward` 丢弃了 `_ = self.self_attn1(local_feats, attention_mask=local_masks)` 的输出；
   - `CausalAdapter.py:112-120`：`CrossAttention.forward` 声明了 `attention_mask=None` 但函数体内未使用（注：`encoder_hidden_states` 是无填充的聚类记忆 `video_memory`/`query_memory`，因此未造成跨样本泄露，但 `local_feats` 填充查询仍参与了计算，后续在第 293 行被显式乘 `local_masks` 清零）。

### 3.2 科学问题二、技术难点与动机二

- **科学问题二**：在开放集拒答排序已被模块 1（PSV）提升至高水平（Charades AUROC `0.9459` / ActivityNet AUROC `0.9740`）之后，如何在**严格单前向、零额外标注、不破坏 `coord_head` 负样本梯度隔离**的前提下，消除 `CausalAdapter` 跨模态融合中的**静态背景视觉注意力汇与共模噪声**，并解耦复合多词查询中的**持续实体/场景角色与瞬时动作/变化角色**，从而显著突破正向定位边界精度天花板（尤其 ActivityNet `R1@0.7=57.7%`、`mean_pos_IoU≈0.45–0.46`）？
- **核心技术难点**：
  1. **共模词噪声 ≠ 视觉帧注意力汇**：LLM 中 `DiffAttn` 对因果前缀词做减法可抵消停用词噪声，但 VTG 交叉注意力是双向短序列（`Lq=9~45`），静态背景帧对*所有*词都响应强烈，单纯沿词维差分无法清除帧级视觉汇；
  2. **无外部句法解析器下的无监督角色解耦**：不能引入 spaCy/POS/LLM 额外依赖或外部标签；如何仅凭预提取 LLaMA 词特征与已有训练集 GT 起止窗，让静态名词与动态动词自发分离、不发生角色坍缩？
  3. **严苛工程约束**：需在 `mode=None` 的 NCPS `2×` 负视频前向中保持严格一致性与 24 GB 显存安全，保证**严格批填充不变性**（不能用 `BatchNorm1d`）以及 FP16/FP32 下零 NaN。
- **动机二**：
  - LLM/VLM 顶会（NeurIPS 2025 Best Paper `Gated Attention`、ICLR 2025 Oral `Diff Transformer`、ICLR 2025 `VisAttnSink`、ECCV 2024 `PAI`）从第一性原理揭示：Softmax 注意力的归一化约束必然诱发注意力汇与共模噪声，而**差分消噪 + 视觉汇预算重分配 + Post-SDPA 稀疏门控**能在不增加推理次数的条件下让注意力聚焦于稀缺判别 token；
  - 组合式视觉识别顶会（CVPR 2024 `Troika`）则证明：将复合文本显式解耦为原语角色并用视觉特征做**跨模态牵引（CMT）**，能有效打破“物体对、动作错”的静态 shortcut。更妙的是，**视频自带时序对比信号**（目标动作角色在 GT 窗内外具有显著方差，而实体/场景角色相对恒定），使角色解耦在 VTG 中拥有比静态图像更天然的自发监督！

### 3.3 与 PSV 贝叶斯阈值 $\theta = \log(1/\mu_{\text{dev}})$ 的双重收益闭环

PSV 模块 1 冻结了基于期望得分最优平衡的零测试集调参阈值（经 `DELIVERY_HANDOFF.md` §3.3 数值核实：Charades $\ln(1/0.5797)=0.5452$，ActivityNet $\ln(1/0.4500)=0.7986$）：

$$\theta = \log\!\left(\frac{1}{\mu_{\text{dev}}}\right)$$

其中 $\mu_{\text{dev}}$ 为独立开发集 `dev_rf` 上被接受正样本的平均 IoU。`SDRC-Adapter` 通过**同一套表征净化机制**同时触发**双重正向收益闭环**：

```mermaid
flowchart LR
    A["SDRC-Adapter<br/>去汇差分 + 角色解耦"] --> B["动作起止边界特征锐化<br/>(消除静态背景干扰)"]
    A --> C["Post-SDPA 稀疏门控<br/>(负视频主动关断响应)"]
    B --> D["正向定位精度提升<br/>R1@0.7↑, mean_pos_IoU↑"]
    D --> E["开发集平均 IoU 上升<br/>μ_dev ↑"]
    E --> F["贝叶斯阈值自然下降<br/>θ = log(1/μ_dev) ↓"]
    F --> G["减少误拒答正样本<br/>(n_pos_rej ↓, TPR ↑, PosIoU ↑)"]
    C --> H["正负视频判别间隔拉大<br/>AUROC ↑, n_neg_acc ↓"]
    G --> I["开放集综合指标协同跃升<br/>Acc ↑↑, mIoU ↑↑, R1@0.5/0.7 ↑↑"]
    H --> I
```

- **定量直觉**：若 ActivityNet 的 $\mu_{\text{dev}}$ 从 `0.4500` 仅提升 `+0.025` 至 `0.4750`，则 $\theta = \log(1/\mu_{\text{dev}})$ 将从 **`0.7986` 自动下降至 `0.7444`（`-0.0542`）**，在不触碰任何测试集超参的前提下同步回收边界模糊的真阳性样本（`n_pos_rej` 下降）！

---

## 4. 方法设计与严格数学推导

### 4.1 整体架构数据流

```mermaid
flowchart TD
    V["原始视频特征<br/>[B, T, 768] + TEF(2)"] --> VM["video_map + FrontDoorEncoder<br/>(沿用 PSV EMA 记忆，不变)"]
    Q["原始 LLaMA 词特征<br/>[B, Lq, 4096]"] --> QM["query_map + FrontDoorEncoder<br/>(沿用 PSV EMA 记忆，不变)"]
    VM --> VP["v_pre [B, T, 256]"]
    QM --> QP["q_pre [B, Lq, 256]"]

    VP --> SINK["DiffVisualSinkRedist<br/>软视觉汇概率 p_sink [B, T]"]
    VP --> ER["ER-Decomp + CMT<br/>3 角色: ent / act / comp"]
    QP --> ER
    SINK --> ER

    ER --> VA["v_aug [B, T, 256]<br/>(含 s_act - s_ent 角色对比残差)"]
    ER --> RC["roles_cal [B, 3, 256]"]
    QP --> CAT["拼接角色摘要键<br/>q_cat = [q_pre; roles_cal] [B, Lq+3, 256]"]
    RC --> CAT

    VA --> CQA["CQAttention (安全掩码 FP32)"]
    CAT --> CQA
    CQA --> DX["GatedMultiheadDiffAttn (Cross-Attn)<br/>Q=v_fused+pe, K/V=q_cat"]
    CAT --> DX
    DX --> DS["GatedMultiheadDiffAttn (Self-Attn)<br/>+ DiffVAR 视觉汇预算重分配"]
    SINK --> DS
    DS --> EQ["PAI-ModEq 单前向均衡转向<br/>(v_pre vs h vs h_mean_valid) + FFN"]
    EQ --> OUTV["video_emb [B, T, 256]"]

    OUTV --> PYD["ConvPyramid + class_head / coord_head<br/>(coord_head 严格隔离 loss_peak)"]
    QP --> RP["RoleAwareAdaPooling<br/>(返回 [B, 1, 256]，零初始化兼容)"]
    RC --> RP
    RP --> SAL["SampledNCELoss &amp; Cosine Saliency"]
```

### 4.2 符号定义表

| 符号 | 形状 | 含义 |
| :--- | :--- | :--- |
| $v_{\text{pre}}, q_{\text{pre}}$ | `[B, T, D]`, `[B, Lq, D]` | `FrontDoorEncoder` 输出的单模态表征（$D=256$） |
| $m^v, m^q$ | `[B, T]`, `[B, Lq]` | 二值有效帧/有效词掩码（`1` 有效，`0` 填充） |
| $p^{\text{sink}}$ | `[B, T]` | 可微视觉注意力汇概率，填充位置恒为 `0` |
| $H, d_h$ | 标量 | 差分头数与单子头维度（默认 $H=4, d_h = D/(2H) = 32$，与基线 8 头参数/矩阵同阶） |
| $\lambda^{(h)}$ | `[H]` | 第 $h$ 个差分头的自适应共模噪声抵消系数 |
| $q^{\text{ent}}, q^{\text{act}}, q^{\text{comp}}$ | 各 `[B, D]` | 解耦后的实体场景、动作变化、整体组合原语角色表征 |
| $\hat{q}^{(r)}$ | `[B, D]` | 经跨模态牵引（CMT）校准后的第 $r$ 个角色表征（$r \in \{\text{ent},\text{act},\text{comp}\}$） |

### 4.3 模块一：可微视觉注意力汇检测与预算重分配（`DiffVisualSinkRedist`）

借鉴 **VisAttnSink (ICLR 2025)** 的“RMSNorm 异常大激活即视觉汇 + 回收多余预算重分配给非汇视觉 token”核心发现，将其改造为**完全可微、无硬编码维度索引、严格批填充不变**的算子：

1. **逐帧 RMSNorm 与通道探针幅值**（FP32 计算）：
   $$\tilde{v}_t = \text{RMSNorm}(v_{\text{pre},t}) = \frac{v_{\text{pre},t}}{\sqrt{\frac{1}{D}\sum_{d=1}^D v_{\text{pre},t,d}^2 + \epsilon}} \odot w_{\text{norm}}, \qquad r_t = \sum_{d=1}^D \text{softplus}(w^{\text{probe}}_d)\, |\tilde{v}_{t,d}|$$
2. **样本内有效帧标准化（确保批填充不变）**：
   $$\mu_i = \frac{\sum_t m^v_{i,t} r_{i,t}}{\max\!\left(\sum_t m^v_{i,t},\, 1\right)}, \qquad \sigma_i = \sqrt{\frac{\sum_t m^v_{i,t}(r_{i,t}-\mu_i)^2}{\max\!\left(\sum_t m^v_{i,t},\, 1\right)} + 10^{-5}}$$
   $$p^{\text{sink}}_{i,t} = \sigma\!\Big(\text{softplus}(\gamma_s)\cdot\Big(\frac{r_{i,t}-\mu_i}{\sigma_i} - \tau_s\Big)\Big)\cdot m^v_{i,t}$$
   其中初始 $\tau_s=1.5,\ \gamma_s=2.0$，使仅极端高激活异常帧（类似 `z > 1.5` 的静态背景汇）在初始化时被柔和标记。
3. **注意力预算回收与比例重分配**（作用于归一化后的注意力图 $A \in \mathbb{R}^{B \times H \times T_q \times T_k}$）：
   记可学习汇保留比例 $\rho = \sigma(\eta_{\text{keep}}) \in (0, 1)$（初始化 $\rho = 0.5$），截取 $\tilde{p}_j = \text{clip}(p^{\text{sink}}_j, 0, 0.99)\,m^v_j$：
   $$\mathcal{B}_{i,j} = (1-\rho)\sum_{t=1}^{T_k} A_{i,j,t}\,\tilde{p}_t, \qquad \pi_{i,j,t} = \begin{cases} \dfrac{A_{i,j,t}(1-\tilde{p}_t)m^v_t}{\sum_{t'} A_{i,j,t'}(1-\tilde{p}_{t'})m^v_{t'}}, & \text{if denom} > 10^{-6} \\ \dfrac{m^v_t}{\max(\sum_{t'} m^v_{t'},\, 1)}, & \text{otherwise} \end{cases}$$
   $$\tilde{A}_{i,j,t} = \Big(A_{i,j,t}(1 - \tilde{p}_t + \rho\tilde{p}_t) + \mathcal{B}_{i,j}\,\pi_{i,j,t}\Big)\cdot m^v_t$$
   **性质**：对任意有效查询行，若 $\sum_t A_{i,j,t} = 1$，则重分配后严格保持概率质量守恒 $\sum_t \tilde{A}_{i,j,t} = 1$，且梯度可平滑穿透 $\tilde{p}_t$ 与 $\rho$。

### 4.4 模块二：带查询门控的跨模态差分注意力（`GatedMultiheadDiffAttn`）

融合 **Diff Transformer (ICLR 2025 Oral)** 与 **Gated Attention (NeurIPS 2025 Best Paper)**：

将输入映射为 $Q \in \mathbb{R}^{B \times 2H \times T_q \times d_h}$、$K \in \mathbb{R}^{B \times 2H \times T_k \times d_h}$ 与 $V \in \mathbb{R}^{B \times H \times T_k \times 2d_h}$（$d_h = D/(2H)$，与标准 $H'=2H$ 头 MHA **投影参数量完全一致**）：

1. **FP32 安全掩码双 Softmax 与可选 `DiffVAR` 汇重分配**：
   $$S = \frac{QK^\top}{\sqrt{d_h}}, \qquad A = \text{softmax}_{\text{FP32}}\!\big(\text{SafeMask}(S, m^k)\big) \cdot m^k$$
   拆分 $A = [A_1, A_2]$，各 `[B, H, T_q, T_k]`。在键侧为视频帧时（视频自注意力及 CMT 牵引注意力），对 $A_1, A_2$ 施加 4.3 节重分配得到 $\tilde{A}_1, \tilde{A}_2$。
2. **逐头自适应截断差分系数**：
   $$\lambda_1^{(h)} = \exp\!\Big(\text{clip}\big(\langle \lambda_{q1}^{(h)}, \lambda_{k1}^{(h)}\rangle, -4, 4\big)\Big), \quad \lambda_2^{(h)} = \exp\!\Big(\text{clip}\big(\langle \lambda_{q2}^{(h)}, \lambda_{k2}^{(h)}\rangle, -4, 4\big)\Big)$$
   $$\lambda^{(h)} = \text{clip}\!\big(\lambda_1^{(h)} - \lambda_2^{(h)} + \lambda_{\text{init}},\ 0,\ 1.5\big), \qquad \lambda_{\text{init}} = 0.8 - 0.6 e^{-0.3 d}$$
   *(单层适配器 $d=0 \Rightarrow \lambda_{\text{init}} = 0.2$；截断至 `[0, 1.5]` 防止短序列 `Lq=9` 上系数爆冲造成注意力翻转)*
3. **差分聚合 + `SubLN` + Post-SDPA 稀疏门控**：
   $$U^{(h)} = (1 - \lambda_{\text{init}})\cdot \text{RMSNorm}\!\Big((\tilde{A}_1^{(h)} - \lambda^{(h)}\tilde{A}_2^{(h)}) V^{(h)}\Big)$$
   $$g = \sigma(W_g x_q + b_g), \quad b_g \leftarrow 2.0, \qquad \text{Out} = W_O\big(\text{concat}_h(g^{(h)} \odot U^{(h)})\big) \cdot m^q$$
   其中 `headwise` 模式 $W_g \in \mathbb{R}^{D \times H}$（默认），`elementwise` 消融模式 $W_g \in \mathbb{R}^{D \times D}$。

### 4.5 模块三：受 `PAI` 启发的单前向轻量启发式均衡残差（`PAI-ModEq`）

> **边界与严谨性声明**：`PAI-ModEq` 仅含 `512` 个逐通道参数（$\alpha_{\text{vis}}, \beta_{\text{diff}} \in \mathbb{R}^{256}$），它是**受 `PAI` (ECCV 2024)“提升视觉权重、抑制共模惯性”直觉启发的单前向轻量启发式残差模块**，**并非**原论文双前向 `CFGLogits`（多模态 logits 与纯文本先验 logits 相减）的数学等价替代——本方案不宣称其拥有 CFG 的分布级先验消除性质，其实际增益将在 `dev_rf` 消融 `A3 → A4` 中被独立检验。

设 $h \in \mathbb{R}^{B \times T \times D}$ 为差分交叉+自注意力输出，$\bar{h}_{\text{valid}} = \frac{\sum_t m^v_t h_t}{\max(\sum_t m^v_t, 1)}$ 为该视频内所有有效帧的共模平均响应：

$$h^{\text{eq}}_t = \Big(v_{\text{pre},t} + \alpha_{\text{vis}} \odot (h_t - v_{\text{pre},t}) + \beta_{\text{diff}} \odot (h_t - \bar{h}_{\text{valid}})\Big) \cdot m^v_t$$

其中 $\alpha_{\text{vis}} \in \mathbb{R}^D$ 初始化为 `1.0`、$\beta_{\text{diff}} \in \mathbb{R}^D$ 初始化为 `0.0`（精确恒等起步！）。当训练推进，$\beta_{\text{diff}} > 0$ 可在单次前向内轻量放大**偏离整段视频静态均值响应的动作突变特征**、抑制恒定场景分量，零额外骨干前向。

### 4.6 模块四：组合式事件角色解耦与跨模态牵引（`ER-Decomp + CMT`）

改造 **Troika (CVPR 2024)** 的三路原语解耦与跨模态牵引：

1. **无解析器原型软角色池化**（原型 $P \in \mathbb{R}^{3 \times D}$）：
   $$W^{\text{role}} = \text{softmax}_{\text{FP32}}\!\Big(\text{SafeMask}\!\Big(\frac{P\, q_{\text{pre}}^\top}{\sqrt{D}},\, m^q\Big)\Big)\cdot m^q \in \mathbb{R}^{B \times 3 \times L_q}, \qquad q^{\text{raw}} = W^{\text{role}}\, q_{\text{pre}} \in \mathbb{R}^{B \times 3 \times D}$$
2. **批无关解耦 MLP（用 `LayerNorm` 替代 Troika 的 `BatchNorm1d`）**：
   $$q^{\text{dis}}_r = q^{\text{raw}}_r + \text{MLP}_r(\text{LN}(q^{\text{raw}}_r)), \qquad r \in \{\text{ent},\text{act},\text{comp}\}$$
3. **无汇差分跨模态牵引（CMT）**：
   $$\hat{q} = \text{LN}\Big(q^{\text{dis}} + \lambda_{\text{cmt}} \odot \text{GatedDiffAttn}(q^{\text{dis}},\, v_{\text{pre}},\, v_{\text{pre}};\, m^k=m^v,\, p^{\text{sink}})\Big) \in \mathbb{R}^{B \times 3 \times D}$$
   其中 $\lambda_{\text{cmt}} \in \mathbb{R}^{3 \times D}$ 初始化为 `0.1`（对齐 Troika `init_lamda`），防止视觉噪声在早期冲垮语义先验。
4. **帧级动作-实体对比差分增强**：
   计算 L2 归一化余弦相似度 $s^{(r)}_t = \cos(v_{\text{pre},t}, \hat{q}^{(r)})$，构造三维对比向量 $\mathbf{c}_t = [s^{\text{act}}_t - s^{\text{ent}}_t,\ s^{\text{comp}}_t,\ s^{\text{act}}_t]$：
   $$v^{\text{aug}}_t = \Big(v_{\text{pre},t} + \gamma_{\text{role}}\cdot \text{MLP}_{\text{c}}(\mathbf{c}_t) \odot \hat{q}^{\text{act}}\Big)\cdot m^v_t$$
   其中 $\gamma_{\text{role}} \in \mathbb{R}$ **零初始化**，使第 0 步与基线严格等价。同时将 $\hat{q}$ 拼接至交叉注意力键端 $q_{\text{cat}} = [q_{\text{pre}}; \hat{q}] \in \mathbb{R}^{B \times (L_q+3) \times D}$（掩码 `[m^q, 1, 1, 1]`）。
5. **零初始化兼容的 `RoleAwareAdaPooling`（保持输出 `[B, 1, D]`）**：
   $$q_{\text{pool}} = \text{AdaPool}(q_{\text{pre}}, m^q) + \tanh(\alpha_{\text{role}})\sum_{r=1}^3 w_r(\hat{q})\,\hat{q}^{(r)}, \qquad w(\hat{q}) = \text{softmax}\big(W_r\,\text{vec}(\hat{q})\big)$$
   $\alpha_{\text{role}}$ 零初始化，与 `NewVTG`、`SampledNCELoss`、余弦显著性乘子 `out_score` **100% 形状兼容**。

### 4.7 零额外标注自发辅助损失（仅作用于训练期正样本分支）

仅利用现有 `train_sub` / `full_train` 的正样本标注窗 $[t_s, t_e]$（并剔除 ActivityNet 中 4 条 `end <= start` 的异常窗）：

1. **角色正交去坍缩损失（`L_orth`）**：
   $$\mathcal{L}_{\text{orth}} = \frac{1}{|P|}\sum_{i \in P} \big(\cos(q^{\text{dis},\text{ent}}_i,\ q^{\text{dis},\text{act}}_i)\big)^2$$
2. **时序方差诱导的角色自发分化损失（`L_role_sep`）**：
   对同时具有有效 GT 内帧 $\mathcal{I}_i$ 与有效 GT 外帧 $\mathcal{O}_i$ 的正样本集合 $P_{\text{io}}$，定义均值相似度对比间隔 $\Delta_i^{(r)} = \overline{s^{(r)}}_{\mathcal{I}_i} - \overline{s^{(r)}}_{\mathcal{O}_i}$：
   $$\mathcal{L}_{\text{role\_sep}} = \frac{1}{|P_{\text{io}}|}\sum_{i \in P_{\text{io}}} \Big[\text{softplus}\big(\kappa(\delta_1 - \Delta_i^{\text{act}})\big) + \text{softplus}\big(\kappa(\delta_2 - (\Delta_i^{\text{act}} - \Delta_i^{\text{ent}}))\big)\Big]$$
   *(默认 $\delta_1=0.10,\ \delta_2=0.05,\ \kappa=5.0$；无需任何词性标注或动词词典，时序局域性差异自动将“动作/状态变化”引导至 $q^{\text{act}}$、将“持续场景/实体”留给 $q^{\text{ent}}$)*
3. **视觉汇预算防坍缩正则（`L_sink_reg`）**：
   $$\mathcal{L}_{\text{sink}} = \frac{1}{|P|}\sum_{i \in P}\Big(\overline{p^{\text{sink}}}_{i,\text{valid}} - \rho_0\Big)^2, \qquad \rho_0 = 0.10$$
4. **总损失**：
   $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{PSV}} + \lambda_{\text{orth}}\mathcal{L}_{\text{orth}} + \lambda_{\text{role}}\mathcal{L}_{\text{role\_sep}} + \lambda_{\text{sink}}\mathcal{L}_{\text{sink}}$$
   推荐起步权重：$\lambda_{\text{orth}}=0.05,\ \lambda_{\text{role}}=0.05,\ \lambda_{\text{sink}}=0.01$（均在 `dev_rf` 上独立消融）。**注意**：三项辅助损失均不触碰 `neg_cls_logits`，且对 `coord_head`/`coef` 梯度严格为 **`0`**（因为它们只反传至 `adapter` 参数）。

### 4.8 数值稳定性与批填充不变性保证

- **FP16/FP32 安全**：所有 `softmax`、`RMSNorm`、`exp(λ)`、`cosine_similarity`、`DiffVAR` 除法及辅助损失全部包裹于项目已有 `_fp32_autocast_guard` 或显式 `.float()` 执行，返回前 `.to(orig_dtype)`；
- **安全掩码填充**：`fill_val = -1e4 if dtype == fp16 else -1e9`，并在 `softmax` 前检测全零键行 `row_valid = (k_mask.sum(dim=1) > 0)` 防止 `0 * nan = nan` 梯度中毒；
- **批填充不变性**：所有统计量（RMSNorm、汇检测 $\mu_i/\sigma_i$、PAI 均值 $\bar{h}_{\text{valid}}$、原型软池化、`LayerNorm` 解耦器）严格按单样本有效掩码独立归约，绝不使用 `BatchNorm1d` 或跨样本均值。

### 4.9 为什么朴素 LLM→VTG 迁移会失败？（原创改造对照）

| 源方法 | 直接照搬到 VTG 的失败模式 | 本方案的原创针对性改造 |
| :--- | :--- | :--- |
| **Diff Transformer** | (1) 依赖 `flash_attn` + RoPE；(2) 单层双向 `Lq=9` 无长因果前缀，词维差分消不掉帧级背景汇且易发生符号翻转 | 纯 PyTorch FP32 逐头截断 $\lambda^{(h)} \in [0, 1.5]$；与键侧 `DiffVAR` 联合实现帧+词双向去噪 |
| **Gated Attention** | 仅用于因果 LLM 解码层，随机初始化易造成单层适配器梯度波动 | 偏置初始化 $b_g=+2.0$ 平滑起步；针对开放集负视频提供主动关断通路，放大正负置信度间隔 |
| **VisAttnSink (VAR)** | 硬编码 LLaMA-2 异常维度索引 + 不可微硬阈值 `tau=20` + 推理期 python 循环 | 改为可学习通道探针 + 样本内有效帧 z-score + 完全可微软概率重分配，零循环批并行 |
| **PAI** | 依赖双路前向 `CFGLogits` 解码与硬编码图像 token 区间，违背单前向红线 | 诚实降维为受其启发的单前向轻量启发式残差 `PAI-ModEq`（512 参数，**非**双前向 CFG 数学等价替代），在消融 `A3→A4` 独立验证有效性 |
| **Troika** | 依赖 `CLIP` 软提示词、外部属性/物体标签词表与破坏 `b=1` 一致性的 `BatchNorm1d` | 改用无解析器 3 原型软池化 + `LayerNorm` + **GT 时序方差自发分化损失**，零外部标注 |

---

## 5. 参考代码剖析与 `PSV-module` 精准工程接入方案

### 5.1 实查官方代码核心逻辑摘录（精简版）

1. **`qiuzh20/gated_attention` — `modeling_qwen3.py::Qwen3Attention`**（L276–365）：
```python
if self.headwise_attn_output_gate:
    query_states, gate_score = torch.split(
        query_states,
        [self.head_dim * self.num_key_value_groups, self.num_key_value_groups], dim=-1)
    gate_score = gate_score.reshape(bsz, q_len, -1, 1)
# ... SDPA softmax in fp32 ...
attn_output = torch.matmul(attn_weights, value_states).transpose(1, 2).contiguous()
if self.headwise_attn_output_gate or self.elementwise_attn_output_gate:
    attn_output = attn_output * torch.sigmoid(gate_score)  # Post-SDPA gate
attn_output = self.o_proj(attn_output.reshape(bsz, q_len, -1))
```

2. **`microsoft/unilm` — `Diff-Transformer/multihead_diffattn.py::MultiheadDiffAttn`**（L92–118）：
```python
lambda_1 = torch.exp(torch.sum(self.lambda_q1 * self.lambda_k1, dim=-1).float()).type_as(q)
lambda_2 = torch.exp(torch.sum(self.lambda_q2 * self.lambda_k2, dim=-1).float()).type_as(q)
lambda_full = lambda_1 - lambda_2 + self.lambda_init
attn_weights = attn_weights.view(bsz, self.num_heads, 2, tgt_len, src_len)
attn_weights = attn_weights[:, :, 0] - lambda_full * attn_weights[:, :, 1]
attn = self.subln(torch.matmul(attn_weights, v)) * (1 - self.lambda_init)
```

3. **`seilk/VisAttnSink` — `src/logic/logic.py::DimProspector` & `VARProcessor`**：
```python
# DimProspector: RMSNorm 异常大激活检测
rms_norm_hs = torch.abs(cls.rmsnorm(hs))
max_rms_values = torch.max(rms_values, dim=-1)[0]
indices = torch.nonzero(max_rms_values > cls.tau)[:, 1]
# VARProcessor: 回收 (1-p) 汇注意力并按非汇比例重分配
selected_attn_map[:, vis_indices] *= p
weight_budget_vis = copied_attention_map[:, vis_indices].sum(dim=1) * (1 - p)
copied_attention_map[:, vis_indices] *= 0
ratios_vis = copied_attention_map[:, im:im+pa] / copied_attention_map[:, im:im+pa].sum(dim=1, keepdim=True)
selected_attn_map[:, im:im+pa] += (weight_budget_vis + weight_budget_text).view(-1, 1) * ratios_vis
```

4. **`bighuang624/Troika` — `code/model/troika.py::Troika`**：
```python
batch_img_features = [batch_img, self.attr_disentangler(batch_img), self.obj_disentangler(batch_img)]
# CMT: Cross-Modal Traction
for layer in self.cmt:
    cmt_text_features = layer(cmt_text_features, batch_patch)
cmt_text_features = idx_text_features + self.lamda * cmt_text_features.squeeze(1)
```

5. **`LALBJ/PAI` — `attention.py::llama_new_forward`**（L86–92）：
```python
if use_attn and not use_cfg:
    attn_weights[:, :, -1, img_start_idx:img_end_idx] = (
        attn_weights[:, :, -1, img_start_idx:img_end_idx].abs() * self.alpha
        + attn_weights[:, :, -1, img_start_idx:img_end_idx]
    )
```

### 5.2 纯 PyTorch 2.2.1 完整适配模块代码（已通过 `mlvc107` CPU 实测）

> 新建独立文件 `models/sdrc_modules.py`（在克隆的模块 2 工作目录中实现，**不修改** `/data/chenyuan/videogrounding/work2/PSV-module/`）。以下核心代码已于 `mlvc107`（`torch==2.2.1+cu118`）通过参数统计、批填充不变性与全零掩码无 NaN 校验。

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def safe_mask_fill(scores: torch.Tensor, key_mask: torch.Tensor) -> torch.Tensor:
    """AMP-safe attention logit masking (key_mask: [B, K] in {0,1})."""
    m = (key_mask > 0).unsqueeze(1).unsqueeze(2)
    fill_val = -1e4 if scores.dtype == torch.float16 else -1e9
    return scores.masked_fill(~m, fill_val)


class PureRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig = x.dtype
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(orig)


class DiffVisualSinkRedist(nn.Module):
    """Differentiable, batch-padding-invariant visual sink detector & VAR redistributor."""

    def __init__(self, dims: int, beta: float = 4.0, init_tau: float = 1.5, init_keep: float = 0.5):
        super().__init__()
        self.norm = PureRMSNorm(dims, eps=1e-6)
        self.sink_probe = nn.Parameter(torch.ones(dims) / math.sqrt(dims))
        self.beta = float(beta)
        self.gamma_s = nn.Parameter(torch.tensor(2.0))
        self.tau_s = nn.Parameter(torch.tensor(float(init_tau)))
        self.eta_keep = nn.Parameter(torch.tensor(math.log(init_keep / (1.0 - init_keep))))

    def compute_sink_prob(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        orig = x.dtype
        m = (mask > 0).float()
        xf = self.norm(x).float().abs()
        w = F.softplus(self.sink_probe.float())
        r = (xf * w.view(1, 1, -1)).sum(dim=-1)  # [B, T]
        cnt = m.sum(dim=1, keepdim=True).clamp(min=1.0)
        mu = (r * m).sum(dim=1, keepdim=True) / cnt
        var = (((r - mu) * m).pow(2)).sum(dim=1, keepdim=True) / cnt
        z = (r - mu) / torch.sqrt(var + 1e-5)
        p_sink = torch.sigmoid(F.softplus(self.gamma_s.float()) * (z - self.tau_s.float())) * m
        return p_sink.to(orig)

    def redistribute(self, attn: torch.Tensor, p_sink: torch.Tensor, key_mask: torch.Tensor) -> torch.Tensor:
        orig = attn.dtype
        a = attn.float()
        m = (key_mask > 0).float().unsqueeze(1).unsqueeze(2)
        ps = p_sink.float().clamp(0.0, 0.99).unsqueeze(1).unsqueeze(2) * m
        keep = torch.sigmoid(self.eta_keep.float())
        reclaimed = (a * ps).sum(dim=-1, keepdim=True) * (1.0 - keep)
        a_kept = a * (1.0 - ps + ps * keep)
        non_sink_w = a * (1.0 - ps) * m
        denom = non_sink_w.sum(dim=-1, keepdim=True)
        fallback = m / m.sum(dim=-1, keepdim=True).clamp(min=1.0)
        ratios = torch.where(denom > 1e-6, non_sink_w / denom.clamp(min=1e-6), fallback)
        return ((a_kept + reclaimed * ratios) * m).to(orig)


class GatedMultiheadDiffAttn(nn.Module):
    """Pure-PyTorch DiffAttn + NeurIPS-2025 Post-SDPA Gating + optional DiffVAR."""

    def __init__(self, embed_dim=256, num_heads=4, depth=0, gate_mode="headwise", dropout=0.0):
        super().__init__()
        assert embed_dim % (2 * num_heads) == 0
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads // 2
        self.scaling = self.head_dim ** -0.5
        self.gate_mode = gate_mode

        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=False)

        self.lambda_init = 0.8 - 0.6 * math.exp(-0.3 * depth)
        self.lambda_q1 = nn.Parameter(torch.zeros(num_heads, self.head_dim).normal_(0.0, 0.1))
        self.lambda_k1 = nn.Parameter(torch.zeros(num_heads, self.head_dim).normal_(0.0, 0.1))
        self.lambda_q2 = nn.Parameter(torch.zeros(num_heads, self.head_dim).normal_(0.0, 0.1))
        self.lambda_k2 = nn.Parameter(torch.zeros(num_heads, self.head_dim).normal_(0.0, 0.1))

        self.subln = PureRMSNorm(2 * self.head_dim, eps=1e-5)
        self.attn_drop = nn.Dropout(dropout)

        if gate_mode == "headwise":
            self.gate_proj = nn.Linear(embed_dim, num_heads, bias=True)
            nn.init.constant_(self.gate_proj.bias, 2.0)
        elif gate_mode == "elementwise":
            self.gate_proj = nn.Linear(embed_dim, embed_dim, bias=True)
            nn.init.constant_(self.gate_proj.bias, 2.0)
        elif gate_mode == "none":
            self.gate_proj = None
        else:
            raise ValueError(f"Unsupported gate_mode: {gate_mode}")

    def forward(self, q_in, k_in, v_in, q_mask=None, k_mask=None, sink_module=None, sink_prob=None):
        orig_dtype = q_in.dtype
        B, Tq, D = q_in.shape
        Tk = k_in.shape[1]

        q = self.q_proj(q_in).view(B, Tq, 2 * self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(k_in).view(B, Tk, 2 * self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(v_in).view(B, Tk, self.num_heads, 2 * self.head_dim).transpose(1, 2)

        scores = torch.matmul(q.float() * self.scaling, k.float().transpose(-1, -2))
        if k_mask is not None:
            scores = safe_mask_fill(scores, k_mask)
            row_valid = (k_mask.sum(dim=1) > 0).view(B, 1, 1, 1)
            scores = torch.where(row_valid, scores, torch.zeros_like(scores))
        attn = F.softmax(scores, dim=-1)
        if k_mask is not None:
            attn = attn * (k_mask > 0).float().view(B, 1, 1, Tk)

        attn = attn.view(B, self.num_heads, 2, Tq, Tk)
        a1, a2 = attn[:, :, 0], attn[:, :, 1]
        if sink_module is not None and sink_prob is not None and k_mask is not None:
            a1 = sink_module.redistribute(a1, sink_prob, k_mask)
            a2 = sink_module.redistribute(a2, sink_prob, k_mask)

        l1 = torch.exp((self.lambda_q1.float() * self.lambda_k1.float()).sum(dim=-1).clamp(-4.0, 4.0))
        l2 = torch.exp((self.lambda_q2.float() * self.lambda_k2.float()).sum(dim=-1).clamp(-4.0, 4.0))
        lam = (l1 - l2 + self.lambda_init).clamp(0.0, 1.5).view(1, self.num_heads, 1, 1)

        out = torch.matmul(self.attn_drop(a1 - lam * a2), v.float())
        out = self.subln(out) * (1.0 - self.lambda_init)
        out = out.transpose(1, 2).contiguous()

        if self.gate_proj is not None:
            g = torch.sigmoid(self.gate_proj(q_in).float())
            out = out * (g.unsqueeze(-1) if self.gate_mode == "headwise" else g.view(B, Tq, self.num_heads, 2 * self.head_dim))

        out = self.out_proj(out.reshape(B, Tq, D).to(orig_dtype))
        if q_mask is not None:
            out = out * (q_mask > 0).to(orig_dtype).unsqueeze(-1)
        return out


class EventRoleDecompCMT(nn.Module):
    """Troika-inspired 3-role decomposition (ent/act/comp) + CMT with LayerNorm (no BatchNorm1d)."""

    def __init__(self, dims=256, num_heads=4, dropout=0.1, init_lambda=0.1):
        super().__init__()
        self.role_proto = nn.Parameter(torch.randn(3, dims) * 0.02)
        self.disentanglers = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(dims), nn.Linear(dims, dims // 2), nn.GELU(),
                nn.Dropout(dropout), nn.Linear(dims // 2, dims)
            )
            for _ in range(3)
        ])
        self.cmt_attn = GatedMultiheadDiffAttn(dims, num_heads=num_heads, depth=0, gate_mode="headwise", dropout=dropout)
        self.cmt_norm = nn.LayerNorm(dims)
        self.cmt_lambda = nn.Parameter(torch.full((3, dims), float(init_lambda)))
        self.contrast_mlp = nn.Sequential(nn.Linear(3, 64), nn.GELU(), nn.Linear(64, dims))
        self.gamma_role = nn.Parameter(torch.zeros(1))

    def forward(self, v_pre, q_pre, v_mask, q_mask, sink_module=None, sink_prob=None):
        B, T, D = v_pre.shape
        logits = torch.matmul(self.role_proto.float(), q_pre.float().transpose(1, 2)) / math.sqrt(D)
        qm = (q_mask > 0).unsqueeze(1)
        fill_val = -1e4 if logits.dtype == torch.float16 else -1e9
        logits = logits.masked_fill(~qm, fill_val)
        # Explicit row_valid guard for all-zero q_mask (consistent with GatedMultiheadDiffAttn)
        row_valid = (q_mask.sum(dim=1) > 0).view(B, 1, 1)
        logits = torch.where(row_valid, logits, torch.zeros_like(logits))
        attn = F.softmax(logits, dim=-1) * qm.float()
        roles_raw = torch.matmul(attn, q_pre.float()).to(q_pre.dtype)
        roles_dis = roles_raw + torch.stack([self.disentanglers[r](roles_raw[:, r]) for r in range(3)], dim=1)

        r_mask = torch.ones((B, 3), device=v_pre.device, dtype=v_mask.dtype)
        cmt_out = self.cmt_attn(roles_dis, v_pre, v_pre, q_mask=r_mask, k_mask=v_mask, sink_module=sink_module, sink_prob=sink_prob)
        roles_cal = self.cmt_norm(roles_dis + self.cmt_lambda.unsqueeze(0) * cmt_out)

        v_n = F.normalize(v_pre.float(), p=2, dim=-1)
        r_n = F.normalize(roles_cal.float(), p=2, dim=-1)
        sims = torch.matmul(v_n, r_n.transpose(1, 2))  # [B, T, 3]
        role_feats = torch.cat([sims[:, :, 1:2] - sims[:, :, 0:1], sims[:, :, 2:3], sims[:, :, 1:2]], dim=-1).to(v_pre.dtype)
        v_role_delta = self.contrast_mlp(role_feats) * roles_cal[:, 1:2, :]
        vm = (v_mask > 0).to(v_pre.dtype).unsqueeze(-1)
        return (v_pre + self.gamma_role * v_role_delta) * vm, roles_dis, roles_cal, sims


class RoleAwareAdaPooling(nn.Module):
    """Drop-in replacement for blocks.AdaPooling returning [B, 1, D] with zero-init residual."""

    def __init__(self, dims=256):
        super().__init__()
        self.att = nn.Linear(dims, 1, bias=False)
        self.role_gate = nn.Linear(3 * dims, 3)
        self.alpha_role = nn.Parameter(torch.zeros(1))

    def forward(self, x, mask, roles_cal=None):
        orig = x.dtype
        logits = self.att(x).float()
        m = (mask > 0).unsqueeze(2)
        logits = logits.masked_fill(~m, -1e9)
        row_valid = (mask.sum(dim=1) > 0).view(x.size(0), 1, 1)
        logits = torch.where(row_valid, logits, torch.zeros_like(logits))
        a = F.softmax(logits, dim=1) * m.float()
        base = torch.matmul(x.float().transpose(1, 2), a).squeeze(2).unsqueeze(1)
        if roles_cal is None:
            return base.to(orig)
        B, _, D = roles_cal.shape
        w = F.softmax(self.role_gate(roles_cal.float().reshape(B, 3 * D)), dim=-1).unsqueeze(-1)
        r_vec = (w * roles_cal.float()).sum(dim=1, keepdim=True)
        return (base + torch.tanh(self.alpha_role.float()) * r_vec).to(orig)


class PureDropPath(nn.Module):
    def __init__(self, p: float = 0.0):
        super().__init__()
        self.p = float(p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.p <= 0.0 or not self.training:
            return x
        keep = 1.0 - self.p
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        return x.div(keep) * x.new_empty(shape).bernoulli_(keep)


class SDRCDecoderLayer(nn.Module):
    """Pure-PyTorch replacement for nncore TransformerDecoderLayer (cross -> self(+DiffVAR) -> PAI-ModEq -> FFN)."""

    def __init__(self, dims=256, num_heads=4, ratio=4, gate_mode="headwise",
                 att_dropout=0.0, ffn_dropout=0.0, droppath=0.1, use_modeq=True):
        super().__init__()
        self.cross_att = GatedMultiheadDiffAttn(dims, num_heads=num_heads, depth=0, gate_mode=gate_mode, dropout=att_dropout)
        self.cross_att_norm = nn.LayerNorm(dims)
        self.self_att = GatedMultiheadDiffAttn(dims, num_heads=num_heads, depth=0, gate_mode=gate_mode, dropout=att_dropout)
        self.self_att_norm = nn.LayerNorm(dims)
        self.use_modeq = bool(use_modeq)
        if self.use_modeq:
            # Lightweight single-forward heuristic inspired by PAI (ECCV 2024); NOT dual-forward CFG
            self.alpha_vis = nn.Parameter(torch.ones(dims))
            self.beta_diff = nn.Parameter(torch.zeros(dims))
        self.ffn = nn.Sequential(
            nn.Linear(dims, dims * ratio), nn.ReLU(inplace=False),
            nn.Dropout(ffn_dropout), nn.Linear(dims * ratio, dims), nn.Dropout(ffn_dropout),
        )
        self.ffn_norm = nn.LayerNorm(dims)
        self.droppath = PureDropPath(droppath)

    def forward(self, x, mem, v_pre, q_pe=None, q_mask=None, k_mask=None, sink_module=None, sink_prob=None):
        orig = x.dtype
        q_in = x if q_pe is None else (x + q_pe)
        x = self.cross_att_norm(x + self.droppath(self.cross_att(q_in, mem, mem, q_mask=q_mask, k_mask=k_mask)))
        sq_in = x if q_pe is None else (x + q_pe)
        h = self.self_att_norm(x + self.droppath(
            self.self_att(sq_in, sq_in, x, q_mask=q_mask, k_mask=q_mask, sink_module=sink_module, sink_prob=sink_prob)
        ))
        if self.use_modeq:
            vm = (q_mask > 0).float().unsqueeze(-1)
            hf = h.float()
            h_mean = (hf * vm).sum(dim=1, keepdim=True) / vm.sum(dim=1, keepdim=True).clamp(min=1.0)
            vp = v_pre.float()
            h = ((vp + self.alpha_vis.float() * (hf - vp) + self.beta_diff.float() * (hf - h_mean)) * vm).to(orig)
        out = self.ffn_norm(h + self.droppath(self.ffn(h)))
        return out * (q_mask > 0).to(orig).unsqueeze(-1) if q_mask is not None else out


# @MODELS.register()  # register in cloned models/CausalAdapter.py; pass tem_cfg=None to avoid unused weights
class SDRCCausalAdapter(CausalAdapter):
    """Subclasses CausalAdapter; preserves EMA memories, FrontDoorEncoder, and CQAttention."""

    def __init__(self, *args, num_heads_diff=4, gate_mode="headwise", use_sink=True,
                 use_modeq=True, use_er_cmt=True, fix_hygiene=False, **kwargs):
        super().__init__(*args, **kwargs)
        D = self.hidden_dims
        self.use_sink = bool(use_sink)
        self.use_er_cmt = bool(use_er_cmt)
        self.fix_hygiene = bool(fix_hygiene)
        self.sink_module = DiffVisualSinkRedist(D) if self.use_sink else None
        self.er_cmt = EventRoleDecompCMT(D, num_heads=num_heads_diff, dropout=0.1) if self.use_er_cmt else None
        self.tem = SDRCDecoderLayer(D, num_heads=num_heads_diff, gate_mode=gate_mode, use_modeq=use_modeq)
        self.last_roles_cal = None
        self.last_aux_cache = None

    def forward(self, video_emb, query_emb, video_msk, query_msk, mode=None, return_prefusion=False):
        B, t, _ = video_emb.size()
        v_m = video_msk.to(dtype=video_emb.dtype).unsqueeze(-1)
        q_m = query_msk.to(dtype=query_emb.dtype).unsqueeze(-1)
        video_emb1 = (video_emb * v_m).clone()
        if self.use_tef:
            v_len = video_msk.sum(dim=1, keepdim=True).to(dtype=video_emb.dtype).clamp(min=1.0)
            idx = torch.arange(0, t, device=video_emb.device, dtype=video_emb.dtype).unsqueeze(0)
            tef = torch.stack((idx / v_len, (idx + 1.0) / v_len), dim=-1) * v_m
            video_emb_in = torch.cat((video_emb * v_m, tef), dim=-1)
        else:
            video_emb_in = video_emb * v_m

        v_emb = self.video_map(video_emb_in) * v_m
        q_emb = self.query_map(query_emb * q_m) * q_m
        pooled_v_mapped = self.video_map_cluster_mean(masked_mean_pool(video_emb1, video_msk))
        pooled_q_mapped = self.query_map_cluster_mean(masked_mean_pool(query_emb, query_msk))
        if mode == "train" and self.training:
            with torch.no_grad():
                v_mem = self.video_memory.squeeze(0)
                v_sim = torch.matmul(F.normalize(pooled_v_mapped, p=2, dim=1), F.normalize(v_mem, p=2, dim=1).T)
                for i, idx_m in enumerate(torch.argmax(v_sim, dim=1)):
                    v_mem[idx_m] = (v_mem[idx_m] + pooled_v_mapped[i]) / 2.0
                self.video_memory = v_mem.unsqueeze(0)
                q_mem = self.query_memory.squeeze(0)
                q_sim = torch.matmul(F.normalize(pooled_q_mapped, p=2, dim=1), F.normalize(q_mem, p=2, dim=1).T)
                for i, idx_m in enumerate(torch.argmax(q_sim, dim=1)):
                    q_mem[idx_m] = (q_mem[idx_m] + pooled_q_mapped[i]) / 2.0
                self.query_memory = q_mem.unsqueeze(0)

        v_pre = self.video_front_door_encoder(v_emb, self.video_memory, video_msk)
        q_pre = self.query_front_door_encoder(q_emb, self.query_memory, query_msk)
        p_sink = self.sink_module.compute_sink_prob(v_pre, video_msk) if self.sink_module is not None else None
        if self.er_cmt is not None:
            v_aug, roles_dis, roles_cal, role_sims = self.er_cmt(
                v_pre, q_pre, video_msk, query_msk, sink_module=self.sink_module, sink_prob=p_sink
            )
            r_msk = torch.ones((B, 3), device=query_msk.device, dtype=query_msk.dtype)
            q_cat = torch.cat([q_pre, roles_cal], dim=1)
            q_cat_msk = torch.cat([query_msk, r_msk], dim=1)
        else:
            v_aug, roles_dis, roles_cal, role_sims = v_pre, None, None, None
            q_cat, q_cat_msk = q_pre, query_msk

        # CRITICAL FIX: populate last_roles_cal on ALL positive calls (train/val/test); skip ONLY NCPS mode=None
        if mode is not None:
            self.last_roles_cal = roles_cal
        if mode == "train":
            self.last_aux_cache = dict(
                roles_dis=roles_dis, roles_cal=roles_cal, role_sims=role_sims,
                p_sink=p_sink, video_msk=video_msk,
            )

        fused = self.cq_attention(v_aug, q_cat, c_mask=video_msk, q_mask=q_cat_msk)
        v_pe = self.pos(fused, mask=video_msk) * v_m
        v_fused = self.tem(
            fused, q_cat, v_pre=v_pre, q_pe=v_pe, q_mask=video_msk, k_mask=q_cat_msk,
            sink_module=self.sink_module, sink_prob=p_sink,
        ) * v_m
        if return_prefusion:
            return v_fused, q_pre, v_pre, q_pre
        return v_fused, q_pre


def compute_sdrc_aux_loss(aux, data, w_orth=0.05, w_role=0.05, w_sink=0.01,
                          delta1=0.10, delta2=0.05, kappa=5.0, rho0=0.10):
    """Positive-only FP32 auxiliary loss; skips no_answer and ActivityNet end<=start anomalous windows."""
    v_msk = (aux["video_msk"] > 0)
    B, T = v_msk.shape
    device = v_msk.device
    has_answer = _get_has_answer(data, B, device)
    zero = v_msk.float().sum() * 0.0
    if aux["roles_dis"] is not None:
        zero = zero + aux["roles_dis"].float().sum() * 0.0
    if aux["p_sink"] is not None:
        zero = zero + aux["p_sink"].float().sum() * 0.0
    loss_orth, loss_role, loss_sink = zero, zero, zero

    with _fp32_autocast_guard(v_msk):
        if w_orth > 0.0 and aux["roles_dis"] is not None and has_answer.any():
            q_ent = aux["roles_dis"][has_answer, 0].float()
            q_act = aux["roles_dis"][has_answer, 1].float()
            loss_orth = (F.cosine_similarity(q_ent, q_act, dim=-1, eps=1e-6).pow(2)).mean()
        if w_sink > 0.0 and aux["p_sink"] is not None and has_answer.any():
            ps = aux["p_sink"][has_answer].float()
            vm = v_msk[has_answer].float()
            p_mean = (ps * vm).sum(dim=1) / vm.sum(dim=1).clamp(min=1.0)
            loss_sink = (p_mean - rho0).pow(2).mean()
        if w_role > 0.0 and aux["role_sims"] is not None and "boundary" in data and has_answer.any():
            sims = aux["role_sims"].float()  # [B, T, 3]
            bnd, fps = data["boundary"], data["fps"]
            t_idx = torch.arange(T, device=device, dtype=torch.float32)
            t0, t1 = t_idx, t_idx + 1.0
            role_terms = []
            for i in range(B):
                if not bool(has_answer[i].item()):
                    continue
                bi = bnd[i]
                fin = torch.isfinite(bi).all(dim=-1)
                if not bool(fin.any().item()):
                    continue
                fi = float(fps[i].item()) if torch.is_tensor(fps[i]) else float(fps[i])
                gt = bi[fin].float() * fi
                # Skip ActivityNet's 4 anomalous intervals with end <= start
                good = gt[:, 1] > gt[:, 0]
                if not bool(good.any().item()):
                    continue
                gt = gt[good]
                in_gt = ((t1.unsqueeze(0) > gt[:, 0:1]) & (t0.unsqueeze(0) < gt[:, 1:2])).any(dim=0) & v_msk[i]
                out_gt = (~in_gt) & v_msk[i]
                if not (bool(in_gt.any().item()) and bool(out_gt.any().item())):
                    continue
                d_ent = sims[i, in_gt, 0].mean() - sims[i, out_gt, 0].mean()
                d_act = sims[i, in_gt, 1].mean() - sims[i, out_gt, 1].mean()
                role_terms.append(
                    F.softplus(kappa * (delta1 - d_act)) + F.softplus(kappa * (delta2 - (d_act - d_ent)))
                )
            if role_terms:
                loss_role = torch.stack(role_terms).mean()
    total = w_orth * loss_orth + w_role * loss_role + w_sink * loss_sink
    return total, dict(loss_orth=loss_orth, loss_role_sep=loss_role, loss_sink=loss_sink)

# BundleLoss hook (in cloned models/loss.py):
# def loss_sdrc_aux(self, data, output):
#     if "sdrc_aux" in data and data["sdrc_aux"] is not None:
#         total, parts = compute_sdrc_aux_loss(data["sdrc_aux"], data, **self.sdrc_loss_cfg)
#         output["loss_sdrc_aux"] = total
#         output.update({f"diag_{k}": v.detach() for k, v in parts.items()})
#     return output
```

> **实测核验（`mlvc107` CPU，`torch==2.2.1+cu118`）**：以上 `SDRCDecoderLayer`、`SDRCCausalAdapter`（配合 `tem_cfg=None` 避免冗余权重）、`RoleAwareAdaPooling`、`EventRoleDecompCMT`（含 `row_valid` 保护）与 `compute_sdrc_aux_loss` 已联合通过冒烟校验：
> - `mode="train"` → `mode=None`（NCPS 负分支）：`video_memory`/`query_memory` EMA、`last_roles_cal`、`last_aux_cache` 逐位 `torch.equal`；
> - `mode="test"`：`last_roles_cal` 非空且激活 `RoleAwareAdaPooling`（测试 `alpha_role=0.5` 时相对纯 `AdaPooling` 输出差异 `diff=1.0722`）；
> - `no_answer=True` 与 `end==start` 异常 GT 窗安全跳过（全 `no_answer` 返回精确 `0.0`）；
> - 全零 `q_mask` 前向+反传所有参数梯度严格 `isfinite()`。

### 5.3 `PSV-module` 精准 Hook 点与最小侵入改动清单

| 原文件与位置 | 原逻辑 | 克隆工作目录中的精确接入改动（`SDRC-Adapter`） | 接口兼容性 |
| :--- | :--- | :--- | :--- |
| `models/CausalAdapter.py:158-302` (`CausalAdapter`) | L292–293 `FrontDoorEncoder` → L295 `cq_attention` → L297 `pos` → L298 `tem` → L302 返回 `(v_fused, q_pre)` | 新增注册类 `SDRCCausalAdapter(CausalAdapter)`（通过 `cfg.model.adapter_cfg.type='SDRCCausalAdapter'` 切换，`tem_cfg=None`），保留 `video_map`, `query_map`, `video_memory`/`query_memory`, `FrontDoorEncoder`, `cq_attention`；在 L293 与 L295 间插入 `DiffVisualSinkRedist` + `EventRoleDecompCMT`，将 L298 `self.tem` 替换为 `SDRCDecoderLayer`（`GatedDiffCrossAttn` + `GatedDiffSelfAttn(+DiffVAR)` + `PAI-ModEq` + `FFN`）。**关键修正**：`self.last_roles_cal` 在**所有正分支调用（`mode is not None`，含 `train`/`val`/`test`）**下均写入（避免推理期静默回退至普通 `AdaPooling`！）；`self.last_aux_cache` 仅在 `mode == "train"` 写入；`mode=None`（NCPS 负分支）绝不覆盖两者、绝不更新 EMA。 | 返回签名仍为 `(v_fused, q_pre)`；`semantic_head` 零改动。 |
| `models/CausalAdapter.py:112-120, 145` | `CrossAttention` 忽略 `attention_mask`；`self_attn1` 输出被丢弃 | 保留为独立配置开关 `fix_hygiene=False`（默认关，避免混淆模块 2 收益归因），单独做卫生消融。 | 零默认行为漂移。 |
| `models/blocks.py:78-87` (`AdaPooling`) | 单线性打分池化 `[B, Lq, 256] -> [B, 1, 256]` | 新增注册 `RoleAwareAdaPooling`（通过 `cfg.model.pooling_cfg.type='RoleAwareAdaPooling'` 切换）。 | `roles_cal=None` 时退化为原 `AdaPooling`。 |
| `models/new_vtg.py:125, 159, 181, 237, 248` (`NewVTG`) | L125 正分支调用 `adapter(..., mode=mode)`；L159/L181 负分支调用 `adapter(..., mode=None)`；L237 `self.pooling(...)` | L125 之前清零 `self.adapter.last_roles_cal=None` 与 `self.adapter.last_aux_cache=None`；L237 若 `pooling` 为 `RoleAwareAdaPooling` 则传入正分支 `self.adapter.last_roles_cal`（`train`/`val`/`test` 均非空！）；L248 前将正分支 `last_aux_cache` 注入 `data["sdrc_aux"]`。**L224–225 `_run_pyramid_class_only` 与 `coord_head` 完全不动！** | 严格保留 `single_forward_per_batch=true`。 |
| `models/loss.py:73-250` (`BundleLoss`) | `loss_cls + loss_reg + loss_sal + loss_neg + loss_peak` | 在 `BundleLoss.forward` 末尾新增可选 `loss_sdrc_aux(data, output)`，调用 `compute_sdrc_aux_loss`（跳过 `no_answer` 与 ActivityNet 中 `end <= start` 的异常 GT 窗）。 | 旧配置无 `sdrc_aux` 时完全恒等。 |

### 5.4 双数据集张量形状追踪（含训练期 NCPS `3×` adapter 调用）

*(注：以下帧长上限均已于 `mlvc107` 特征目录与标注 JSONL 实测核对：`Charades` 特征 `9,848` 个文件抽样 `1,095` 得 `T min=3 / med=30 / p99=52.1 / max=123` 帧；`ActivityNet` `train` 标注 `dur max=344.46s` 对应 `fps=0.5` 下 `≈172.2` 帧，特征 `14,883` 个文件抽样 `1,064` 得 `T min=2 / med=59 / p99=118 / max=154` 帧，取 `T≤180` 为安全帧数上界。)*

| 阶段 / 张量 | Charades-STA-RF (`fps=1`, `strides=(1,2,4,8)`, `K=256`, `B=64`) | ActivityNet-RF (`fps=0.5`, `strides=(1,2,4,8,16)`, `K=64`, `B=64`) |
| :--- | :--- | :--- |
| 输入 `video` / `query` | `[64, T≤123, 768]` / `[64, Lq≤19, 4096]`（实测中位 `T=30, Lq=13`, `p99 T≈53`） | `[64, T≤180, 768]` / `[64, Lq≤45, 4096]`（实测中位 `T=59, Lq=20`, `p99 T=118`, `max dur 344.46s≈172 帧`） |
| `v_pre` / `q_pre` | `[64, T, 256]` / `[64, Lq, 256]` | `[64, T, 256]` / `[64, Lq, 256]` |
| `p_sink` | `[64, T]` | `[64, T]` |
| `roles_dis`, `roles_cal` | `[64, 3, 256]` | `[64, 3, 256]` |
| `q_cat = [q_pre; roles_cal]` | `[64, Lq+3, 256]`（`≤22`） | `[64, Lq+3, 256]`（`≤48`） |
| `GatedDiffCrossAttn` 权重 | `[64, 4, 2, T, Lq+3]` | `[64, 4, 2, T, Lq+3]` |
| `GatedDiffSelfAttn` 权重 | `[64, 4, 2, T, T]`（与基线 8 头 `[64,8,T,T]` **同大小**！） | `[64, 4, 2, T, T]`（`T=180` 单次 FP32 仅 `66.4 MB`） |
| `video_emb`（正 / `shift` / `hard`） | 各 `[64, T, 256]`（共 `3×` 调用） | 各 `[64, T, 256]`（共 `3×` 调用） |
| `query_pool` | `[64, 1, 256]` | `[64, 1, 256]` |
| `pymid` 各层长度（例 `T=64` / `T=128`） | `[64, 32, 16, 8]` | `[128, 64, 32, 16, 8]` |

### 5.5 五条红线显式核验清单

- [x] **红线 1（严格单前向）**：推理 `mode="test"` 仅执行 1 次 `adapter`、1 次 `pyramid`、1 次 `semantic_head`；`forward_count.json` 必须满足 `single_forward_per_batch=true`。
- [x] **红线 2（零测试集泄漏）**：`SDRC-Adapter` 全程仅在 `train_sub` / `full_train` 上训练，消融与停机门控仅看 `dev_rf`，`semantic_head` 6 维 LR 与 $\theta=\log(1/\mu_{\text{dev}})$ 仅在 `dev_rf` 拟合。
- [x] **红线 3（NCPS 梯度隔离与 `3×` 调用安全）**：`_run_pyramid_class_only` 原样保留，`loss_peak` 对 `coord_head` 与 `coef` 梯度严格为 `0.0`；`shift_v` / `hard_v` 调用 `adapter(..., mode=None)` 时不更新 `video_memory`/`query_memory` EMA、不覆盖 `last_aux_cache` 与 `last_roles_cal`；正分支（`mode is not None`）均写入 `last_roles_cal` 以确保训练/验证/测试一致，辅助损失仅在正分支 `mode="train"` 计算。
- [x] **红线 4（双数据集统一 + 批填充不变）**：完全统一代码同时支持 Charades（`fps=1, strides=(1,2,4,8), K=256`）与 ActivityNet（`fps=0.5, strides=(1,2,4,8,16), K=64`）；零 `BatchNorm1d`，`mlvc107` CPU 实测 `B=1` vs 填充 `B=2` 最大误差 `≤ 8.34e-7`，填充区输出恒为 `0.0`。
- [x] **红线 5（环境与只读保护）**：纯 PyTorch 2.2.1+cu118（`torch`, `torch.nn`, `F`），零 `einops`/`flash-attn`/`timm`/`transformers`；所有新增代码写入独立克隆目录，**`/data/chenyuan/videogrounding/work2/PSV-module/` 零修改**。

---

## 6. 实验协议、消融矩阵、预期收益与风险预案

### 6.1 实测参数量、FLOPs 与 24 GB GPU 显存预算（含训练期 `3×` adapter 调用）

*(注：模块参数量已于 `mlvc107` 实测；`max_abs_diff` 为 `B=1` 未填充 vs `B=2` 填充误差)*

| 组件 | 参数量 | `max_abs_diff`（实测） | 说明 |
| :--- | :---: | :---: | :--- |
| `DiffVisualSinkRedist` | `515` | `8.94e-08` | 通道探针 + `RMSNorm(256)` + `γ_s, τ_s, η_keep` |
| `GatedMultiheadDiffAttn ×2`（`H=4, d_h=32`） | `527,496`（净增 **`+1,160`**） | 交叉 `8.34e-07` / 自 `7.75e-07` | 替换原 `tem` 两个 MHA（`526,336`） |
| `PAI-ModEq`（`α_vis, β_diff`） | `512` | `0.0`（初始） | 零初始化对比均值转向 |
| `EventRoleDecompCMT` | `481,989` | `0.0`（初始 `γ_role=0`） | 3 原型 + 3 `LayerNorm` 解耦器 + 共享 CMT |
| `RoleAwareAdaPooling` | `2,564`（净增 **`+2,308`**） | `1.19e-07` | 替换原 `AdaPooling`（`256`） |
| **模型总参数量（净增量）** | **Charades: `6,560,100` (`+486,484`, `+8.01%`)**<br>**ANet: `7,087,461` (`+486,484`, `+7.37%`)** | 填充区 `0.0` | **零**额外视觉/文本骨干加载 |

**24 GB GPU（TITAN RTX / RTX 3090）训练峰值显存估算（`B=64`, FP32, 含 `3×` adapter 反传激活）**：
- `GatedDiffSelfAttn` 注意力矩阵（`[64, 4, 2, T, T]`，FP32，公式 `2048 × T²` 字节）：
  - Charades：常见 `T_pad=64` 单次 `8.4 MB`（`p99≈53` 帧）；`T_pad=96` 单次 `18.9 MB`（`3×` 前向 + 激活保留 `≈ 0.11 GB`）；抽样最坏 `T_pad=123` 单次 `31.0 MB`（`3× ≈ 0.19 GB`）；
  - ActivityNet：`p99=118` 帧（单次 `28.5 MB`）；典型 `T_pad=128` 单次 `33.6 MB`（`3× ≈ 0.20 GB`）；最坏 `dur=344.46s @ 0.5 fps ≈ 172` 帧（取 `T_pad=180` 帧安全上界）：单次 `66.4 MB`，`3×` 前向 `≈ 0.40 GB`（若改用 `num_heads=8, d_h=16` 消融则翻倍至 `~0.80 GB`）。
- 叠加模型权重、AdamW 状态、特征缓存与金字塔头，预计**峰值显存 `Charades ~2–4 GB` / `ActivityNet ~3–6 GB`**，充裕容纳于单张 24 GB GPU；单次前向额外 FLOPs 估算 `< +0.15 GFLOPs/batch`（相比原 `video_map`/`query_map` `4096->256` 投影开销极小）。

### 6.2 自动化单元测试清单（`tests/test_sdrc.py`，训练前必过）

| 用例 | 断言内容 | 通过阈值 |
| :--- | :--- | :--- |
| **T1** 纯净导入检查 | 导入 `sdrc_modules` 前后 `sys.modules` 不含 `einops`, `flash_attn`, `timm`, `transformers` | 严格不含 |
| **T2** 批填充不变性 | `eval()` 模式下 `B=1`（`T=31,Lq=13`）vs `B=2` 填充（`T=64,Lq=20`） | `max_abs_diff < 1e-5`，填充帧输出 `== 0.0` |
| **T3** 极端掩码与异常 GT | 全零 `v_mask`/`q_mask` 样本（验证 `EventRoleDecompCMT` `row_valid` 保护）+ ActivityNet 4 类 `end <= start` 反序/零长窗输入 `compute_sdrc_aux_loss` | 前向输出与全部参数梯度 `isfinite()`；全 `no_answer` 返回精确 `0.0` |
| **T4** FP16 AMP 安全性 | `torch.cuda.amp.autocast(dtype=torch.float16)` 前向+反传 10 步 | 零 `NaN/Inf`，`loss` 正常下降 |
| **T5** NCPS 梯度隔离与非污染 | (a) 仅对 `loss_peak` 反传，`coord_head` 与 `coef` 梯度范数；(b) `mode=None` 调用后 EMA `video_memory`/`query_memory`、`last_roles_cal` 与 `last_aux_cache` | (a) 严格 `== 0.0`；(b) 逐位 `torch.equal` |
| **T6** 单前向评测校验 | 跑完 `r01_eval_integrated.py` 检查 `forward_count.json` | `single_forward_per_batch == true` |
| **T7** 训练-推理角色池化一致性 | `mode="test"`（与 `mode="val"`）下断言 `adapter.last_roles_cal is not None` 且 `RoleAwareAdaPooling` 实际使用 `last_roles_cal`（`alpha_role != 0` 时与 `roles_cal=None` 输出显著不同） | `last_roles_cal` 非空且与返回张量一致，输出差异 `> 1e-4`（非静默回退） |

### 6.3 渐进式 `dev_rf` 消融矩阵与 Stop/Go 门控

所有消融统一在 `dev_rf` 上使用 `s7` 快速筛选（沿用 PSV 训练超参：`AdamW lr=2.5e-4, wd=1e-4, epochs=50, step=[30], warmup=500, bs=64`）：

| 编号 | 配置变更 | 核心验证问题 |
| :---: | :--- | :--- |
| **A0** | PSV 统一基线（复现核对） | 锚定 `dev_rf` 的 `mean_pos_IoU`, `μ_dev`, `R1@0.5/0.7`, `AUROC` |
| **A1** | `A0` + 仅 `GatedAttn`（无 Diff，无 Sink，无 ER） | 单独量化 NeurIPS 2025 Best Paper 门控在 VTG 正负样本上的独立贡献 |
| **A2** | `A1` + `DiffAttn`（`H=4, d_h=32`） | 验证双 Softmax 差分消噪相比普通门控是否进一步提升 `R1@0.7` |
| **A3** | `A2` + `DiffVisualSinkRedist` | 验证可微视觉汇重分配对长视频静态背景的抑制效应（重点看 ActivityNet） |
| **A4** | `A3` + `PAI-ModEq` | 独立检验受 `PAI` 启发的单前向轻量启发式残差（非双前向 CFG）是否增益起止边界 |
| **A5** | `A4` + `ER-Decomp + CMT + RoleAwareAdaPooling`（无辅助损失） | 验证结构性 3 角色分解与牵引本身带来的增益 |
| **A6** | `A5` + `L_orth (0.05) + L_role_sep (0.05) + L_sink (0.01)` | **完整 `SDRC-Adapter`**：验证时序自发角色分化损失是否消除角色坍缩 |
| **A7** | 敏感性微消融：(a) `headwise` vs `elementwise` 门控；(b) `H=4` vs `H=8`；(c) `fix_hygiene=True` | 确认最优轻量配置，排除实现细节干扰 |

- **Stop/Go 门控（`dev_rf` 判定，零测试集窥视）**：
  - **Go**：相对 `A0`，ActivityNet 或 Charades 的 `dev_rf` **`mean_pos_IoU` ≥ `+0.008` 或 `R1@0.7` ≥ `+0.8%`**，且 **`AUROC` 不下降超过 `0.002`** → 进入正式 5 种子协议；
  - **Pivot**：若 `A6` 优于 `A0` 但弱于 `A4`/`A5` → 按 `dev_rf` 精简保留有效子组件（严禁强行堆叠无效组件！）。

### 6.4 正式评测协议（`s7` → 5-seed）

1. 在 `s7` 筛选通过后，使用完全相同的超参运行 **5 个随机种子（`s7` + 4 个固定种子）**，分别覆盖 **Charades-STA-RF** 与 **ActivityNet-RF**；
2. 每个种子严格走完 PSV 统一流水线：主干 50 epoch → 冻结并复用/验证 `NCPSSemanticHead`（仅 `train_sub` 正样本拟合）→ 在 `dev_rf` 上重新拟合 6 维逻辑回归校准参数与期望得分阈值 $\theta = \log(1/\mu_{\text{dev}})$ → **单检查点单前向**评估测试集，同步汇报 **5-seed mean ± std** 及 `s7` 结果，并核查 `forward_count.json` 与 `n_pos_rej / n_neg_acc` 变化。

### 6.5 预期收益区间（审慎估计）

| 数据集 | 主要定位指标（纯主干 / 统一） | 预期提升（5-seed mean） | 机制来源 |
| :--- | :--- | :---: | :--- |
| **ActivityNet-RF**（主战场，长视频多背景） | `R1@0.7` (`57.96`) / `PosIoU` (`22.18`) / `mIoU` (`66.72`) / `Acc` (`91.76`) | `R1@0.7`: **`+0.8 ~ +2.0`**<br>`mIoU`: **`+0.7 ~ +1.8`**<br>`Acc`: **`+0.2 ~ +0.7`**<br>`AUROC`: **`+0.001 ~ +0.004`** | `DiffVAR` 与 `PAI-ModEq` 显著缓解长视频静态背景汇；`ER-Decomp` 拆分 20+ 词复合描述；`μ_dev` 上升自然降低 $\theta=0.7986$ 回收误拒正样本。 |
| **Charades-STA-RF**（室内短视频） | `R1@0.7` (`65.99`) / `PosIoU` (`24.87`) / `mIoU` (`70.24`) / `Acc` (`86.72`) | `R1@0.7`: **`+0.5 ~ +1.5`**<br>`mIoU`: **`+0.5 ~ +1.4`**<br>`Acc`: **`+0.2 ~ +0.6`**<br>`AUROC`: **`+0.001 ~ +0.003`** | 室内场景背景高度重复（墙/门/桌），差分注意力与角色对比 `s_act - s_ent` 直接拉开动作与静止帧差异。 |

### 6.6 风险预案与失败回退（坚决规避 P2 Round 1–6 陷阱）

> **明确禁令**：若正向定位提升未达预期，**绝不**退回到 P2 Round 1–6 已验证失败的冻结后处理边界微调（±5%/10%/20% 启发式扩缩窗）。所有回退均在表征学习与训练期机制内部完成。

| 风险 / 失败模式 | 可观测诊断信号（`dev_rf` / 训练日志） | 预设回退方案 |
| :--- | :--- | :--- |
| **1. 短查询差分过抵消**（Charades `Lq=9`） | `λ` 收敛至上限 `1.5`，`loss_cls` 震荡高于基线 | 将 $\lambda$ 截断上限由 `1.5` 收紧至 `0.8`，或交叉注意力仅开启 `GatedAttn`（保留差分于视频自注意力 `A3`）。 |
| **2. 视觉汇探针误吸 TEF 边界帧**（`t=0`/`T-1`） | 可视化 `p_sink` 集中于视频首尾 1 帧而非静态背景 | 令 `DiffVisualSinkRedist` 在**去掉 TEF 的 `v_pre` 主体通道**（或加边界掩码剔除首尾各 1 帧）上计算 `p_sink`，或调低 `λ_sink` / 固定 `ρ=0.7`。 |
| **3. 角色坍缩**（3 个角色余弦相似度 `>0.95`） | 日志中 `L_orth` 不下降或 `q_ent/q_act` 相似度趋近 `1` | 适度上调 `λ_orth`（`0.05 -> 0.10`）与 `λ_role`（`0.05 -> 0.10`），并对 3 个 `Disentangler` 使用正交初始化 + 更强 Dropout（`0.3`）。 |
| **4. ActivityNet 异常 GT 窗干扰**（`train_sub` 中 4 条 `end <= start`） | `L_role_sep` 出现异常大值或空 `I_i`/`O_i` | 在 `loss_role_sep` 中显式跳过 `end <= start` 或 `|I_i| == 0` 或 `|O_i| == 0` 的样本，并在 T3 单元测试中强制覆盖。 |
| **5. 参数微增导致轻微过拟合**（Charades `4,802` 视频） | `train loss` 显著低于 `A0` 但 `dev_rf` `R1@0.7` 反降 | 共享 1 个 `Disentangler` 主干 + 轻量角色低秩 Adapter（bottleneck `64`），参数净增可压缩至 `< 0.15M`；或直接取精简版 `A3`/`A4`（仅净增 `< 2.5K` 参数！）。 |
| **6. 校准后阈值 `θ` 波动放大误拒/误收** | `μ_dev` 上升但 `FPR` 意外升高 | 在 `dev_rf` 固定核验匹配 FPR 下的 `mIoU`/`Acc` 净增益，确保收益源自**定位与排序本质提升**而非单一阈值偏移。 |
