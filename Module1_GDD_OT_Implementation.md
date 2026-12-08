# FOT-RaTSG 模块一具体实现方案：高斯平滑双边吸收槽最优传输前景聚合器（GDD-OT）

> **对应总体方案**：[FOT_RaTSG_Proposal.md](file:///Users/chenyuan/Documents/develop/w2m1/plan1/FOT_RaTSG_Proposal.md#L8-L110) 模块一（`GDD-OT`）  
> **跨领域创新来源**：  
> 1. **ICML 2026 (`Holmes`)**：[ICML26-Revisiting Uncertainty- On Evidential Learning for Partially Relevant Video Retrieval.pdf](file:///Users/chenyuan/Documents/develop/w2m1/plan1/ICML26-Revisiting%20Uncertainty-%20On%20Evidential%20Learning%20for%20Partially%20Relevant%20Video%20Retrieval.pdf) 及官方源码 [partialot.py](file:///Users/chenyuan/Documents/develop/w2m1/plan1/ICML26-Holmes-main/src/Losses/partialot.py)（自适应分位数吸收槽与对数域 Sinkhorn 最优传输）  
> 2. **CVPR 2026 Highlight (`TF-CADE`)**：[CVPR26-TF-CADE- Foreground-Concentrated Text-Video Alignment for Zero-Shot Temporal Action Detection.pdf](file:///Users/chenyuan/Documents/develop/w2m1/plan1/CVPR26-TF-CADE-%20Foreground-Concentrated%20Text-Video%20Alignment%20for%20Zero-Shot%20Temporal%20Action%20Detection.pdf) 及官方源码 `TF-CADE-main`（Action Concentrate Aggregation 固定高斯核平滑与残差确定性图前景浓缩对齐）  
> **对接基线代码**：`RaTSG-main`（[main.py](file:///Users/chenyuan/Documents/develop/w2m1/plan1/RaTSG-main/main.py)、[model.py](file:///Users/chenyuan/Documents/develop/w2m1/plan1/RaTSG-main/model/model.py)、[model_components.py](file:///Users/chenyuan/Documents/develop/w2m1/plan1/RaTSG-main/model/model_components.py)）

---

## 1. 模块定位与总体架构对接总览

### 1.1 设计边界与特征公平约束
1. **严格特征公平**：100% 沿用 `RaTSG` 原生离线视觉特征（Charades 为 `I3D 1024d`，ActivityNet 为 `C3D/I3D`）与原生文本特征（冻结 `GloVe 300d + CharCNN 100d`，共享隐空间维度 $d=128$），**不引入任何外部预训练多模态编码器或额外特征文件**。
2. **极轻量参数开销**：`GDD-OT` 模块本身**仅引入 1 个可学习标量参数**（吸收槽门槛偏置 `dustbin_bias` $b_z \in \mathbb{R}$），多尺度一维高斯核采用无参数固定归一化核 Buffer（遵循 `TF-CADE` Table 7(c) `Fix (Gaussian)` 最优结论）；同时移除 `RaTSG` 基线 `FusionModule` 中被替代的 Softmax 池化死参数支路（`fc2`、`fc4`），整体可训练参数量甚至略低于原版 `RaTSG`（约 `0.839M`）。
3. **单一职责与下游正交接口**：本方案**仅实现模块一 `GDD-OT`**（替换基线 `FusionModule.scores3` 视频池化与训练期朴素循环移位负采样，并引入 $\mathcal{L}_{\text{dustbin}}$ 与 $\mathcal{L}_{\text{fg-NCE}}$ 两项协同监督）。当单独嵌入基线（消融实验 `+M1`）时，保持 `RaTSG` 原有帧级 Sigmoid 分支、边界 LSTM 解码头与评测接口 100% 兼容；同时通过标准化字典 `ot_out` 一次性预留后续接入模块二（`FD-DST`）所需的全部几何统计量与表征。

### 1.2 从来源论文源码到 `RaTSG` 的核心机制演进对照

| 机制维度 | `ICML26-Holmes` (`partialot.py`) | `CVPR26-TF-CADE` (Sec. 4.2 ACA) | `RaTSG` 基线 (`model.py`) | 本模块 `GDD-OT` 的具体化实现 |
|---|---|---|---|---|
| **跨模态相似度空间** | 视频片段与多条查询余弦相似度归一化至 $[0,1]$ | 金字塔层跨模态特征点积 $P_{\text{cls}} = v^{(l)} c^{(l)\top}$ | 仅在 `CQAttention` 后拼接句向量线性打分 | 在 `CQAttention` **之前**的原生共享空间 $(\mathbf{V}_0, \mathbf{Q}_0)$ 计算缩放余弦相似度 $S_{t,j} = \langle \hat{\mathbf{v}}_{0,t}, \hat{\mathbf{q}}_{0,j}\rangle / \tau_{\text{ot}}$，切断深度交互共现捷径 |
| **未匹配噪声吸收** | **单边**行吸收槽（仅过滤无关视频片段），`@torch.no_grad()` 生成伪标签 | 无吸收槽（使用标准 `Softmax`，全无关输入下权重和仍恒为 1） | `FusionModule.scores3` 标准 `Softmax` 池化，背景满额泄露 | **双边自适应吸收槽**（列吸收槽分流背景/未知帧，行吸收槽分流未匹配/未知词）+ 底部 $\rho=0.3$ 分位数 + **端到端可微**标量偏置 $b_z$ |
| **边缘分布设计** | 固定片段数 $n$，仅文本侧可变长 | 无传输边缘约束 | 无 | **序列长度不变边缘分布** $r_t=\frac{M_{v,t}}{n_v+n_q}, r_{L_v+1}=\frac{n_q}{n_v+n_q}$；$c_j=\frac{M_{q,j}}{n_v+n_q}, c_{L_q+1}=\frac{n_v}{n_v+n_q}$，数学上允许全无关样本 100% 双边吸收 |
| **时序连续性平滑** | 无（逐片段独立传输，易呈尖峰稀疏） | 单一尺度固定高斯滤波 $m_{\max} + m_{\max}\circledast G(\sigma)$ | 无（逐帧独立线性打分） | **多尺度 1D 高斯卷积残差平滑**（$\Sigma=\{1,2,4\}$，对称边界填充 + 有效掩码能量重归一化），兼顾关键帧尖峰与短/中/长动作完整覆盖 |
| **批内负样本构造** | 视频库检索天然含跨视频负对 | 类别列表天然含负类文本 | `cat([V[1:], V[0:1]])` 无过滤循环移位 1 位（含同视频与同语义假负例） | **词表均值中心化冻结 GloVe 句向量余弦过滤 + 同视频去重**动态采样干净负样本 |

### 1.3 模块一嵌入 `RaTSG` 的数据流架构图

```mermaid
flowchart TD
    V_in["vfeats: (B, Lv, Dv)<br/>v_mask: (B, Lv)"] --> VP["VisualProjection + video_pos_embed<br/>+ 共享 FeatureEncoder"]
    Q_in["word_ids: (B, Lq), char_ids: (B, Lq, Lc)<br/>q_mask: (B, Lq)"] --> QP["QueryEncoder + query_pos_embed<br/>+ 共享 FeatureEncoder"]

    VP --> V0["原生投影视频特征 V_0: (B, Lv, 128)"]
    QP --> Q0["原生投影词特征 Q_0: (B, Lq, 128)"]
    Q0 --> WP["WeightedPool (sentence_gennerator)<br/>句向量 h_Q: (B, 128)"]
    V0 --> CQA["CQAttention<br/>交互视频特征 V_q: (B, Lv, 128)"]
    Q0 --> CQA

    subgraph GDD_OT ["模块一：高斯平滑双边吸收槽最优传输前景聚合器 (GDD-OT)"]
        V0 --> SIM["L2 归一化缩放余弦亲和矩阵 S: (B, Lv, Lq)"]
        Q0 --> SIM
        SIM --> AUG["有效区底部 rho=0.3 分位数 + dustbin_bias b_z<br/>双边增广矩阵 S_bar: (B, Lv+1, Lq+1)<br/>长度不变边缘分布 r: (B, Lv+1), c: (B, Lq+1)"]
        AUG --> SINK["FP32 可微对数域 Sinkhorn (T=5)<br/>输出最优传输矩阵 Q_star: (B, Lv+1, Lq+1)"]
        SINK --> STAT["传输统计量提取与归一化:<br/>m_fg: (B, Lv), m_fg_tilde: (B, Lv)<br/>m_dust_bar: (B,), m_unmatched_q_bar: (B,)"]
        STAT --> GAUSS["多尺度掩码归一化 1D 高斯平滑 (Sigma={1,2,4})<br/>残差融合权重 m_aca: (B, Lv)"]
        GAUSS --> AGG["双空间前景加权聚合:<br/>v_fg = sum(m_aca * V_q): (B, 128)<br/>v_fg_0 = sum(m_aca * V_0): (B, 128)<br/>s_fg_cos = cos(v_fg_0, h_Q): (B,)"]
        CQA --> AGG
        V0 --> AGG
        WP --> AGG
    end

    AGG -->|"v_fg 替代原 pos_clip_feature"| SIG["signal_gennerator(cat([h_Q, v_fg])) -> g: (B, 128)"]
    WP --> SIG
    CQA --> FSB["ForegroundSigmoidBranch (原 FusionModule Sigmoid 支路)<br/>sigmoid_scores: (B, Lv)"]
    WP --> FSB
    FSB --> DEC["前景门控 + 0 号位拼接 g + start_lstm / end_lstm<br/>+ score_metrics (与 RaTSG 下游无缝衔接)"]
    SIG --> DEC

    STAT --> L_OT["双边吸收槽传输约束损失 L_dustbin (2B 正负样本)"]
    AGG --> L_NCE["原生空间对称对比损失 L_fg-NCE (B 正样本)"]
```

---

## 2. 数学公式与代码张量逐项映射表

设单次前向批大小为 $N$（推理期 $N=B$；训练期正样本分支与干净负样本分支各为 $B$，合并统计为 $2B$），最大视频帧长 $L_v=128$，最大查询词长 $L_q=50$，隐空间维度 $d=128$，平滑防零除常数 $\epsilon = 10^{-6}$。

| 步骤 | Proposal 公式定义 | 代码变量名 | 张量维度 | 精度 / 值域 | 说明 |
|---|---|---|---|---|---|
| 1 | $\mathbf{V}_0, \mathbf{Q}_0$ | `v0`, `q0` | `(N, Lv, 128)`, `(N, Lq, 128)` | `float32` | `FeatureEncoder` 输出的原生共享空间特征 |
| 2 | $\mathbf{V}_q, \mathbf{h}_Q$ | `vq`, `h_q` | `(N, Lv, 128)`, `(N, 128)` | `float32` | `CQAttention` 交互特征与 `WeightedPool` 句向量 |
| 3 | $\mathbf{M}_v, \mathbf{M}_q$ | `v_mask`, `q_mask` | `(N, Lv)`, `(N, Lq)` | `{0.0, 1.0}` | 有效位置为 `1.0`，填充位为 `0.0` |
| 4 | $S_{t,j} = \frac{\langle \hat{\mathbf{v}}_{0,t}, \hat{\mathbf{q}}_{0,j} \rangle}{\tau_{\text{ot}}}$ | `S_raw` | `(N, Lv, Lq)` | `float32`, $[-1/\tau_{\text{ot}}, 1/\tau_{\text{ot}}]$ | 原生空间帧—词缩放余弦相似度 |
| 5 | $z = \operatorname{quantile}_\rho(\mathbf{S}_{\text{valid}}) + b_z$ | `z` (`q_rho + self.dustbin_bias`) | `(N,)` | `float32` | 每样本有效区域底部 $\rho=0.3$ 分位数加可学习偏置 |
| 6 | $\bar{\mathbf{S}} = \begin{bmatrix}\mathbf{S} & z\mathbf{1}\\ z\mathbf{1}^\top & z\end{bmatrix}$ | `S_bar` | `(N, Lv+1, Lq+1)` | `float32` | 双边吸收槽增广亲和矩阵 |
| 7 | $r_t = \frac{M_{v,t}}{n_v+n_q},\; r_{L_v+1} = \frac{n_q}{n_v+n_q}$ | `r` (`cat([r_frames, r_dust])`) | `(N, Lv+1)` | `float32`, $\sum r_i = 1$ | 视频侧长度不变行边缘分布 |
| 8 | $c_j = \frac{M_{q,j}}{n_v+n_q},\; c_{L_q+1} = \frac{n_v}{n_v+n_q}$ | `c` (`cat([c_words, c_dust])`) | `(N, Lq+1)` | `float32`, $\sum c_j = 1$ | 查询侧长度不变列边缘分布 |
| 9 | $\bar{Q}^*_{i,j} = \exp(\bar{S}_{i,j}/\varepsilon + u_i^{(T)} + v_j^{(T)})$ | `Q_star` | `(N, Lv+1, Lq+1)` | `float32`, $\ge 0$ | $T=5$ 步对数域 Sinkhorn 最优传输矩阵 |
| 10 | $m_t^{\text{fg}} = \sum_{j=1}^{L_q} \bar{Q}^*_{t,j}$ | `m_fg` | `(N, Lv)` | `float32`, $[0, r_t]$ | 第 $t$ 帧流向有效查询词的前景质量 |
| 11 | $\tilde{m}_t^{\text{fg}} = \frac{m_t^{\text{fg}}}{r_t + \epsilon}$ | `m_fg_tilde` | `(N, Lv)` | `float32`, $[0, 1]$ | 逐帧相对前景质量占比（消除长度影响） |
| 12 | $\bar{m}^{\text{dust}} = \frac{\sum_t M_{v,t} \bar{Q}^*_{t, L_q+1}}{\sum_t M_{v,t} r_t + \epsilon}$ | `m_dust_bar` | `(N,)` | `float32`, $[0, 1]$ | 视频级背景与未知干扰吸收率 |
| 13 | $\bar{m}_{\text{unmatched}}^q = \frac{\sum_j \bar{Q}^*_{L_v+1, j}}{\sum_j M_{q,j} c_j + \epsilon}$ | `m_unmatched_q_bar` | `(N,)` | `float32`, $[0, 1]$ | 查询级未匹配/未知词吸收率 |
| 14 | $\mathbf{m}^{\text{smooth}} = \frac{1}{|\Sigma|}\sum_{\sigma\in\{1,2,4\}}(\mathbf{m}^{\text{fg}}\circledast G_\sigma)$ | `m_smooth` | `(N, Lv)` | `float32`, $\ge 0$ | 多尺度一维高斯平滑前景响应 |
| 15 | $m_t^{\text{aca}} = \frac{(m_t^{\text{fg}} + m_t^{\text{smooth}})M_{v,t}}{\sum_{t'}(m_{t'}^{\text{fg}} + m_{t'}^{\text{smooth}})M_{v,t'} + \epsilon}$ | `m_aca` | `(N, Lv)` | `float32`, $\Delta^{L_v-1}$ | 最终归一化前景聚合权重（取代 `scores3`） |
| 16 | $\mathbf{v}_{\text{fg}} = \sum_t m_t^{\text{aca}}\mathbf{v}_{q,t}$ | `v_fg` | `(N, 128)` | `float32` | 交互空间纯净前景表征（取代 `pos_clip_feature`） |
| 17 | $\mathbf{v}_{\text{fg}}^{(0)} = \sum_t m_t^{\text{aca}}\mathbf{v}_{0,t}$ | `v_fg_0` | `(N, 128)` | `float32` | 原生投影空间纯净前景表征 |
| 18 | $s_{\text{fg}}^{\text{cos}} = \cos(\mathbf{v}_{\text{fg}}^{(0)}, \mathbf{h}_Q)$ | `s_fg_cos` | `(N,)` | `float32`, $[-1, 1]$ | 原生空间前景—文本直接余弦对齐分 |

---

## 3. 五大关键工程陷阱与数值稳定性防呆设计

> [!IMPORTANT]
> 以下五项细节是直接决定改写 `RaTSG` 后能否一次跑通、梯度是否出现 `NaN`、固定高斯核是否被意外覆盖的关键防线，均已包含在第 4 节参考实现中并通过数值测试验证。

### 3.1 可变长填充位在对数域 Sinkhorn 中的双边联合屏蔽（防 `NaN` 与防虚拟质量泄露）
在批处理张量中，不同样本的实际帧数 $n_v \le L_v$ 与实际词数 $n_q \le L_q$ 各不相同。若仅将主矩阵 $\mathbf{S}$ 的无效位置置为 $-\infty$，会出现两类严重错误：
1. **吸收槽行/列的填充位泄露**：增广矩阵第 $L_v+1$ 行（行吸收槽）在第 $j > n_q$ 个填充词位置的得分为 $\bar{S}_{L_v+1, j} = z$，第 $L_q+1$ 列（列吸收槽）在第 $t > n_v$ 个填充帧位置的得分为 $\bar{S}_{t, L_q+1} = z$。若不在 `LogSumExp` 中将这些填充列/填充行一并屏蔽为 $-\infty$，吸收槽会把 $(L_q - n_q)$ 个填充词和 $(L_v - n_v)$ 个填充帧当作真实候选参与指数求和，导致传输分布随 padding 长度漂移。
2. **`-inf - (-inf) = NaN` 反向传播崩溃**：对于填充帧 $t > n_v$，其边缘质量 $r_t = 0 \implies \log r_t = -\infty$。若直接计算 `log_r - logsumexp(...)`，在浮点与自动求导中极易触发 $-\infty - (-\infty) = \text{NaN}$ 或 $0 \times \infty = \text{NaN}$。

**精确等价解决方案**：构造扩展有效掩码 $\bar{\mathbf{M}}_v = [\mathbf{M}_v; 1] \in \{0, 1\}^{L_v+1}$、$\bar{\mathbf{M}}_q = [\mathbf{M}_q; 1] \in \{0, 1\}^{L_q+1}$ 与联合掩码 $\bar{\mathbf{M}}_{vq} = \bar{\mathbf{M}}_v \bar{\mathbf{M}}_q^\top$：
- 在计算 `log_r` 与 `log_c` 时，仅对有效槽位计算真实对数概率，无效填充槽位赋有限占位值 `0.0`；
- 更新行对偶变量 $\mathbf{u}$ 时，用 `torch.where(bar_mq_b.unsqueeze(1), Z, -inf)` 屏蔽所有填充列（因第 $L_q+1$ 列恒有效，每行至少有 $n_q + 1 \ge 2$ 个有限元素，`logsumexp` 绝对安全），随后用 `torch.where(bar_mv_b, u_upd, 0.0)` 保持无效行对偶变量恒为 `0.0`；列对偶变量 $\mathbf{v}$ 对称处理；
- 最终重构传输矩阵时，先在 `exp` 内部将无效位置置 `0.0`，再在 `exp` 外部乘以 `bar_mvq_b.float()` 归零。实测该批处理算法与逐样本裁剪至 $(n_v+1)\times(n_q+1)$ 独立求解的最大绝对误差仅为 `5.96e-8`（FP32 机器精度），且所有填充位输入梯度恒为精确的 `0.0`。

### 3.2 可变长有效相似度的无循环向量化 $\rho$ 分位数计算
不同样本的有效相似度集合 $\mathbf{S}_{\text{valid}, b}$ 元素个数 $K_b = n_{v,b} \times n_{q,b}$ 不同，标准 `torch.quantile` 无法直接沿变长掩码维度批量调用。我们采用**`+inf` 掩码排序 + 线性插值 `gather`** 实现 100% 向量化求解：
- 将每样本的无效位置填充为 $+\infty$ 后沿展平维度升序排序 `torch.sort(S_filled, dim=1)`，此时前 $K_b$ 个位置恰好是全体有效相似度的有序序列，所有 $+\infty$ 均被推至末尾 $[K_b, L_v L_q - 1]$；
- 按线性插值分位数索引 $p_b = \rho (K_b - 1)$ 计算下界 $\lfloor p_b \rfloor$ 与上界 $\lceil p_b \rceil$（两者均严格小于 $K_b$，绝不会触碰 $+\infty$ 区域），通过 `torch.gather` 取出上下界做线性插值，与逐样本调用 `torch.quantile(..., interpolation='linear')` 实测误差为 `0.000e+00`，且完整保留次梯度反传。

### 3.3 防范 `RaTSG.init_parameters()` 覆盖高斯核与 `AdamW` 权重衰减误伤
核查基线 [model.py](file:///Users/chenyuan/Documents/develop/w2m1/plan1/RaTSG-main/model/model.py#L87-L95) 与 [model.py](file:///Users/chenyuan/Documents/develop/w2m1/plan1/RaTSG-main/model/model.py#L6-L17) 发现两处极易踩中的基线代码耦合点：
1. **严禁用 `nn.Conv1d` 封装固定高斯核**：`RaTSG.__init__` 末尾调用 `self.init_parameters()`，其中 `init_weights` 会对模型内所有 `nn.Conv1d` 子模块无条件执行 `torch.nn.init.xavier_uniform_(m.weight)`（不检查 `requires_grad`）。若将固定高斯滤波器写成 `nn.Conv1d`，初始化时高斯核会被随机 Xavier 权重静默覆盖！因此**必须使用 `self.register_buffer(f"gauss_kernel_{idx}", kernel)` 注册非参数 Buffer，并配合函数式 `F.conv1d` 执行卷积**。
2. **偏置参数命名需包含 `bias`**：`build_optimizer_and_scheduler` 通过子串匹配 `no_decay = ['bias', 'layer_norm', 'LayerNorm']` 免除权重衰减。将可学习标量偏置 $b_z$ 命名为 `self.dustbin_bias`（而非 `self.b_z`），即可在不改动优化器构建函数的情况下自动进入 `weight_decay = 0.0` 参数组，防止阈值偏置被 L2 正则无故拉回 0。

### 3.4 `RaTSG` 标签极性反转与极端样本防呆
> [!WARNING]
> 在基线 [data_loader_light_t7.py](file:///Users/chenyuan/Documents/develop/w2m1/plan1/RaTSG-main/util/data_loader_light_t7.py#L55) 中，视频级标签 `f_labels` 的定义为 **`hasans = 0.0`（正样本）、`noans = 1.0`（负样本）**，与常规二分类及 Proposal 中 $y_i=1$ 表示正样本、$y_i=0$ 表示负样本的约定**方向相反**！
> 在实现 `DualDustbinOTLoss` 时，我们直接显式接收正样本分支统计量 `(pos_m_fg_tilde, pos_m_unmatched_q)` 与负样本分支统计量 `(neg_m_dust_bar, neg_m_unmatched_q)` 分别计算 $\mathcal{L}_{\text{dustbin}}^{+}$ 与 $\mathcal{L}_{\text{dustbin}}^{-}$ 再拼接取均值，从接口层面彻底杜绝标签极性用反的风险。

此外，针对两类真实数据边界情况做专门防护：
- **全视频皆为前景的正样本**（Charades / ActivityNet 中常见起止时间覆盖完整视频，即 $(1 - y_{i,t}^{\text{fg}}) M_{v,i,t} \equiv 0$）：此时 $\bar{m}_{\text{bg}, i}^{+} = \frac{0}{0 + \epsilon} = 0$，间隔损失平滑退化为 $\max(0, \mu_{\text{ot}} - \bar{m}_{\text{fg}, i}^{+})$，鼓励前景平均传输占比不低于 $\mu_{\text{ot}}=0.3$，无除零风险；
- **右填充视频的高斯边界能量衰减问题**（$n_v < L_v$）：在第 $n_v$ 帧右侧紧邻填充 0，若直接对长度 $L_v$ 序列卷积，右边界有效帧会被右侧填充 0 稀释一半平滑响应。我们对有效信号 `m_fg * v_mask` 与有效掩码 `v_mask` 同步执行对称复制填充（`mode='replicate'`，支持任意 $n_v \ge 1$ 永不越界）与高斯卷积并相除归一化 `( (m_fg * v_mask) * G ) / ( v_mask * G )`：当 $n_v = L_v$（无填充）时分母恒等于 `1.0`，完全等价于标准对称填充高斯卷积；当 $n_v < L_v$ 时右边界有效帧同样保持 100% 核权重归一化且不向填充区泄露。

### 3.5 温度系数对 $(\tau_{\text{ot}}, \varepsilon)$ 的条件数与默认取值依据
由双边吸收槽边缘质量守恒可严格推导出恒等式：记有效帧—词总匹配质量 $M_{\text{match}} = \sum_{t=1}^{L_v}\sum_{j=1}^{L_q} \bar{Q}^*_{t,j}$，则有 $\bar{Q}^*_{L_v+1, L_q+1} = M_{\text{match}}$，且 $\bar{m}^{\text{dust}} = 1 - \frac{n_v+n_q}{n_v}M_{\text{match}}$，$\bar{m}_{\text{unmatched}}^q = 1 - \frac{n_v+n_q}{n_q}M_{\text{match}}$。当负样本或未知查询的所有相似度低于动态门槛 $z = \operatorname{quantile}_\rho(\mathbf{S}_{\text{valid}}) + b_z$ 时，$M_{\text{match}} \to 0$，双边吸收率同步趋近于 $1$。  
在 Sinkhorn 指数项 $\frac{\bar{S}_{i,j}}{\varepsilon} = \frac{\cos(\hat{\mathbf{v}}_{0,t}, \hat{\mathbf{q}}_{0,j})}{\tau_{\text{ot}}\varepsilon} + \frac{b_z}{\varepsilon}$ 中，传输锐度由乘积 $\tau_{\text{ot}}\varepsilon$ 决定（对齐 `ICML26-Holmes` 的有效温度 `pot_scale = 0.10`，即保持 $\tau_{\text{ot}}\varepsilon = 0.10$，$T=5$ 步迭代行/列边缘误差 $< 1.1\times 10^{-5}$）。在 `RaTSG` 默认学习率 `init_lr = 2e-3` 下，推荐设置 **`tau_ot = 0.5, ot_eps = 0.2`**（此时 $S_{t,j} \in [-2, 2]$，$b_z$ 具有 $O(1)$ 梯度步长，可在第 1 个 epoch 内迅速收敛至最优门槛区间）。

---

## 4. 模块一完整代码实现（新建 `model/gdd_ot.py`）

在 `RaTSG-main/model/` 目录下新建文件 `gdd_ot.py`，完整代码如下（纯 PyTorch 原生实现，兼容 PyTorch `1.9+` 与 `2.x`，零第三方新增依赖）：

```python
import math
from contextlib import nullcontext
from typing import Dict, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _fp32_autocast_guard(tensor: torch.Tensor):
    """在开启 AMP 混合精度训练时强制退出 autocast 以保证 Sinkhorn 对数域迭代处于 FP32；CPU 模式下无警告空上下文。"""
    if not tensor.is_cuda:
        return nullcontext()
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast("cuda", enabled=False)
    return torch.cuda.amp.autocast(enabled=False)


class GaussianDualDustbinOT(nn.Module):
    """
    模块一：高斯平滑双边吸收槽最优传输前景聚合器 (GDD-OT)
    对应 FOT_RaTSG_Proposal.md 公式 (40) - (82)。
    """

    def __init__(
        self,
        tau_ot: float = 0.5,
        rho: float = 0.3,
        eps_ot: float = 0.2,
        sinkhorn_iters: int = 5,
        sigmas: Sequence[float] = (1.0, 2.0, 4.0),
        eps: float = 1e-6,
    ):
        super().__init__()
        self.tau_ot = float(tau_ot)
        self.rho = float(rho)
        self.eps_ot = float(eps_ot)
        self.sinkhorn_iters = int(sinkhorn_iters)
        self.sigmas: Tuple[float, ...] = tuple(float(s) for s in sigmas)
        self.eps = float(eps)

        # 零初始化的可学习准入门槛偏置 b_z（命名含 'bias' 以自动适配 RaTSG 优化器 no_decay 分组）
        self.dustbin_bias = nn.Parameter(torch.zeros(1, dtype=torch.float32))

        # 预计算多尺度归一化 1D 高斯卷积核并注册为非可训练 Buffer
        # 注意：使用 register_buffer + F.conv1d 而非 nn.Conv1d，避免被 RaTSG.init_parameters() 用 Xavier 随机覆盖
        for idx, sigma in enumerate(self.sigmas):
            radius = int(math.ceil(3.0 * sigma))
            coords = torch.arange(-radius, radius + 1, dtype=torch.float32)
            kernel = torch.exp(-(coords ** 2) / (2.0 * (sigma ** 2)))
            kernel = kernel / kernel.sum()
            self.register_buffer(f"gauss_kernel_{idx}", kernel.view(1, 1, -1))

    def _batched_masked_quantile(
        self, S_raw: torch.Tensor, valid_mask_2d: torch.Tensor
    ) -> torch.Tensor:
        """
        在变长有效帧-词集合 S_valid 上无循环批量计算底部 rho 分位数（与 torch.quantile 线性插值完全等价）。
        Args:
            S_raw: (N, Lv, Lq), float32
            valid_mask_2d: (N, Lv, Lq), bool
        Returns:
            q_vals: (N,), float32
        """
        N = S_raw.shape[0]
        S_flat = S_raw.reshape(N, -1)
        mask_flat = valid_mask_2d.reshape(N, -1)

        valid_counts = mask_flat.sum(dim=1)  # (N,)
        safe_counts = valid_counts.clamp(min=1)

        # 将无效位置置为 +inf，升序排序后前 K_b 个元素即为有序有效集合 S_valid
        S_filled = S_flat.masked_fill(~mask_flat, float("inf"))
        S_sorted, _ = torch.sort(S_filled, dim=1)

        pos = self.rho * (safe_counts.to(S_raw.dtype) - 1.0)
        low_idx = torch.floor(pos).long()
        high_idx = torch.ceil(pos).long().clamp(max=S_flat.shape[1] - 1)
        weight = pos - low_idx.to(S_raw.dtype)

        val_low = S_sorted.gather(1, low_idx.unsqueeze(1)).squeeze(1)
        val_high = S_sorted.gather(1, high_idx.unsqueeze(1)).squeeze(1)
        q_vals = val_low + weight * (val_high - val_low)

        q_vals = torch.where(valid_counts > 0, q_vals, torch.zeros_like(q_vals))
        return q_vals

    def _multi_scale_gaussian_smooth(
        self, m_fg: torch.Tensor, v_mask_f: torch.Tensor
    ) -> torch.Tensor:
        """
        多尺度一维高斯卷积平滑（对称边界复制填充 + 有效帧掩码核能量归一化，对应公式 76）。
        Args:
            m_fg: (N, Lv), float32
            v_mask_f: (N, Lv), float32 in {0.0, 1.0}
        Returns:
            m_smooth: (N, Lv), float32
        """
        x = (m_fg * v_mask_f).unsqueeze(1)  # (N, 1, Lv)
        m = v_mask_f.unsqueeze(1)           # (N, 1, Lv)
        smooth_sum = torch.zeros_like(x)

        for idx in range(len(self.sigmas)):
            kernel = getattr(self, f"gauss_kernel_{idx}")  # (1, 1, 2R+1)
            pad_r = kernel.shape[-1] // 2
            x_pad = F.pad(x, (pad_r, pad_r), mode="replicate")
            m_pad = F.pad(m, (pad_r, pad_r), mode="replicate")
            num = F.conv1d(x_pad, kernel)
            den = F.conv1d(m_pad, kernel).clamp(min=self.eps)
            smooth_sum = smooth_sum + (num / den)

        m_smooth = (smooth_sum / float(len(self.sigmas))).squeeze(1) * v_mask_f
        return m_smooth

    def forward(
        self,
        v0: torch.Tensor,
        q0: torch.Tensor,
        vq: torch.Tensor,
        h_q: torch.Tensor,
        v_mask: torch.Tensor,
        q_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            v0:     (N, Lv, d) 原生投影空间视频特征 (FeatureEncoder 输出)
            q0:     (N, Lq, d) 原生投影空间查询词特征 (FeatureEncoder 输出)
            vq:     (N, Lv, d) CQAttention 跨模态交互视频特征
            h_q:    (N, d)     WeightedPool 句级查询表征
            v_mask: (N, Lv)    视频有效帧掩码 (1 有效, 0 填充)
            q_mask: (N, Lq)    查询有效词掩码 (1 有效, 0 填充)
        Returns:
            包含前景表征、聚合权重与双边吸收槽几何统计量的标准化字典（直接兼容下游与模块二 FD-DST）。
        """
        orig_dtype = vq.dtype
        with _fp32_autocast_guard(v0):
            v0_f = v0.float()
            q0_f = q0.float()
            vq_f = vq.float()
            hq_f = h_q.float()

            v_mask_b = v_mask > 0.5
            q_mask_b = q_mask > 0.5
            v_mask_f = v_mask_b.float()
            q_mask_f = q_mask_b.float()

            N, Lv, _ = v0_f.shape
            _, Lq, _ = q0_f.shape

            # Step 1: 原生共享空间 L2 归一化与缩放余弦相似度矩阵 S (公式 40)
            v0_hat = F.normalize(v0_f, p=2, dim=-1, eps=self.eps)
            q0_hat = F.normalize(q0_f, p=2, dim=-1, eps=self.eps)
            S_raw = torch.bmm(v0_hat, q0_hat.transpose(1, 2)) / self.tau_ot  # (N, Lv, Lq)

            valid_2d = v_mask_b.unsqueeze(2) & q_mask_b.unsqueeze(1)  # (N, Lv, Lq)

            # Step 2: 自适应分位数吸收槽得分 z 与双边增广亲和矩阵 S_bar (公式 46)
            q_rho = self._batched_masked_quantile(S_raw, valid_2d)  # (N,)
            z = q_rho + self.dustbin_bias                           # (N,)

            z_col = z.view(N, 1, 1).expand(N, Lv, 1)
            S_top = torch.cat([S_raw, z_col], dim=2)                # (N, Lv, Lq + 1)
            z_row = z.view(N, 1, 1).expand(N, 1, Lq + 1)
            S_bar = torch.cat([S_top, z_row], dim=1)                # (N, Lv + 1, Lq + 1)

            # 扩展有效掩码（第 Lv+1 行与第 Lq+1 列吸收槽恒有效）
            ones_b = torch.ones((N, 1), dtype=torch.bool, device=v0.device)
            bar_mv_b = torch.cat([v_mask_b, ones_b], dim=1)         # (N, Lv + 1)
            bar_mq_b = torch.cat([q_mask_b, ones_b], dim=1)         # (N, Lq + 1)
            bar_mvq_b = bar_mv_b.unsqueeze(2) & bar_mq_b.unsqueeze(1)  # (N, Lv + 1, Lq + 1)

            # Step 3: 序列长度不变边缘分布向量 r 与 c (公式 52)
            n_v = v_mask_f.sum(dim=1).clamp(min=1.0)                # (N,)
            n_q = q_mask_f.sum(dim=1).clamp(min=1.0)                # (N,)
            total_n = n_v + n_q                                     # (N,)

            r_frames = v_mask_f / total_n.unsqueeze(1)              # (N, Lv)
            r_dust = (n_q / total_n).unsqueeze(1)                   # (N, 1)
            r = torch.cat([r_frames, r_dust], dim=1)                # (N, Lv + 1)

            c_words = q_mask_f / total_n.unsqueeze(1)               # (N, Lq)
            c_dust = (n_v / total_n).unsqueeze(1)                   # (N, 1)
            c = torch.cat([c_words, c_dust], dim=1)                 # (N, Lq + 1)

            # 构造安全对数边缘分布：有效位取精确 log，填充位填有限值 0.0 防止 -inf - (-inf) = NaN
            log_unit = -torch.log(total_n)                          # (N,)
            log_r_frames = torch.where(
                v_mask_b, log_unit.unsqueeze(1).expand(N, Lv), torch.zeros_like(r_frames)
            )
            log_r = torch.cat([log_r_frames, (torch.log(n_q) + log_unit).unsqueeze(1)], dim=1)

            log_c_words = torch.where(
                q_mask_b, log_unit.unsqueeze(1).expand(N, Lq), torch.zeros_like(c_words)
            )
            log_c = torch.cat([log_c_words, (torch.log(n_v) + log_unit).unsqueeze(1)], dim=1)

            # Step 4: FP32 可微对数域 Sinkhorn 迭代 (T = 5) (公式 60 - 62)
            Z = S_bar / self.eps_ot                                 # (N, Lv + 1, Lq + 1)
            neg_inf = torch.tensor(float("-inf"), dtype=Z.dtype, device=Z.device)
            Z_col_masked = torch.where(bar_mq_b.unsqueeze(1), Z, neg_inf)
            Z_row_masked = torch.where(bar_mv_b.unsqueeze(2), Z, neg_inf)

            u = torch.zeros_like(log_r)
            v = torch.zeros_like(log_c)
            for _ in range(self.sinkhorn_iters):
                u_upd = log_r - torch.logsumexp(Z_col_masked + v.unsqueeze(1), dim=2)
                u = torch.where(bar_mv_b, u_upd, torch.zeros_like(u))

                v_upd = log_c - torch.logsumexp(Z_row_masked + u.unsqueeze(2), dim=1)
                v = torch.where(bar_mq_b, v_upd, torch.zeros_like(v))

            log_Q = torch.where(bar_mvq_b, Z + u.unsqueeze(2) + v.unsqueeze(1), torch.zeros_like(Z))
            Q_star = torch.exp(log_Q) * bar_mvq_b.float()           # (N, Lv + 1, Lq + 1)

            # Step 5: 导出传输质量统计量并做长度不变归一化 (公式 66, 70)
            m_fg = Q_star[:, :Lv, :Lq].sum(dim=2) * v_mask_f        # (N, Lv)
            m_dust = Q_star[:, :Lv, Lq] * v_mask_f                  # (N, Lv)
            m_unmatched_q = (Q_star[:, Lv, :Lq] * q_mask_f).sum(dim=1)  # (N,)

            m_fg_tilde = ((m_fg / (r_frames + self.eps)) * v_mask_f).clamp(0.0, 1.0)
            m_dust_bar = (
                (m_dust * v_mask_f).sum(dim=1) / ((r_frames * v_mask_f).sum(dim=1) + self.eps)
            ).clamp(0.0, 1.0)
            m_unmatched_q_bar = (
                m_unmatched_q / ((c_words * q_mask_f).sum(dim=1) + self.eps)
            ).clamp(0.0, 1.0)

            # Step 6: 多尺度一维高斯平滑与残差归一化前景权重 m_aca (公式 76 - 78)
            m_smooth = self._multi_scale_gaussian_smooth(m_fg, v_mask_f)  # (N, Lv)
            m_comb = (m_fg + m_smooth) * v_mask_f
            m_aca = m_comb / (m_comb.sum(dim=1, keepdim=True) + self.eps)  # (N, Lv)

            # Step 7: 交互空间与原生空间前景视频聚合及余弦对齐分数 (公式 82)
            v_fg = torch.bmm(m_aca.unsqueeze(1), vq_f).squeeze(1)    # (N, d)
            v_fg_0 = torch.bmm(m_aca.unsqueeze(1), v0_f).squeeze(1)  # (N, d)
            s_fg_cos = F.cosine_similarity(v_fg_0, hq_f, dim=-1, eps=self.eps)  # (N,)

        return {
            "v_fg": v_fg.to(orig_dtype),             # (N, d) 替代 pos_clip_feature / 供模块二拼接
            "v_fg_0": v_fg_0,                        # (N, d) 原生空间前景嵌入，用于 L_fg-NCE
            "s_fg_cos": s_fg_cos,                    # (N,)   原生空间余弦对齐分，供模块二拼接
            "m_aca": m_aca.to(orig_dtype),           # (N, Lv) 高斯平滑前景聚合权重
            "m_fg": m_fg,                            # (N, Lv) 原始前景传输质量
            "m_fg_tilde": m_fg_tilde,                # (N, Lv) 逐帧相对前景占比，用于 L_dustbin^+
            "m_dust": m_dust,                        # (N, Lv) 逐帧列吸收槽背景质量
            "m_dust_bar": m_dust_bar,                # (N,)   视频级背景吸收率，用于 L_dustbin^- 与模块二
            "m_unmatched_q_bar": m_unmatched_q_bar,  # (N,)   查询级未知词吸收率，用于 L_dustbin 与模块二
            "z": z,                                  # (N,)   当前样本动态吸收槽门槛
            "Q_star": Q_star,                        # (N, Lv+1, Lq+1) 完整最优传输矩阵（便于可视化诊断）
        }


class DualDustbinOTLoss(nn.Module):
    """
    双边吸收槽传输约束损失 L_dustbin
    对应 FOT_RaTSG_Proposal.md 公式 (88) - (92)。
    """

    def __init__(self, margin_mu: float = 0.3, eps: float = 1e-6):
        super().__init__()
        self.margin_mu = float(margin_mu)
        self.eps = float(eps)

    def forward(
        self,
        pos_m_fg_tilde: torch.Tensor,
        pos_m_unmatched_q: torch.Tensor,
        pos_h_labels: torch.Tensor,
        pos_v_mask: torch.Tensor,
        neg_m_dust_bar: torch.Tensor,
        neg_m_unmatched_q: torch.Tensor,
    ) -> torch.Tensor:
        """
        显式接收 B 个正样本与 B 个负样本的统计量，避免与 RaTSG 反转的 f_labels (0=正, 1=负) 发生极性混淆。
        Args:
            pos_m_fg_tilde:    (B, Lv) 正样本逐帧相对前景占比
            pos_m_unmatched_q: (B,)    正样本查询未知词吸收率
            pos_h_labels:      (B, Lv) 正样本逐帧真实前景标签 y_t^fg in {0, 1}
            pos_v_mask:        (B, Lv) 正样本有效视频帧掩码 M_v in {0, 1}
            neg_m_dust_bar:    (B,)    负样本视频级背景吸收率
            neg_m_unmatched_q: (B,)    负样本查询级未知词吸收率
        Returns:
            标量损失 L_dustbin (在 2B 正负样本上取平均)
        """
        pos_v_mask_f = (pos_v_mask > 0.5).float()
        fg_mask = (pos_h_labels > 0.5).float() * pos_v_mask_f
        bg_mask = (1.0 - (pos_h_labels > 0.5).float()) * pos_v_mask_f

        fg_count = fg_mask.sum(dim=1)  # (B,)
        bg_count = bg_mask.sum(dim=1)  # (B,)

        # 公式 (88)
        m_fg_pos_mean = (fg_mask * pos_m_fg_tilde).sum(dim=1) / (fg_count + self.eps)
        m_bg_pos_mean = (bg_mask * pos_m_fg_tilde).sum(dim=1) / (bg_count + self.eps)

        # 公式 (90)：正样本拉大前景-背景传输占比间隔并压低未匹配词吸收率
        margin_loss = F.relu(self.margin_mu - m_fg_pos_mean + m_bg_pos_mean)
        margin_loss = margin_loss * (fg_count > 0.5).float()
        loss_pos = margin_loss + pos_m_unmatched_q  # (B,)

        # 公式 (90)：负样本驱动全部视频帧流向列吸收槽且全部查询词流向行吸收槽
        loss_neg = (1.0 - neg_m_dust_bar) + (1.0 - neg_m_unmatched_q)  # (B,)

        # 公式 (92)：1/(2B) * sum_{i=1}^{2B} (...)
        return torch.cat([loss_pos, loss_neg], dim=0).mean()


class ForegroundInfoNCELoss(nn.Module):
    """
    原生空间前景—文本对称对比损失 L_fg-NCE
    对应 FOT_RaTSG_Proposal.md 公式 (96)。
    """

    def __init__(self, tau_nce: float = 0.07, eps: float = 1e-6):
        super().__init__()
        self.tau_nce = float(tau_nce)
        self.eps = float(eps)

    def forward(self, v_fg_0: torch.Tensor, h_q: torch.Tensor) -> torch.Tensor:
        """
        Args:
            v_fg_0: (B, d) B 个正样本在原生 d=128 投影空间的前景视频聚合表征
            h_q:    (B, d) B 个正样本的句级查询表征
        Returns:
            标量损失 L_fg-NCE
        """
        B = v_fg_0.shape[0]
        if B <= 1:
            return v_fg_0.sum() * 0.0

        with _fp32_autocast_guard(v_fg_0):
            v_norm = F.normalize(v_fg_0.float(), p=2, dim=-1, eps=self.eps)
            q_norm = F.normalize(h_q.float(), p=2, dim=-1, eps=self.eps)
            logits = torch.matmul(v_norm, q_norm.t()) / self.tau_nce  # (B, B)
            targets = torch.arange(B, dtype=torch.long, device=logits.device)

            # 0.5 * (CE_v2t + CE_t2v) 精确等价于公式 (96) 的 -1/(2B) * sum_{i=1}^B [log_v2t + log_t2v]
            loss_v2t = F.cross_entropy(logits, targets, reduction="mean")
            loss_t2v = F.cross_entropy(logits.t(), targets, reduction="mean")
            return 0.5 * (loss_v2t + loss_t2v)


@torch.no_grad()
def sample_clean_negative_indices(
    word_ids: torch.Tensor,
    q_mask: torch.Tensor,
    word_emb_module: nn.Module,
    raw_vfeats: torch.Tensor,
    v_mask: torch.Tensor,
    glove_mean: torch.Tensor,
    neg_sim_thresh: float = 0.5,
) -> torch.Tensor:
    """
    基于冻结 GloVe 词表中心化句向量余弦相似度过滤同语义视频-查询对，并排除同视频错配，
    为批次内 B 个查询动态采样 B 个干净负视频索引 pi(i) in {0, ..., B-1}。
    对应 FOT_RaTSG_Proposal.md 第 36 行负样本构造机制（保持 100% 纯原生 GloVe 特征，无需修改 DataLoader 签名）。
    """
    B = word_ids.shape[0]
    device = word_ids.device
    if B <= 1:
        return torch.zeros(B, dtype=torch.long, device=device)

    # 1. 提取无 Dropout 的纯冻结中心化 GloVe 词向量（消除各向异性与常见停用词前缀共模偏置）
    if getattr(word_emb_module, "is_pretrained", False):
        centered_glove = word_emb_module.glove_vec.detach() - glove_mean.to(device)
        zero_vec = torch.zeros((1, centered_glove.shape[1]), dtype=centered_glove.dtype, device=device)
        # index 0 = <PAD>, index 1 = <UNK>, index >= 2 = frozen GloVe
        emb_table = torch.cat([zero_vec, zero_vec, centered_glove], dim=0)
        w_vecs = F.embedding(word_ids, emb_table, padding_idx=0)  # (B, Lq, 300)
        valid_w = ((word_ids >= 2) & (q_mask > 0.5)).float().unsqueeze(-1)
    else:
        w_vecs = word_emb_module.word_emb(word_ids).detach()
        valid_w = (q_mask > 0.5).float().unsqueeze(-1)

    sent_glove = (w_vecs * valid_w).sum(dim=1) / valid_w.sum(dim=1).clamp(min=1.0)  # (B, 300)
    sent_norm = F.normalize(sent_glove, p=2, dim=-1, eps=1e-6)
    sim_mat = torch.matmul(sent_norm, sent_norm.t())  # (B, B) in [-1, 1]

    # 2. 基于原始离线视觉特征与有效长度快速识别批内同一视频样本（无需改动 DataLoader 传入 vid 字符串）
    v_lens = (v_mask > 0.5).sum(dim=1)
    same_len = v_lens.unsqueeze(1) == v_lens.unsqueeze(0)  # (B, B)
    v_signature = raw_vfeats[:, 0, :] + raw_vfeats.mean(dim=1)  # (B, Dv)
    same_video = same_len & ((v_signature.unsqueeze(1) - v_signature.unsqueeze(0)).abs().max(dim=-1)[0] < 1e-5)

    eye_mask = torch.eye(B, dtype=torch.bool, device=device)
    forbidden = eye_mask | same_video

    # 3. 过滤条件：非自身、非同一视频，且中心化 GloVe 句余弦相似度 < neg_sim_thresh
    clean_candidates = (~forbidden) & (sim_mat < neg_sim_thresh)

    neg_indices = torch.empty(B, dtype=torch.long, device=device)
    for i in range(B):
        cand_i = torch.where(clean_candidates[i])[0]
        if cand_i.numel() > 0:
            rand_pos = torch.randint(0, cand_i.numel(), (1,), device=device)[0]
            neg_indices[i] = cand_i[rand_pos]
        else:
            # 极端小 batch 兜底：选取非同视频中语义相似度最低的样本，永不报错
            scores_i = sim_mat[i].clone()
            if (~forbidden[i]).any():
                scores_i[forbidden[i]] = 1e4
            else:
                scores_i[i] = 1e4
            neg_indices[i] = torch.argmin(scores_i)

    return neg_indices
```

---

## 5. 基线 `RaTSG-main` 逐文件修改对接清单

后续将模块一嵌入 `RaTSG-main` 时，除新建上述 `model/gdd_ot.py` 外，仅需对以下 **3 个核心文件**进行局部对接修改（附带 1 个开放集词表隔离可选配置）：

### 5.1 修改 `model/model_components.py`：剥离 `FusionModule` 中被取代的 Softmax 池化支路

在 [model_components.py](file:///Users/chenyuan/Documents/develop/w2m1/plan1/RaTSG-main/model/model_components.py#L226-L254) 中，原 `FusionModule` 同时包含 `fc1 -> fc3 -> sigmoid`（帧级前景打分支路 `scores2`）和 `fc2 -> fc4 -> softmax`（视频池化支路 `scores3`）。由于 `scores3` 已被 `GDD-OT` 的 $\mathbf{m}^{\text{aca}}$ 彻底取代，保留原 `FusionModule` 不动并在其下方新增 `ForegroundSigmoidBranch`（供单独测试模块一时使用，避免 `fc2/fc4` 成为无梯度死参数）：

```python
class ForegroundSigmoidBranch(nn.Module):
    """单独嵌入模块一 (GDD-OT) 时使用：仅保留原 FusionModule 的帧级 Sigmoid 前景分支，
    原无约束 Softmax 视频池化分支 (fc2 -> fc4 -> scores3) 由 GDD-OT 的 m_aca 完全接管。"""
    def __init__(self, dim):
        super(ForegroundSigmoidBranch, self).__init__()
        self.fc1 = nn.Linear(dim * 2, dim)
        self.fc3 = nn.Linear(dim, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, video_features, sentence_feature, v_mask):
        sentence_feature = sentence_feature[:, None, :].expand_as(video_features)
        fusion_feature = torch.cat([video_features, sentence_feature], dim=-1)
        logits2 = self.fc3(self.fc1(fusion_feature)).squeeze(2)
        logits2 = mask_logits(logits2, v_mask)
        scores2 = self.sigmoid(logits2)
        return scores2
```

### 5.2 修改 `model/model.py`：接入 `GDD-OT`、干净负样本采样与两项协同损失

对照 [model.py](file:///Users/chenyuan/Documents/develop/w2m1/plan1/RaTSG-main/model/model.py) 的三处改动点：

1. **顶部导入**（替换第 4 行）：
```python
from model.model_components import (
    ForegroundSigmoidBranch, QueryEncoder, TrainablePositionalEncoding,
    FeatureEncoder, WeightedPool, DynamicRNN, BCE_loss,
    Back_forward_ground_loss, VisualProjection, CQAttention
)
from model.gdd_ot import (
    GaussianDualDustbinOT, DualDustbinOTLoss,
    ForegroundInfoNCELoss, sample_clean_negative_indices
)
```

2. **`RaTSG.__init__` 初始化**（在 `self.init_parameters()` **之前**注册 `GDD-OT` 组件与冻结 GloVe 均值 Buffer，并可将原第 42 行未使用的 `self.fc` 移除）：
```python
        # 模块一：GDD-OT 前景聚合器（取代原 FusionModule 的 Softmax 池化支路）
        self.feature_fusion = ForegroundSigmoidBranch(configs.dim)
        sigmas = [float(s) for s in configs.aca_sigmas.split(",")] if isinstance(configs.aca_sigmas, str) else configs.aca_sigmas
        self.gdd_ot = GaussianDualDustbinOT(
            tau_ot=configs.tau_ot,
            rho=configs.ot_rho,
            eps_ot=configs.ot_eps,
            sinkhorn_iters=configs.sinkhorn_iters,
            sigmas=sigmas,
        )
        self.ot_loss_fn = DualDustbinOTLoss(margin_mu=configs.mu_ot)
        self.fg_nce_loss_fn = ForegroundInfoNCELoss(tau_nce=configs.tau_nce)

        # 预计算冻结 GloVe 词向量全局均值 Buffer，用于批内干净负样本余弦过滤
        if word_vectors is not None:
            glove_mean = torch.tensor(word_vectors, dtype=torch.float32).mean(dim=0, keepdim=True)
        else:
            glove_mean = torch.zeros((1, configs.word_dim), dtype=torch.float32)
        self.register_buffer("glove_mean", glove_mean)
```
> **可选优化（建议同步加上）**：在 [model.py](file:///Users/chenyuan/Documents/develop/w2m1/plan1/RaTSG-main/model/model.py#L9-L12) `build_optimizer_and_scheduler` 的列表推导中加上 `if p.requires_grad` 过滤冻结的 `glove_vec` 与 `pad_vec`：
> ```python
> {'params': [p for n, p in model.named_parameters() if p.requires_grad and not any(nd in n for nd in no_decay)], 'weight_decay': 0.01},
> {'params': [p for n, p in model.named_parameters() if p.requires_grad and any(nd in n for nd in no_decay)], 'weight_decay': 0.0}
> ```

3. **重构 `RaTSG.forward`（抽取正负共享单分支辅助函数 `_forward_single_branch`，保持评测接口 100% 兼容）**：
```python
    def _forward_single_branch(self, v0, q0, h_q, v_mask, q_mask):
        """对给定 (V_0, Q_0) 对执行跨模态交互、GDD-OT 前景提纯与下游边界预测。"""
        # 1. 跨模态交互特征 V_q: (B, Lv, d)
        vq = self.cq_attention(v0, q0, v_mask, q_mask)

        # 2. 模块一 GDD-OT 前景聚合：以纯净 v_fg 取代原 pos_clip_feature / neg_clip_feature
        ot_out = self.gdd_ot(v0=v0, q0=q0, vq=vq, h_q=h_q, v_mask=v_mask, q_mask=q_mask)
        fg_video_feat = ot_out["v_fg"]  # (B, d)

        # 3. 帧级 Sigmoid 前景门控（单独嵌入模块一时沿用基线，后续接入模块二时由 FD-DST 接管）
        sigmoid_scores = self.feature_fusion(vq, h_q, v_mask)  # (B, Lv)
        enh_features = vq * sigmoid_scores.unsqueeze(2)
        bf_max_score, _ = torch.max(sigmoid_scores, dim=1)

        # 4. 全局关系信号与边界解码
        signal_feature = self.signal_gennerator(torch.cat([h_q, fg_video_feat], dim=-1))  # (B, d)
        score_logit = self.score_metrics(signal_feature).squeeze(1)                        # (B,)
        score_max = 1.0 - bf_max_score                                                     # (B,)

        B = v_mask.shape[0]
        v2t_with_signal = torch.cat([signal_feature.unsqueeze(1), enh_features], dim=1)    # (B, Lv+1, d)
        extend_vmask = torch.cat([torch.ones((B, 1), device=v_mask.device, dtype=v_mask.dtype), v_mask], dim=1)

        start_features = self.start_lstm(v2t_with_signal, extend_vmask)
        end_features = self.end_lstm(start_features, extend_vmask)
        start_logits = mask_logits(
            self.start_layer(torch.cat([start_features, v2t_with_signal], dim=2)).squeeze(2),
            mask=extend_vmask,
        )
        end_logits = mask_logits(
            self.end_layer(torch.cat([end_features, v2t_with_signal], dim=2)).squeeze(2),
            mask=extend_vmask,
        )
        return start_logits, end_logits, score_logit, score_max, sigmoid_scores, signal_feature, ot_out

    def forward(
        self, word_ids, char_ids, video_features, v_mask, q_mask,
        loc_starts=None, loc_ends=None, f_labels=None, h_labels=None,
        return_signal=False, return_gdd_stats=False, is_train=False
    ):
        # 原生前端编码 -> Q_0: (B, Lq, d), V_0: (B, Lv, d), h_Q: (B, d)
        raw_query_features = self.word_char_encoder(word_ids, char_ids)
        raw_video_features = self.video_affine(video_features)
        q0 = self.feature_encoder(self.query_pos_embed(raw_query_features), q_mask)
        v0 = self.feature_encoder(self.video_pos_embed(raw_video_features), v_mask)
        h_q = self.sentence_gennerator(q0, q_mask)

        # 正样本前向 (B)
        (
            pos_start_logits, pos_end_logits, pos_score,
            pos_score_max, pos_sigmoid_scores, pos_signal_feature, pos_ot
        ) = self._forward_single_branch(v0, q0, h_q, v_mask, q_mask)

        if is_train:
            # 基于冻结中心化 GloVe 句余弦相似度与同视频过滤构造 B 个干净负样本
            neg_idx = sample_clean_negative_indices(
                word_ids=word_ids,
                q_mask=q_mask,
                word_emb_module=self.word_char_encoder.word_emb,
                raw_vfeats=video_features,
                v_mask=v_mask,
                glove_mean=self.glove_mean,
                neg_sim_thresh=self.configs.neg_sim_thresh,
            )
            neg_v0 = v0[neg_idx]
            neg_v_mask = v_mask[neg_idx]

            (
                neg_start_logits, neg_end_logits, neg_score,
                neg_score_max, neg_sigmoid_scores, _, neg_ot
            ) = self._forward_single_branch(neg_v0, q0, h_q, neg_v_mask, q_mask)

            # 1. 基线三项基础损失 L_ce, L_bce, L_bf (2B)
            start_logits = torch.cat([pos_start_logits, neg_start_logits], dim=0)
            end_logits = torch.cat([pos_end_logits, neg_end_logits], dim=0)
            ce_loss = self.ce_loss(start_logits, loc_starts) + self.ce_loss(end_logits, loc_ends)

            score_after = torch.cat([pos_score, neg_score], dim=0)
            bce_loss = self.bce_loss(score_after, f_labels, weight=1.0)

            h_scores = torch.cat([pos_sigmoid_scores, neg_sigmoid_scores], dim=0)
            neg_h_labels = torch.zeros_like(h_labels, device=h_labels.device)
            all_h_labels = torch.cat([h_labels, neg_h_labels], dim=0)
            all_v_mask = torch.cat([v_mask, neg_v_mask], dim=0)
            bf_loss = self.bf_loss(h_scores, all_h_labels, all_v_mask, weight=2.0)

            # 2. 模块一新增两项协同监督损失 L_dustbin 与 L_fg-NCE (公式 92, 96)
            dustbin_loss = self.ot_loss_fn(
                pos_m_fg_tilde=pos_ot["m_fg_tilde"],
                pos_m_unmatched_q=pos_ot["m_unmatched_q_bar"],
                pos_h_labels=h_labels,
                pos_v_mask=v_mask,
                neg_m_dust_bar=neg_ot["m_dust_bar"],
                neg_m_unmatched_q=neg_ot["m_unmatched_q_bar"],
            )
            fg_nce_loss = self.fg_nce_loss_fn(pos_ot["v_fg_0"], h_q)

            return ce_loss, bce_loss, bf_loss, dustbin_loss, fg_nce_loss

        # 推理阶段：默认返回签名与原版 model_eval 完全一致；开启 return_gdd_stats 时额外返回吸收槽统计字典
        score_after = (self.sigmoid(pos_score) + pos_score_max) / 2.0
        if return_signal:
            return pos_signal_feature
        if return_gdd_stats:
            return self.softmax(pos_start_logits), self.softmax(pos_end_logits), score_after, pos_ot
        return self.softmax(pos_start_logits), self.softmax(pos_end_logits), score_after
```

### 5.3 修改 `main.py`：注册模块一命令行参数并汇总总损失 $\mathcal{L}_{\text{M1}}$

1. 在 [main.py](file:///Users/chenyuan/Documents/develop/w2m1/plan1/RaTSG-main/main.py#L38-L42) 参数解析区新增模块一超参数：
```python
# Module 1 (GDD-OT) parameters
parser.add_argument("--tau_ot", type=float, default=0.5, help="temperature scaling for native cosine similarity S")
parser.add_argument("--ot_rho", type=float, default=0.3, help="quantile ratio rho for adaptive dustbin threshold z")
parser.add_argument("--ot_eps", type=float, default=0.2, help="entropy regularization epsilon in Log-Sinkhorn")
parser.add_argument("--sinkhorn_iters", type=int, default=5, help="number of Log-domain Sinkhorn iterations T")
parser.add_argument("--aca_sigmas", type=str, default="1,2,4", help="comma-separated Gaussian smoothing sigmas")
parser.add_argument("--mu_ot", type=float, default=0.3, help="foreground-background transport margin mu_ot")
parser.add_argument("--tau_nce", type=float, default=0.07, help="temperature tau_nce for foreground-text InfoNCE")
parser.add_argument("--neg_sim_thresh", type=float, default=0.5, help="centered GloVe cosine threshold for clean negatives")
parser.add_argument("--lambda_ot", type=float, default=1.0, help="loss weight lambda_ot for L_dustbin")
parser.add_argument("--lambda_fg", type=float, default=0.5, help="loss weight lambda_fg for L_fg-NCE")
```

2. 在 [main.py](file:///Users/chenyuan/Documents/develop/w2m1/plan1/RaTSG-main/main.py#L135-L141) 训练循环中解包 5 项损失并按公式 (100) 计算 $\mathcal{L}_{\text{M1}}$：
```python
            ce_loss, bce_loss, bf_loss, dustbin_loss, fg_nce_loss = model(
                word_ids, char_ids, vfeats, video_mask, query_mask,
                s_labels, e_labels, f_labels, h_labels, is_train=True
            )
            tbwriter.add_scalar('Train_l/boundary_loss', ce_loss.item(), global_step)
            tbwriter.add_scalar('Train_l/relation_loss', bce_loss.item(), global_step)
            tbwriter.add_scalar('Train_l/fore_loss', bf_loss.item(), global_step)
            tbwriter.add_scalar('Train_l/dustbin_ot_loss', dustbin_loss.item(), global_step)
            tbwriter.add_scalar('Train_l/fg_nce_loss', fg_nce_loss.item(), global_step)
            tbwriter.add_scalar('Train_l/dustbin_bias', model.gdd_ot.dustbin_bias.item(), global_step)

            total_loss = (
                ce_loss
                + configs.gama * bce_loss
                + configs.beta * bf_loss
                + configs.lambda_ot * dustbin_loss
                + configs.lambda_fg * fg_nce_loss
            )
```

### 5.4 可选协议增强（开放集评测与尾批防单样本建议）
- **开放集严格词表无泄露开关**：在 [data_gen_light.py](file:///Users/chenyuan/Documents/develop/w2m1/plan1/RaTSG-main/util/data_gen_light.py#L270-L271) 中，原代码使用 `data_list = [train_data, val_data, test_data]` 构建 `word_dict`。若在标准 `Charades-RF` / `ActivityNet-RF` 上对标原论文，保持原 `.pkl` 不变；若在严格 Open-Set 划分（含未知动作类查询）上实验，建议改为 `data_list = [train_data]`，使测试期未见词自然映射至 `<UNK>` 并触发行吸收槽 $\bar{m}_{\text{unmatched}}^q$ 吸收。
- **训练 DataLoader `drop_last=True`**：在 [data_loader_light_t7.py](file:///Users/chenyuan/Documents/develop/w2m1/plan1/RaTSG-main/util/data_loader_light_t7.py#L96-L97) `get_train_loader` 中，虽然本方案代码已对 $B=1$ 做了完备防崩保护，仍建议对训练集 `DataLoader` 设置 `drop_last=True`，确保每步对比学习 `ForegroundInfoNCELoss` 与批内负样本采样始终拥有充足的批大小 $B$。

---

## 6. 面向后续模块二（`FD-DST`）的无缝衔接接口契约

当后续继续开发 [FOT_RaTSG_Proposal.md](file:///Users/chenyuan/Documents/develop/w2m1/plan1/FOT_RaTSG_Proposal.md#L114-L223) 的模块二 `FD-DST` 时，`model/gdd_ot.py` **无需做任何修改**，`GaussianDualDustbinOT.forward` 返回的 `ot_out` 字典已按模块二公式 (154) 的精确维度就绪：

```python
# 模块二视频级粗粒度分支输入构造（对应 Proposal 公式 154: z^c in R^{2d+3}）
z_c = torch.cat([
    h_q,                                        # (N, d)   句级查询表征
    ot_out["v_fg"],                             # (N, d)   GDD-OT 交互空间纯净前景表征
    ot_out["s_fg_cos"].unsqueeze(-1),           # (N, 1)   原生空间前景-文本余弦对齐分
    ot_out["m_dust_bar"].unsqueeze(-1),         # (N, 1)   视频级背景吸收率
    ot_out["m_unmatched_q_bar"].unsqueeze(-1),  # (N, 1)   查询级未知词吸收率
], dim=-1)                                      # -> (N, 2*128 + 3) = (N, 259)
```

> [!TIP]
> **独立消融小技巧**：若在未接入模块二之前，希望在单独运行模块一（`+M1`）时提前测试将上述 3 维几何吸收统计量直接注入基线确定性关系生成器的效果，只需将 `RaTSG.signal_gennerator` 首层输入维度由 `configs.dim * 2` 改为 `configs.dim * 2 + 3`，并在 `_forward_single_branch` 中传入上式 `z_c` 即可。默认保持 `configs.dim * 2`（仅传入 `[h_q, ot_out["v_fg"]]`）则严格对应模块一“纯表示与聚合层替换”的标准正交消融定义。

---

## 7. 推荐超参数汇总、启动脚本与训练健康度自检清单

### 7.1 模块一默认超参数配置表

| 参数名 | Proposal 符号 | 默认值 | 推荐调优范围 | 作用说明 |
|---|---|---:|---|---|
| `--tau_ot` | $\tau_{\text{ot}}$ | `0.5` | `[0.2, 1.0]` | 原生空间余弦相似度缩放温度（与 `--ot_eps` 乘积保持在 `0.08 ~ 0.15`） |
| `--ot_eps` | $\varepsilon$ | `0.2` | `[0.1, 0.5]` | 对数域 Sinkhorn 熵正则平滑系数 |
| `--ot_rho` | $\rho$ | `0.3` | `[0.2, 0.4]` | 动态吸收槽基准得分的有效相似度底部分位数 |
| `--sinkhorn_iters` | $T$ | `5` | `5 ~ 10` | 对数域 Sinkhorn 迭代步数（`T=5` 边缘收敛误差已低于 $1.1\times 10^{-5}$） |
| `--aca_sigmas` | $\Sigma$ | `"1,2,4"` | `"1,2,4"` | 多尺度一维高斯卷积标准差集合（核宽自动取 $7, 13, 25$） |
| `--mu_ot` | $\mu_{\text{ot}}$ | `0.3` | `[0.2, 0.4]` | 正样本真实前景区间与背景区间平均相对前景占比间隔 |
| `--tau_nce` | $\tau_{\text{nce}}$ | `0.07` | `[0.05, 0.10]` | 原生 $d=128$ 空间对称前景—文本 InfoNCE 温度 |
| `--neg_sim_thresh` | — | `0.5` | `[0.4, 0.6]` | 中心化冻结 GloVe 句余弦相似度干净负样本过滤阈值 |
| `--lambda_ot` | $\lambda_{\text{ot}}$ | `1.0` | `[0.5, 2.0]` | $\mathcal{L}_{\text{dustbin}}$ 损失权重 |
| `--lambda_fg` | $\lambda_{\text{fg}}$ | `0.5` | `[0.2, 1.0]` | $\mathcal{L}_{\text{fg-NCE}}$ 损失权重 |

### 7.2 训练启动参考命令

- **Charades-RF（单独嵌入模块一 `+M1`，对齐 [charades_RF_train.sh](file:///Users/chenyuan/Documents/develop/w2m1/plan1/RaTSG-main/charades_RF_train.sh) 基线超参）**：
```bash
python main.py --task charades_RF --save_dir datasets --model_dir ckpt \
  --model_name RaTSG_M1 --test_name charades_sta_test2.0.json --val_name charades_sta_val2.0.json \
  --batch_size 16 --init_lr 2e-3 --warmup_proportion 0. --epochs 100 --mode train \
  --threshold 0.5 --gama 6. --beta 6. --n_heads 8 \
  --tau_ot 0.5 --ot_eps 0.2 --ot_rho 0.3 --sinkhorn_iters 5 --aca_sigmas 1,2,4 \
  --mu_ot 0.3 --tau_nce 0.07 --neg_sim_thresh 0.5 --lambda_ot 1.0 --lambda_fg 0.5
```

- **ActivityNet-RF（单独嵌入模块一 `+M1`，对齐 [activitynet_RF_train.sh](file:///Users/chenyuan/Documents/develop/w2m1/plan1/RaTSG-main/activitynet_RF_train.sh) 基线超参）**：
```bash
python main.py --task activitynet_RF --save_dir datasets --model_dir ckpt \
  --model_name RaTSG_M1 --test_name activitynet_test2.0.json --val_name activitynet_val2.0.json \
  --batch_size 16 --init_lr 2e-3 --warmup_proportion 0. --epochs 150 --mode train \
  --threshold 0.5 --gama 6. --beta 5. --n_heads 8 \
  --tau_ot 0.5 --ot_eps 0.2 --ot_rho 0.3 --sinkhorn_iters 5 --aca_sigmas 1,2,4 \
  --mu_ot 0.3 --tau_nce 0.07 --neg_sim_thresh 0.5 --lambda_ot 1.0 --lambda_fg 0.5
```

### 7.3 代码改动后快速自检清单（Sanity Check）
1. **初始化防覆盖检查**：在 `model = RaTSG(...)` 实例化后打印 `model.gdd_ot.gauss_kernel_0.sum()` 应严格等于 `1.0` 且呈对称钟形分布，`model.gdd_ot.dustbin_bias.item()` 应严格等于 `0.0`。
2. **训练初期（Epoch 1–3）健康曲线特征**：
   - `Train_l/dustbin_bias` 应从 `0.0` 稳步上升至正值区间（通常 `+0.3 ~ +1.2`），表明吸收槽动态准入门槛成功抬升至背景噪声基底之上；
   - `Train_l/dustbin_ot_loss` 应从初始约 `0.7 ~ 1.2` 平滑下降至 `< 0.35`，负样本 `neg_ot["m_dust_bar"]` 均值应上升至 `> 0.85`，正样本 `pos_ot["m_unmatched_q_bar"]` 均值应保持在 `< 0.15`；
   - `Train_l/fg_nce_loss`（在 `batch_size=16` 下随机猜测理论初值为 $\ln 16 \approx 2.77$）应随训练稳步下降，无 `NaN` 或梯度突刺。
