# 模块一 GDD-OT v3 实施计划

> 沿用文件名 `Module1_GDD_OT_v2_Plan.md`。本版替代原 v2 实施路线，当前仅完成设计与冻结 E2 权重的只读探针，尚未实现或训练 v3。后续改动限于 `GDD-OT/`，保持 `RaTSG-main/` 和共享数据不变。历史结果见 [M1 与 E1–E4 实验报告](Module1_GDD_OT_Experiments.md)。

**研究问题**　当视频只支持查询中的部分语义时，模型能否判断哪些词缺少视觉证据，找到能够支持完整事件的连续区间，并在证据不足时拒答？

**核心方案**　全视频求解一次带查询吸收槽和自适应视觉软容量的传输计划。保留词与帧的对应关系，逐区间计算语义覆盖和时间覆盖。定位使用扣除均匀背景后的区间分数，拒答使用基础边界模型加权的绝对区间证据。

**关键判据**　在相同投影、先验、温度预算、损失、解码和校准协议下，动态联合分配能否胜过逐词 Attention、静态前景偏置及事后过载惩罚？定位和拒答分别验证。若只胜过无分支的 RaTSG，结论仅限于新增分支整体有效。

## 1. 依据、目标与约束

### 1.1 历史结果与归因修正

| 数据集 | 同环境 RaTSG，mIoU / Acc | 历史变体，mIoU / Acc | 主要问题 |
|---|---|---|---|
| Charades-RF，1024 维，阈值 0.5 | 60.99 / 75.54 | E2，61.87 / 75.22 | HasAns 68.01 → 62.31，PosOnly-mIoU 51.91 → 49.80 |
| ActivityNet-RF，500 维，阈值 0.4 | 59.86 / 80.28 | E3，59.89 / 80.35 | 综合增益很小，需排查扩框和错误贴尾 |

按[当前评测实现](util/runner_utils_light_t7.py#L77)，正确拒答记 IoU 为 1。正负各半且各项用比例表示时，$\mathrm{mIoU}=(\mathrm{NoAnsAcc}+\mathrm{HasAnsAcc}\times\mathrm{TP\text{-}IoU})/2$。Charades E2 的 +0.88 点可拆成拒答贡献 +2.53、正例贡献 −1.65。R1 也受正确拒答影响，必须同时报告强制接答的纯定位结果。

旧版 [modal_symmetric](model/gdd_ot.py#L164) 在收敛后，将真实词总质量归一化为 1。记真实前景质量为 $G_f$、背景质量为 $B_f$、未匹配质量为 $D$、前景占比为 $p$。由 $G_f+B_f+D=1$ 和 $G_f\le p$ 只能推出 $D\ge1-p-B_f$。背景也可承接匹配，原计划中 $D\ge1-p$ 的无条件下界不成立。

冻结 E2 权重，仅把旧求解器迭代数提高至 80，短片段验证样本的平均容量利用率 $\operatorname{mean}(G_f/p)$ 为 37.16% / 29.25%（Charades / ActivityNet）。因此需区分容量限制、视觉相似度不足和监督目标缺失。短片段定义与取样见第 7 节。

### 1.2 设计取舍

- 保留零初始化残差投影、WeightedPool、可消融局部高斯平滑、FP32 对数域计算、token-0 监督、LayerNorm、标签平滑和验证集冻结阈值。
- 用单侧超容量惩罚替换视频端双侧 KL。允许同一帧支持人物、物体和动作，避免强制不同词分占不同时间格。词端保留 dustbin，背景帧可闲置。
- 取消 OT 对 `raw_logits2` 的直接注入、固定 0.95 前景质量目标、视频级 TopK BCE、259 维拼接和额外的 `ell_ot` 重复融合。ActivityNet 训练集有 5,050/37,421 个正例的真实片段短于原 TopK，短事件需要独立评测。
- 以合法区间的期望 IoU 替换期望端点 GIoU。Packed BiLSTM 作为独立减参实验，所有强对照统一解码器。
- 同环境同特征下争取两数据集 mIoU、Acc、R1@0.5/0.7、PosOnly-mIoU 提升 1.5–2.5 点，并争取最终可训练参数量低于复现基线。以上均为研究目标，目前没有 v3 性能预测或减参实测。

## 2. 架构与数据流

```mermaid
flowchart TD
    V["视频编码 v0"] --> CQ["CQAttention 与 FusionModule"]
    Q["文本编码 q0"] --> CQ
    CQ --> FG["原生前景概率 a"]
    CQ --> REL["全局拒答 logit z_rel"]
    CQ --> DEC["token-0 与起止边界头"]
    FG --> DEC
    DEC --> P["基础区间分布 P_base"]
    DEC --> NULL["token-0 对数几率 ell_0"]
    V --> S["残差投影与帧词相似度"]
    Q --> S
    Q --> C["WeightedPool 词权重 c"]
    FG --> K["停止梯度的帧容量 kappa"]
    S --> OT["全视频软容量 OT"]
    C --> OT
    K --> OT
    OT --> T["传输矩阵 T 与未匹配质量 d"]
    T --> E["语义覆盖 C 乘时间覆盖 B"]
    E --> R["扣除均匀背景的 R"]
    R --> LOC["合法区间重排序"]
    P --> LOC
    E --> A["绝对区间证据加权"]
    P --> A
    NULL --> CAL["拒答校准"]
    REL --> CAL
    A --> CAL
    LOC --> OUT["输出区间或 No Answer"]
    CAL --> OUT
```

每个视频查询对独立求解。下文省略 batch 维度，$n$ 为有效帧数，$q$ 为有效词数，$t=1,\ldots,n$，$j=1,\ldots,q$。0 号位置专供拒答，不能进入 OT 或合法区间集合。$\operatorname{sg}$ 表示停止梯度。

训练时正例与错排负例各走一次相同分支。正例的 GT 只用于损失和诊断，容量、传输、区间评分及拒答特征都来自推理时可得的输入。负例使用对应负视频的实际长度、mask 和前景预测。

## 3. 自适应视觉容量约束 OT

### 3.1 相似度与语义需求

在 [FeatureEncoder 输出](model/model.py#L207) 上使用两个无偏置残差投影，维度 128 时新增 $2\times128^2=32{,}768$ 个权重。在模型递归初始化完成后将两个投影置零。

$$
S^{raw}_{tj}=\frac{\cos(v_t^0+W_vv_t^0,\ q_j^0+W_qq_j^0)}{\tau_{ot}},
\qquad
c_j=\frac{\alpha}{q}+(1-\alpha)\operatorname{sg}(\alpha_j^q).
$$

$\alpha_j^q$ 取自原生 WeightedPool 的有效词注意力，初始 $\alpha=0.5$。padding 置零，保证 $\sum_j c_j=1$。仅切断经 $c$ 的梯度，保留原生池化路径和相似度路径的梯度。对照实验包括均匀词权和允许词权反传。

沿有效时间轴对每个词做可选的高斯平滑，初始 $\sigma=1$、核宽 7。分子卷积 `S_raw × mask`，分母卷积 `mask` 后归一化得到 $S$。首轮沿用探针的共享吸收槽得分 $z_j=0.3\,\operatorname{mean}_{valid}(S)+b_z$，$b_z$ 初始为 0。所有对照共享此定义。

### 3.2 视觉容量

令 $a_t=\sigma(l_t^{fg})$ 来自 [FusionModule](model/model_components.py) 原始前景分支，按有效帧归一化为 $\bar a_t=a_t/\sum_u a_u$。当总和极小时回退到均匀分布。定义

$$
r_t=\frac1n,\qquad
\kappa_t=\gamma_c\left[\frac{\delta}{n}+(1-\delta)\operatorname{sg}(\bar a_t)\right].
$$

初始 $\delta=0.2,\ \gamma_c=1.5$。$r_t$ 是长度归一化的参考测度，$\kappa_t$ 是开始收费的软容量，二者分开。高可信前景可以承接更多词，未使用的容量不收费。前景分支继续接受帧监督，不能通过容量路径自行放宽惩罚。监控错误前景先验对短片段的影响。

### 3.3 目标函数与求解

令 $T\in\mathbb R_+^{n\times q}$，$d_j$ 为未匹配词质量，$m_t=\sum_jT_{tj}$。每个有效词满足 $\sum_tT_{tj}+d_j=c_j$。先验矩阵 $R^0_{tj}=r_tc_j$，吸收槽行 $R^0_{0j}=c_j$，传输矩阵按相同顺序增广为 $\bar T$。使用广义 KL，即按元素求和 $x\log(x/y)-x+y$，允许参考测度与传输计划总量不同。

$$
D_+(m\Vert\kappa)=
\begin{cases}
m\log(m/\kappa)-m+\kappa,&m>\kappa,\\
0,&m\le\kappa.
\end{cases}
$$

$$
\max_{T,d}\quad
\sum_{tj}T_{tj}S_{tj}+\sum_jd_jz_j
-\varepsilon D_{\rm KL}(\bar T\Vert R^0)
-\tau_v\sum_tD_+(m_t\Vert\kappa_t).
$$

令 $Z=S/\varepsilon$，$\rho=\tau_v/(\tau_v+\varepsilon)$，词列缩放变量 $v_j$ 吸收 $\log c_j$。令 $u=0$，先按下式做一次列初始化，之后交替更新，最后一步必须为列更新。

$$
u_t=-\rho\left[\log r_t+\operatorname{LSE}_j(Z_{tj}+v_j)-\log\kappa_t\right]_+,
$$

$$
v_j=\log c_j-\operatorname{LSE}\left(
z_j/\varepsilon,\ \{\log r_t+Z_{tj}+u_t\}_{t=1}^n\right).
$$

$$
T_{tj}=r_t\exp(Z_{tj}+u_t+v_j),\qquad
d_j=\exp(z_j/\varepsilon+v_j).
$$

- 初始 $\varepsilon=0.10,\ \rho=0.4$，对应 $\tau_v\approx0.0667$。先用 12 轮，在固定样本上与高迭代解比较。列守恒只验证最后一次归一化，另测再做一次行更新的最大残差。
- $\rho=0$ 时逐词在 $[Z_{tj}+\log r_t,\ z_j/\varepsilon]$ 上做 Softmax，再乘 $c_j$，得到严格等温对照。若所有帧均未超载，动态解也退化为独立分配。
- 关闭自动混合精度，求解与质量聚合使用 FP32。LSE 排除 padding，输出显式清零无效行列。避免对全无效切片进行 `-inf - (-inf)`。拒绝空视频或空查询并记录样本标识。
- 返回 $T,d,m,D=\sum_jd_j$、超容量质量 $\sum_t[m_t-\kappa_t]_+$、行残差和列残差。训练时保持对投影及相似度的可微性。对照记录从独立解到动态解的传输变化量和排名变化。

## 4. 从完整传输矩阵核验连续区间

### 4.1 语义覆盖与时间覆盖

遍历有效闭区间 $\mathcal I=\{[s,e]\mid 1\le s\le e\le n\}$。对任意 $I$，令 $l=e-s+1$，定义

$$
x_j(I)=\sum_{t\in I}T_{tj},\qquad M_I=\sum_jx_j(I),\qquad
C(I)=\left(\sum_j\sqrt{c_jx_j(I)}\right)^2.
$$

$C(I)\le M_I$，当词支持与需求成比例时取等。例如四词权重均为 0.25，区间内分配为 $(0.25,0.25,0,0)$ 或 $(0.125,0.125,0.125,0.125)$ 时，总质量都是 0.5，但 $C$ 分别为 0.25 和 0.5。仅使用 $m_t$ 会丢失这一区别。

$C$ 随区间扩大单调不减，因此加入时间覆盖项。令 $M_I=0$ 时 $B(I)=E(I)=0$，否则

$$
B(I)=\frac{(\sum_{t\in I}\sqrt{m_t})^2}{lM_I},\qquad
E(I)=C(I)B(I),\qquad 0\le E(I)\le M_I\le1.
$$

若总匹配质量为 1，所有词按 $c_j$ 在长度为 $h$ 的 GT 内均匀分布，背景为零，则给定长度 $l$ 的最佳重叠区间满足 $E(I)=\min(l/h,h/l)$，真实区间达到唯一最大值。真实动作常有稀疏关键帧或间歇，需验证 $B$ 是否过度惩罚长事件。该评分也无法单独证明动作顺序、语义关系或同一事件身份。

### 4.2 定位使用相对证据

令 $V=[1,n]$，$C_V=C(V)$，基础起止 logits 分别为 $a_s^{start}$ 和 $b_e^{end}$。

$$
\begin{aligned}
L_{\rm base}(I)&=a_s^{start}+b_e^{end},&
P_{\rm base}&=\operatorname{softmax}_{\mathcal I}(L_{\rm base}),\\
R(I)&=E(I)-\frac{l}{n}C_V,&
L_{\rm loc}(I)&=L_{\rm base}(I)+\beta_{\rm ot}R(I),\\
P_{\rm loc}&=\operatorname{softmax}_{\mathcal I}(L_{\rm loc}),&
I^*&=\arg\max_{I\in\mathcal I}L_{\rm loc}(I).
\end{aligned}
$$

- 当每个词的匹配质量沿时间均匀分布时，所有区间 $R(I)=0$。全片均匀的真实长事件由基础头定位，不能承诺 OT 在该情形下提升。
- $\beta_{\rm ot}$ 初始 0.5，约束在 $[0,4]$，按训练进度逐步引入。报告相对基础解码的区间改变率、改对率和改错率。允许 $\beta_{\rm ot}=0$。
- 与[旧版解码](model/model.py#L269)的起止**概率相加**区分开。B2 及后续对照统一使用合法区间的 **logits 相加**，一次联合 argmax 返回同一候选的两个端点。保留旧解码供历史复现。
- 按 [data_util.py](util/data_util.py#L142) 使用 1-based 闭区间。若内部移除 token-0 并改用零基数组，标签同步减一，输出时还原。区间长度、交集均有 `+1`。测试仍由现有时间映射和连续时间 IoU 评测。

### 4.3 拒答使用绝对证据

$$
E_{\rm video}=\sum_{I\in\mathcal I}\operatorname{sg}(P_{\rm base}(I))E(I).
$$

拒答只用原始基础区间分布加权。所有合法区间参与归一化，训练时也不向拒答特征添加 GT 窗或扰动窗。$P_{\rm base}$ 在这条路径停止梯度，$E$ 保留配对损失梯度。单独监控全局匹配质量 $1-D$ 和 $C_V$，默认不再把它们叠加进融合头。

取 `noanswer=1`。关系分数 $z_{\rm rel}$ 在分类线性层前使用 LayerNorm，送入 token-0 的原始特征保持不变。token-0 使用真实位置上的 logsumexp 计算精确对数几率。

$$
\ell_0=\tfrac12\left[
a_0^{start}-\operatorname{LSE}_{s=1}^n a_s^{start}
+b_0^{end}-\operatorname{LSE}_{e=1}^n b_e^{end}\right],
\qquad
\ell_{\rm support}=-\operatorname{logit}(E_{\rm video}).
$$

$$
P_{\rm no}=\sigma\left(w_1\hat z_{\rm rel}+w_2\hat\ell_0+
w_3\hat\ell_{\rm support}+b\right).
$$

带帽变量用校准数据的均值、标准差标准化。首轮冻结主干和证据，拟合非负权重的逻辑回归，$w_3$ 从接近零开始，允许为零。仅在**离线校准特征**上将概率保护到 $[10^{-6},1-10^{-6}]$。训练 OT 的损失直接用质量，不用硬裁剪后再计算概率 BCE。

以 $P_{\rm no}\ge t$ 输出空结果，否则输出 $I^*$。始终保留 $z_{\rm rel}+\ell_0$ 两路校准基线。低定位质量可能来自边界误差，不能直接当作无答案标签。若区间证据无法改善两路校准基线，应保留定位分支，单独报告拒答结果。

### 4.4 计算和数值保护

全视频仅需一次 OT。沿时间维分别计算 $T$ 和 $\sqrt m$ 的前缀和，并在左侧补零。按起点或候选分块，通过 `prefix[e] - prefix[s-1]` 求各项。$n=128$ 时有 8,256 个合法区间。求解复杂度 $O(Knq)$，评分复杂度 $O(n^2q)$，无需对每区间重新求解或构造区间两两比较矩阵。

前缀差因浮点舍入可能出现微小负值，开方前作非负保护。对零质量分支使用安全分母和零输出，避免 `sqrt(0)` 的无限导数。可用 $\sqrt{x+\epsilon_s}-\sqrt{\epsilon_s}$ 做训练期平滑，初始 $\epsilon_s=10^{-12}$，验证与 FP64 直接求和结果的误差、均匀输入残差及反向梯度。仍需监控极小质量的梯度峰值。

## 5. 训练目标与优化

### 5.1 正例的候选区间监督

记 GT 为 $G=[s^*,e^*]$。在训练时生成以下区间，经边界截断、去重、去除 GT 和空区间后构成 $\mathcal N(G)$。

| 候选 | 构造 | 目标 |
|---|---|---|
| 截断 | 分别从左、右删除 20%–50% 长度 | 检查动作是否缺失 |
| 扩张 | 以原中心为基准扩至 1.5 倍、2 倍，必要时向另一侧平移 | 抑制过宽框 |
| 等宽错位 | 左右平移半个或一个 GT 宽度 | 排除相似错位事件 |
| 贴尾 | 保留起点，终点延至 $n$ | 检查过度向后扩张 |

候选只提供相对定位质量监督，不能直接标成无答案。单帧、贴边和全片 GT 跳过不适用的构造。若同视频存在该查询的其他已知正确区间，排除会误罚正确匹配的候选。按每个视频先求均值，无候选时该项为零。

$$
\begin{aligned}
L_{\rm rank}&=\operatorname{mean}_{I\in\mathcal N(G)}
\left[\mu(1-\operatorname{IoU}(I,G))-R(G)+R(I)\right]_+,\\
L_{\rm support}&=[\mu_c-C(G)]_+,\\
L_{\rm IoU}&=1-\sum_{I\in\mathcal I}P_{\rm loc}(I)\operatorname{IoU}(I,G).
\end{aligned}
$$

$L_{\rm support}$ 只要求一定程度的语义支持，避免把所有词强制压入 GT。$L_{\rm IoU}$ 直接对合法候选的 IoU 求期望，保留多峰分布信息。以上三项只作用于有答案样本。

### 5.2 同句正负视频监督

同一查询 $Q$ 对应训练正视频 $V^+$ 和错排负视频 $V^-$，使用

$$
L_{\rm pair}=\left[\mu_p-E_{\rm video}(V^+,Q)+E_{\rm video}(V^-,Q)\right]_+.
$$

复用[现有负采样](model/gdd_ot.py)，统一采用 `derangement`。额外核验真实视频 ID、已知同查询正配对，排除明显假负样本。疑似语义重叠样本仅按训练集信息降低权重，记录规则、命中率和有效样本数。若找不到可靠负例则跳过，所有对照使用同一负例及权重。验证集的同句正负配对仅用于评估。

### 5.3 总损失

$$
\begin{aligned}
L=&\ L_{\rm CE}+\lambda_{\rm bf}L_{\rm bf}+
\lambda_{\rm rel}L_{\rm rel}+\lambda_{\rm IoU}L_{\rm IoU}\\
&+\lambda_{\rm rank}L_{\rm rank}+
\lambda_{\rm sup}L_{\rm support}+\lambda_{\rm pair}L_{\rm pair}.
\end{aligned}
$$

- $L_{\rm CE}$ 保留正例起止标签和负例 token-0 双头 CE。$L_{\rm rel}$ 在 $z_{\rm rel}$ 上使用 BCEWithLogits，正视频目标 0.05，负视频目标 0.95。[数据标签约定](util/data_loader_light_t7.py#L43)不变。
- $L_{\rm bf}$ 只计算有效帧 BCEWithLogits。正视频内前景、背景分别求均值后等权合并，无背景时仅取前景。负视频在有效帧上求均值，最后正负视频等权平均。B2 与所有强对照共用。
- 记录加权后各项对共享编码器和投影层的梯度范数、夹角、裁剪触发率。校准器首轮离线拟合，不把校准梯度反传到主干。

### 5.4 原型起始配置

| 部分 | 建议初值 |
|---|---|
| OT | `tau_ot=0.5`，`ot_eps=0.10`，`uot_lambda=0.4`，`sinkhorn_iters=12`，`ot_rho=0.3`（吸收槽均值系数），`b_z=0` |
| 容量和词权 | `capacity_floor=0.2`，`capacity_scale=1.5`，`query_uniform_ratio=0.5`，`aca_sigmas=1` |
| 区间 | `ot_loc_beta=0.5`，`rank_margin=0.2`，`support_margin=0.4`，`pair_margin=0.15` |
| 基础损失 | `lambda_ce=1`，`lambda_bf=4`，`lambda_rel=3`，`lambda_iou=0.5` |
| 新增监督 | `lambda_rank=1`，`lambda_support=0.25`，`lambda_pair=0.5` |
| 训练 | `batch_size=16`，`drop_last=True`，`init_lr=2e-3`，`warmup_proportion=0.05`，`wd=0.01`，`clip_norm=1`，首轮 `seed=12345` |

以上是待验证起点。区分 `uot_lambda` 与吸收槽的 `ot_rho`。偏置、归一化参数及 OT 标量不施加权重衰减。端到端训练前 10% 预热主干，10%–30% 线性引入新增 OT 损失和定位残差，之后联合优化。冻结主干的快速验证直接从同一 B2 权重开始，不重复预热主干。

## 6. 证明动态传输贡献的实验设计

### 6.1 主对照矩阵

| 组别 | 配置 | 可回答的问题 |
|---|---|---|
| B0 | 历史 RaTSG 权重，保留原解码和原固定阈值 | 同环境历史参考 |
| B1 | 对齐采样和预算的 RaTSG，加 warmup、LN、标签平滑及平衡选模 | 训练与选模改动有多大影响 |
| B2 | B1 加平衡帧 BCE、联合区间 logits、期望 IoU 和 `z_rel + p0` 校准 | 强无匹配分支基线 |
| A1 | B2 加同容量投影、逐词 Softmax + dustbin、完整区间评分及第 5 节新增监督，$\rho=0$ | 独立 Attention 能否完成任务 |
| A2 | A1 加由同一 $\kappa_t$ 构造的静态前景偏置 | 收益是否只来自前景先验 |
| A3 | A1 完成独立分配后扣除过载惩罚，不重新分配 | 是否需要动态重新分配 |
| O1 | A1 改为动态行更新，$\kappa_t=\gamma_c/n$ | 均匀容量的联合竞争是否有效 |
| O2 | O1 加自适应容量 | 查询条件化容量是否有用 |
| O3 | O2 权重加完整三路拒答校准 | 相对两路校准的增量 |

**控制变量。** A1–O2 共用投影维度与初始化、词权重、相似度、核、吸收槽、候选、监督、负样本、优化预算和解码器。首轮比较同温 A1 与 O2，再给每组相同温度搜索预算。原 v2 双侧 KL 的等效温度推导不能直接套用到单侧容量。对 A1–O2 的每份权重都评估两路与三路校准，O3 是最终组合名称。比较拒答时不能让 O3 独享额外输入或拟合预算。

- A2 的初始实现可在真实帧 `Z` 上加 $\eta\log(\kappa_t/(\gamma_c r_t))$，不改 dustbin，$\eta$ 在开发数据上选择。
- A3 的初始实现可令 $o_t=D_+(m_t\Vert\kappa_t)$，按区间扣除 $\eta\sum_{t\in I}o_t$，传输矩阵保持独立解。将扣罚后的证据同时用于定位与拒答，绝对证据限制在 $[0,1]$，报告截断率。A2、A3 的偏置和扣罚强度需事先确定搜索范围。
- 对最强组另做单因素消融。依次移除语义覆盖（$C\to M_I$）、时间覆盖（$B\to1$）、定位残差、排序损失、配对损失、平滑以及词权重。记录哪些变化只影响拒答、哪些改变真实边界。
- 参数量按相同口径分别报告总量、冻结量、可训练量和推理开销。若采用双向 `DynamicRNN(64/方向)`，对 B2–O3 同步启用，使用含 token-0 的长度打包和固定长度解包。理论上两个 LSTM 共减少 65,536 个权重，抵消两个 128 维投影后约减少 32K，仍需计入其他层并核对历史权重结构。单向版本保留用于独立归因。

### 6.2 评测与数据隔离

1. 固定训练、校准和选模数据清单。第一版建议在官方验证集内部按原始查询来源视频分组，固定划出校准子集，其余用于选模和定阈值。同句正负对留在同一分组。样本有限时可用交叉拟合得到折外分数。记录配对后负视频跨组复用情况。所有模型共用同一划分，禁止在测试集上拟合、选阈值或选模型。
2. 在选模数据上扫描 $t\in[0.10,0.90]$，步长 0.02，按 $0.5(\mathrm{mIoU}+\mathrm{Acc})$ 选 checkpoint 和单一阈值 $t_B$。并列时优先较早轮次，再选最接近 0.5 的阈值。保存权重标识、标准化统计、校准系数、划分、阈值和配置。主表按各模型冻结的 $t_B$ 评测，并列报告 Charades 0.5、ActivityNet 0.4。历史 B0 若仅有固定阈值结果，单列或用同协议重评，不能混用。
3. 历史 B0 与 E2 配置的总步数为 Charades 77,600 / 77,500、ActivityNet 350,850 / 350,700。历史复现和新训练组分别标注。强对照锁定采样、`drop_last`、总步数、优化器、特征、数据和主干初始权重。
4. 缓存中验证与测试共享视频为 Charades 699/1,035、ActivityNet 4,885/4,885。沿用官方划分，公开重叠情况，不将其描述为未见视频独立检验。
5. 关键组 B2、最强 Attention、O2/O3 至少三个配对种子。报告均值、标准差、逐种子差值和配对置信区间。定位按视频聚类重采样，同句拒答考虑源视频和目标视频复用。只在开发数据上决定实验方向。

### 6.3 必报诊断

| 维度 | 记录内容 |
|---|---|
| 纯定位 | 全部正例强制接答的 PosOnly-mIoU、R1@0.5/0.7、起止绝对误差除以时长、预测宽度与真实宽度之比 |
| 拒答 | Acc、HasAns、NoAns、各路及融合 AUROC、同句配对正确率、校准误差、加入 OT 后纠错数与引错数 |
| 联合任务 | mIoU、R1@0.3/0.5/0.7、全体正例中接答且定位命中比例、正确拒答和正例分别对 mIoU 的贡献 |
| 机制 | $D,C_V,E_{\rm video}$、超载频率和质量、传输重分配量、$R$ 对候选排序的改变率、各项梯度及推理耗时和显存 |
| 分桶 | 前景占比小于 0.15、单帧、全片、不同视频长度、GT 中段结束和 GT 真贴尾。分开统计错误贴尾率与真贴尾召回 |

以相同样本交叉重算四种组合，固定 B2 的接答决策换 O2 的框，固定 B2 的框换 O3 的决策，再与两个原组合对比。分开解释定位变化、拒答变化及二者交互。

**压力测试。** 同时报告 GT 胜截断窗、扩张窗、等宽错窗、贴尾窗的比例。另用同视频关键词部分重合而 GT IoU 不超过 0.1 的两条查询，判断各自 GT 是否胜过对方 GT。可用训练句频不超过 5% 的英文词构造交集且双方各有独有词的代理子集。此前验证缓存统计得到同视频对 62 / 14,292 组、部分词重合负样本 114 / 4,382 条。该规则不能确认语义缺失，Charades 小样本仅作探索。

## 7. 已有只读探针及局限

**下表均为冻结旧 E2 编码器的验证集结果。没有训练投影、排序监督、配对监督或校准器，不能作为 v3 最终成绩。** 两个数据集顺序始终为 Charades、ActivityNet。

- 权重为 [GDD_E2_70525.t7](checkpoints/charades_rf/GDD_E2_charades_RF_i3d_128/model/GDD_E2_70525.t7) 和 [GDD_E2_327320.t7](checkpoints/activitynet_rf/GDD_E2_activitynet_RF_i3d_128/model/GDD_E2_327320.t7)。CPU eval，取缓存 `val_set` 正例中 $(e^*-s^*+1)/n<0.15$ 的记录。Charades 全部 192 条，ActivityNet 按缓存顺序使用 `random.Random(12345).sample` 抽 512 条。
- 使用原生编码、零残差投影、0.5 混合词权、掩码归一化高斯核、$b_z=0$ 和第 5.4 节初值。逐词 Softmax 与动态容量仅改变 $\rho=0/0.4$。比较 $R(G)>R(I)$。错窗优先使用紧邻左侧的等宽区间，左侧不足时用右侧。两倍框以原中心扩张，越界则整体平移。
- 同句正负对在这两份缓存上可由 `sentence_id` 末段 `1xxx` 对应 `0xxx` 找回，必须逐条确认文本相同且视频不同。完整验证集分别可构成 1,860 和 17,505 对。下表仅使用上述短片段对应的 192 和 512 对，按正视频证据严格大于负视频计胜，token-0 用 $-\ell_0$。正式统计另报平局比例。

| 数据集 | 方法 | GT 胜等宽错窗 | GT 胜两倍扩框 | 同句配对，$1-D$ | 同句配对，$E_{\rm video}$ | 同句配对，原 token-0 |
|---|---|---:|---:|---:|---:|---:|
| Charades | Softmax + dustbin | 75.52% | 64.06% | 67.71% | 62.50% | 82.29% |
| Charades | 自适应容量 OT | 76.04% | 62.50% | 68.75% | 62.50% | 82.29% |
| ActivityNet | Softmax + dustbin | 72.07% | 46.68% | 71.09% | 67.77% | 86.72% |
| ActivityNet | 自适应容量 OT | 72.07% | 45.31% | 71.48% | 67.58% | 86.72% |

探针能较常区分等宽错窗，但 ActivityNet 上 GT 胜两倍扩框的比例不足一半。动态容量未稳定胜过同温 Attention，单路区间证据也弱于 token-0。优先验证扩框排序监督和对 token-0 错例的增量价值，不据此预设 OT 有效。

## 8. 实施顺序、文件边界与验收

### 8.1 后续代码落点

| 文件 | 计划职责 |
|---|---|
| [model/gdd_ot.py](model/gdd_ot.py) | 新增残差投影、掩码平滑、单侧容量求解、独立 Attention 与诊断，保留旧类 |
| [model/model_components.py](model/model_components.py) | 暴露词权重与前景 logits，平衡帧损失、区间前缀和评分、期望 IoU、可选 Packed BiLSTM |
| [model/model.py](model/model.py) | 新路径开关、正负视频分支、联合区间解码、排序和配对损失、证据输出、初始化与优化器参数组 |
| [main.py](main.py) | 配置、日程、划分和选模、checkpoint 与校准器绑定，旧配置缺失字段时回退旧路径 |
| [util/runner_utils_light_t7.py](util/runner_utils_light_t7.py) | 缓存评测输出、校准、冻结阈值、分桶及交叉重算，支持无 OT 的基线 |
| [scripts/](scripts/) | 统一实验入口、种子与数据配置、评估命令及机制检查，独立保存 v3 产物 |

旧 E1–E4 脚本、权重加载和原始数值路径需保持兼容。`data/` 与 `datasets/` 为共享链接，禁止覆盖缓存。先用历史权重验证现有路径，再启用新分支。

### 8.2 Phase 0 · 数学和工程单测

- [ ] FP32 有效列守恒和总质量误差均小于 $10^{-5}$。另测行固定点残差以及 12 轮与高迭代参考解的偏差。
- [ ] $\rho=0$ 与显式逐词 Softmax + dustbin 一致。构造有、无过载两例，确认过载时其他词会重分配，未过载时不收取低利用率惩罚。
- [ ] 对均匀传输矩阵检验 $R(I)=0$。同总质量的四词例符合第 4.1 节结果。理想 GT 支持下验证评分峰值，另测单点脉冲、同帧多词和分散多峰。
- [ ] 检验单帧、两帧、全片、贴尾、无有效扰动候选、极小匹配质量和随机 padding。所有有效输出与梯度有限，非法区间永不入选。
- [ ] 前缀和与直接求和一致。检查索引往返、token-0、正负标签方向、停止梯度路径、初始化后零投影及旧权重兼容性。
- [ ] 两个数据集各跑一次真实 `batch_size=16` 前反向，记录峰值显存、耗时、参数量和各损失梯度。单测通过后再启动正式训练。

### 8.3 Phase 1–3 · 分阶段判断

1. **冻结主干验证。** 在两个数据集上分别训练或复用同协议 B2。冻结相同主干，仅训练匹配投影、吸收槽和分支标量。优先比较 A1、A2、O2，再用 A3 和 O1 拆解过载惩罚与容量来源。看 GT 胜扩框、同视频相似动作、同句配对和 token-0 纠错。
2. **端到端验证。** 对 B2、最强 Attention 和动态 OT 使用一致预算，完成区间排序与配对训练。冻结主干探针不决定最终胜负。若 OT 只在单一分桶有效，报告适用范围，检查过载是否真正激活及前景先验是否错误。
3. **正式验收。** 完成配对多种子、独立校准、统一阈值协议、复杂度和分路消融。若定位收益只来自新评分与监督，将贡献归给区间核验。若拒答未超过两路校准，保留该基线。只有动态 OT 在强对照下获得可重复的独立增益，才将对应收益归给联合传输。

### 8.4 研究定位与相关工作

[RaTSG](https://proceedings.neurips.cc/paper_files/paper/2024/hash/4b96695d9885f038110b8b16ef50e882-Abstract-Conference.html) 和 [Moment of Untruth](https://openaccess.thecvf.com/content/WACV2025/papers/Flanagan_Moment_of_Untruth_Dealing_with_Negative_Queries_in_Video_Moment_WACV_2025_paper.pdf) 涉及无匹配查询下的定位与拒答。[QUOTE](https://arxiv.org/abs/2612.02686) 与 [ABRR](https://arxiv.org/abs/2611.13310) 两篇预印本分别探索非平衡 OT 视觉压缩和边界细化。本文拟验证的区别是利用查询条件化的软容量分配词帧证据，再用同一传输矩阵核验连续区间并辅助拒答。现阶段没有完成全面查新，不主张已证明首创性。
