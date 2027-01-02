# 模块 2 方案三：不确定性感知与风险自适应定位决策框架（AURG v2 修订版）

> **方案代号**：`Plan_03_Uncertainty_Risk_Adaptive_Grounding`（简称 **AURG**: *Ambiguity-aware Uncertainty-calibrated Risk-adaptive Grounding*）
> **衔接基线**：模块 1 `PSV-module`（`NCPS-VTG-R01`，`/data/chenyuan/videogrounding/work2/PSV-module`，Commit `29be0e2`，只读未修改）
> **适用数据集**：`Charades-STA-RF`（`fps=1`, `strides=(1,2,4,8)`, `K=256`）与 `ActivityNet-RF`（`fps=0.5`, `strides=(1,2,4,8,16)`, `K=64`）
> **运行环境**：`/data/chenyuan/environments/causalvtg/bin/python`（`torch==2.2.1+cu118`, `numpy`, `scipy==1.16.3`, `scikit-learn==1.4.1.post1`, `nncore==0.4.4`；**零** `einops` / `mamba-ssm` / `causal-conv1d` / `flash-attn` / `timm` 依赖；单卡 24 GB TITAN RTX / RTX 3090）
> **修订记录（v2 — 逐项闭环评审意见）**：
> 1. **[CRITICAL] 修复 CRC 可交换性违规**：`dev_rf` 内部严格按视频分组切分为互不重叠的 `dev_fit`（60% 视频：拟合 `kappa_ep`/`tau_cal`/`QDeltaMDSLLR`/`LR_pi`/`LR_mu`）与 `dev_cal`（40% 视频：严格未参与任何拟合，执行 `crc_get_lhat_bad_accept`）；明确标注 `train_sub`（90%）→ `full_train`（100%）残余分布偏移假设（零测试集泄漏）。
> 2. **[Major] 消除 `gn_prec_inv` 内部矛盾**：统一规定每个检查点必须在其**自身匹配的训练潜在空间**中重算 `gn_prec_inv`（`train_sub` 检查点用 `train_sub` 特征；最终 `full_train` 检查点用 `full_train` 特征），并作为 buffer 打包进各自 `model.pth`（`strict=True`）。
> 3. **[Major] 补齐 `epoch` 传递钩子与无交集区间梯度**：新增 `AURGScheduleHook(Hook)`（参照 `tools/launch.py::NegTraceHook`）驱动 `beta: 1.0 -> 0.5` 退火与 `loss_tail_crt` warmup；并将 `loss_tail_crt` 中的 `IoU^diff` 替换为 **1D Generalized IoU（`GIoU_1D`）**，消除预测窗与 GT 无交集时的严格零梯度平台。
> 4. **[Moderate] 数学与统计口径修正**：`Q-DeltaMDS` 补齐 `1/2` 因子与 `slogdet` 对数行列式差，成为**精确高斯对数似然比 `QDeltaMDSLLR`**；显式区分**视频簇等权风险**与**查询等权 Open-Set `mIoU`** 的加权差异；更正 PSV 基线参数量为 **`9.66M`（Charades）/ `10.09M`（ActivityNet）**（`6.07M / 6.60M` 可训练主干 + `3.46M` 冻结语义头）；全面向量化 `laplace_expected_iou_and_mbr_batch` 消除 Python 样本循环。
> 5. **[Moderate] 补全 §5.2 纯 PyTorch 2.2.1 参考实现**：新增 `AURGBundleLoss`、`compute_temp_margin`、`QDeltaMDSLLR`、`AURGSemanticCalibrator` 与 `AURGScheduleHook` 完整可解析代码，并将 `use_mbr=False` 显著设为默认保守开关（呼应 P2 Round 1–6 教训）。

---

## 1. 方案概览与核心亮点

本方案针对开放集视频时序定位（Open-Set VTG）在完成模块 1（PSV）后仍存在的**双重结构性瓶颈**，提出一套完全基于 **2024–2026 顶会不确定性量化、共形风险控制与选择性预测理论** 的原创模块 2——**AURG（Ambiguity-aware Uncertainty-calibrated Risk-adaptive Grounding）**。

### 1.1 一句话总结

> 将模块 1 的“**确定性边界点回归 + 数据集常数贝叶斯阈值 $\theta = \log(1/\mu_{\text{dev}})$**”升级为“**单次前向异方差拉普拉斯边界建模与局部曲率代理方差估计 + `1D GIoU` 尾部风险训练 + 向量化确定性拉普拉斯求积 + 匹配隐空间高斯-牛顿杠杆与精确高斯似然比校准的样本自适应 Bayes-CRC 拒答规则**”，在不增加任何测试期多次采样的前提下，同时抬升 **正样本定位精度（`PosIoU`、`R1@0.7`）** 与 **开放集拒答决策收益（`Acc`、`mIoU`、`AUROC`）**。

### 1.2 核心亮点与四大原创组件

| 组件 | 英文缩写 | 作用阶段 | 解决的精准痛点 | 关键特性 |
| :--- | :--- | :--- | :--- | :--- |
| **1. 单次前向尺度因子化异方差边界头** | **SF-Laplace** | 训练 & 推理 | `coord_head` 仅输出确定性偏移且用无权重 `L1Loss`，无法刻画标注歧义与 `fps=0.5` 量化噪声 | 借鉴 `TIC-TAC`（ICML 2024）曲率感知方差思想，用 $O(T_\ell)$ 局部掩码有限差分替代高开销 `vmap(hessian)`；`β`-加权异方差拉普拉斯 NLL 保护均值梯度不退化 |
| **2. 端到端期望 IoU 质量头与 `1D GIoU` 尾部风险训练** | **E2E-IoU-CRT** | 训练 | 离线后处理无法塑形特征表征，平均 L1 对 `R1@0.7` 尾部误差不敏感，且普通 `IoU^diff` 在无交集时零梯度 | 借鉴 `CRT`（NeurIPS 2025）可微风险训练范式，联合监督候选真实 IoU 质量分 $\hat{u}_{i,m}$ 并施加基于 `1D GIoU` 的温度 sigmoid 尾部风险损失，`AURGScheduleHook` 控制 warmup 与退火，严格隔离 `loss_peak` 梯度 |
| **3. 向量化确定性拉普拉斯积分（可选 MBR）** | **Lap-Quad / MBR** | 推理 | 仅凭点预测 $(\hat{s}_i, \hat{e}_i)$ 无法估计样本级期望定位质量 $\hat{\mu}_i$ | 全批次并行 `[B, G^2]`（$G=7$，49 点逆 CDF 网格，零随机数采样），解析求取 $\hat{\mu}_i^{\text{Lap}}$、尾概率 $\hat{q}_{i,\tau}^{\text{Lap}}$；**默认 `use_mbr=False`**（规避 P2 Round 1–6 盲目偏移风险），仅在 `dev_fit`/`dev_cal` 显著获益时开启 |
| **4. 样本自适应 Bayes-CRC 与精确高斯似然比拒答器** | **Ada-Bayes-CRC** | 离线分划校准（`dev_fit` / `dev_cal`）& 推理 | PSV 用数据集常数 $\mu_{\text{dev}}$（Charades `0.5797` / ANet `0.4500`）替代样本真实 $\mu_i$，误拒高质量正样本并误收低质模糊样本 | 融合 `ACP-GN`（ICLR 2025）匹配隐空间末层高斯-牛顿杠杆、`SC-LR`（ICLR 2026）`TempMargin` + 精确高斯对数似然比 `QDeltaMDSLLR`（含 `1/2` 与 `slogdet` 项），以及在**独立留出 `dev_cal`** 上标定的 `CRC`（ICLR 2024 Spotlight）风险控制阈值 $\hat{\lambda}_{\text{CRC}}$ |

### 1.3 基线对齐基准（严格摘自 `PSV-module/DELIVERY_HANDOFF.md`）

| 数据集 | 配置 | `Acc` | `R1@0.3` | `R1@0.5` | `R1@0.7` | `mIoU` | `AUROC` | `PosIoU` | 现有常数阈值 $\theta=\log(1/\mu_{\text{dev}})$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Charades-STA-RF** | CausalVTG Table 3 | 84.78 | — | — | — | 67.86 | — | — | — |
| **Charades-STA-RF** | PSV Unified 5-seed mean | 86.72 | 78.84 | 74.84 | 65.99 | 70.24 | 0.9459 | 24.87 | `0.5452` ($\mu_{\text{dev}}=0.5797$) |
| **Charades-STA-RF** | PSV Unified `s7`（交付基线） | 86.77 | 79.46 | 75.40 | 66.64 | 70.64 | 0.9471 | 25.10 | `0.5452` ($\mu_{\text{dev}}=0.5797$) |
| **ActivityNet-RF** | CausalVTG Table 3 | 89.20 | — | — | — | 63.82 | — | — | — |
| **ActivityNet-RF** | PSV Unified 5-seed mean | 91.76 | 75.60 | 67.21 | 57.96 | 66.72 | 0.9740 | 22.18 | `0.7986` ($\mu_{\text{dev}}=0.4500$) |
| **ActivityNet-RF** | PSV Unified `s7`（交付基线） | 91.76 | 75.64 | 67.14 | 57.70 | 66.67 | 0.9741 | 22.07 | `0.7986` ($\mu_{\text{dev}}=0.4500$) |

> **关键观察**：ActivityNet-RF 上 `s7` 交付基线（`n_rows=34041`）中 `n_accept=17898, n_reject=16143, n_pos_rej=960, n_neg_acc=1844`。由于常数阈值忽略了单样本定位质量差异，大量真实高 IoU 正样本（`n_pos_rej=960`）被保守拒答，同时部分低 IoU 模糊正样本及难负样本（`n_neg_acc=1844`）被错误放行——这正是 AURG 的核心突破口。

---

## 2. 跨领域顶会/顶刊论文与官方代码库溯源表

本方案严格遵循排他性来源域要求：**仅选取 2024–2026 年已正式接收/发表于 ICML / NeurIPS / ICLR 的不确定性量化、共形风险控制与选择性预测顶会论文**，**零**视频时序定位/VMR/TSG 论文、**零** SSM/Mamba/频谱/小波、**零**目标检测框回归头、**零** LLM 注意力汇、**零**最优传输/双曲嵌入、**零** `einops` 依赖。全部 5 个官方 GitHub 仓库均已实际拉取并核验源码结构。

| # | 论文标题 | 作者 | 已核验会议与年份 | 原始领域 | 论文链接（OpenReview / arXiv） | 官方 GitHub 仓库与已核验源码 | 借鉴与改造的核心机制 |
| :---: | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1** | *TIC-TAC: A Framework For Improved Covariance Estimation In Deep Heteroscedastic Regression* | Megh Shukla, Mathieu Salzmann, Alexandre Alahi | **ICML 2024** | 深度异方差回归 / 不确定性量化 | [OpenReview: zdNTiTs5gU](https://openreview.net/forum?id=zdNTiTs5gU) / [arXiv:2310.18953](https://arxiv.org/abs/2310.18953) | [vita-epfl/TIC-TAC](https://github.com/vita-epfl/TIC-TAC)<br>已核验：`Univariate/loss.py` (`tic_loss`, `beta_nll_loss`, `faithful_loss`)、`Univariate/utils.py` (`get_tic_variance`, `_get_derivatives`)、`Univariate/regressor.py` (`Regressor`) | 借鉴“**方差应与预测曲率/局部敏感度耦合**”原理及 $\beta$-加权/解耦保护均值的损失对比设计；**改造**：抛弃高开销二阶 `vmap(hessian)` 与高斯假设，替换为 $O(T_\ell)$ 掩码一/二阶时序差分代理 + 有界异方差拉普拉斯分布 |
| **2** | *Conformal Risk Control* | Anastasios N. Angelopoulos, Stephen Bates, Adam Fisch, Lihua Lei, Tal Schuster | **ICLR 2024 Spotlight** | 共形预测 / 分布无关风险控制 | [OpenReview: kJ41Z9J3Wy](https://openreview.net/forum?id=kJ41Z9J3Wy) / [arXiv:2208.02814](https://arxiv.org/abs/2208.02814) | [aangelopoulos/conformal-risk](https://github.com/aangelopoulos/conformal-risk)<br>已核验：`core/get_lhat.py` (`get_lhat`) | 借鉴单调有界损失函数的有限样本风险控制定理 $\frac{n}{n+1}\hat{R}_n(\hat{\lambda}) + \frac{B}{n+1} \le \alpha$；**改造**：在严格独立留出 `dev_cal` 上控制开放集 VTG 单调错误接受损失 $L_i^{\text{BA}}(\lambda)=\mathbb{I}[\psi_i \ge \lambda](1 - y_i u_i)$，并显式刻画视频簇等权与查询等权估计量差异 |
| **3** | *Approximating Full Conformal Prediction for Neural Network Regression with Gauss-Newton Influence* | Dharmesh Tailor, Alvaro H. C. Correia, Eric Nalisnick, Christos Louizos | **ICLR 2025** | 事后共形回归 / 局部认知不确定性 | [OpenReview: vcX0k4rGTt](https://openreview.net/forum?id=vcX0k4rGTt) | [Qualcomm-AI-research/newton-influence-conformal](https://github.com/Qualcomm-AI-research/newton-influence-conformal)<br>已核验：`lib/crr.py` (`eval_crr_vovk`)、`README.md` | 借鉴“**无需留出额外训练切分，利用高斯-牛顿局部影响度量预测不确定性**”思想；**改造**：为**每个检查点**在其自身匹配的训练特征空间上离线预计算末层正则逆协方差 $\mathbf{\Lambda}^{-1}$ 并存入该检查点 buffer，推理期单次矩阵乘得杠杆 $h_i$ |
| **4** | *Conformal Risk Training: End-to-End Optimization of Conformal Risk Control* | Christopher Yeh, Nicolas Christianson, Adam Wierman, Yisong Yue | **NeurIPS 2025** | 端到端共形风险优化 | [OpenReview: iOMnn1hSBO](https://openreview.net/forum?id=iOMnn1hSBO) / [arXiv:2510.08748](https://arxiv.org/abs/2510.08748) | [chrisyeh96/conformal-risk-training](https://github.com/chrisyeh96/conformal-risk-training)<br>已核验：`run_polyp.py` (`calc_fnr`, `calc_fpr`, `fpr_loss`, `e2ecrc`)、`problems/nonrobust.py` (`NonRobustProblem`) | 借鉴“**将事后风险校准目标可微松弛并回传训练期，以同时改善尾部风险与平均效用**”范式；**改造**：在 `AURGBundleLoss` 中加入端到端候选 IoU 质量监督与基于 `1D GIoU` 的温度 sigmoid 尾部定位风险损失 $\mathcal{L}_{\text{tail}}$（无交集仍有强吸引梯度） |
| **5** | *Know When to Abstain: Optimal Selective Classification with Likelihood Ratios* | Alvin Heng, Harold Soh | **ICLR 2026 Poster** | 选择性预测 / 最优拒答决策论 | [OpenReview: Hkg4TI9xl](https://openreview.net/forum?id=Hkg4TI9xl) / [arXiv:2505.15008](https://arxiv.org/abs/2505.15008) | [clear-nus/sc-likelihood-ratios](https://github.com/clear-nus/sc-likelihood-ratios)<br>已核验：`scores/rlog.py` (`RLog`)、`scores/delta_mds.py` (`DeltaMDS`, `get_mean_prec`)、`calculate_selector_scores.py` | 借鉴基于 Neyman–Pearson 引理的最优拒答双信号：`RLog`（Top-2 边际差）与 `DeltaMDS`（正确/错误条件马氏距离差）；**改造**：重构为时序非重叠竞争峰边际 `TempMargin` 与带 Ledoit-Wolf 收缩正则化、含精确 `1/2` 与 `slogdet` 项的高斯对数似然比 `QDeltaMDSLLR` |

> **文献边界说明**：经典背景概念（如 $\beta$-NLL 权重直觉与贝叶斯最优拒答不等式）仅在数学动机中作为常识性基础引用，不计入上述 5 篇核心 2024–2026 支撑论文。

---

## 3. 故事线与科学问题二

### 3.1 科学问题二（Scientific Problem II）

在开放集视频时序定位中，模块 1（PSV）已经通过负视频候选峰值抑制（NCPS）和冻结语义校验头（`NCPSSemanticHead`）显著提升了**视频-查询存在性判别能力**（Charades `AUROC=0.9459`，ActivityNet `AUROC=0.9740`）。然而，开放集评测奖励函数是**存在性判别与定位质量的高度耦合乘积**：

$$s_i(a_i) = \begin{cases} a_i \cdot u_i, & y_i = 1 \quad (\text{可回答查询，} u_i = \mathrm{IoU}(\hat{I}_i, I_i^*) \in [0, 1]), \\ 1 - a_i, & y_i = 0 \quad (\text{不可回答查询}), \end{cases}$$

其中 $a_i \in \{0, 1\}$ 为接受/拒答决策。由此引出**科学问题二**：

> **在人工边界标注歧义与跨数据集采样率量化误差（`fps=1` vs `fps=0.5`）并存的条件下，如何仅用单次前向推理，同时刻画每个候选时间窗的边界偶然不确定性与模型认知不确定性，并将该不确定性转化为既能提升正样本定位精度（`PosIoU`、`R1@0.7`）、又能实现样本自适应风险控制拒答（`Acc`、`mIoU`）的闭环决策机制？**

### 3.2 技术难点（Technical Challenges）

1. **异方差联合优化的均值退化陷阱**：若直接将 `coord_head` 的确定性 `L1Loss` 替换为标准异方差 NLL，网络会通过调大困难/噪声样本的预测方差来“躺平”规避惩罚，导致边界均值估计反而退化、方差塌缩或爆炸（`TIC-TAC` [ICML 2024] 所揭示的核心病态）。同时，`TIC-TAC` 原生的 `vmap(hessian)` 计算图在变长时序金字塔（$M \approx 480$ 候选、24 GB 显存）上完全不可扩展。
2. **标注分布的非高斯重尾与异常区间**：Charades/ActivityNet 边界误差受标注员主观起止点分歧与帧率截断（ActivityNet 每帧跨度 2 秒）影响，呈明显重尾且偶发异常（`ActivityNet train_sub` 存在 4 条 `end <= start` 异常 GT）。对称高斯假设严重失真，而单纯事后固定比例扩缩边界（已证伪的 P2 Round 1–6 ±5%/10%/20%）无法随样本歧义度动态调整。
3. **局部最优与全局开放集效用的目标割裂**：`PSV-module` 中定位分支（`coord_head`）与拒答分支（`NCPSSemanticHead`）完全解耦，训练期从未监督“当前 Top-1 候选的预期 IoU 是多少”，推理期只能以数据集常数 $\mu_{\text{dev}}$ 替代所有样本的真实 $\mu_i$，造成系统性次优拒答。
4. **严格的统计可交换性与工程红线约束**：不允许将拟合过校准参数的同一批 `dev_rf` 样本再用于共形阈值标定（会破坏 CRC 有限样本保证）；不允许测试期 MC-Dropout 多次前向或深度集成；不允许向 `coord_head` / 不确定性头泄漏 NCPS `loss_peak` 梯度；不允许任何测试集阈值/校准泄漏。

### 3.3 动机二（Motivation II）：从固定 $\mu_{\text{dev}}$ 到样本自适应 $\hat{\mu}_i$ 的双重收益闭环

对真实开放集奖励 $s_i(a_i)$ 求条件期望（记 $\pi_i = P(y_i=1 \mid x_i) = \sigma(z_i)$，$\mu_i = \mathbb{E}[u_i \mid y_i=1, x_i]$）：

$$\mathbb{E}[s_i(1) \mid x_i] = \pi_i \mu_i, \qquad \mathbb{E}[s_i(0) \mid x_i] = 1 - \pi_i.$$

因此，最大化开放集 `mIoU` 的**真实贝叶斯最优决策边界**为：

$$a_i^* = \mathbb{I}[\pi_i \mu_i \ge 1 - \pi_i] \iff z_i + \log \mu_i \ge 0.$$

（同理，对于指标 `R1@τ`，真实贝叶斯最优规则是将 $\mu_i$ 替换为高质尾概率 $q_{i,\tau} = P(u_i \ge \tau \mid y_i=1, x_i)$，即 $z_i + \log q_{i,\tau} \ge 0$。）

PSV 现有实现强制令 $\mu_i \equiv \mu_{\text{dev}}$（Charades 为 `0.5797`，ActivityNet 为 `0.4500`），等效于用静态平面阈值 $z_i \ge \theta = \log(1/\mu_{\text{dev}})$ 切分所有查询，导致两类对称遗憾（Regret）：

- **第一类遗憾（过度拒答高质正样本）**：当查询存在清晰瞬时动作（真实 $\mu_i \approx 0.85$）且 $z_i \in [0.16, 0.80)$ 时，真实贝叶斯准则 $z_i + \log 0.85 > 0$ **应接受**（期望收益显著高于拒绝），但 ActivityNet 常数阈值 $\theta = 0.7986$ 会**错误拒答**，直接损失 `PosIoU` 与 `R1@0.7`。
- **第二类遗憾（过度放行模糊低质样本）**：当查询涉及长视频模糊过渡或严重边界分歧（真实 $\mu_i \approx 0.15$）且 $z_i \in [0.80, 1.90)$ 时，常数阈值盲目接受，实际只拿到极低 IoU（如 `0.1`），而如果存在哪怕小概率误判 $y_i=0$，其机会成本高达 $1 - \pi_i$。

**双重收益闭环**：

```mermaid
flowchart LR
    A["训练期: SF-Laplace + E2E-IoU-CRT (曲率代理异方差 + 1D GIoU 尾部风险)"] --> B["定位精度提升: 更锐利、抗噪声的 Top-1 边界 (PosIoU / R1@0.7 上升)"]
    A --> C["单次前向分布输出: (s_hat, e_hat, b_l, b_r) + 匹配隐空间杠杆 h_i + TempMargin"]
    C --> D["推理期: 向量化 Lap-Quad (可选 MBR 默认关闭)"]
    D --> E["离线双切分校准: dev_fit 拟合 LLR/LR_pi/LR_mu -> 独立 dev_cal 计算 lambda_CRC"]
    E --> F["开放集决策提升: 挽救高质正样本、拦下低质模糊样本 (Acc / mIoU / AUROC 上升)"]
```

---

## 4. 方法设计与严格数学推导

### 4.1 符号表

| 符号 | 维度 / 范围 | 物理含义 |
| :--- | :--- | :--- |
| $B, T, T_\ell, M$ | 正整数 | 批大小、原始有效/填充时间步、第 $\ell$ 层金字塔长度、有效候选总数 $M=\sum_\ell T_\ell$ |
| $\mathbf{E}_\ell, m_\ell$ | $[B, T_\ell, D], \{0,1\}^{B\times T_\ell}$ | `ConvPyramid` 第 $\ell$ 层输出特征与严格有效掩码（`D=256`） |
| $p_m, s_m$ | 标量 | 第 $m$ 个候选点坐标（帧单位）与对应金字塔步长（`stride`） |
| $\hat{d}_{l,m}, \hat{d}_{r,m}$ | $>0$ | `coord_head` 预测的左/右归一化正偏移（$\exp(\mathbf{o}_{\mu,m}) \cdot c_{\ell}$） |
| $d_{l,m}^*, d_{r,m}^*$ | $\ge 0$ | 训练集 GT 归一化左/右偏移（由 `BundleLoss.get_target_single` 产生） |
| $\hat{b}_{l,m}, \hat{b}_{r,m}$ | $[b_{\min}, b_{\max}]$ | 预测的拉普拉斯边界尺度参数（归一化单位，换算秒级需乘 $s_m / \text{fps}_i$） |
| $\hat{u}_{i,m}$ | $[0, 1]$ | `iou_head` 预测的候选质量分 $\hat{u}_{i,m} = \sigma(q_{i,m})$ |
| $h_i$ | $\ge 0$ | `ACP-GN` 离线匹配隐空间末层高斯-牛顿杠杆（认知不确定性代理） |
| $\Delta_i^{\text{LLR}}$ | $\mathbb{R}$ | `QDeltaMDSLLR` 精确高斯对数似然比得分（含 `1/2` 与 `slogdet` 项） |
| $r_i^{\text{margin}}$ | $\ge 0$ | `TempMargin` Top-1 峰与最高时序非重叠次峰的 logit 差 |
| $\hat{\pi}_i, \hat{\mu}_i$ | $(0, 1)$ | 校准后的查询存在性后验概率与期望定位质量 $\mathbb{E}[u_i \mid y_i=1, x_i]$ |
| $\hat{\lambda}_{\text{CRC}}$ | $\mathbb{R}$ | 严格在独立留出 `dev_cal` 上由 `CRC` 标定的有限样本单调风险控制阈值 |

### 4.2 组件一：单次前向尺度因子化异方差拉普拉斯头（SF-Laplace）

#### (1) 为什么不直接照搬 `TIC-TAC`？
`TIC-TAC`（ICML 2024）的原始实现 `get_tic_variance` 在每步前向中调用 `torch.func.vmap(jacrev)` 与 `vmap(hessian)` 计算输出均值 $\hat{y}(x)$ 对输入 $x$ 的梯度平方与海森平方，形成泰勒展开基 $[g^2, \kappa^2, 1]$。在我们的变长 1D 金字塔场景（$B=32\text{--}64, M\approx 300\text{--}600, D=256$）中，逐候选二阶自动微分的时间与显存开销均为 $O(B M D^2)$，直接触发 24 GB 显存溢出并破坏混合精度稳定性。

#### (2) 掩码感知局部曲率敏感度代理（$O(BM)$，严格 batch-padding 不变）
在 `ConvPyramid` 第 $\ell$ 层（特征 $\mathbf{E}_\ell \in \mathbb{R}^{B \times T_\ell \times D}$，掩码 $m_\ell \in \{0,1\}^{B \times T_\ell}$）上，对**停止梯度**的特征与预测偏移构造时序一阶/二阶有限差分能量：

$$\tilde{g}_{\ell,t} = \frac{\|\bar{\mathbf{e}}_{\ell,t+1} - \bar{\mathbf{e}}_{\ell,t}\|_2^2\, m_{\ell,t} m_{\ell,t+1} + \|\bar{\mathbf{e}}_{\ell,t} - \bar{\mathbf{e}}_{\ell,t-1}\|_2^2\, m_{\ell,t-1} m_{\ell,t}}{\max(m_{\ell,t} m_{\ell,t+1} + m_{\ell,t-1} m_{\ell,t},\ 1)},$$

$$\tilde{\kappa}_{\ell,t} = \|\bar{\mathbf{e}}_{\ell,t+1} - 2\bar{\mathbf{e}}_{\ell,t} + \bar{\mathbf{e}}_{\ell,t-1}\|_2^2 \cdot m_{\ell,t-1} m_{\ell,t} m_{\ell,t+1},$$

其中 $\bar{\mathbf{e}}_{\ell,t} = \mathrm{sg}(\mathbf{E}_{\ell,t}) / \sqrt{D}$。再拼接预测偏移自身的停止梯度局部差分 $\delta_{\ell,t} = \mathrm{sg}(\|\Delta_t \hat{\mathbf{d}}_{\ell,t}\|_2^2 / 2)$，得到 4 维曲率基向量 $\boldsymbol{\psi}_{\ell,t} = \log(1 + [\tilde{g}_{\ell,t},\ \tilde{\kappa}_{\ell,t},\ \delta_{\ell,t},\ 1])^\top$。

#### (3) 尺度因子化参数化与 FP32 稳定性
并行于 `coord_head` 的轻量 `scale_head`（两层掩码感知 `Conv1d(k=3)`，输入 $\mathrm{sg}(\mathbf{E}_\ell)$，**不接收 `loss_peak` 梯度**）输出 2 维残差对数方差 $\mathbf{o}_{b,\ell,t}$ 与 4 维非负泰勒基系数 $\mathbf{w}_{\ell,k} = \mathrm{softplus}(\boldsymbol{\theta}_{\ell,k})$。总边界尺度（FP32 下计算）定义为：

$$v_{k,\ell,t} = \mathrm{softplus}(\mathbf{o}_{b,k,\ell,t}) + \mathbf{w}_{\ell,k}^\top \boldsymbol{\psi}_{\ell,t}, \qquad \hat{b}_{k,\ell,t} = \mathrm{clamp}\!\left(\sqrt{v_{k,\ell,t} + \epsilon},\ b_{\min},\ b_{\max}\right),$$

其中 $\epsilon = 10^{-4}$，$b_{\min} = 0.05$，$b_{\max} = 8.0$（初始化时令 `conv2.bias = -0.5`、`raw_tic_weight = -2.0`，使训练初期 $\hat{b} \approx 0.8\text{--}1.0$ 平稳启动）。

#### (4) $\beta$-加权异方差拉普拉斯 NLL 与均值保护梯度
给定有效正样本掩码 $\mathcal{P} = \{(i, m): \text{cls\_tgt}_{i,m}=1 \land m \in \mathcal{V}_i \land \text{has\_answer}_i=1 \land d_{r,m}^* + d_{l,m}^* > 10^{-4}\}$（自然过滤 `ActivityNet train_sub` 中的 4 条异常 `end <= start` 区间！），单边界异方差拉普拉斯 NLL 为：

$$\ell_{\text{Lap}}(d^*, \hat{d}, \hat{b}) = \left[\log(2\hat{b}) + \frac{|d^* - \hat{d}|_\eta}{\hat{b}}\right] \cdot \mathrm{sg}(\hat{b}^{\beta}), \qquad \beta \in [0, 1],$$

其中 $|x|_\eta = \sqrt{x^2 + \eta^2} - \eta$（$\eta=10^{-4}$ 消除零点次梯度震荡）。偏导为：

$$\frac{\partial \ell_{\text{Lap}}}{\partial \hat{d}} \approx \mathrm{sign}(\hat{d} - d^*) \cdot \hat{b}^{\beta - 1}, \qquad \frac{\partial \ell_{\text{Lap}}}{\partial \hat{b}} = \hat{b}^{\beta - 1}\!\left(1 - \frac{|d^* - \hat{d}|_\eta}{\hat{b}}\right).$$

- $\beta = 1.0$：均值梯度退化为标准 `L1Loss`，尺度分支平衡点严格位于条件平均绝对偏差 $\hat{b}^* = |d^* - \hat{d}|$；
- $\beta = 0.5$（默认由 `AURGScheduleHook` 在前 10 个 epoch 从 `1.0` 线性退火至 `0.5`）：高噪声/人类分歧边界对均值的拉拽衰减 $\hat{b}^{-0.5}$，保留拉普拉斯中位数鲁棒性并避免纯 NLL（$\beta=0$）均值偏移陷阱；
- **解耦选项（Faithful 模式）**：若把分子替换成 $\mathrm{sg}(|d^* - \hat{d}|_\eta)$ 另加原 `L1Loss`，则完全隔离尺度学习对 `coord_head` 的反向影响（消融 `A2b` 专门对比）。

总回归损失：
$$\mathcal{L}_{\text{reg}}^{\text{AURG}} = \frac{1}{2|\mathcal{P}|}\sum_{(i,m)\in\mathcal{P}} \sum_{k\in\{l,r\}} \ell_{\text{Lap}}(d_{k,i,m}^*, \hat{d}_{k,i,m}, \hat{b}_{k,i,m}) + \lambda_{\text{scale}}\cdot \frac{1}{2|\mathcal{P}|}\sum_{(i,m)\in\mathcal{P}} \sum_{k\in\{l,r\}} (\log \hat{b}_{k,i,m})^2,$$
其中 $\lambda_{\text{scale}} = 10^{-3}$。

---

### 4.3 组件二：端到端期望 IoU 质量头与 `1D GIoU` 尾部风险训练（E2E-IoU-CRT）

借鉴 `Conformal Risk Training`（NeurIPS 2025），在 `coord_head` 与 `scale_head` 旁挂载极轻量的 **`CandidateIoUHead`**（输入拼接 $[\mathrm{sg}(\mathbf{E}_\ell),\ \mathrm{sg}(\log \hat{d}_l),\ \mathrm{sg}(\log \hat{d}_r),\ \mathrm{sg}(\log \hat{b}_l),\ \mathrm{sg}(\log \hat{b}_r)]$，共 `260` 维，输出 1D logit $q_{i,m}$）。

1. **连续 IoU 校准损失（BCE + 轻权重 L1）**：
   $$\mathcal{L}_{\text{iou}} = \frac{1}{|\mathcal{P}|}\sum_{(i,m)\in\mathcal{P}} \Big[\mathrm{BCEWithLogits}(q_{i,m}, u_{i,m}^*) + 0.5\cdot |\sigma(q_{i,m}) - u_{i,m}^*|\Big],$$
   其中 $u_{i,m}^* = \mathrm{sg}(\mathrm{IoU}(\hat{I}_{i,m}, I_{i,m}^*)) \in [0, 1]$。

2. **基于 `1D GIoU` 的 CRT 风格可微尾部风险损失（修复无交集零梯度缺陷！）**：
   > **缺陷修正说明**：标准可微交并比 `IoU^diff` 在预测窗 $\hat{I}_{i,m}=[\hat{s},\hat{e}]$ 与 GT 窗 $I_{i,m}^*=[s^*,e^*]$ **无交集**（`inter == 0`）时，其关于 $(\hat{s}, \hat{e})$ 的梯度**严格为零**，导致早期或困难候选完全无法接收尾部拉回信号。
   
   为此，我们采用 **带停止梯度包围尺度归一化中心距的 `1D GIoU` 代理**（`temporal_giou_1d`）：令最小包围区间长度 $C = \max(\hat{e}, e^*) - \min(\hat{s}, s^*)$，并集长度 $U = (\hat{e} - \hat{s}) + (e^* - s^*) - \mathrm{inter}$，中心点 $c_p = \frac{1}{2}(\hat{s}+\hat{e}),\ c_g = \frac{1}{2}(s^*+e^*)$，定义：
   $$\mathrm{GIoU}^{\text{1D}}_{\text{smooth}}(\hat{I}, I^*) = \frac{\mathrm{inter}}{\max(U, 10^{-6})} - \frac{(c_p - c_g)^2}{\max(\mathrm{sg}(C)^2, 10^{-6})} \in [-1, 1].$$
   - **当两区间重合且对齐时**：$\mathrm{GIoU}^{\text{1D}}_{\text{smooth}} = \mathrm{IoU}^{\text{diff}}$，与目标阈值 $\tau=0.7$ 对齐；
   - **当两区间无交集时**：$\mathrm{inter}=0$，因分母 $\mathrm{sg}(C)^2$ 已停止梯度，**左右两端点各自获得严格非零且同时指向 GT 的吸引梯度**（$\frac{\partial}{\partial \hat{s}} = \frac{\partial}{\partial \hat{e}} = -\frac{c_p - c_g}{C^2}$），彻底杜绝 `IoU^diff` 零梯度平台与包围盒分母反向拉扯。

   对应 CRT 温度 sigmoid 尾部风险损失（并附 `0.1 * relu(tau - s)` 非饱和保护项防止大差距下 sigmoid 导数消失；前 10 epoch warmup 权值为 0，由 `AURGScheduleHook` 线性升至 `0.05`）：
   $$\mathcal{L}_{\text{tail}} = \frac{1}{|\mathcal{P}|}\sum_{(i,m)\in\mathcal{P}} w_{i,m}^{\text{cls}} \cdot \left[\sigma\!\left(\frac{\tau - \mathrm{GIoU}^{\text{1D}}_{\text{smooth}}(\hat{I}_{i,m}, I_{i,m}^*)}{T_{\text{crt}}}\right) + 0.1\,\max\!\left(0,\ \tau - \mathrm{GIoU}^{\text{1D}}_{\text{smooth}}(\hat{I}_{i,m}, I_{i,m}^*)\right)\right],$$
   其中 $\tau=0.7,\ T_{\text{crt}}=0.15$，$w_{i,m}^{\text{cls}} = \mathrm{sg}\!\left(\sigma(c_{i,m}) / \max(\bar{\sigma}_c, 10^{-4})\right)$。

> **总训练损失与梯度隔离铁律**：
> $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{cls}}(1.0) + \mathcal{L}_{\text{reg}}^{\text{AURG}}(0.2) + \mathcal{L}_{\text{sal}}(0.01) + \mathcal{L}_{\text{neg}}(0.1) + \lambda_{\text{peak}}\mathcal{L}_{\text{peak}}(0.02) + \lambda_{\text{iou}}\mathcal{L}_{\text{iou}}(0.1) + \lambda_{\text{tail}}(t)\mathcal{L}_{\text{tail}}.$$
> `scale_head`、`iou_head`、`coord_head` 与 `coef` 均不参与 `_run_pyramid_class_only`，故 $\nabla_{\theta_{\text{reg/scale/iou}}} \mathcal{L}_{\text{peak}} \equiv \mathbf{0}$ 严格成立。

---

### 4.4 组件三：全批次向量化确定性拉普拉斯求积（默认 `use_mbr=False`）

对批次中所有 $B$ 个样本的 Top-1 预测秒级区间 $\hat{\mathbf{s}}, \hat{\mathbf{e}} \in \mathbb{R}^{B}$ 及秒级拉普拉斯尺度 $\tilde{\mathbf{b}}_l, \tilde{\mathbf{b}}_r \in \mathbb{R}^{B}$（$\tilde{b}_{k,i} = \tau_{\text{cal}}\sqrt{(b_{k,i} \cdot s_{m^*}/\text{fps}_i)^2 + \kappa_{\text{ep}} h_i}$），使用固定 $G=7$ 点等概率逆 CDF 分位数网格 $p_g = \frac{g+0.5}{G}$：
$$Q(p; \mu, b) = \mu - b\,\mathrm{sign}(p - 0.5)\ln\!\big(1 - 2|p - 0.5|\big).$$
**完全向量化为 `[B, G^2]`（即 `[B, 49]`）张量并行运算**（无任何 Python per-sample 循环、零随机数、严格单次前向）：
1. **解析期望 IoU**：$\hat{\mu}_i^{\text{Lap}} = \sum_{gh} w_{i,gh}\,\mathrm{IoU}([\hat{s}_i, \hat{e}_i], [s_{i,g}, e_{i,h}])$；
2. **解析高质尾概率**：$\hat{q}_{i,\tau}^{\text{Lap}} = \sum_{gh} w_{i,gh}\,\mathbb{I}[\mathrm{IoU}([\hat{s}_i, \hat{e}_i], [s_{i,g}, e_{i,h}]) \ge \tau]$（$\tau \in \{0.5, 0.7\}$）；
3. **可选非对称最小贝叶斯风险（MBR）精修开关（`use_mbr=False` 默认关闭！）**：
   > **P2 Round 1–6 警示（Kill-Switch）**：由于历史 P2 Round 1–6 的固定比例事后边界微调已被证伪，本方案默认 **`use_mbr=False`**（直接保留端到端训练输出的模式区间 $(\hat{s}_i, \hat{e}_i)$）。仅在消融实验 `A4` 中于 `dev_fit`/`dev_cal` 上以 `[B, 25, 49]` 并行矩阵乘测试“按样本自身非对称尺度 $\tilde{b}_l, \tilde{b}_r$ 与时长截断 $[0, D_i]$ 诱导”的 MBR 解码；**若增益 $< +0.05$ mIoU 或方差为负，立即永久保持 `use_mbr=False`**。

---

### 4.5 组件四：匹配隐空间杠杆、精确高斯似然比与**严格可交换**的 Bayes-CRC 校准

#### (1) 检查点匹配隐空间的离线末层高斯-牛顿杠杆（借鉴 `ACP-GN`, ICLR 2025）
> **一致性铁律（修复矛盾）**：不同训练运行（`train_sub` 90% vs `full_train` 100%）的共享特征空间存在正交旋转/尺度差异，因此**严禁**跨检查点混用 $\mathbf{\Lambda}^{-1}$！每个检查点必须在其**自身匹配的训练集前向特征**上离线重算一次并写入该检查点自身的 `gn_prec_inv` buffer（`strict=True`）：
> - **`train_sub` 检查点**（用于生成 `dev_rf` 校准数据）：使用 `train_sub` 正样本 Top-1 特征计算 $\mathbf{\Lambda}_{\text{sub}}^{-1}$；
> - **最终 `full_train` 检查点**（用于正式测试推理）：使用 `full_train` 正样本 Top-1 特征重算 $\mathbf{\Lambda}_{\text{full}}^{-1}$；
> - 同时记录训练集杠杆中位数标量 `gn_ref_med` 并用 $\tilde{h}_i = h_i / \max(\text{gn\_ref\_med}, 10^{-6})$ 归一化，确保 `train_sub` 与 `full_train` 上杠杆的特征量纲严格可比！

$$\mathbf{\Lambda}^{-1} = \left(\frac{1}{|\mathcal{D}_{\text{match}}|}\sum_{i \in \mathcal{D}_{\text{match}}} \mathbf{z}_i \mathbf{z}_i^\top + \gamma_0 \mathbf{I}_D\right)^{-1} \in \mathbb{R}^{256 \times 256}, \qquad h_i = \mathbf{z}_i^\top \mathbf{\Lambda}^{-1} \mathbf{z}_i, \qquad \tilde{h}_i = \frac{h_i}{\mathrm{median}_{\mathcal{D}_{\text{match}}}(h)}.$$

推理期认知-偶然融合尺度：$\tilde{b}_{k,i}^{\text{sec}} = \tau_{\text{cal}} \sqrt{(\hat{b}_{k,i}^{\text{sec}})^2 + \kappa_{\text{ep}} \tilde{h}_i}$。

#### (2) 时序边际 `TempMargin` 与**精确高斯对数似然比** `QDeltaMDSLLR`（借鉴 `SC-LR`, ICLR 2026）
- **`TempMargin`（适配自 `RLog`）**：复用 `decode_candidates_unified` 输出的预 NMS 排序列表 `all_valid_boundary`，求 Top-1 候选 $\hat{I}_i$ 与最强非重叠竞争峰（$\mathrm{IoU} < 0.3$）的 raw logit 差 $r_i^{\text{margin}} = c_{i,m^*} - \max_{m:\mathrm{IoU}<0.3} c_{i,m}$（无竞争峰时截断为 `6.0`）。
- **`QDeltaMDSLLR`（修复 `1/2` 因子与 `slogdet` 项，精确高斯 LLR！）**：对 9 维联合表示 $\mathbf{f}_i = [\text{gp}_i,\ e_{0..3,i},\ \mathrm{logit}(\hat{u}_{i,m^*}),\ \log\bar{b}_i,\ r_i^{\text{margin}},\ \log(1+\tilde{h}_i)]^\top \in \mathbb{R}^{9}$，划分为高质正组 $\mathcal{G} = \{i: y_i=1 \land u_i \ge 0.5\}$ 与拒答/低质组 $\mathcal{B} = \{i: y_i=0 \lor (y_i=1 \land u_i < 0.5)\}$。在 **`dev_fit`** 上使用 `sklearn.covariance.LedoitWolf` 拟合正定收缩均值与精度矩阵 $(\mathbf{m}_{\mathcal{G}}, \mathbf{\Omega}_{\mathcal{G}})$、$(\mathbf{m}_{\mathcal{B}}, \mathbf{\Omega}_{\mathcal{B}})$，并用 `np.linalg.slogdet` 预存 $\log|\mathbf{\Omega}_{\mathcal{G}}|$ 与 $\log|\mathbf{\Omega}_{\mathcal{B}}|$，推理期计算**严格精确的高斯对数似然比**：

$$\Delta_i^{\text{LLR}} = \log \frac{\mathcal{N}(\mathbf{f}_i \mid \mathbf{m}_{\mathcal{G}}, \mathbf{\Omega}_{\mathcal{G}}^{-1})}{\mathcal{N}(\mathbf{f}_i \mid \mathbf{m}_{\mathcal{B}}, \mathbf{\Omega}_{\mathcal{B}}^{-1})} = \frac{1}{2}\Big[\log|\mathbf{\Omega}_{\mathcal{G}}| - \log|\mathbf{\Omega}_{\mathcal{B}}| - (\mathbf{f}_i - \mathbf{m}_{\mathcal{G}})^\top \mathbf{\Omega}_{\mathcal{G}} (\mathbf{f}_i - \mathbf{m}_{\mathcal{G}}) + (\mathbf{f}_i - \mathbf{m}_{\mathcal{B}})^\top \mathbf{\Omega}_{\mathcal{B}} (\mathbf{f}_i - \mathbf{m}_{\mathcal{B}})\Big].$$

（由于 $\mathbf{\Omega} = \mathbf{\Sigma}^{-1}$ 为对称正定收缩精度矩阵，`slogdet` 返回 `sign=+1` 与有限 `logdet`，严格避免数值溢出并消除常数项偏差。）

#### (3) 修复 CRC 可交换性违规：严格双切分（`dev_fit` 60% / `dev_cal` 40% 视频分组隔离）

> **[CRITICAL 修复] 彻底消除样本内自校准**：旧版在同一份 `dev_rf` 上同时拟合 `QDeltaMDSLLR`（~180 参数）、`LR_pi`（11 参数）、`LR_mu`（6 参数）、`kappa_ep`、`tau_cal` 并标定 $\hat{\lambda}_{\text{CRC}}$，违背了 Angelopoulos et al. (ICLR 2024, Theorem 1) 的可交换性前提！

修订后协议（**全程零测试集接触**）：
1. 按确定性哈希 `assign_video_folds(vids, n_folds=5, seed=42)` 将 `dev_rf` 的所有视频划分为 **互不重叠的两部分**：
   - **`dev_fit`（3 个 fold，约 60% 视频）**：用于拟合全部学习参数——`kappa_ep`, `tau_cal`, `QDeltaMDSLLR`（`LedoitWolf` 均值/精度/`logdet`）、10D 存在性校准器 `LR_pi`（$L_2$ `C=0.1`）以及 5D 正样本质量校准器 `LR_mu`（$L_2$ `C=0.1`，输出 $\hat{\mu}_i = \mathrm{clamp}(\sigma(\mathbf{w}_\mu^\top \tilde{\mathbf{x}}_i^\mu + b_\mu), 0.05, 1.0)$）。
   - **`dev_cal`（2 个 fold，约 40% 视频）**：**完全冻结**上述 `dev_fit` 拟合的全部参数后，在前向推理得样本自适应效用得分 $\psi_i = z_i + \log \hat{\mu}_i$，**仅在未见过的 `dev_cal` 上**调用 `crc_get_lhat_bad_accept` 计算 $\hat{\lambda}_{\text{CRC}}(\alpha)$！
2. **双评估口径透明分离**：
   - **`A7`（CRC 认证风险控制曲线）**：**严格冻结** `dev_fit` 校准器 + `dev_cal` 标定的 $\hat{\lambda}_{\text{CRC}}(\alpha)$，因此对 `train_sub` 模型在同分布留出集上的**有限样本风险上界严格成立**！
   - **`A6`（`λ=0` 无自由度理论贝叶斯点）**：先在 `dev_rf` 上用 5 折视频分组 OOF（out-of-fold）核验无过拟合与稳定性，再以冻结参数推理 `λ=0`；明确记录 **“若在全部 `dev_rf` 上重拟合，则不再适用同集合 CRC 保证”**。
3. **残余分布偏移诚实声明（`train_sub` 90% → `full_train` 100%）**：
   严格有限样本可交换性定理直接保证的是 `train_sub` 检查点在未见 IID 测试样本上的错误接受风险；当将 `dev_fit` 校准器与 `dev_cal` 阈值迁移至最终 `full_train`（100% 数据训练）检查点时，存在微弱的模型能力提升分布偏移（通常使真实风险略低于校准界，因为 `full_train` 精度更高，但理论上非严格等同分布）。因此我们**绝不接触测试集重校准**，而是同时报告 `train_sub` 检查点（严格可交换参考）与 `full_train` 检查点（最终交付）上的经验 `Bad-Accept Risk` 对比！

#### (4) 有限样本 CRC 定理与**视频簇 vs 查询等权**加权差异说明
定义单样本单调错误接受损失：
$$L_i^{\text{BA}}(\lambda) = \mathbb{I}[\psi_i \ge \lambda] \cdot (1 - y_i u_i) \in [0, 1].$$
在独立未见的 `dev_cal` 上满足非增性与有界性（$B=1$），由 Angelopoulos et al. (ICLR 2024 Spotlight, Theorem 1)，选取满足 $\frac{n}{n+1}\hat{R}_n(\lambda) + \frac{1}{n+1} \le \alpha$ 的最小 $\lambda$ 即得 $\mathbb{E}[L_{n+1}^{\text{BA}}(\hat{\lambda}_{\text{CRC}})] \le \alpha$。

**关于视频聚集相关性与加权不一致的严格说明**：
Open-Set `mIoU` 按**每条查询等权**计分，而同一视频下的多条查询存在相关性：
- **`query_iid` 模式**（$n = n_{\text{query}}$）：目标量与 Open-Set `mIoU` 查询权重**完全一致**，但忽略同视频多查询轻微相关性，边界在理论上略微乐观；
- **`vid_equal` 模式**（簇均损失 $\bar{L}_v(\lambda) = \frac{1}{|Q_v|}\sum_{i\in Q_v} L_i^{\text{BA}}(\lambda) \in [0,1]$，$n = n_{\text{vid}}$）：**严格满足跨视频独立/可交换假设**，但控制的是“**随机抽取一个视频、再随机抽取该视频一条查询**”的期望风险（视频等权，而非查询等权）；
- **`vid_size_norm` 模式**（规模归一化簇损失 $\tilde{L}_v(\lambda) = \frac{1}{m_{\max}}\sum_{i\in Q_v} L_i^{\text{BA}}(\lambda) \in [0,1]$，$m_{\max}=\max_{v \in \mathcal{D}_{\text{cal}}}|Q_v|$，$n = n_{\text{vid}}$）：在 $n_{\text{vid}}$ 独立视频层面满足严格上界 $\mathbb{E}[\tilde{L}_v] \le \alpha_{\text{grp}} = \alpha \cdot \bar{m}/m_{\max}$，与**查询等权风险**严格成正比！

> `A7` 将同时报告 `query_iid` 与 `vid_equal`（保守上界），并附带 `dev_cal` 上的平均查询数 $\bar{m}$ 与 $m_{\max}$ 统计，做到零隐藏假设。

---

## 5. 参考代码剖析与 `PSV-module` 精准工程接入方案

### 5.1 已核验官方参考代码核心逻辑摘录

1. **`vita-epfl/TIC-TAC/Univariate/loss.py` & `utils.py`（ICML 2024）**：
   - `beta_nll_loss`: `loss = torch.log(var_hat) + ((y - y_hat) ** 2) / var_hat; scaling = torch.clone(var_hat).detach() ** beta_nll; loss *= scaling`
   - `faithful_loss`: `mse_loss = torch.pow(y - y_hat, 2); nll_loss = torch.log(var_hat) + (mse_loss.detach() / var_hat)`
   - `get_tic_variance`: `taylor_expansion = torch.cat((grads, hessians, ones), dim=1); variance = torch.sum(taylor_coeffecients * taylor_expansion, dim=1, keepdim=True)`
2. **`aangelopoulos/conformal-risk/core/get_lhat.py`（ICLR 2024 Spotlight）**：
   - `rhat = calib_loss_table.mean(axis=0); lhat_idx = max(np.argmax(((n/(n+1)) * rhat + B/(n+1)) >= alpha) - 1, 0); return lambdas[lhat_idx]`
3. **`chrisyeh96/conformal-risk-training/run_polyp.py`（NeurIPS 2025）**：
   - `approx_fps = torch.sigmoid((preds[neg_masks] - lam) / T); return (approx_fps * flat_weights_neg).sum() / N`
4. **`clear-nus/sc-likelihood-ratios/scores/rlog.py` & `delta_mds.py`（ICLR 2026）**：
   - `RLog`: `top2_vals, _ = torch.topk(logits, 2, axis=1); score = top2_vals[:, 0] - top2_vals[:, 1]`
   - `DeltaMDS`: `mds_correct - mds_wrong`（改造为带 `LedoitWolf` 与 `1/2` + `slogdet` 的精确高斯 LLR）

### 5.2 纯 PyTorch 2.2.1 完整核心适配实现（零 `einops`、零 CUDA 编译）

以下完整模块置于独立目录 `/data/chenyuan/videogrounding/work2/AURG-module/models/aurg.py`（**绝不修改 `/data/chenyuan/videogrounding/work2/PSV-module/`**）：

```python
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from .ncps import _fp32_autocast_guard


def compute_masked_temporal_curvature(feat, mask, pred_offsets=None):
    """O(B * T_l) batch-padding-invariant proxy for TIC first/second derivatives."""
    b, t, d = feat.shape
    m = mask.to(dtype=torch.float32)
    e = feat.detach().float() / math.sqrt(float(d))
    e = e * m.unsqueeze(-1)

    if t < 2:
        g_feat = e.new_zeros((b, t))
        k_feat = e.new_zeros((b, t))
    else:
        diff_fwd = (e[:, 1:] - e[:, :-1]).pow(2).sum(dim=-1)
        pv = m[:, 1:] * m[:, :-1]
        g_sum, g_cnt = e.new_zeros((b, t)), e.new_zeros((b, t))
        g_sum[:, :-1] += diff_fwd * pv
        g_cnt[:, :-1] += pv
        g_sum[:, 1:] += diff_fwd * pv
        g_cnt[:, 1:] += pv
        g_feat = (g_sum / g_cnt.clamp(min=1.0)) * m

        if t < 3:
            k_feat = e.new_zeros((b, t))
        else:
            lap = (e[:, 2:] - 2.0 * e[:, 1:-1] + e[:, :-2]).pow(2).sum(dim=-1)
            tv = m[:, 2:] * m[:, 1:-1] * m[:, :-2]
            k_feat = e.new_zeros((b, t))
            k_feat[:, 1:-1] = lap * tv

    if pred_offsets is not None and t >= 2:
        po = pred_offsets.detach().float() * m.unsqueeze(-1)
        pdiff = (po[:, 1:] - po[:, :-1]).pow(2).mean(dim=-1)
        pv = m[:, 1:] * m[:, :-1]
        pg_sum, pg_cnt = e.new_zeros((b, t)), e.new_zeros((b, t))
        pg_sum[:, :-1] += pdiff * pv
        pg_cnt[:, :-1] += pv
        pg_sum[:, 1:] += pdiff * pv
        pg_cnt[:, 1:] += pv
        g_pred = (pg_sum / pg_cnt.clamp(min=1.0)) * m
    else:
        g_pred = e.new_zeros((b, t))

    basis = torch.stack([g_feat, k_feat, g_pred, m], dim=-1)  # [B, T, 4]
    return torch.log1p(basis.clamp(min=0.0)) * m.unsqueeze(-1)


class HeteroscedasticScaleHead(nn.Module):
    """TIC-inspired mask-aware Laplace scale head (strictly isolated from loss_peak)."""

    def __init__(self, dims=256, num_levels=5, kernel_size=3, b_min=0.05, b_max=8.0, eps=1e-4):
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(dims, dims, kernel_size, padding=pad)
        self.act = nn.ReLU(inplace=False)
        self.conv2 = nn.Conv1d(dims, 2, kernel_size, padding=pad)
        nn.init.constant_(self.conv2.bias, -0.5)
        self.raw_tic_weight = nn.Parameter(torch.full((num_levels, 2, 4), -2.0))
        self.b_min = float(b_min)
        self.b_max = float(b_max)
        self.eps = float(eps)

    def forward_level(self, x, mask, level_idx, pred_offsets=None):
        with _fp32_autocast_guard(x):
            xf = x.detach().float()
            mf = mask.to(dtype=torch.float32).unsqueeze(-1)
            xf = xf * mf
            h = self.act(self.conv1(xf.transpose(-1, -2)).transpose(-1, -2)) * mf
            raw_res = self.conv2(h.transpose(-1, -2)).transpose(-1, -2) * mf
            psi = compute_masked_temporal_curvature(xf, mask, pred_offsets)
            w = F.softplus(self.raw_tic_weight[level_idx].float())
            tic_term = torch.einsum("btf,kf->btk", psi, w)
            b_hat = torch.sqrt(F.softplus(raw_res) + tic_term + self.eps).clamp(self.b_min, self.b_max)
            return b_hat * mf


class CandidateIoUHead(nn.Module):
    """Mask-aware per-candidate expected-IoU quality logit head."""

    def __init__(self, dims=256, extra_dims=4, kernel_size=3):
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(dims + extra_dims, dims // 2, kernel_size, padding=pad)
        self.act = nn.ReLU(inplace=False)
        self.conv2 = nn.Conv1d(dims // 2, 1, kernel_size, padding=pad)

    def forward_level(self, x, mask, pred_offsets, pred_scales):
        with _fp32_autocast_guard(x):
            mf = mask.to(dtype=torch.float32).unsqueeze(-1)
            extra = torch.cat(
                [pred_offsets.detach().float().clamp(min=1e-4).log(),
                 pred_scales.detach().float().clamp(min=1e-4).log()],
                dim=-1,
            ) * mf
            inp = torch.cat([x.detach().float(), extra], dim=-1) * mf
            h = self.act(self.conv1(inp.transpose(-1, -2)).transpose(-1, -2)) * mf
            return self.conv2(h.transpose(-1, -2)).transpose(-1, -2) * mf


def temporal_giou_1d(ps, pe, gs, ge, eps=1e-6):
    """Smooth 1D IoU + detached-scale center penalty (strictly non-zero endpoint pull on disjoint spans)."""
    inter = (torch.minimum(pe, ge) - torch.maximum(ps, gs)).clamp(min=0.0)
    len_p = (pe - ps).clamp(min=eps)
    len_g = (ge - gs).clamp(min=eps)
    union = (len_p + len_g - inter).clamp(min=eps)
    iou = inter / union
    enc_s = torch.minimum(ps, gs)
    enc_e = torch.maximum(pe, ge)
    enc_det = (enc_e - enc_s).clamp(min=eps).detach()
    cp = 0.5 * (ps + pe)
    cg = 0.5 * (gs + ge)
    giou_smooth = iou - (cp - cg).pow(2) / enc_det.pow(2)
    return iou, giou_smooth


def laplace_expected_iou_and_mbr_batch(
    s_hat, e_hat, b_l, b_r, durations, grid_size=7, use_mbr=False
):
    """Fully vectorized [B, G^2] zero-RNG quadrature (use_mbr=False by default!).

    Args:
        s_hat, e_hat, b_l, b_r: [B] FP32 tensors (seconds).
        durations: [B] FP32 tensor (<=0 or non-finite means no upper duration clamp).
    Returns:
        exp_iou [B], p_05 [B], p_07 [B], s_out [B], e_out [B]
    """
    dev = s_hat.device
    s0 = s_hat.float().unsqueeze(1)                      # [B, 1]
    e0 = e_hat.float().unsqueeze(1)                      # [B, 1]
    bl = b_l.float().clamp(min=1e-3).unsqueeze(1)        # [B, 1]
    br = b_r.float().clamp(min=1e-3).unsqueeze(1)        # [B, 1]
    has_dur = torch.isfinite(durations) & (durations > 0)
    dur = torch.where(has_dur, durations.float(), torch.full_like(durations, float("inf"))).unsqueeze(1)

    p = (torch.arange(grid_size, device=dev, dtype=torch.float32) + 0.5) / float(grid_size)
    q_unit = -torch.sign(p - 0.5) * torch.log((1.0 - 2.0 * (p - 0.5).abs()).clamp(min=1e-6))  # [G]
    sg = torch.minimum((s0 + bl * q_unit.unsqueeze(0)).clamp(min=0.0), dur)  # [B, G]
    eh = torch.minimum((e0 + br * q_unit.unsqueeze(0)).clamp(min=0.0), dur)  # [B, G]

    s_mat = sg.unsqueeze(2).expand(-1, grid_size, grid_size).reshape(-1, grid_size * grid_size)  # [B, G^2]
    e_mat = eh.unsqueeze(1).expand(-1, grid_size, grid_size).reshape(-1, grid_size * grid_size)  # [B, G^2]
    valid = (e_mat > s_mat + 1e-6).float()
    valid_sum = valid.sum(dim=1, keepdim=True)
    fallback = valid_sum < 1.0
    w = valid / valid_sum.clamp(min=1.0)

    inter0 = (torch.minimum(e0, e_mat) - torch.maximum(s0, s_mat)).clamp(min=0.0)
    union0 = (torch.maximum(e0, e_mat) - torch.minimum(s0, s_mat)).clamp(min=1e-6)
    iou0 = inter0 / union0

    exp_iou = torch.where(fallback.squeeze(1), torch.ones_like(s_hat), (w * iou0).sum(dim=1))
    p_05 = torch.where(fallback.squeeze(1), torch.ones_like(s_hat), (w * (iou0 >= 0.5).float()).sum(dim=1))
    p_07 = torch.where(fallback.squeeze(1), torch.ones_like(s_hat), (w * (iou0 >= 0.7).float()).sum(dim=1))

    if not use_mbr:
        return exp_iou, p_05, p_07, s_hat.float(), e_hat.float()

    # Optional [B, 25, G^2] MBR decoding (kill-switch: keep False unless dev_fit/dev_cal gain >= 0.05)
    deltas = torch.tensor([-0.5, -0.25, 0.0, 0.25, 0.5], device=dev, dtype=torch.float32)
    dl, dr = torch.meshgrid(deltas, deltas, indexing="ij")
    cand_s = torch.minimum((s0 + bl * dl.reshape(1, -1)).clamp(min=0.0), dur)  # [B, 25]
    cand_e = torch.minimum((e0 + br * dr.reshape(1, -1)).clamp(min=0.0), dur)  # [B, 25]
    c_valid = cand_e > cand_s + 1e-4

    inter = (torch.minimum(cand_e.unsqueeze(2), e_mat.unsqueeze(1))
             - torch.maximum(cand_s.unsqueeze(2), s_mat.unsqueeze(1))).clamp(min=0.0)
    union = (torch.maximum(cand_e.unsqueeze(2), e_mat.unsqueeze(1))
             - torch.minimum(cand_s.unsqueeze(2), s_mat.unsqueeze(1))).clamp(min=1e-6)
    cand_exp = ((inter / union) * w.unsqueeze(1)).sum(dim=2).masked_fill(~c_valid, -1.0)  # [B, 25]
    best_val, best_idx = cand_exp.max(dim=1)
    idx_exp = best_idx.unsqueeze(1)
    s_best = cand_s.gather(1, idx_exp).squeeze(1)
    e_best = cand_e.gather(1, idx_exp).squeeze(1)
    take = (best_val > exp_iou) & (~fallback.squeeze(1))
    return (
        torch.where(take, best_val, exp_iou),
        p_05,
        p_07,
        torch.where(take, s_best, s_hat.float()),
        torch.where(take, e_best, e_hat.float()),
    )


def compute_temp_margin(all_valid_boundary, max_margin=6.0, iou_disjoint_thr=0.3, eps=1e-6):
    """Disjoint-peak logit margin (VTG adaptation of SC-LR RLog).

    Args:
        all_valid_boundary: Tensor [N_valid, 3] sorted descending by logit ([s, e, prob]).
    """
    if all_valid_boundary is None or all_valid_boundary.size(0) < 2:
        return float(max_margin)
    s = all_valid_boundary[:, 0].float()
    e = all_valid_boundary[:, 1].float()
    p = all_valid_boundary[:, 2].float().clamp(min=eps, max=1.0 - eps)
    logits = torch.log(p / (1.0 - p))
    s0, e0, l0 = s[0], e[0], logits[0]
    inter = (torch.minimum(e[1:], e0) - torch.maximum(s[1:], s0)).clamp(min=0.0)
    union = (torch.maximum(e[1:], e0) - torch.minimum(s[1:], s0)).clamp(min=eps)
    disjoint = (inter / union) < float(iou_disjoint_thr)
    if not bool(disjoint.any().item()):
        return float(max_margin)
    runner_up = logits[1:][disjoint].max()
    return float((l0 - runner_up).clamp(0.0, float(max_margin)).item())


class QDeltaMDSLLR(nn.Module):
    """Exact Gaussian log-likelihood ratio with 1/2 factor and LedoitWolf slogdet terms."""

    def __init__(self, feat_dim=9):
        super().__init__()
        self.feat_dim = int(feat_dim)
        self.register_buffer("mean_good", torch.zeros(feat_dim, dtype=torch.float32))
        self.register_buffer("mean_bad", torch.zeros(feat_dim, dtype=torch.float32))
        self.register_buffer("prec_good", torch.eye(feat_dim, dtype=torch.float32))
        self.register_buffer("prec_bad", torch.eye(feat_dim, dtype=torch.float32))
        self.register_buffer("logdet_prec_good", torch.zeros(1, dtype=torch.float32))
        self.register_buffer("logdet_prec_bad", torch.zeros(1, dtype=torch.float32))

    @torch.no_grad()
    def fit_ledoit_wolf(self, feats_np, is_good_np):
        """Fit strictly on dev_fit split (never on dev_cal or test!)."""
        from sklearn.covariance import LedoitWolf
        f = np.asarray(feats_np, dtype=np.float64)
        g = np.asarray(is_good_np, dtype=bool)
        assert g.sum() >= self.feat_dim + 2 and (~g).sum() >= self.feat_dim + 2
        for mask, m_name, p_name, ld_name in (
            (g, "mean_good", "prec_good", "logdet_prec_good"),
            (~g, "mean_bad", "prec_bad", "logdet_prec_bad"),
        ):
            fg = f[mask]
            lw = LedoitWolf(assume_centered=False).fit(fg)
            prec = lw.precision_
            sign, logdet = np.linalg.slogdet(prec)
            if sign <= 0 or not np.isfinite(logdet):
                raise ValueError(f"Non-PD LedoitWolf precision matrix for {p_name}")
            getattr(self, m_name).copy_(torch.tensor(lw.location_, dtype=torch.float32))
            getattr(self, p_name).copy_(torch.tensor(prec, dtype=torch.float32))
            getattr(self, ld_name).copy_(torch.tensor([logdet], dtype=torch.float32))
        return self

    def forward(self, f):
        """Exact log N(f | good) - log N(f | bad) for f: [B, feat_dim]."""
        with _fp32_autocast_guard(f):
            ff = f.float()
            dg = ff - self.mean_good.float()
            db = ff - self.mean_bad.float()
            qg = torch.einsum("bi,ij,bj->b", dg, self.prec_good.float(), dg)
            qb = torch.einsum("bi,ij,bj->b", db, self.prec_bad.float(), db)
            ld_diff = self.logdet_prec_good.float() - self.logdet_prec_bad.float()
            return 0.5 * (ld_diff - qg + qb)


class AURGSemanticCalibrator(nn.Module):
    """Combines frozen PSV semantic features, QDeltaMDSLLR, 10D pi-head, 5D mu-head, and CRC lambda."""

    def __init__(self, semantic_head, feat_dim_llr=9, mu_min=0.05):
        super().__init__()
        self.semantic_head = semantic_head  # reused frozen 384-D CLIP-like linear projections
        self.q_llr = QDeltaMDSLLR(feat_dim=feat_dim_llr)
        self.mu_min = float(mu_min)

        self.register_buffer("gn_prec_inv", torch.eye(256, dtype=torch.float32))
        self.register_buffer("gn_ref_med", torch.ones(1, dtype=torch.float32))
        self.register_buffer("epistemic_kappa", torch.zeros(1, dtype=torch.float32))
        self.register_buffer("scale_temp", torch.ones(1, dtype=torch.float32))

        self.register_buffer("pi_mean", torch.zeros(10, dtype=torch.float32))
        self.register_buffer("pi_scale", torch.ones(10, dtype=torch.float32))
        self.register_buffer("pi_weight", torch.zeros(10, dtype=torch.float32))
        self.register_buffer("pi_bias", torch.zeros(1, dtype=torch.float32))

        self.register_buffer("mu_mean", torch.zeros(5, dtype=torch.float32))
        self.register_buffer("mu_scale", torch.ones(5, dtype=torch.float32))
        self.register_buffer("mu_weight", torch.zeros(5, dtype=torch.float32))
        self.register_buffer("mu_bias", torch.zeros(1, dtype=torch.float32))

        self.register_buffer("crc_lambda", torch.zeros(1, dtype=torch.float32))

    def compute_leverage(self, top1_feat):
        """top1_feat: [B, 256] -> normalized Gauss-Newton leverage h_tilde: [B]."""
        with _fp32_autocast_guard(top1_feat):
            z = top1_feat.float()
            h = torch.einsum("bi,ij,bj->b", z, self.gn_prec_inv.float(), z).clamp(min=0.0)
            return h / self.gn_ref_med.float().clamp(min=1e-6)

    def forward(self, sem_ev, gp_logit, iou_logit, b_norm_mean, temp_margin, h_tilde, exp_iou_lap):
        """Single-pass FP32 calibrated utility decision. All inputs shape [B] except sem_ev [B, 4]."""
        with _fp32_autocast_guard(gp_logit):
            gp = gp_logit.float()
            log_b = b_norm_mean.float().clamp(min=1e-4).log()
            log_h = torch.log1p(h_tilde.float().clamp(min=0.0))
            f9 = torch.cat(
                [gp.unsqueeze(1), sem_ev.float(), iou_logit.float().unsqueeze(1),
                 log_b.unsqueeze(1), temp_margin.float().unsqueeze(1), log_h.unsqueeze(1)],
                dim=1,
            )  # [B, 9]
            llr = self.q_llr(f9)  # [B]

            x10 = torch.cat(
                [gp.unsqueeze(1), gp.clamp(-1.0, 1.0).unsqueeze(1), sem_ev.float(),
                 iou_logit.float().unsqueeze(1), log_b.unsqueeze(1),
                 temp_margin.float().unsqueeze(1), llr.unsqueeze(1)],
                dim=1,
            )  # [B, 10]
            z_pi = ((x10 - self.pi_mean.float()) / self.pi_scale.float().clamp(min=1e-6)) @ self.pi_weight.float() + self.pi_bias.float()

            x5 = torch.stack(
                [exp_iou_lap.float(), iou_logit.float().sigmoid(), log_b, temp_margin.float(), log_h],
                dim=1,
            )  # [B, 5]
            mu_logit = ((x5 - self.mu_mean.float()) / self.mu_scale.float().clamp(min=1e-6)) @ self.mu_weight.float() + self.mu_bias.float()
            mu_hat = mu_logit.sigmoid().clamp(min=self.mu_min, max=1.0)

            util_logit = z_pi + mu_hat.log()
            accept = util_logit >= self.crc_lambda.float()
            return dict(
                semantic_logit=z_pi,
                expected_iou=mu_hat,
                q_llr=llr,
                bayes_utility_logit=util_logit,
                semantic_accept=accept,
                crc_lambda=float(self.crc_lambda.item()),
            )


class AURGBundleLoss(nn.Module):
    """Wraps PSV BundleLoss behavior with beta-Laplace NLL, IoU quality, and 1D GIoU tail risk."""

    def __init__(
        self,
        base_bundle_loss,
        beta_start=1.0,
        beta_end=0.5,
        anneal_epochs=10,
        faithful_decouple=False,
        scale_prior_weight=1e-3,
        iou_loss_weight=0.1,
        tail_loss_weight=0.05,
        tail_warmup_epochs=10,
        tail_tau=0.7,
        tail_temp=0.15,
        reg_weight=0.2,
    ):
        super().__init__()
        self.base = base_bundle_loss
        self.beta_start = float(beta_start)
        self.beta_end = float(beta_end)
        self.anneal_epochs = int(anneal_epochs)
        self.faithful_decouple = bool(faithful_decouple)
        self.scale_prior_weight = float(scale_prior_weight)
        self.iou_loss_weight = float(iou_loss_weight)
        self.tail_loss_weight = float(tail_loss_weight)
        self.tail_warmup_epochs = int(tail_warmup_epochs)
        self.tail_tau = float(tail_tau)
        self.tail_temp = float(tail_temp)
        self.reg_weight = float(reg_weight)
        self.current_epoch = 0

    def set_epoch(self, epoch):
        self.current_epoch = int(epoch)

    def _current_beta(self):
        if self.anneal_epochs <= 0:
            return self.beta_end
        r = min(max(self.current_epoch / float(self.anneal_epochs), 0.0), 1.0)
        return self.beta_start + (self.beta_end - self.beta_start) * r

    def _current_tail_weight(self):
        if self.current_epoch < self.tail_warmup_epochs:
            return 0.0
        r = min((self.current_epoch - self.tail_warmup_epochs + 1) / 5.0, 1.0)
        return self.tail_loss_weight * r

    def forward(self, data, output):
        cls_tgt, reg_tgt = self.base.get_target(data)
        output = self.base.loss_cls(data, output, cls_tgt)
        if self.base._loss_sal is not None:
            output = self.base.loss_sal(data, output)
        if self.base._loss_neg is not None and "neg_relavent_score" in data:
            output = self.base.loss_neg(data, output)
        output = self.base.loss_peak(data, output)

        # Positive valid mask with anomalous GT guard (end > start, covers ANet 4 bad rows)
        out_coord = data["out_coord"].float()          # [B, M, 2]
        out_scale = data["out_scale"].float()          # [B, M, 2]
        out_iou_logit = data["out_iou_logit"].squeeze(-1).float()  # [B, M]
        out_cls = data["out_class"].squeeze(-1).detach().float()   # [B, M]
        has_ans = data.get("has_answer", torch.ones(out_coord.size(0), device=out_coord.device, dtype=torch.bool)).bool()
        valid = torch.cat(data["pymid_msk"], dim=1).bool()
        gt_len_ok = (reg_tgt[:, :, 0] + reg_tgt[:, :, 1]) > 1e-4
        pos = cls_tgt.bool() & valid & has_ans[:, None] & gt_len_ok

        if not pos.any():
            z = (out_coord.sum() + out_scale.sum() + out_iou_logit.sum()) * 0.0
            output["loss_reg"] = z
            output["loss_iou_quality"] = z
            output["loss_tail_crt"] = z
            return output

        p_pred = out_coord[pos]         # [N, 2]
        p_tgt = reg_tgt.float()[pos]    # [N, 2]
        p_b = out_scale[pos].clamp(min=0.05, max=8.0)
        beta = self._current_beta()

        with _fp32_autocast_guard(p_pred):
            smooth_abs = torch.sqrt((p_pred - p_tgt).pow(2) + 1e-8) - 1e-4
            if self.faithful_decouple:
                l1_mean = smooth_abs.mean()
                nll_scale = (torch.log(2.0 * p_b) + smooth_abs.detach() / p_b).mean()
                loss_reg = l1_mean + nll_scale
            else:
                nll = (torch.log(2.0 * p_b) + smooth_abs / p_b) * p_b.detach().pow(beta)
                loss_reg = nll.mean()
            loss_reg = loss_reg + self.scale_prior_weight * p_b.log().pow(2).mean()
            output["loss_reg"] = loss_reg * self.reg_weight

            # 1D GIoU works even when pred and GT spans are disjoint!
            pts = data["point"].float()  # [M, 4]
            pt_pos = pts[:, 0].unsqueeze(0).expand_as(out_coord[:, :, 0])[pos]
            pt_str = pts[:, 3].unsqueeze(0).expand_as(out_coord[:, :, 0])[pos]
            ps = pt_pos - p_pred[:, 0] * pt_str
            pe = pt_pos + p_pred[:, 1] * pt_str
            gs = pt_pos - p_tgt[:, 0] * pt_str
            ge = pt_pos + p_tgt[:, 1] * pt_str
            iou_d, giou_d = temporal_giou_1d(ps, pe, gs, ge)

            # IoU quality head supervision (detached target IoU)
            q_logit = out_iou_logit[pos]
            u_tgt = iou_d.detach().clamp(0.0, 1.0)
            loss_iou = F.binary_cross_entropy_with_logits(q_logit, u_tgt) + 0.5 * (q_logit.sigmoid() - u_tgt).abs().mean()
            output["loss_iou_quality"] = loss_iou * self.iou_loss_weight

            # CRT-style differentiable tail risk loss with non-saturating 1D surrogate
            tw = self._current_tail_weight()
            if tw > 0.0:
                prob_w = out_cls[pos].sigmoid()
                prob_w = prob_w / prob_w.mean().clamp(min=1e-4)
                margin = self.tail_tau - giou_d
                loss_tail = (prob_w * (torch.sigmoid(margin / self.tail_temp) + 0.1 * margin.clamp(min=0.0))).mean()
                output["loss_tail_crt"] = loss_tail * tw
            else:
                output["loss_tail_crt"] = p_pred.sum() * 0.0

        return output


def crc_get_lhat_bad_accept(scores, y_ans, iou_vals, alpha, lambdas, vid_ids=None, mode="vid_equal"):
    """Finite-sample CRC threshold on strictly disjoint dev_cal for L_BA = 1[s>=lam]*(1 - y*u).

    Modes:
        - 'query_iid': query-equal weighting (matches mIoU weighting, ignores intra-video correlation)
        - 'vid_equal': video-equal cluster mean (exact exchangeable n = n_vid, video-equal risk)
        - 'vid_size_norm': sum / m_max per video (exact exchangeable n = n_vid, proportional to query risk)
    """
    scores = np.asarray(scores, dtype=np.float64)
    loss_coeff = 1.0 - (np.asarray(y_ans, dtype=np.float64) * np.asarray(iou_vals, dtype=np.float64))
    lambdas = np.sort(np.asarray(lambdas, dtype=np.float64))
    chosen = float(lambdas[-1])
    for lam in lambdas:
        li = (scores >= lam).astype(np.float64) * loss_coeff
        if mode == "query_iid" or vid_ids is None:
            n = len(li)
            r_hat = float(li.mean())
        else:
            uniq, inv = np.unique(vid_ids, return_inverse=True)
            sums = np.zeros(len(uniq), dtype=np.float64)
            cnts = np.zeros(len(uniq), dtype=np.float64)
            np.add.at(sums, inv, li)
            np.add.at(cnts, inv, 1.0)
            n = len(uniq)
            if mode == "vid_equal":
                r_hat = float((sums / np.maximum(cnts, 1.0)).mean())
            elif mode == "vid_size_norm":
                m_max = float(np.maximum(cnts.max(), 1.0))
                r_hat = float((sums / m_max).mean())
            else:
                raise ValueError(f"Unsupported CRC mode: {mode}")
        if (n / (n + 1.0)) * r_hat + (1.0 / (n + 1.0)) <= alpha:
            chosen = float(lam)
            break
    return chosen
```

### 5.3 与 `PSV-module` 的精准钩子对接（含 `epoch` 传递钩子！）

| 原文件 / 类 / 方法（`PSV-module` 只读参照） | 行号定位 | 新模块 `AURG-module` 精准接入动作 |
| :--- | :--- | :--- |
| `tools/launch.py::NegTraceHook` & `engine.register_hook` | L124–169, L302–304 | **新增 `AURGScheduleHook(Hook)`**，实现 `before_train_epoch(self, engine)` 调用 `(engine.model.module if hasattr(engine.model, 'module') else engine.model).loss.set_epoch(int(engine.epoch))`，兼容 DDP 与 `--resume` |
| `models/new_vtg.py::NewVTG.__init__` | L27–85 | 新增可选 `scale_head_cfg`, `iou_head_cfg`, `use_mbr=False`；挂载 `AURGSemanticCalibrator`（含 `gn_prec_inv [256, 256]`, `QDeltaMDSLLR`） |
| `models/new_vtg.py::NewVTG._run_pyramid_heads` | L87–102 | 在 `out_coord` 后按层级调用 `self.scale_head.forward_level` 与 `self.iou_head.forward_level`，返回 `out_scale`, `out_iou_logit` |
| `models/new_vtg.py::NewVTG._run_pyramid_class_only` | L104–109 | **完全原样保留，零修改**！确保 NCPS 负视频仅过 `pyramid` + `class_head` |
| `models/new_vtg.py::NewVTG.forward` | L222–349 | 训练态：透传 `out_scale`, `out_iou_logit` 给 `AURGBundleLoss`；推理态（`mode="test"`）：提取 Top-1 共享特征算 `h_tilde`、调用 `compute_temp_margin` 与向量化 `laplace_expected_iou_and_mbr_batch(..., use_mbr=self.use_mbr)`、送入 `AURGSemanticCalibrator` |
| `models/loss.py::BundleLoss` | L63–250 | 原封不动复用为 `AURGBundleLoss.base`（保留 `loss_cls`, `loss_sal`, `loss_neg`, `loss_peak`），外部包裹 `β`-拉普拉斯 NLL + `loss_iou_quality` + `1D GIoU loss_tail_crt` |
| `models/ncps_semantic_head.py::NCPSSemanticHead` | L13–181 | **复用冻结的 384 维对比投影与 `e0..e3` 特征提取**，作为 `AURGSemanticCalibrator.semantic_head` 子模块 |
| `tools/fit_aurg_calibration.py`（新增） | — | **分检查点匹配**重算 `gn_prec_inv` + `gn_ref_med`（`train_sub` ckpt → `train_sub` 特征；`full_train` ckpt → `full_train` 特征）；在 `dev_rf` 上按视频切分 `dev_fit`（60%）/ `dev_cal`（40%）：前者拟合 `kappa_ep`/`tau_cal`/`QDeltaMDSLLR`/`LR_pi`/`LR_mu`，后者独立执行 `crc_get_lhat_bad_accept`，全部打包进 `model.pth` |

```python
# tools/launch.py 内的 epoch 调度钩子（与 NegTraceHook 同级注册）
class AURGScheduleHook(Hook):
    def __init__(self, name='AURGScheduleHook'):
        super().__init__(name=name)

    def before_train_epoch(self, engine):
        model = engine.model.module if hasattr(engine.model, 'module') else engine.model
        loss_mod = getattr(model, 'loss', None)
        if loss_mod is not None and hasattr(loss_mod, 'set_epoch'):
            loss_mod.set_epoch(int(engine.epoch))
```

### 5.4 双数据集张量形状追踪表

| 张量 | Charades-STA-RF（`fps=1`, `strides=(1,2,4,8)`） | ActivityNet-RF（`fps=0.5`, `strides=(1,2,4,8,16)`） |
| :--- | :--- | :--- |
| `video` / `video_msk` | `[B, T, 770]` / `[B, T]` | `[B, T, 770]` / `[B, T]` |
| `query` / `query_msk` | `[B, Lq, 4096]` / `[B, Lq]` | `[B, Lq, 4096]` / `[B, Lq]` |
| `pymid[i]` / `pymid_msk[i]` | 4 层（`s=1,2,4,8`，`x_len<s` 跳过）`[B, T_l, 256]` | 5 层（`s=1,2,4,8,16`，`x_len<s` 跳过）`[B, T_l, 256]` |
| `out_class` / `out_coord` / `out_scale` | `[B, M, 1]` / `[B, M, 2]` / `[B, M, 2]` | 同左（FP32，`b_hat in [0.05, 8.0]`） |
| `out_iou_logit` | `[B, M, 1]`（FP32） | `[B, M, 1]`（FP32） |
| `gn_prec_inv` (buffer) | `[256, 256]`（256 KB，检查点自身匹配） | `[256, 256]`（256 KB，检查点自身匹配） |
| `exp_iou_lap`, `p_05`, `p_07` | `[B]`（全批 `[B, 49]` 并行求积） | `[B]`（全批 `[B, 49]` 并行求积） |
| `f9` / `x10` / `x5` | `[B, 9]` / `[B, 10]` / `[B, 5]`（FP32） | 同左 |

### 5.5 五大不可妥协红线核查表

| # | 红线要求 | 本方案合规设计 | 自动化校验方式 |
| :---: | :--- | :--- | :--- |
| **1** | **严格单次前向**（无 MC-Dropout / 集成） | 推理仅走 `NewVTG.forward(..., mode="test")`，求积 `[B, 49]` 全批单次张量运算 | `forward_count.json` 断言 `model==adapter==pyramid==scale_head==iou_head==semantic_head==n_batches`, `single_forward_per_batch=true` |
| **2** | **零测试集泄漏 & 严格 CRC 可交换** | `gn_prec_inv` 仅用检查点自身训练特征；`dev_rf` 内严格视频分组切分 **`dev_fit`（60%）拟合参数 / `dev_cal`（40%）独立运行 CRC** | 单元测试断言 `vid_set(dev_fit) ∩ vid_set(dev_cal) == ∅` 且所有校准输入路径不含 `test` |
| **3** | **NCPS 梯度严格隔离** | `_run_pyramid_class_only` 原样保留；`scale_head`, `iou_head`, `coord_head`, `coef` 均不参与负样本前向 | 反向测试：`loss_peak.backward()` 后四者 `.grad` 全为 `None` 或 `0.0` |
| **4** | **双数据集统一架构** | 单一代码分支兼容 `Charades (fps=1, s=1..8)` 与 `ActivityNet (fps=0.5, s=1..16)`；过滤 `end<=start` 异常 GT | 双配置烟雾测试 + `B=1` vs `pad=17` 的 `B=4` 数值一致性（`max_abs_diff < 1e-5`） |
| **5** | **纯 PyTorch 2.2.1 / 24GB / 零改动基线** | 仅使用 `torch`, `torch.nn`, `F`, `numpy`, `scikit-learn`；新建目录开发，`/data/chenyuan/videogrounding/work2/PSV-module/` 只读未动 | AST 导入审计 + `git status` 核验基线目录干净无修改 |

---

## 6. 实验协议、消融矩阵、预期收益与风险预案

### 6.1 单元测试与冒烟验证清单

1. **梯度隔离测试**：构造 `B=4` 随机输入（含 `has_answer=False` 与 `end<=start`），单独执行 `loss_peak.backward()`，断言 `coord_head` / `scale_head` / `iou_head` / `coef` 梯度严格为 `None`/`0`。
2. **`1D GIoU` 无交集梯度测试**：构造完全不相交的预测区间 `[1, 2]` 与 GT `[5, 6]`，断言 `temporal_giou_1d` 导数 `d(loss_tail_crt)/d(ps)` 与 `d(loss_tail_crt)/d(pe)` **严格非零且方向指向 GT**。
3. **Batch-Padding 不变性 & 向量化等价测试**：`B=1` 与右补 13 帧 `NaN`/极大值的 `B=4` 输出误差 `<1e-5`；且两次运行 `laplace_expected_iou_and_mbr_batch` 逐位一致。
4. **`AURGScheduleHook` 退火测试**：模拟 `epoch=0, 5, 10, 15`，断言 `beta` 从 `1.0 -> 0.75 -> 0.5 -> 0.5`、`tail_weight` 从 `0 -> 0 -> 0.01 -> 0.05` 精确切换。
5. **CRC 切分无泄漏 & 单调性测试**：断言 `dev_fit` 与 `dev_cal` 视频 ID 零交集，并在 1000 次合成蒙特卡洛切分下验证 `Bad-Accept Risk` 均值 $\le \alpha$。

### 6.2 严格解耦“定位收益”与“决策收益”的消融矩阵

| 编号 | 变体名称 | `SF-Laplace` | `E2E-IoU-CRT` | `Lap-MBR` | `Ada-Bayes-CRC` | 目的（严格归因） |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| **B0** | `PSV-module` 基线（常数 $\theta$） | ✗ | ✗ | ✗ | ✗（固定 $\mu_{\text{dev}}$） | 权威锚点（Charades `mIoU=70.24`, ANet `66.72`） |
| **A1** | 仅升级推理决策（PSV 冻结 + `TempMargin` + `QDeltaMDSLLR`） | ✗ | ✗ | ✗ | 启发式特征版 | 测量**纯决策侧**增益下界 |
| **A2a** | `B0 + SF-Laplace (Coupled β: 1.0->0.5)` + 固定 $\theta$ | ✓ | ✗ | ✗ | ✗ | 测量异方差拉普拉斯对纯定位 `R1@0.7`/`PosIoU` 的独立贡献 |
| **A2b** | `B0 + SF-Laplace (Faithful 解耦)` + 固定 $\theta$ | ✓ (解耦) | ✗ | ✗ | ✗ | 对比 `Coupled` 与 `Faithful` 均值保护效果 |
| **A2c** | `A2a` 去除 TIC 曲率基（纯 MLP 方差） | ✓ (无 TIC) | ✗ | ✗ | ✗ | 验证 `TIC` 局部曲率敏感度基的必要性 |
| **A3** | `A2a + E2E-IoU-CRT (1D GIoU)` + 固定 $\theta$ | ✓ | ✓ | ✗ | ✗ | 测量端到端 IoU 监督 + `1D GIoU` 尾部风险损失的独立定位增益 |
| **A4** | `A3 + Lap-MBR (use_mbr=True)` + 固定 $\theta$ | ✓ | ✓ | ✓ | ✗ | 检验 MBR 是否优于模式解码；**< +0.05 mIoU 即永久关闭** |
| **A5** | `A3 + Ada-Bayes-CRC`（仅 $\hat{\mu}_i^{\text{Lap}}$） | ✓ | ✓ | ✗ | 仅 $\hat{\mu}_i^{\text{Lap}}$ | 测量样本自适应 $\hat{\mu}_i$ 替代常数 $\mu_{\text{dev}}$ 的核心决策增益 |
| **A6** | **AURG 完整版**（`λ=0` 理论最优点，冻结 `dev_fit` 评估 + 5 折 OOF 核验） | ✓ | ✓ | (默认关) | 完整 10D+5D | 主结果：零阈值自由度理论最优 `Acc / mIoU` |
| **A7** | **AURG + 独立 `dev_cal` CRC 曲线**（$\alpha \in \{0.05, 0.08, 0.10, 0.12\}$） | ✓ | ✓ | (默认关) | 完整 + 独立 $\hat{\lambda}_{\text{CRC}}$ | 并行汇报 `query_iid` / `vid_equal` / `vid_size_norm` 与经验风险上界 |

### 6.3 推进协议（`s7` -> 5-seed）

1. **阶段 1（`dev_rf` 双切分快速筛选）**：在 `Charades train_sub (s42)` 与 `ActivityNet train_sub (s42)` 上完成 `A1–A7`，严格确认定位收益（`A3` vs `B0`）与决策收益（`A6` vs `A3`）各自独立为正。
2. **阶段 2（全量单种子 `s7` 闭环）**：在 `full_train` 上从头训练，**在 `full_train` 匹配隐空间重算 `gn_prec_inv` 与 `gn_ref_med`**，挂载冻结校准器打包为 `model.pth` 并验证 `single_forward_per_batch=true`。
3. **阶段 3（5 种子显著性验证）**：在 `seeds = [7, 42, 100, 123, 2026]` 上完整复跑，报告均值 ± 标准差、配对 bootstrap p-value、**ECE**、**AURC** 与 **Spearman $\rho(\hat{\mu}_i, u_i)$**；同时记录 `train_sub`（严格可交换）与 `full_train`（含残余偏移）的经验 `Bad-Accept Risk` 对照。

### 6.4 显存、参数量（已修正 PSV 基线！）与延迟预算（单卡 24 GB）

**PSV 基线实际统一检查点 `model.pth` 参数量**：
- **Charades-STA-RF**：**`9.66M`**（`6.07M` 可训练主干 + `3.46M` 冻结语义头 + buffer）
- **ActivityNet-RF**：**`10.09M`**（`6.60M` 可训练主干 + `3.46M` 冻结语义头 + buffer）

| 新增组件 | 新增参数量 | 训练期额外显存 | 推理期额外延迟（`B=1` / `B=64`） |
| :--- | :---: | :---: | :---: |
| `HeteroscedasticScaleHead`（`Conv1d(k=3)` ×2 + `raw_tic_weight [5,2,4]`） | `~198 K` | `< 15 MB` | `< 0.12 ms` / `< 0.45 ms` |
| `CandidateIoUHead`（`260 -> 128 -> 1`） | `~100 K` | `< 10 MB` | `< 0.08 ms` / `< 0.30 ms` |
| `compute_masked_temporal_curvature` | `0` | `< 5 MB` | `< 0.05 ms` / `< 0.20 ms` |
| `laplace_expected_iou_and_mbr_batch`（向量化 `[B, 49]`，默认 `use_mbr=False`） | `0` | `0`（仅推理） | `< 0.04 ms` / `< 0.15 ms` |
| `gn_prec_inv` + `QDeltaMDSLLR` + 10D/5D 校准器（buffers） | `~66 K` buffers (`~260 KB`) | `0` | `< 0.03 ms` / `< 0.12 ms` |
| **合计增量（相对 `9.66M / 10.09M` 基线）** | **`~0.30 M` (+3.1% / +3.0%)** | **`< 30 MB`** | **`< 0.32 ms` / `< 1.22 ms`** |

单卡 24 GB 训练峰值显存 `< 10 GB`，训练耗时增量 `< 5%`，`model.pth` 体积约 `39–41 MB`。

### 6.5 预期收益与诚实风险预案

- **预期合理收益区间（相对 `PSV-module` 5-seed mean）**：
  - `Charades-STA-RF`：`mIoU` `+0.4 ~ +1.0`、`Acc` `+0.3 ~ +0.8`、`R1@0.7` `+0.5 ~ +1.2`、`PosIoU` `+0.4 ~ +0.9`、`AUROC` `+0.003 ~ +0.008`；
  - `ActivityNet-RF`：`mIoU` `+0.5 ~ +1.2`、`Acc` `+0.4 ~ +0.9`、`R1@0.7` `+0.5 ~ +1.3`、`PosIoU` `+0.5 ~ +1.1`、`AUROC` `+0.002 ~ +0.006`。

| 潜在风险 / 失效模式 | 触发判据 | 规避 / 回退预案 |
| :--- | :--- | :--- |
| **R1. 异方差 NLL 造成均值定位退化** | `A2a` 在 `dev_rf` 上 `Pos-only mIoU` 低于 `B0` 超过 `0.2` | 切换 `A2b (Faithful 解耦)`，锁回标准 `L1Loss` 均值梯度 |
| **R2. `Lap-MBR` 重蹈 P2 Round 1–6 覆辙** | `A4` 相对 `A3` 在 `dev_fit`/`dev_cal` 上增益 `< +0.05` | 保持默认 **`use_mbr=False`**（Kill-Switch），绝不强行微调边界 |
| **R3. `train_sub` → `full_train` 检查点分布偏移** | `full_train` 重算 `gn_prec_inv` 后，杠杆与 `expected_iou` 分布仍偏移 `> 0.08` | 使用 `gn_ref_med` 归一化杠杆 + 强 $L_2$ 正则（`C=0.1`）；在报告中诚实分离 `train_sub`（严格 CRC）与 `full_train`（近似迁移）结果，绝不触碰测试集重拟合 |
| **R4. `tail_crt` 训练震荡或边界过宽** | 前 15 epoch 平均宽度膨胀 `> 20%` | 已由 `AURGScheduleHook` 设为前 10 epoch warmup=0；必要时放宽 $\tau=0.5$ 或降权至 `0.02` |
| **R5. 同视频多查询相关性与加权差异** | `query_iid` 风险略高于 $\alpha$ | 并行汇报 `vid_equal` 与 `vid_size_norm` 保守界，明确标出 $\bar{m}$ 与 $m_{\max}$ |
| **R6. ActivityNet 4 条异常 `end<=start` GT** | `gt_len <= 0` 进入回归/IoU 头 | `gt_len_ok = (reg_tgt[...,0] + reg_tgt[...,1]) > 1e-4` 硬掩码 + `1e-6` 分母保护 |

---

## 7. 交付与复现索引（计划产出目录）

本方案仅修订设计文档（**未修改 `/data/chenyuan/videogrounding/work2/PSV-module/`**）。获批实施时，推荐在独立目录 `/data/chenyuan/videogrounding/work2/AURG-module/` 下落盘：

- `models/aurg.py`：`compute_masked_temporal_curvature`, `HeteroscedasticScaleHead`, `CandidateIoUHead`, `temporal_giou_1d`, `laplace_expected_iou_and_mbr_batch`, `compute_temp_margin`, `QDeltaMDSLLR`, `AURGSemanticCalibrator`, `AURGBundleLoss`, `crc_get_lhat_bad_accept`
- `tools/launch.py`：在 `NegTraceHook` 旁注册 `AURGScheduleHook(Hook)`（驱动 `epoch` 退火与 warmup）
- `tools/fit_aurg_calibration.py`：分检查点匹配重算 `gn_prec_inv`/`gn_ref_med`；在 `dev_rf` 内按视频分组严格隔离 `dev_fit`（60%）与 `dev_cal`（40%）完成校准与 CRC 标定
- `tools/test_aurg_unit.py`：覆盖第 6.1 节全部 5 项自包含单元测试（含 `1D GIoU` 无交集梯度与 `dev_fit`/`dev_cal` 零交集断言）
- `configs/{charades,activitynet}/aurg_*.py`：与 `PSV-module` 一一对齐的 `train_sub` / `full` 双数据集统一配置
