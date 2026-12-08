# 子方案一：语义显著性分解模块

实施顺序：**先完成本子方案，单独训练并验收，再实施子方案二。**

本模块对应 proposal 的“语义显著性分解模块”，负责查询条件化的高／低显著性分解、高显著信息增强、低显著背景重组及代理无匹配样本监督。它直接接在 RaTSG 的 `CQAttention` 和 `FusionModule` 后，沿用 Baseline 的粗粒度判别头与定位头即可形成完整可训练模型。

总览与公共基础见[整体实施总览](/data/chenyuan/videogrounding/RaTSG-main/w2m1/开放集主方案_RaTSG代码实施方案.md)。本文件是实施规格，尚未创建或修改对应模型源码。

## 1. 模块目标、边界和先决条件

对应的主要技术挑战是分布外语义及无匹配场景缺少可靠训练对照。本模块学习“哪些视频位置支持当前查询”，并扩大代理无匹配训练样本的覆盖。

本阶段完成：

1. 复用现有显著性分支，输出可监督的帧级相关性。
2. 用软高显著性池化增强有效语义；用残差门控保留全长定位序列。
3. 用固定教师、训练标注和文本相似度控制背景候选质量，构造低权重的伪未知样本。
4. 通过前景监督与不跨真实边界的一致性约束，使分解结果稳定。

本阶段沿用原粗粒度判别头、原多粒度推理分数和硬起止标签；证据融合新头、GRL、局部边界软目标和独立校准在子方案二实现。本阶段没有这些结构也必须能独立训练、评估与保存 checkpoint。

前置工作只有总览中的工程对照 B1，不是第三个研究模块。使用 B1 作为学生初始化和固定教师来源。教师配置为 Baseline，不启用任何新模块，后续两个子方案都使用同一份教师。

标签统一：相关为 y=0，无关为 y=1；真实视频位置 1..n，空结果槽 0；P=原始相关对，N0=完整跨视频代理负对，Ns=背景重组代理负对。低显著性只用于候选筛选，不直接当作确定无关真值。

## 2. 网络实现：显著性分解与高显著增强

### 2.1 暴露现有前景 logits

为 `FusionModule.forward` 增加 `return_logits=False` 参数。为 True 时，额外返回 `fc3(fc1(...))` 的未掩码值；保留原有模块名和参数名，便于加载 Baseline 权重。

训练前景损失使用 `binary_cross_entropy_with_logits` 后再乘有效 mask。池化和可视化时使用：

$$
s_t=\sigma(f_t),\quad s_t\leftarrow m_t s_t.
$$

不要把用于屏蔽 padding 的极小值送入新的 soft-target 损失再简单乘 0，避免数值异常。

### 2.2 训练采用软分解，采样采用硬阈值

设高显著阈值 $\tau_h=0.7$、低显著阈值 $\tau_l=0.2$，中间区域保持未决。

对学生网络，使用连续高显著性权重 u_t（与真实前景标签 h_t 区分）：

$$
u_t=\sigma\left(\frac{s_t-\tau_h}{0.1}\right),\qquad
\widetilde\alpha_t=
\frac{m_t a_t(0.1+u_t)}{\sum_u m_u a_u(0.1+h_u)+10^{-6}}.
$$

令 $r\in[0,1]$ 为训练日程中的启用系数：

$$
\alpha_t=(1-r)a_t+r\widetilde\alpha_t,\qquad
v_{\mathrm{clip}}=\sum_t\alpha_tX_t.
$$

再按原代码将 `clip_feature` 与 `sentence_feature` 拼接，送入 `signal_gennerator` 和 `score_metrics` 得到 $z_g$。推理时 $r=1$。

硬集合 $H=\{t:s_t\geq0.7\}$ 和 $L=\{t:s_t\leq0.2\}$ 用于可视化；负样本采样使用固定教师的低显著性集合。不要通过选取非零位置将 H 压缩成更短的定位序列。

若正样本没有超过高阈值的帧，连续池化仍可计算；前景监督会继续训练它。推理中若 H 为空，也不强制挑一个最大值位置作为“已找到事件”的证据。

### 2.3 定位分支采用残差门控

将原来的 `X * s` 平滑切换为：

$$
X_t^{\mathrm{loc}}=X_t\left[(1-r)s_t+r(0.1+0.9s_t)\right]m_t.
$$

这样可以减轻早期显著性误判对边界帧的完全抑制。特殊 token 仍来自原 `signal_gennerator`，时间序列仍为 `[special; X_loc]`。

`v_mask` 始终只表示 padding；不要用高显著性 mask 替换它。否则低显著位置会被误解释为序列不存在，改变 LSTM 输入及合法区间集合。

## 3. 低显著背景与伪未知样本构造

### 3.1 固定教师与训练标注索引

使用总览中工程对照 Baseline B1 的已训练权重创建教师：`eval()`、参数 `requires_grad=False`、全部筛选放在 `torch.no_grad()` 下。本版固定教师，不引入 EMA 更新，以避免学生通过改变选择规则自我强化。

教师采用 B1 的原始无关分数和原前景分数，不依赖学生新增的融合权重。其置信度用于启发式筛选，不解释为未知语义的正确性保证。

仅从 `dataset['train_set']` 构建两个索引：

1. `annotations_by_vid[vid]`：该训练视频所有已知查询、起止索引及区间并集。
2. 训练文本 TF-IDF 稀疏向量：使用 `record['words']`，IDF 为 `log((N+1)/(df+1))+1`，L2 归一化；用 Python 的计数器和稀疏字典即可实现，不新增大文本模型。

这些索引只用于排除已知风险，不能把“没有标注”当作“没有事件”。采样和标注查询均不得读取验证或测试集。

### 3.2 完整跨视频代理负样本 N0

对每个正样本查询 $Q_i$：

1. 在当前 batch 中找 `vid_j != vid_i` 的候选视频；还需排除已知相同文本或已知同视频正配对。不能只检查 batch 行号不同。
2. 计算 Q_i 与候选视频所有训练描述的最大 TF-IDF 余弦相似度。大于 0.3 的候选先排除；0.3 是待验证起点，不是语义不相关的数学判据。
3. 每个查询最多取 4 个候选，由教师计算候选完整视频与 Q_i 的相关性；仅保留教师无关分数不低于 0.8 的候选。
4. 通过筛选后均匀抽取一个候选作为 N0，记录 `reliability=teacher_p_no.detach()`、`noanswer_target=1`、空槽起止标签 0。
5. 没有候选时，跳过该查询的 N0；不将自己或同视频另一条查询强行当作负样本。B=1 且没有候选时只训练原始正样本。

教师筛选会偏向其容易识别的负对。因此需要记录筛选通过率、语义相似度分布及误标抽检结果，不将该筛选描述为覆盖了全部难负样本。

### 3.3 构造重组代理负样本 Ns

对 Q_i，使用上一步已经通过查询语义与教师完整视频筛选的 donor 视频，构造过程如下。

1. **重新计算查询条件显著性**：对每个 donor 使用目标 Q_i 的教师显著性，不使用 donor 自己原始查询下的显著性。
2. **排除已标注事件**：将 donor 的全部已标注区间在左右各扩展 1 个有效特征位置，排除这些位置。1-based 标签转为 0-based mask 时只减 1 一次。
3. **局部低显著性**：对教师前景概率做宽度 3 的 mask-aware 均值平滑，仅保留平滑后不大于 0.2 的有效位置。平滑分母只统计有效帧。
4. **保留连续结构**：在剩余位置中提取连续窗口，长度 4～16 个特征位置；不逐帧打乱，不线性插值混合两个特征向量。
5. **多视频重组**：从至少 2 个、最多 4 个不同 donor 采样窗口，拼接到与原始正样本相同的有效长度 n_i。最后一个窗口可截断；同一窗口最多复用 2 次。背景不足则放弃本次 Ns。
6. **重编码**：拼接的是 `video_affine` 之前的原始预提取特征；随后统一加位置编码并重新经过编码器、融合和判别头。不要拼接已携带不同位置编码和上下文的中间特征。
7. **整序列复核**：固定教师重新检查完整合成序列，要求 `teacher_p_no >= 0.8` 且原始逐帧前景最大值 `<= 0.2`。两项均通过才加入 Ns。
8. **设置标签与权重**：`noanswer_target=0.95`；前景 soft target 为 0.05；`reliability=teacher_p_no.detach()`；`loc_supervision=False`，不给合成序列施加空槽起止 CE。

每个 batch 接纳的 Ns 不超过 `ceil(0.5 * B)`。构造时记录 `(query_id, donor_vids, donor_windows, output_length, teacher_scores)`，便于重现和抽检。

Ns 的已知风险是重复事件未标注、教师漏检和拼接形成新语义。低权重与软标签只减轻误标影响，不消除风险。抽检建议覆盖至少 200 个通过筛选的样本；若无法得到足够可靠的 Ns，先改筛选或降低采样比例，不提高负标签强度。背景覆盖过少时应如实报告该模块的低通过率。

### 3.4 实现边界情况

- batch 内独立视频不足 3 个：可以存在 N0，跳过 Ns；本阶段不建立来源对抗分支。
- padding 不是背景，不能参与采样或填充有效视频长度。
- 不足长度的背景不能靠重复零向量补成有效帧；允许 padding 的部分必须置 `v_mask=0`，本方案优先放弃该 Ns。
- N0、Ns 数量可以少于 B，后续损失与训练代码不得再假设总 batch 恰好为 2B 或 3B。
- 教师候选可分块推理，并缓存当前 batch 的查询和自然视频编码；每个查询最多 4 个候选，避免无上限的 B² 全模型调用。

## 4. 可独立落地的接口和数据流

### 4.1 网络模块接口

建议新增 `/data/chenyuan/videogrounding/RaTSG-main/model/semantic_saliency.py`：

```python
class SemanticSaliencyDecomposition(torch.nn.Module):
    def forward(self, pair_features, frame_logits, pool_weights, v_mask, ramp):
        # pair_features 是已有 CQAttention 输出 X，已经以当前查询为条件。
        # 按第 2 节计算，函数本身不采样负样本、不计算监督损失。
        return {
            "frame_probs": frame_probs,      # [N,T]，padding=0
            "high_mask": high_mask,          # [N,T]，仅表示高显著集合
            "low_mask": low_mask,            # [N,T]，不是负标签
            "pool_weights": alpha,           # [N,T]
            "clip_feature": clip_feature,    # [N,d]
            "loc_features": loc_features,    # [N,T,d]，保持原始时间轴
        }
```

该接口的 low_mask 来自学生，只用于展示及分解输出；第 3 节的负样本采样仍使用固定教师在目标查询条件下重新计算的背景 mask，两者不能混用。

### 4.2 主模型和 Baseline 判别头的衔接

增加 `forward_pairs(word_ids, char_ids, video, v_mask, q_mask, need_span=True)`，一次只处理外部已组装的配对，不在模型内再次循环移位视频。

```text
原编码与 CQAttention -> X
原 FusionModule -> raw frame_logits、s、a
SemanticSaliencyDecomposition(X, frame_logits, a, mask, ramp)
  -> clip_feature -> 原 signal_gennerator -> 原 score_metrics -> zg
  -> loc_features -> [原特殊 token; 全长序列] -> 原 LSTM -> 起止 logits
```

推理仍用 Baseline 公式：`legacy_score_no = (sigmoid(zg) + 1 - masked_max(s))/2`。该分数越高越无关；默认运行阈值 0.5。训练仍对 zg 计算相关性 BCE，不把该概率均值误当 raw logit。合法区间解码统一使用总览的公共实现。

本阶段主模型的返回契约：

```python
out = {
    "frame_logits": frame_logits,             # [N,T]，未掩码原始值
    "frame_probs": decomposition["frame_probs"],
    "pair_features": pair_features,           # [N,T,d]，为模块二保留可导表示
    "coarse_logit": zg,                       # [N]，越大越无关
    "legacy_noanswer_score": legacy_score_no, # [N]，Baseline 概率分数
    "noanswer_logit": None,                   # 子方案二接入后填充
    "start_logits": start_logits,             # [N,T+1]；need_span=False 时为 None
    "end_logits": end_logits,
}
```

### 4.3 采样元数据

外部 sampler 输出 P/N0/Ns，并打包为 N 行；不要假设 N 恒等于 2B 或 3B。每一行查询输入通过 query_owner 从原始 B 条查询索引，不能误用 donor 自己的查询。

必须保留：`group`（0/1/2）、`query_owner`、`noanswer_target`（0/1/0.95）、`starts/ends`（P 真值、N0 为 0、Ns 为 -100）、`frame_target`（P 真值、N0 为 0、Ns 为 0.05）、`reliability`、`teacher_frame_probs`、`eligible_bg_mask`、donor 视频与窗口信息。

`teacher_frame_probs` 和 `eligible_bg_mask` 对 N0/Ns 保留有效数据，供模块二构建来源配对；P 的对应占位值不会用于来源损失。模块一只负责提供这些事实，不创建来源标签或来源判别器。

### 4.4 一个训练 step

```python
student.train()
teacher.eval()
with torch.no_grad():
    mined = miner.build(positive_batch, teacher, train_index, global_step)
pairs, meta = pack_pair_groups(positive_batch, mined)
out = student.forward_pairs(
    pairs.word_ids, pairs.char_ids, pairs.video,
    pairs.v_mask, pairs.q_mask, need_span=True,
)
losses = compute_stage1_losses(out, pairs, meta, schedule)
optimizer.zero_grad()
losses["total"].backward()
torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
optimizer.step()
scheduler.step()
```

教师参数全部冻结，不加入 optimizer。评估时不调用 miner，不加载训练教师。

## 5. 阶段一损失：不依赖模块二

### 5.1 组平衡和可靠性权重


对任意样本组 G 定义：

$$
\operatorname{Avg}_G(r\ell)=\frac{\sum_{i\in G}r_i\ell_i}{\max(1,|G|)}.
$$

分母不使用权重和，因此降低 reliability 会实际减小该组的损失贡献。G 为空时返回与当前计算图连接的标量零，例如 `reference.sum() * 0.0`。

定义组平衡算子：

$$
\operatorname{Real}(\ell)=
\begin{cases}
\tfrac12[\operatorname{Avg}_P(\ell)+\operatorname{Avg}_{N_0}(r\ell)],& |N_0|>0,\\
\operatorname{Avg}_P(\ell),& |N_0|=0.
\end{cases}
$$

N0 为空时退回仅正样本损失，避免没有负样本时仍将正样本损失乘以 0.5。

### 5.2 原相关性监督与帧前景监督

$$
L_{\mathrm{rel},1}=\operatorname{Real}[\mathrm{BCELogits}(z_g,y)].
$$

这里的 zg 是原 `score_metrics` 输出；本阶段既没有融合 z_no，也没有另加一份粗粒度辅助 BCE。


P 的前景标签为 `s_ind-1 .. e_ind-1` 的闭区间，N0 的前景标签全为 0。逐样本前景损失为：

$$
\ell_{\mathrm{fg},i}=\frac{\sum_t m_{it}(1+h_{it})
\mathrm{BCELogits}(f_{it},h_{it})}{\max(1,n_i)},\qquad
L_{\mathrm{fg}}=\operatorname{Real}(\ell_{\mathrm{fg}}).
$$

硬标签时正帧权重为 2、背景权重为 1，与现有 `Back_forward_ground_loss(weight=2.0)` 的意图一致。

### 5.3 定位监督

P 的起止使用原硬标签交叉熵，标签为 1..n；N0 的起止标签均为特殊槽 0，乘 reliability；Ns 不参与起止损失，-100 只是用于防误用的 ignore 占位值。

$$
L_{\mathrm{loc,hard}}=\operatorname{Real}[\mathrm{CE}(b^s,s)+\mathrm{CE}(b^e,e)].
$$

### 5.4 分解结果的局部一致性


只对 P 的相邻有效帧，在真实前景标签相同的位置施加：

$$
L_{\mathrm{tv}}=
\frac{\sum_{i\in P,t<n_i}\mathbf1[h_{it}=h_{i,t+1}]
(s_{i,t+1}-s_{it})^2}
{\max(1,\sum_{i\in P,t<n_i}\mathbf1[h_{it}=h_{i,t+1}])}.
$$

该项不跨越已标注的前景／背景切换位置，也不对整个起止概率分布做无差别平滑。n=1 时本项为零。

本项归属语义显著性分解模块。模块二沿用该项，不再新增一份相同的平滑损失。

### 5.5 Ns 监督和总损失

对 Ns 使用软无关标签 0.95、帧前景目标 0.05：

$$
L_{\mathrm{syn},1}=\operatorname{Avg}_{N_s}\left[r\left(
\gamma\mathrm{BCELogits}(z_g,0.95)+\beta\ell_{\mathrm{fg}}^{(0.05)}\right)\right].
$$

阶段一完整目标为：

$$
L_1=L_{\mathrm{loc,hard}}+\gamma L_{\mathrm{rel},1}+\beta L_{\mathrm{fg}}
+\lambda_sL_{\mathrm{syn},1}+\lambda_{tv}L_{\mathrm{tv}}.
$$

Charades 使用 gamma=6、beta=6；ActivityNet 使用 gamma=6、beta=5。lambda_s=0.25、lambda_tv=0.05 为课程启用后的初始配置。没有 Ns 时对应损失为图内标量零，P 仍可正常训练。

`compute_stage1_losses` 返回的 total 已组合全部权重，主训练循环不得再使用旧的 `ce + gama*bce + beta*bf` 对它二次加权。

## 6. 逐文件实施清单

| 文件 | 阶段一改动 | 完成时的状态 |
| --- | --- | --- |
| [model_components.py](/data/chenyuan/videogrounding/RaTSG-main/model/model_components.py:228) | `FusionModule` 增加可选 raw logits 返回，保留原参数名 | Baseline 权重可复用 |
| `/data/chenyuan/videogrounding/RaTSG-main/model/semantic_saliency.py`（拟新增） | 实现 `SemanticSaliencyDecomposition`、高显著池化和残差门控 | 只负责分解与表征，不含 GRL 或新相关性头 |
| [model.py](/data/chenyuan/videogrounding/RaTSG-main/model/model.py:100) | 增加 `forward_pairs`，接入模块一，复用原信号生成器、分数头与 LSTM | 不在新入口内额外生成负样本 |
| `/data/chenyuan/videogrounding/RaTSG-main/util/open_set_sampling.py`（拟新增） | 训练索引、TF-IDF、固定教师筛选、连续背景窗口重组、元数据打包 | 输出变长 P/N0/Ns 及可复现窗口信息 |
| `/data/chenyuan/videogrounding/RaTSG-main/util/open_set_losses.py`（拟新增） | `masked_fg_loss`、组平衡、TV、`compute_stage1_losses` | 无 `noanswer_logit` 依赖，无来源损失 |
| [data_loader_light_t7.py](/data/chenyuan/videogrounding/RaTSG-main/util/data_loader_light_t7.py:24) | 新入口返回 B 个正样本及 records，不提前拼接 2B 标签 | 标签与原样本一一对应 |
| [main.py](/data/chenyuan/videogrounding/RaTSG-main/main.py:135) | 建立固定教师、采样器与阶段一训练分支 | 训练日志与 checkpoint 可单独保存 |
| [runner_utils_light_t7.py](/data/chenyuan/videogrounding/RaTSG-main/util/runner_utils_light_t7.py:110) | 使用 legacy_noanswer_score 与公共合法解码，增加采样／定位分组评估 | 阶段一不需要校准文件也可评估 |

## 7. 配置与训练日程

建议新增 `--module_stage {baseline,saliency,full}`，本阶段选择 `saliency`；`--open_set_v2` 为公共新入口开关。它们是待实现参数，当前原程序尚不支持。旧整体版的 A1～A6 不再作为实施顺序，阶段划分以本文件与子方案二为准。

| 参数 | 阶段一值 |
| --- | --- |
| module_stage | saliency |
| teacher_checkpoint | 固定 B1 checkpoint |
| saliency_high / saliency_low | 0.7 / 0.2 |
| gate_floor | 0.1 |
| teacher_no_min / caption_sim_max | 0.8 / 0.3 |
| max_donors_per_query | 4 |
| syn_ratio / syn_label_eps | 0.5 / 0.05 |
| lambda_syn / lambda_tv | 0.25 / 0.05，按日程启用 |
| boundary_eps / grl_max / lambda_coarse | 0 / 0 / 0，本阶段不建立相应分支 |

首次工程微调从 B1 出发训练 30 epochs，原模块学习率 2e-4，若模块一含可学习新增参数则学习率 1e-3；AdamW、梯度裁剪 1.0，沿用既有调度器。

| 进度 | 启用内容 |
| --- | --- |
| epoch 1～5 | P、筛选 N0；r=0，Ns/TV 权重为 0，先核对基础损失与采样 |
| epoch 6～10 | r 从 0 到 1；lambda_syn 从 0 到 0.25；lambda_tv 从 0 到 0.05；Ns 上限始终为 0.5B |
| epoch 11～30 | 模块一完整训练，所有阶段一系数固定 |

这不是对最优训练轮数的结论。对照实验需给 B1 相同的额外训练预算。验证只使用总览中 val_select，预留 val_cal/val_policy 给后续校准；本阶段常规对比固定原阈值 0.5。

## 8. 实施顺序、消融与完成标准

按以下顺序落地，不需要同时实现模块二：

1. 公共 B1 与 `forward_pairs`、变长分组损失先跑通。
2. 接入显著性软分解、残差定位门控和局部一致性，只用 P/N0 训练。
3. 接入固定教师与训练描述过滤，验证 N0 质量和通过率。
4. 接入连续背景重组 Ns、软标签和低权重监督，保存抽检记录。
5. 完成单模块训练，保存最佳阶段一权重与固定接口。

| 消融 | 内容 | 用途 |
| --- | --- | --- |
| B1 | 原网络和损失，公共工程对照 | 基准 |
| S1-a | 显著性分解、残差门控及局部一致性；无 Ns、无教师过滤 | 检查表征改动 |
| S1-b | S1-a 加教师和训练描述过滤 N0 | 检查代理负标签控制 |
| S1-full | S1-b 加 Ns、软标签和低权重监督 | 得到模块一交付结果 |

验收至少包括：

- r=0 且额外损失关闭时，原池化和原门控可恢复；关闭模块后可对应 B1。
- 高低显著集合不替换 padding mask，不改变时间索引；正样本不存在高显著帧时仍能训练。
- B=1、n=1、同视频多查询、无 donor、Ns=0 时损失与梯度正常；padding 不参与损失和采样。
- 对目标查询重新计算 donor 显著性；合成序列按原窗口可重现，教师无梯度。
- 输出 N0/Ns 接纳率、抽检误标情况、前景预测图、RF 指标、真实相关定位指标及额外训练开销。Ns 抽检建议至少 200 个通过样本，低接纳率须如实记录。

不以一次指标上升替代上述工程验收，也不承诺经过筛选的代理负对一定为真负对。

## 9. 交给模块二的产物

模块一完成后交付：

1. 阶段一最佳 student checkpoint，保存 `module_stage=saliency`、网络参数、配置、optimizer/scheduler/RNG 状态、数据缓存标识和固定划分标识。
2. B1 固定教师的路径和内容哈希；模块二继续使用这份教师，不自动替换成阶段一学生。
3. 本文件第 4 节的 forward 与采样元数据接口，尤其是可导 `pair_features`、raw `frame_logits`、`coarse_logit`、query_owner 与背景资格 mask。
4. 模块一单独的评估结果、采样质量记录和可视化。

阶段二开始时加载这些学生权重，继承已实现的分解模块、采样器、标签和 TV 项。模块一继续参与联合训练；固定教师继续冻结。

下一步阅读[子方案二：多粒度判别优化](/data/chenyuan/videogrounding/RaTSG-main/w2m1/子方案二_多粒度判别优化.md)。
