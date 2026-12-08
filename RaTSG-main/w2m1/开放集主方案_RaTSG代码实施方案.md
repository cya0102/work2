# RaTSG 开放集主方案：两个模块的分步实施总览

科学问题：**判别不确定性问题**。

按照 proposal 的模块划分，整个实施方案拆为两个可依次落地的子方案：

1. [子方案一：语义显著性分解模块](/data/chenyuan/videogrounding/w2m1/RaTSG-main/w2m1/子方案一_语义显著性分解模块.md)：先实现查询条件显著性分解、高显著增强、低显著背景重组与伪未知监督，沿用 Baseline 判别头完成独立训练。
2. [子方案二：多粒度判别优化](/data/chenyuan/videogrounding/w2m1/RaTSG-main/w2m1/子方案二_多粒度判别优化.md)：在子方案一权重和接口上实现多尺度证据融合、受限来源对抗、边界判别优化及拒识校准。

本文件保留公共任务约定、Baseline 事实、解码和实验规范；具体代码修改、损失及日程以对应子方案为准。原整体版交叉排列的 A1～A6 改为“B1 公共准备 → 子方案一独立完成 → 子方案二接续完成”。本次仅重组文档，模型源码尚未修改。

原始内容摘录见[开放集方案_判别不确定性问题.md](/data/chenyuan/videogrounding/w2m1/RaTSG-main/w2m1/开放集方案_判别不确定性问题.md)。

## 1. 模块职责和实现顺序

| 划分 | 核心职责 | 独立完成时的模型 | 后续交付 |
| --- | --- | --- | --- |
| 公共准备 B1 | 统一标签、raw logits、同视频排除、合法解码和数据划分 | Baseline 网络与原损失 | B1 初始化权重与固定教师 |
| 子方案一：语义显著性分解 | 帧语义显著性、软高显著池化、残差门控、伪未知构造、前景一致性 | RaTSG + 模块一，沿用原相关性判别与硬边界监督 | 单模块 checkpoint、表示及采样元数据接口 |
| 子方案二：多粒度判别优化 | 粗细证据融合、来源 GRL、边界软目标、存在性校准 | RaTSG + 模块一 + 模块二 | 完整 checkpoint、校准文件与完整评估 |

两个模块的计算关系是串接与联合优化：模块一提供表示和训练样本，模块二使用它们优化判别。阶段一不依赖模块二的输出，阶段二不重建另一套分解或采样器。

归属特别说明：不跨真实边界的**显著性局部一致性 L_tv 属于模块一**；针对起止标签的**局部软目标属于模块二**。高显著池化归模块一，池化后粗粒度分数与局部证据的融合归模块二，避免重复实现和重复计损失。

两个子方案沿用之前对原 proposal 的必要修正：低显著性不直接等于负标签；已有 Baseline 粗细分支被复用；不使用缺少类别监督的单一未知原型；相关性 BCE 正常优化，GRL 只反转构造来源信息。

## 2. 第一性原理与任务约定

### 2.1 将存在性和区间定位分开定义

沿用当前代码的标签方向：

- $y=0$：视频中存在查询描述的片段，`hasanswer`。
- $y=1$：视频中不存在查询描述的片段，`noanswer`。

需要学习的联合分布可写为：

$$
P(Y\mid V,Q)=
\begin{cases}
p_{\mathrm{no}}(V,Q), & Y=\varnothing,\\
[1-p_{\mathrm{no}}(V,Q)]\,P(s,e\mid V,Q,y=0), & Y=(s,e).
\end{cases}
$$

这意味着需要分别处理两种不确定性：

1. **存在性不确定性**：是否有足够证据认定视频包含查询事件？它决定是否返回空结果。
2. **条件边界不确定性**：在事件确实存在的条件下，开始和结束位置是否明确？它决定区间质量及边界置信度。

边界分布较宽不能直接解释为“事件不存在”。第一版推理只依据校准后的存在性分数决定拒识；边界不确定性单独记录，不自动改写为 `noanswer`。

### 2.2 分布外查询不等于无关查询

训练中没见过的表述，也可能准确描述视频；训练中常见的表述，也可能与当前视频完全无关。因此，目标是学习**给定视频与给定查询之间的条件相关性**，不能仅凭查询是否属于训练词汇／风格就拒识。

本方案将“伪未知”具体定义为**代理无匹配视频与查询对**，沿用二元相关性标签，不新增“未知动作类别”。已有数据没有完整动作类别标签，也不支持把所有无关视频压到同一个未知语义原型。

### 2.3 显著性是证据强度，不是负标签

低显著性可能来自背景，也可能来自模型漏检、短动作、遮挡或边界过渡。由此得到三个实现要求：

- 低显著性只用于筛选候选背景，不能直接赋予确定负标签。
- 硬阈值不能删除原始时间轴，否则起止索引与时间映射会失效。
- 正样本已有起止标注，应直接使用监督信号约束显著性，而不是重新把高显著性预测当作唯一真值。

### 2.4 对抗学习必须明确“消除什么信息”

粗粒度相关性本身有助于判断事件是否存在。如果对粗粒度相关性损失直接施加梯度反转，共享编码器就被要求最大化相关性分类错误，这与主任务冲突。

因此，本方案保留粗粒度相关性分支的正常梯度，另设一个只区分**完整跨视频代理负样本／背景重组代理负样本**的来源判别器。仅对该来源判别器使用 GRL，尝试减少拼接痕迹捷径。这个修改采用“保留任务信息、削弱来源信息”的对抗原则；GRL 的基本作用见 [Domain-Adversarial Training of Neural Networks](https://jmlr.org/papers/v17/15-239.html)。对本任务的收益仍需消融验证。

## 3. 当前 Baseline 的代码事实

以下事实来自当前工作区代码。RaTSG 论文的多粒度相关性判别与关系感知定位框架见[原论文第 3 节](https://papers.neurips.cc/paper_files/paper/2024/file/4b96695d9885f038110b8b16ef50e882-Paper-Conference.pdf)；具体修改以本地代码为准。

| 环节 | 当前实现及位置 | 对新方案的约束 |
| --- | --- | --- |
| 视频和文本编码 | [RaTSG.forward](/data/chenyuan/videogrounding/w2m1/RaTSG-main/model/model.py:97)：词字符编码、视频投影、位置编码和 `feature_encoder` | 使用已有预提取特征，不新增视频骨干网络 |
| 跨模态融合 | [CQAttention](/data/chenyuan/videogrounding/w2m1/RaTSG-main/model/model_components.py:26) | 直接复用融合特征，不再新增一个功能重复的跨模态编码器 |
| 帧级显著性 | [FusionModule.forward](/data/chenyuan/videogrounding/w2m1/RaTSG-main/model/model_components.py:237) 返回 sigmoid 前景分数和 softmax 池化权重 | 复用现有显著性分支，并额外暴露未掩码 logits |
| 视频级判别 | [信号和分数生成](/data/chenyuan/videogrounding/w2m1/RaTSG-main/model/model.py:115)：池化特征与句子特征进入 `signal_gennerator`、`score_metrics` | 粗粒度分支已经存在，不应重复作为新增模块 |
| 时间定位 | [定位头](/data/chenyuan/videogrounding/w2m1/RaTSG-main/model/model.py:133)：首位插入特殊 token，两个 LSTM 预测起止 | 保留特殊槽与已有 LSTM，不压缩视频时间轴 |
| 训练负样本 | [训练分支](/data/chenyuan/videogrounding/w2m1/RaTSG-main/model/model.py:151)：将 batch 视频循环移位，与原查询配对 | 已有代理负样本；新增贡献必须来自质量控制与负样本覆盖的改进 |
| 相关性标签 | [train_collate_fn](/data/chenyuan/videogrounding/w2m1/RaTSG-main/util/data_loader_light_t7.py:55)：正样本标签 0、负样本标签 1 | 所有损失、校准和阈值判断统一为“分数越大越无关” |
| 训练监督 | [训练数据处理](/data/chenyuan/videogrounding/w2m1/RaTSG-main/util/data_gen_light.py:20) 与 [标注构造](/data/chenyuan/videogrounding/w2m1/RaTSG-main/util/data_loader_light_t7.py:43) | 当前任务具有起止边界监督，不按弱监督方案实现 |
| 空结果编码 | [time_to_index](/data/chenyuan/videogrounding/w2m1/RaTSG-main/util/data_util.py:142)：空结果为 `(0,0)`，视频位置为 `1..n` | 特殊槽不能参与真实区间解码，标签不能再次整体加 1 |
| 推理相关性 | [当前分数](/data/chenyuan/videogrounding/w2m1/RaTSG-main/model/model.py:209)：`(sigmoid(pos_score) + 1 - max(foreground))/2` | 现有 `case_score` 表示无关程度 |

已核对本地缓存的数据规模：

| 数据集 | 训练相关对 | 验证相关／无关对 | 测试相关／无关对 | 视频输入特征维度 |
| --- | ---: | ---: | ---: | ---: |
| Charades-STA-RF | 12,408 | 1,860／1,860 | 1,860／1,860 | 1024 |
| ActivityNet-RF | 37,421 | 17,505／17,505 | 17,031／17,031 | 500 |

两个训练集均只有原始相关对，无关训练对由程序构造。默认隐藏维度为 128，最大视频长度为 128，最大查询长度为 50。ActivityNet 当前特征输入维度是 500，应沿用现有配置；不要仅根据目录名 `i3d` 推断其维度或重新提取特征。

## 4. 公共工程准备 B1

B0 为当前原仓库实验。B1 保留 Baseline 网络、原相关性 BCE 和原前景／定位损失，仅统一以下工程基础：

1. `FusionModule` 可选暴露未掩码的帧 logits；`forward_pairs` 处理已给定配对，便于后续外部采样。
2. `y=0` 相关、`y=1` 无关；0 为空槽、真实位置 1..n；同视频不同查询不能自动视为负对。
3. 采用第 6 节的公共合法联合解码；B0→B1 的解码差异单独报告，不归为研究模块收益。
4. 原入口保持兼容；新入口统一数据缓存和配置，外部构造配对后不再调用模型内部循环移位分支。
5. 冻结数据划分与选模规则，B1 不启用教师过滤、Ns、新池化、新融合头、GRL 或软边界目标。

建议新增 `--open_set_v2` 和 `--module_stage {baseline,saliency,full}`，分别对应 B1、新模块一和完整两模块。它们是待实现参数，不是当前已经可用的命令行选项。原整体文档的 `variant=a1..a6` 实施预设不再沿用。

将官方验证集按 vid 分组、固定 seed=12345 划成 val_select / val_cal / val_policy，目标约 50%／25%／25%，尽量保持相关／无关比例。val_select 用于选网络权重；val_cal 和 val_policy 预留给模块二的校准、阈值拟合；测试集不参与任何选择。

所有阶段在 val_select 用同一规则选模，例如 AUROC_no 与 mIoU_pos_oracle 的调和平均，两项均取 0..1；mIoU_pos_oracle 是仅对真相关样本强制定位的诊断指标，部署结果另报。

已有发布权重可用于调通工程，但可能经历完整验证集选模。正式比较需统一验证划分和选模历史。训练代码当前先创建数据再在 test 分支加载旧配置，实施时应将所需 checkpoint 配置解析前置，避免词表和输入维度错位。

缓存应使用独立目录并保存文件／划分标识。当前词表使用了 train/val/test 文本；主对照统一词表，不同时改变表示基础；严格文本 OOD 结论则要求 train-only 词表并让各对照同时重训。

## 5. 两阶段共享接口与权重衔接

| 接口／数据 | 模块一提供 | 模块二使用方式 |
| --- | --- | --- |
| frame_logits `[N,T]` | 原显著性分支 raw logits，不用极小 padding 值替换 | masked 最大值与 top-k 证据 |
| pair_features `[N,T,d]` | 查询条件融合表示 X，保留梯度 | 背景来源对抗的共享表示 |
| coarse_logit `[N]` | 原信号生成器与原分数头输出 zg | 与局部证据融合，保留正常辅助 BCE |
| start/end_logits `[N,T+1]` | 原定位头输出 | 局部边界目标与统一合法解码 |
| P/N0/Ns 及 group、query_owner | 统一外部采样和查询归属 | 不重新生成另一套配对 |
| reliability、teacher_frame_probs、eligible_bg_mask | 训练时 detached 事实 | 来源条件配对、等量背景选择 |
| noanswer_logit | 模块一为 None，推理用 legacy_noanswer_score | 模块二补充融合 raw logit，供新损失和校准 |

固定教师在两个阶段均来自 B1，模型二启动时不会换成阶段一学生。阶段二学生加载阶段一最佳权重，模块一继续联合微调；只初始化模块二新增参数，重建含新增参数组的 optimizer。

模块二替换阶段一的相关性和边界目标，继承前景、采样、门控及 TV。完整损失不能简单写成两个阶段 total 相加，具体替换关系见子方案二第 5 节。

checkpoint 统一记录网络配置、module_stage、接口版本、权重来源、教师标识、数据缓存和划分标识。训练断点另存 optimizer/scheduler/RNG 状态，校准文件与最终 student 权重一一绑定。

## 6. 两阶段统一的合法区间解码

现有 [extract_start_end_index_with_case_score](/data/chenyuan/videogrounding/w2m1/RaTSG-main/model/model.py:220) 对起止概率求和、使用 `triu`，再分别提取起止。新实现应显式屏蔽非法位置，并从同一个联合最优单元取出起止，避免独立取最大值在并列情况下组合出不同候选；同时排除 padding。

对真实位置定义：

$$
J_{uv}=b_u^s+b_v^e,\qquad 1\leq u\leq v\leq n_i.
$$

这里 b 是原始起止 logits。最大化其和等价于最大化独立起止概率乘积；相比原实现的概率求和，评分准则有所改变，必须在工程对照 B1、模块一和模块二中统一使用，不能将这部分收益计入新增网络模块。

参考实现：

```python
def decode_open_set(start_logits, end_logits, v_mask, p_no, threshold):
    # logits: [N,T+1]；位置 0 是特殊槽。这里不传入 softmax 后的概率。
    valid = v_mask.bool()
    if not bool(valid.any(dim=1).all()):
        raise ValueError("empty video is an invalid input")
    n_batch, t_max = valid.shape
    span_score = start_logits[:, 1:, None] + end_logits[:, None, 1:]
    upper = torch.ones(t_max, t_max, dtype=torch.bool,
                       device=valid.device).triu()
    legal = valid[:, :, None] & valid[:, None, :] & upper[None]
    flat = span_score.masked_fill(~legal, float("-inf")).flatten(1).argmax(1)
    starts = flat // t_max + 1
    ends = flat % t_max + 1
    reject = p_no >= threshold
    starts = starts.masked_fill(reject, 0)
    ends = ends.masked_fill(reject, 0)
    return starts, ends
```

转为秒时继续使用现有 `index_to_time(start, end, record['v_len'], duration)`。空结果必须先拦截，不能把 0 送入该函数，也不能把 128 当作所有视频的有效长度。

可在合法区间上对 J 做 softmax，得到条件区间分布，用于记录最大区间概率及归一化熵。归一化分母为 `log(n*(n+1)/2)`；n=1 时熵定义为 0。这些值是预测分布的诊断量，未经额外验证不称为经过校准的边界正确概率，更不用于额外拒识。

## 7. 统一评估与公平比较

| 指标组 | 必须输出 | 解释 |
| --- | --- | --- |
| 原 RF 任务 | R@1 IoU=0.3/0.5/0.7、mIoU_RF、Acc、Hasanswer Acc、Noanswer Acc | 保留原代码 empty-empty 计 1 的规则，便于对照 |
| 真相关样本定位 | mIoU_pos_all、R@1_pos_all；另报 mIoU_pos_oracle | pos_all 将被拒识的相关样本记为 0，避免只报告“被接纳样本”的虚高精度 |
| 存在性排序 | AUROC_no、AUPR_no、AUPR_has | 明确无关为正类，AUPR_has 使用 1-p_no |
| 固定运行点 | 真实相关放行率、无关误放行率 | 主阈值由相关放行率 95% 的验证约束确定 |
| 概率校准 | BCE/NLL、Brier score、15 个等宽 bins 的 ECE | 均对真实二元相关性标签统计 |
| 采样质量 | N0/Ns 接纳率、独立 donor 数、抽检误标率、教师分数分布 | 无合格样本时也要输出，而不是静默回填 |
| 代价 | 参数量、单样本推理耗时、训练耗时、显存峰值 | 推理不包括教师和采样；训练必须计入它们 |

RF 总 mIoU 中无关样本拒识正确会直接贡献 1，因此不能只凭该数值上升声称边界更准确。当前 RF 验证／测试为相关和无关各半；部署先验变化时，需要重新验证校准和阈值。

阶段一比较 B1 与 S1-full；阶段二比较“模块一继续训练同等轮数”与 S2-full，额外训练预算要一致。最终同时报告 B1、模块一、完整两模块在相同校准策略下的结果，另列原始分数结果；不能只校准完整模型。

至少 3 个相同随机种子配对比较。除总指标外，检查短／长事件、语义重叠程度和采样接纳率，训练成本须计入固定教师与采样。

RF 测试不能单独证明任意未知领域泛化；严格 OOD 实验需明确留出的文本／事件语义，并同时核验 OOD 相关与无关样本。区间熵／相关性概率也不等于完成认知与数据不确定性的严格分解。

## 8. 下一步执行入口

现在从[子方案一第 1 节](/data/chenyuan/videogrounding/w2m1/RaTSG-main/w2m1/子方案一_语义显著性分解模块.md)开始，实现公共 B1 后独立完成语义显著性分解模块；按其验收清单交付权重和数据接口。

之后进入[子方案二第 1 节](/data/chenyuan/videogrounding/w2m1/RaTSG-main/w2m1/子方案二_多粒度判别优化.md)，在阶段一权重上接入多粒度判别优化。两个文件分别给出网络公式、阶段损失、代码改动、训练日程和验收门槛，不需要同时实现全部模块。
