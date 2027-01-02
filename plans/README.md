# Work2 模块二（Module 2）方案总索引与执行路线图

> **前置基线（严格只读）**：`/data/chenyuan/videogrounding/work2/PSV-module/`（`DELIVERY_HANDOFF.md` 统一交付口径：Charades `mIoU=70.24, Acc=86.72, AUROC=0.9459`；ActivityNet `mIoU=66.72, Acc=91.76, AUROC=0.9740` 5-seed mean）  
> **完整审计报告（含 Round-2 复审）**：[`REVIEW_AUDIT_REPORT.md`](./REVIEW_AUDIT_REPORT.md)

---

## 1. 四份候选方案总览与 Round-2 终裁

| 优先序 | 方案文件 | 代号 | 核心源域（2024–2026 顶会） | 挂载位置 | 参数净增（实测） | R1 → R2 总分 | **终裁** |
| :-: | :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| **Top-1** | [`Plan_01_SSM_Spectral_Temporal_Dynamics.md`](./Plan_01_SSM_Spectral_Temporal_Dynamics.md) | **`SWDP`** | 时序预测 × 频谱/小波 × SSM/Gated DeltaNet | `self.pyramid` + 隔离突变边界头 | Charades `+0.46M` / ANet `+0.27M` | `8.90` → **`9.00`** | **`PASS`** |
| **Top-2** | [`Plan_02_Detection_Aligned_Boundary_Distribution.md`](./Plan_02_Detection_Aligned_Boundary_Distribution.md) | **`DABD`** | 2D 目标检测（D-FINE, DEIM, YOLOv10, RT-DETR, Salience DETR） | `coord_head` + `BundleLoss` 分配/损失 | **`+0.077M` (`+0.097M` 含 `SalGate`)** | `8.51` → **`8.80`** | **`PASS`** |
| **Top-3** | [`Plan_04_VLM_Attention_Denoising_Compositional.md`](./Plan_04_VLM_Attention_Denoising_Compositional.md) | **`SDRC-Adapter`** | LLM/VLM 注意力去噪 × 幻觉缓解 × CZSL 解耦 | `self.adapter` + `self.pooling` | `+0.49M` | `8.41` → **`8.64`** | **`PASS`** |
| **Top-4** | [`Plan_03_Uncertainty_Risk_Adaptive_Grounding.md`](./Plan_03_Uncertainty_Risk_Adaptive_Grounding.md) | **`AURG`** | 异方差回归 × 共形风险控制 × 选择性预测 | 尺度/IoU 头 + 自适应决策层 | `+0.30M` *(+260KB buffers)* | `8.19` → **`8.61`** | **`PASS`** |

> **Round-2 复审核心核验汇总**：
> - **文献与查重**：20 篇核心论文 **全部已核验 2024–2026 顶会录用、0 重复、0 近重复、0 仓库重复、20/20 官方 GitHub HTTP 200**；**0 篇 VG/VMR/TSG**，`Plan 02` **0 篇 TAL**。
> - **缺陷闭环**：Round-1 提出的 **全部 18 项缺陷（含 2 项 CRITICAL 与 5 项 Major）已 100% 闭环并经 `mlvc107` 源码 diff + AST + 真实 CUDA GPU 验证通过**（零禁用导入、零语法错误、零回归）。
> - **实施期残余提醒**：
>   - `Plan 01`：首轮监控 `solve_triangular` 在 `TITAN RTX` 上的单 epoch 耗时。
>   - `Plan 02`：关注 `TaskAlignedAssigner1D` 逐样本 Python 循环耗时（必要时向量化）。
>   - `Plan 04`：配置 `SDRCCausalAdapter` 时显式传 `tem_cfg=None` 避免冗余权重。
>   - `Plan 03`：`AURGScheduleHook` 须注册在 `if comm.is_main_process()` 之外；`vid_size_norm` 模式传入目标查询风险须按 $\bar{m}/m_{\max}$ 折算。

---

## 2. 推荐执行顺序

1. **首选启动 `Plan 01 (SWDP)`**（在独立克隆目录开发，绝不修改 `PSV-module/`）：跑通单元测试与 `dev_rf` 消融 `B0 → A1 → A2 → A3 → A4`，验证 `solve_triangular` 吞吐后晋级 `s7` → 5-seed。
2. **并列竞速 `Plan 02 (DABD)`**（独立分支）：运行 `16-batch` 梯度标定与 `dev_rf` 消融（含 `A4s` `SalGate`、`A5` vs `A5b` `LQE bg_mode`），与 `SWDP` 在同口径 `s7` 上公平 PK。
3. **跟进上游 `Plan 04 (SDRC-Adapter)` 与决策层 `Plan 03 (AURG)`**：独立验证上游跨模态去汇与终端样本自适应拒答（`AURG` 默认保持 `use_mbr=False`）。
4. **严格正交叠加原则**：仅在单方案各自证实有效后，按 `Plan 01 (金字塔) + Plan 02 (精简边界头) + Plan 03 (Ada-Bayes-CRC)` 逐步做单变量叠加消融，禁止一次性堆叠。

---

## 3. 共同红线提醒
- `PSV-module/` 严格只读（`git status --short PSV-module/` 仅含既有未追踪 `DELIVERY_HANDOFF.md`）。
- 严格单次前向（`mode="test"`, `single_forward_per_batch=true`）。
- 零测试集泄漏（所有校准、阈值、超参仅使用 `train_sub` / `full_train` / `dev_rf`；CRC 严格在互斥 `dev_cal` 上执行）。
- NCPS 梯度隔离（`loss_peak` 对 `coord_head` / `coef` / 定位专用头梯度严格为 `0`）。
- 双数据集统一代码（Charades `fps=1, strides=(1,2,4,8)` & ActivityNet `fps=0.5, strides=(1,2,4,8,16)` + 过滤 4 条 `end <= start` 异常 GT）。
