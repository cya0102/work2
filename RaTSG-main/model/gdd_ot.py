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
