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
    模块一：高斯平滑双边吸收槽最优传输前景聚合器 (GDD-OT) —— 支持可控消融版本：
      - marginal_mode='length_coupled' : 原版 M1 边缘 r_t = 1/(n_v+n_q), c_j = 1/(n_v+n_q)
      - marginal_mode='modal_symmetric': E2-E4 对称归一化边缘 r_t = 1/(n_v*(1+gamma)), c_j = 1/(n_q*(1+gamma)),
                                         r_dust = c_dust = gamma/(1+gamma)，彻底消除 n_v >> n_q 容量锁死
      - sigmas=()                      : 关闭高斯平滑（直接用 m_fg）
      - nce_proj_head=True             : 为 L_fg-NCE 与 s_fg_cos 引入独立线性投影头，防止对比损失干扰共享 FeatureEncoder
    """

    def __init__(
        self,
        tau_ot: float = 0.5,
        rho: float = 0.3,
        eps_ot: float = 0.2,
        sinkhorn_iters: int = 5,
        sigmas: Sequence[float] = (1.0, 2.0, 4.0),
        marginal_mode: str = "length_coupled",
        dustbin_mass: float = 1.0,
        nce_proj_head: bool = False,
        dim: int = 128,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.tau_ot = float(tau_ot)
        self.rho = float(rho)
        self.eps_ot = float(eps_ot)
        self.sinkhorn_iters = int(sinkhorn_iters)
        self.sigmas: Tuple[float, ...] = tuple(float(s) for s in sigmas if float(s) > 0.0)
        self.marginal_mode = str(marginal_mode)
        self.dustbin_mass = float(dustbin_mass)
        self.nce_proj_head = bool(nce_proj_head)
        self.eps = float(eps)

        # 零初始化的可学习准入门槛偏置 b_z（命名含 'bias' 以自动适配 RaTSG 优化器 no_decay 分组）
        self.dustbin_bias = nn.Parameter(torch.zeros(1, dtype=torch.float32))

        if self.nce_proj_head:
            self.v_nce_proj = nn.Linear(dim, dim)
            self.q_nce_proj = nn.Linear(dim, dim)

        # 预计算多尺度归一化 1D 高斯卷积核并注册为非可训练 Buffer（避免被 RaTSG.init_parameters() 用 Xavier 覆盖）
        for idx, sigma in enumerate(self.sigmas):
            radius = int(math.ceil(3.0 * sigma))
            coords = torch.arange(-radius, radius + 1, dtype=torch.float32)
            kernel = torch.exp(-(coords ** 2) / (2.0 * (sigma ** 2)))
            kernel = kernel / kernel.sum()
            self.register_buffer(f"gauss_kernel_{idx}", kernel.view(1, 1, -1))

    def _batched_masked_quantile(
        self, S_raw: torch.Tensor, valid_mask_2d: torch.Tensor
    ) -> torch.Tensor:
        N = S_raw.shape[0]
        S_flat = S_raw.reshape(N, -1)
        mask_flat = valid_mask_2d.reshape(N, -1)

        valid_counts = mask_flat.sum(dim=1)
        safe_counts = valid_counts.clamp(min=1)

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
        if len(self.sigmas) == 0:
            return torch.zeros_like(m_fg)

        x = (m_fg * v_mask_f).unsqueeze(1)
        m = v_mask_f.unsqueeze(1)
        smooth_sum = torch.zeros_like(x)

        for idx in range(len(self.sigmas)):
            kernel = getattr(self, f"gauss_kernel_{idx}")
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

            # Step 1: 原生共享空间 L2 归一化与缩放余弦相似度矩阵 S
            v0_hat = F.normalize(v0_f, p=2, dim=-1, eps=self.eps)
            q0_hat = F.normalize(q0_f, p=2, dim=-1, eps=self.eps)
            S_raw = torch.bmm(v0_hat, q0_hat.transpose(1, 2)) / self.tau_ot

            valid_2d = v_mask_b.unsqueeze(2) & q_mask_b.unsqueeze(1)

            # Step 2: 自适应分位数吸收槽得分 z 与双边增广亲和矩阵 S_bar
            q_rho = self._batched_masked_quantile(S_raw, valid_2d)
            z = q_rho + self.dustbin_bias

            z_col = z.view(N, 1, 1).expand(N, Lv, 1)
            S_top = torch.cat([S_raw, z_col], dim=2)
            z_row = z.view(N, 1, 1).expand(N, 1, Lq + 1)
            S_bar = torch.cat([S_top, z_row], dim=1)

            ones_b = torch.ones((N, 1), dtype=torch.bool, device=v0.device)
            bar_mv_b = torch.cat([v_mask_b, ones_b], dim=1)
            bar_mq_b = torch.cat([q_mask_b, ones_b], dim=1)
            bar_mvq_b = bar_mv_b.unsqueeze(2) & bar_mq_b.unsqueeze(1)

            # Step 3: 边缘分布构造（支持 length_coupled 与 modal_symmetric 消融对比）
            n_v = v_mask_f.sum(dim=1).clamp(min=1.0)
            n_q = q_mask_f.sum(dim=1).clamp(min=1.0)

            if self.marginal_mode == "modal_symmetric":
                # 双模态等总质量：视频帧总质量 = 查询词总质量 = 1/(1+gamma)，双边吸收槽各占 gamma/(1+gamma)
                gamma = self.dustbin_mass
                denom = 1.0 + gamma
                r_frames = v_mask_f / (n_v.unsqueeze(1) * denom)
                c_words = q_mask_f / (n_q.unsqueeze(1) * denom)

                log_denom = math.log(denom)
                log_gamma_norm = math.log(gamma) - log_denom

                log_r_valid = (-torch.log(n_v) - log_denom).unsqueeze(1).expand(N, Lv)
                log_r_frames = torch.where(v_mask_b, log_r_valid, torch.zeros_like(r_frames))
                log_r_dust = torch.full((N, 1), log_gamma_norm, dtype=v0_f.dtype, device=v0.device)
                log_r = torch.cat([log_r_frames, log_r_dust], dim=1)

                log_c_valid = (-torch.log(n_q) - log_denom).unsqueeze(1).expand(N, Lq)
                log_c_words = torch.where(q_mask_b, log_c_valid, torch.zeros_like(c_words))
                log_c_dust = torch.full((N, 1), log_gamma_norm, dtype=v0_f.dtype, device=v0.device)
                log_c = torch.cat([log_c_words, log_c_dust], dim=1)
            elif self.marginal_mode == "length_coupled":
                total_n = n_v + n_q
                r_frames = v_mask_f / total_n.unsqueeze(1)
                c_words = q_mask_f / total_n.unsqueeze(1)

                log_unit = -torch.log(total_n)
                log_r_frames = torch.where(
                    v_mask_b, log_unit.unsqueeze(1).expand(N, Lv), torch.zeros_like(r_frames)
                )
                log_r = torch.cat([log_r_frames, (torch.log(n_q) + log_unit).unsqueeze(1)], dim=1)

                log_c_words = torch.where(
                    q_mask_b, log_unit.unsqueeze(1).expand(N, Lq), torch.zeros_like(c_words)
                )
                log_c = torch.cat([log_c_words, (torch.log(n_v) + log_unit).unsqueeze(1)], dim=1)
            else:
                raise ValueError(f"Unknown ot_marginal_mode: {self.marginal_mode}")

            # Step 4: FP32 可微对数域 Sinkhorn 迭代
            Z = S_bar / self.eps_ot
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
            Q_star = torch.exp(log_Q) * bar_mvq_b.float()

            # Step 5: 导出传输质量统计量并做长度不变归一化
            m_fg = Q_star[:, :Lv, :Lq].sum(dim=2) * v_mask_f
            m_dust = Q_star[:, :Lv, Lq] * v_mask_f
            m_unmatched_q = (Q_star[:, Lv, :Lq] * q_mask_f).sum(dim=1)

            m_fg_tilde = ((m_fg / (r_frames + self.eps)) * v_mask_f).clamp(0.0, 1.0)
            m_dust_bar = (
                (m_dust * v_mask_f).sum(dim=1) / ((r_frames * v_mask_f).sum(dim=1) + self.eps)
            ).clamp(0.0, 1.0)
            m_unmatched_q_bar = (
                m_unmatched_q / ((c_words * q_mask_f).sum(dim=1) + self.eps)
            ).clamp(0.0, 1.0)

            # Step 6: 高斯平滑与前景聚合权重 m_aca（sigmas 为空时直接用 m_fg）
            if len(self.sigmas) > 0:
                m_smooth = self._multi_scale_gaussian_smooth(m_fg, v_mask_f)
                m_comb = (m_fg + m_smooth) * v_mask_f
            else:
                m_comb = m_fg * v_mask_f
            m_aca = m_comb / (m_comb.sum(dim=1, keepdim=True) + self.eps)

            # Step 7: 交互空间与原生空间前景视频聚合及余弦对齐分数
            v_fg = torch.bmm(m_aca.unsqueeze(1), vq_f).squeeze(1)
            v_fg_0 = torch.bmm(m_aca.unsqueeze(1), v0_f).squeeze(1)

            if self.nce_proj_head:
                v_fg_0_nce = self.v_nce_proj(v_fg_0)
                h_q_nce = self.q_nce_proj(hq_f)
            else:
                v_fg_0_nce = v_fg_0
                h_q_nce = hq_f
            s_fg_cos = F.cosine_similarity(v_fg_0_nce, h_q_nce, dim=-1, eps=self.eps)

        return {
            "v_fg": v_fg.to(orig_dtype),
            "v_fg_0": v_fg_0,
            "v_fg_0_nce": v_fg_0_nce,
            "h_q_nce": h_q_nce,
            "s_fg_cos": s_fg_cos,
            "m_aca": m_aca.to(orig_dtype),
            "m_fg": m_fg,
            "m_fg_tilde": m_fg_tilde,
            "m_dust": m_dust,
            "m_dust_bar": m_dust_bar,
            "m_unmatched_q_bar": m_unmatched_q_bar,
            "z": z,
            "Q_star": Q_star,
        }


class DualDustbinOTLoss(nn.Module):
    """
    双边吸收槽传输约束损失 L_dustbin。
    - length_coupled : 原版 M1 公式
    - modal_symmetric: 对正样本按真实前景占比 p_fg 约束超额未匹配词 relu(pos_m_unmatched_q - (1 - p_fg))，
                       彻底消除“逼迫背景帧去匹配词”的内在梯度矛盾，全局理论最小值为精确的 0.0。
    """

    def __init__(self, margin_mu: float = 0.3, marginal_mode: str = "length_coupled", eps: float = 1e-6):
        super().__init__()
        self.margin_mu = float(margin_mu)
        self.marginal_mode = str(marginal_mode)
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
        pos_v_mask_f = (pos_v_mask > 0.5).float()
        fg_mask = (pos_h_labels > 0.5).float() * pos_v_mask_f
        bg_mask = (1.0 - (pos_h_labels > 0.5).float()) * pos_v_mask_f

        fg_count = fg_mask.sum(dim=1)
        bg_count = bg_mask.sum(dim=1)

        m_fg_pos_mean = (fg_mask * pos_m_fg_tilde).sum(dim=1) / (fg_count + self.eps)
        m_bg_pos_mean = (bg_mask * pos_m_fg_tilde).sum(dim=1) / (bg_count + self.eps)

        margin_loss = F.relu(self.margin_mu - m_fg_pos_mean + m_bg_pos_mean)
        margin_loss = margin_loss * (fg_count > 0.5).float()

        if self.marginal_mode == "modal_symmetric":
            p_fg = fg_count / pos_v_mask_f.sum(dim=1).clamp(min=1.0)
            pos_unm_loss = F.relu(pos_m_unmatched_q - (1.0 - p_fg))
        else:
            pos_unm_loss = pos_m_unmatched_q

        loss_pos = margin_loss + pos_unm_loss
        loss_neg = (1.0 - neg_m_dust_bar) + (1.0 - neg_m_unmatched_q)
        return torch.cat([loss_pos, loss_neg], dim=0).mean()


class ForegroundInfoNCELoss(nn.Module):
    """原生空间前景—文本对称对比损失 L_fg-NCE。"""

    def __init__(self, tau_nce: float = 0.07, eps: float = 1e-6):
        super().__init__()
        self.tau_nce = float(tau_nce)
        self.eps = float(eps)

    def forward(self, v_fg_0: torch.Tensor, h_q: torch.Tensor) -> torch.Tensor:
        B = v_fg_0.shape[0]
        if B <= 1:
            return v_fg_0.sum() * 0.0

        with _fp32_autocast_guard(v_fg_0):
            v_norm = F.normalize(v_fg_0.float(), p=2, dim=-1, eps=self.eps)
            q_norm = F.normalize(h_q.float(), p=2, dim=-1, eps=self.eps)
            logits = torch.matmul(v_norm, q_norm.t()) / self.tau_nce
            targets = torch.arange(B, dtype=torch.long, device=logits.device)

            loss_v2t = F.cross_entropy(logits, targets, reduction="mean")
            loss_t2v = F.cross_entropy(logits.t(), targets, reduction="mean")
            return 0.5 * (loss_v2t + loss_t2v)


@torch.no_grad()
def _detect_same_video(raw_vfeats: torch.Tensor, v_mask: torch.Tensor) -> torch.Tensor:
    v_lens = (v_mask > 0.5).sum(dim=1)
    same_len = v_lens.unsqueeze(1) == v_lens.unsqueeze(0)
    v_signature = raw_vfeats[:, 0, :] + raw_vfeats.mean(dim=1)
    return same_len & ((v_signature.unsqueeze(1) - v_signature.unsqueeze(0)).abs().max(dim=-1)[0] < 1e-5)


@torch.no_grad()
def sample_derangement_negative_indices(
    raw_vfeats: torch.Tensor,
    v_mask: torch.Tensor,
) -> torch.Tensor:
    """
    批内无放回随机重排（Derangement）负采样：
      - 保证每批 B 个查询对应 B 个唯一负视频（彻底消除 argmin 塌缩）；
      - 排除自身与同视频样本，完整保留批内难负样本，对齐测试集真实分布。
    """
    B = raw_vfeats.shape[0]
    device = raw_vfeats.device
    if B <= 1:
        return torch.zeros(B, dtype=torch.long, device=device)

    eye_mask = torch.eye(B, dtype=torch.bool, device=device)
    forbidden = eye_mask | _detect_same_video(raw_vfeats, v_mask)
    arange_b = torch.arange(B, device=device)

    # 优先尝试随机全排列（极大概率 1~3 次命中无冲突错排，保持严格无放回 B 个唯一负视频）
    for _ in range(32):
        perm = torch.randperm(B, device=device)
        if not forbidden[arange_b, perm].any():
            return perm

    # 若批内存在少量同视频冲突，对单次随机排列做局部交换修复
    perm = torch.randperm(B, device=device)
    for i in range(B):
        if forbidden[i, perm[i]]:
            swapped = False
            for j in range(B):
                if i != j and (not forbidden[i, perm[j]]) and (not forbidden[j, perm[i]]):
                    tmp = perm[i].clone()
                    perm[i] = perm[j]
                    perm[j] = tmp
                    swapped = True
                    break
            if not swapped:
                # 极端情况兜底：随机选取任一非同视频索引（绝不使用 argmin！）
                valid_cands = torch.where(~forbidden[i])[0]
                if valid_cands.numel() > 0:
                    perm[i] = valid_cands[torch.randint(0, valid_cands.numel(), (1,), device=device)[0]]
                else:
                    perm[i] = (i + 1) % B
    return perm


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
    """原版 M1 中心化 GloVe 过滤负采样（保留用于消融对照）。"""
    B = word_ids.shape[0]
    device = word_ids.device
    if B <= 1:
        return torch.zeros(B, dtype=torch.long, device=device)

    if getattr(word_emb_module, "is_pretrained", False):
        centered_glove = word_emb_module.glove_vec.detach() - glove_mean.to(device)
        zero_vec = torch.zeros((1, centered_glove.shape[1]), dtype=centered_glove.dtype, device=device)
        emb_table = torch.cat([zero_vec, zero_vec, centered_glove], dim=0)
        w_vecs = F.embedding(word_ids, emb_table, padding_idx=0)
        valid_w = ((word_ids >= 2) & (q_mask > 0.5)).float().unsqueeze(-1)
    else:
        w_vecs = word_emb_module.word_emb(word_ids).detach()
        valid_w = (q_mask > 0.5).float().unsqueeze(-1)

    sent_glove = (w_vecs * valid_w).sum(dim=1) / valid_w.sum(dim=1).clamp(min=1.0)
    sent_norm = F.normalize(sent_glove, p=2, dim=-1, eps=1e-6)
    sim_mat = torch.matmul(sent_norm, sent_norm.t())

    eye_mask = torch.eye(B, dtype=torch.bool, device=device)
    forbidden = eye_mask | _detect_same_video(raw_vfeats, v_mask)
    clean_candidates = (~forbidden) & (sim_mat < neg_sim_thresh)

    neg_indices = torch.empty(B, dtype=torch.long, device=device)
    for i in range(B):
        cand_i = torch.where(clean_candidates[i])[0]
        if cand_i.numel() > 0:
            rand_pos = torch.randint(0, cand_i.numel(), (1,), device=device)[0]
            neg_indices[i] = cand_i[rand_pos]
        else:
            scores_i = sim_mat[i].clone()
            if (~forbidden[i]).any():
                scores_i[forbidden[i]] = 1e4
            else:
                scores_i[i] = 1e4
            neg_indices[i] = torch.argmin(scores_i)

    return neg_indices


@torch.no_grad()
def sample_negative_indices(
    mode: str,
    word_ids: torch.Tensor,
    q_mask: torch.Tensor,
    word_emb_module: nn.Module,
    raw_vfeats: torch.Tensor,
    v_mask: torch.Tensor,
    glove_mean: torch.Tensor,
    neg_sim_thresh: float = 0.5,
) -> torch.Tensor:
    B = raw_vfeats.shape[0]
    device = raw_vfeats.device
    if mode == "derangement":
        return sample_derangement_negative_indices(raw_vfeats=raw_vfeats, v_mask=v_mask)
    elif mode == "cyclic":
        if B <= 1:
            return torch.zeros(B, dtype=torch.long, device=device)
        return torch.cat([torch.arange(1, B, device=device), torch.zeros(1, dtype=torch.long, device=device)])
    elif mode == "clean_glove":
        return sample_clean_negative_indices(
            word_ids=word_ids, q_mask=q_mask, word_emb_module=word_emb_module,
            raw_vfeats=raw_vfeats, v_mask=v_mask, glove_mean=glove_mean, neg_sim_thresh=neg_sim_thresh
        )
    else:
        raise ValueError(f"Unknown neg_sample_mode: {mode}")
