import math
from contextlib import nullcontext
from typing import Dict, Iterable, Optional, Sequence, Set, Tuple, Union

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


# ==============================================================================
# GDD-OT v2: 掩码归一化高斯平滑、软容量单侧约束 OT 与训练期安全负采样
# ==============================================================================

def _parse_sigmas_v2(sigmas: Optional[Union[str, Sequence[float]]]) -> Tuple[float, ...]:
    if sigmas is None:
        return ()
    if isinstance(sigmas, (int, float)):
        return (float(sigmas),) if float(sigmas) > 0.0 else ()
    if isinstance(sigmas, str):
        s = sigmas.strip().lower()
        if s in ("", "none", "off", "0"):
            return ()
        return tuple(float(x) for x in s.split(",") if x.strip() and float(x.strip()) > 0.0)
    return tuple(float(x) for x in sigmas if float(x) > 0.0)


def build_gaussian_kernel_1d(sigma: float, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """构造归一化 1D 高斯核 (1, 1, K)，sigma=1 时半径为 3、核宽 K=7。"""
    radius = int(math.ceil(3.0 * float(sigma)))
    coords = torch.arange(-radius, radius + 1, dtype=dtype)
    kernel = torch.exp(-(coords ** 2) / (2.0 * (float(sigma) ** 2)))
    kernel = kernel / kernel.sum().clamp(min=1e-12)
    return kernel.view(1, 1, -1)


def masked_gaussian_smooth_1d(
    x: torch.Tensor,
    mask: torch.Tensor,
    kernel: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    沿时间维做掩码归一化 1D 高斯平滑（分子分母均使用零填充 conv1d）：
      out = (conv1d(x * mask, kernel, pad) / conv1d(mask, kernel, pad).clamp(min=eps)) * mask
    支持 x 形状为 (B, Lv, Lq) 或 (B, Lv)，mask 形状为 (B, Lv)（或与 x 同形）。
    """
    squeeze_last = False
    if x.dim() == 2:
        x_3d = x.unsqueeze(-1)
        squeeze_last = True
    elif x.dim() == 3:
        x_3d = x
    else:
        raise ValueError(f"masked_gaussian_smooth_1d expects 2D or 3D x, got shape {tuple(x.shape)}")

    B, Lv, C = x_3d.shape
    if kernel.dim() == 1:
        k = kernel.view(1, 1, -1)
    elif kernel.dim() == 3:
        k = kernel
    else:
        raise ValueError(f"kernel must be 1D or 3D, got shape {tuple(kernel.shape)}")

    k_len = k.shape[-1]
    if k_len % 2 != 1:
        raise ValueError(f"kernel width must be odd for symmetric padding, got {k_len}")
    pad_r = k_len // 2
    k = k.to(device=x_3d.device, dtype=x_3d.dtype)

    if mask.dim() == 2:
        mask_2d = (mask > 0.5).to(dtype=x_3d.dtype, device=x_3d.device)
        mask_3d = mask_2d.unsqueeze(-1)
        den_in = mask_2d.unsqueeze(1)  # (B, 1, Lv)
        den_3d = None
    elif mask.dim() == 3 and mask.shape[-1] == 1:
        mask_2d = (mask.squeeze(-1) > 0.5).to(dtype=x_3d.dtype, device=x_3d.device)
        mask_3d = mask_2d.unsqueeze(-1)
        den_in = mask_2d.unsqueeze(1)
        den_3d = None
    elif mask.dim() == 3 and mask.shape[-1] == C:
        mask_3d = (mask > 0.5).to(dtype=x_3d.dtype, device=x_3d.device)
        den_in = None
        den_3d = mask_3d
    else:
        raise ValueError(f"Incompatible mask shape {tuple(mask.shape)} for x shape {tuple(x_3d.shape)}")

    num_in = (x_3d * mask_3d).transpose(1, 2).reshape(B * C, 1, Lv)
    num = F.conv1d(num_in, k, padding=pad_r).reshape(B, C, Lv).transpose(1, 2)

    if den_in is not None:
        den = F.conv1d(den_in, k, padding=pad_r).clamp(min=eps).transpose(1, 2)  # (B, Lv, 1)
    else:
        den = F.conv1d(den_3d.transpose(1, 2).reshape(B * C, 1, Lv), k, padding=pad_r)
        den = den.reshape(B, C, Lv).transpose(1, 2).clamp(min=eps)

    out = (num / den) * mask_3d
    if squeeze_last:
        return out.squeeze(-1)
    return out


def _one_sided_kl(m: torch.Tensor, kappa: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    """计算单侧广义 KL 过载惩罚 D_+(m || kappa) = m*log(m/kappa) - m + kappa (m > kappa 否则 0)。"""
    kappa_safe = kappa.clamp(min=1e-12)
    m_safe = torch.maximum(m, kappa_safe)
    kl = m_safe * (torch.log(m_safe) - torch.log(kappa_safe)) - m_safe + kappa_safe
    return torch.where((m > kappa) & valid_mask, kl, torch.zeros_like(m))



@torch.jit.script
def _sinkhorn_dynamic_loop_jit(
    Z: torch.Tensor,
    z_eps: torch.Tensor,
    log_r: torch.Tensor,
    log_c: torch.Tensor,
    log_kappa: torch.Tensor,
    v_mask_b: torch.Tensor,
    q_mask_b: torch.Tensor,
    rho_val: float,
    sinkhorn_iters: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    neg_inf = float("-inf")
    Z_r_m = (log_r.unsqueeze(2) + Z).masked_fill(~v_mask_b.unsqueeze(2), neg_inf)
    Z_q_m = Z.masked_fill(~q_mask_b.unsqueeze(1), neg_inf)
    z_eps_col = z_eps.unsqueeze(1)
    u = torch.zeros_like(log_r)
    lse_real = torch.logsumexp(Z_r_m, dim=1)
    lse_c = torch.logaddexp(lse_real, z_eps_col)
    v = torch.where(q_mask_b, log_c - lse_c, torch.zeros_like(log_c))
    for _ in range(sinkhorn_iters):
        lse_r = torch.logsumexp(Z_q_m + v.unsqueeze(1), dim=2)
        u_upd = -rho_val * F.relu(log_r + lse_r - log_kappa)
        u = torch.where(v_mask_b, u_upd, torch.zeros_like(log_r))
        lse_real = torch.logsumexp(Z_r_m + u.unsqueeze(2), dim=1)
        lse_c = torch.logaddexp(lse_real, z_eps_col)
        v = torch.where(q_mask_b, log_c - lse_c, torch.zeros_like(log_c))
    return u, v


class SoftCapacityOTv2(nn.Module):
    """
    GDD-OT v2 第 3 节：自适应视觉软容量单侧约束最优传输求解器。
    支持第 6.1 节四种控制变量模式：
      - 'independent'    : rho=0 显式逐词 Softmax + dustbin (A1)
      - 'static_bias'    : Z_{tj} + eta*log(kappa_t / (gamma_c * r_t))，不动 dustbin，rho=0 (A2)
      - 'posthoc_penalty': 独立求解并返回 o_t = D_+(m_t || kappa_t) (A3)
      - 'dynamic_ot'     : FP32 对数域 Sinkhorn 单侧软容量迭代，先列初始化再交替 sinkhorn_iters 轮，末步为列更新 (O1/O2/O3)
    """

    VALID_OT_MODES = ("independent", "static_bias", "posthoc_penalty", "dynamic_ot")
    VALID_QUERY_WEIGHT_MODES = ("mixed_sg", "uniform", "mixed_grad")
    VALID_CAPACITY_MODES = ("adaptive", "uniform")

    def __init__(
        self,
        dim: int = 128,
        ot_mode: str = "dynamic_ot",
        tau_ot: float = 0.5,
        ot_eps: float = 0.10,
        uot_lambda: float = 0.4,
        sinkhorn_iters: int = 12,
        ot_rho: float = 0.3,
        sigmas: Union[str, Sequence[float]] = (1.0,),
        query_weight_mode: str = "mixed_sg",
        query_uniform_ratio: float = 0.5,
        capacity_mode: str = "adaptive",
        capacity_floor: float = 0.2,
        capacity_scale: float = 1.5,
        static_bias_eta: float = 1.0,
        eps: float = 1e-6,
    ):
        super().__init__()
        if ot_mode not in self.VALID_OT_MODES:
            raise ValueError(f"Unknown ot_mode: {ot_mode}, expected one of {self.VALID_OT_MODES}")
        if query_weight_mode not in self.VALID_QUERY_WEIGHT_MODES:
            raise ValueError(
                f"Unknown query_weight_mode: {query_weight_mode}, expected one of {self.VALID_QUERY_WEIGHT_MODES}"
            )
        if capacity_mode not in self.VALID_CAPACITY_MODES:
            raise ValueError(
                f"Unknown capacity_mode: {capacity_mode}, expected one of {self.VALID_CAPACITY_MODES}"
            )

        self.dim = int(dim)
        self.ot_mode = str(ot_mode)
        self.tau_ot = float(tau_ot)
        self.ot_eps = float(ot_eps)
        self.uot_lambda = float(uot_lambda)
        self.sinkhorn_iters = int(sinkhorn_iters)
        self.ot_rho = float(ot_rho)
        self.sigmas: Tuple[float, ...] = _parse_sigmas_v2(sigmas)
        self.query_weight_mode = str(query_weight_mode)
        self.query_uniform_ratio = float(query_uniform_ratio)
        self.capacity_mode = str(capacity_mode)
        self.capacity_floor = float(capacity_floor)
        self.capacity_scale = float(capacity_scale)
        self.static_bias_eta = float(static_bias_eta)
        self.eps = float(eps)

        # 两个无偏置残差投影（dim=128 时共 2*128^2=32,768 个权重），初始化为零
        self.ot_v_proj = nn.Linear(self.dim, self.dim, bias=False)
        self.ot_q_proj = nn.Linear(self.dim, self.dim, bias=False)
        # 吸收槽偏置 b_z（命名含 bias 自动进入 no_decay）
        self.dustbin_bias = nn.Parameter(torch.zeros(1, dtype=torch.float32))
        self.reset_residual_projections()

        for idx, sigma in enumerate(self.sigmas):
            self.register_buffer(f"gauss_kernel_{idx}", build_gaussian_kernel_1d(sigma, dtype=torch.float32))

    @torch.no_grad()
    def reset_residual_projections(self):
        """在模型递归初始化后重新将残差投影矩阵清零。"""
        nn.init.zeros_(self.ot_v_proj.weight)
        nn.init.zeros_(self.ot_q_proj.weight)

    @staticmethod
    def _solve_independent_softmax(
        Z: torch.Tensor,
        z_eps: torch.Tensor,
        log_r: torch.Tensor,
        log_c: torch.Tensor,
        c: torch.Tensor,
        v_mask_b: torch.Tensor,
        q_mask_b: torch.Tensor,
        valid_2d: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """rho=0 显式逐词 Softmax + dustbin 精确等温解。"""
        B, Lv, Lq = Z.shape
        real_logits = log_r.unsqueeze(2) + Z  # (B, Lv, Lq)
        real_logits = real_logits.masked_fill(~v_mask_b.unsqueeze(2), float("-inf"))
        dust_logits = z_eps.view(B, 1, 1).expand(B, 1, Lq)
        all_logits = torch.cat([real_logits, dust_logits], dim=1)  # (B, Lv + 1, Lq)

        # dustbin 行始终有限，故 dim=1 绝无全 -inf 切片
        probs = F.softmax(all_logits, dim=1)
        c_masked = c * q_mask_b.float()
        T = probs[:, :Lv, :] * c_masked.unsqueeze(1) * valid_2d.float()
        d = probs[:, Lv, :] * c_masked

        # 记录对应对偶变量 v（满足 T = r*exp(Z + v), d = exp(z/eps + v)）
        lse_col = torch.logsumexp(all_logits, dim=1)
        v_dual = torch.where(q_mask_b, log_c - lse_col, torch.zeros_like(log_c))
        return T, d, v_dual

    def forward(
        self,
        v0: torch.Tensor,
        q0: torch.Tensor,
        v_mask: torch.Tensor,
        q_mask: torch.Tensor,
        fg_prob: torch.Tensor,
        word_alpha: torch.Tensor,
        sample_ids: Optional[Sequence] = None,
        check_empty: bool = True,
        compute_diagnostics: bool = True,
    ) -> Dict[str, torch.Tensor]:
        if v0.dim() != 3 or q0.dim() != 3:
            raise ValueError(f"SoftCapacityOTv2 expects 3D v0/q0, got {tuple(v0.shape)} and {tuple(q0.shape)}")
        B, Lv, _ = v0.shape
        _, Lq, _ = q0.shape
        if Lv == 0 or Lq == 0:
            sid = sample_ids[0] if (sample_ids is not None and len(sample_ids) > 0) else "batch_0"
            raise ValueError(f"SoftCapacityOTv2 received zero-length sequence ({sid}: Lv={Lv}, Lq={Lq})")
        if fg_prob.shape[:2] != (B, Lv) or word_alpha.shape[:2] != (B, Lq):
            raise ValueError(
                f"SoftCapacityOTv2 token-0 isolation check failed: "
                f"v0={(B, Lv)}, fg_prob={tuple(fg_prob.shape)}, q0={(B, Lq)}, word_alpha={tuple(word_alpha.shape)}"
            )

        with _fp32_autocast_guard(v0):
            v0_f = v0.float()
            q0_f = q0.float()
            v_mask_b = v_mask > 0.5
            q_mask_b = q_mask > 0.5
            v_mask_f = v_mask_b.float()
            q_mask_f = q_mask_b.float()
            fg_prob_f = fg_prob.float()
            word_alpha_f = word_alpha.float()

            n_v = v_mask_f.sum(dim=1).clamp(min=1.0)
            n_q = q_mask_f.sum(dim=1).clamp(min=1.0)
            if check_empty:
                n_v_raw = v_mask_f.sum(dim=1)
                n_q_raw = q_mask_f.sum(dim=1)
                empty_v = n_v_raw < 0.5
                empty_q = n_q_raw < 0.5
                if empty_v.any() or empty_q.any():
                    bad_idxs = torch.where(empty_v | empty_q)[0].tolist()
                    bad_msgs = []
                    for idx in bad_idxs:
                        sid = sample_ids[idx] if (sample_ids is not None and idx < len(sample_ids)) else f"batch_idx={idx}"
                        bad_msgs.append(f"{sid}(n_v={int(n_v_raw[idx].item())}, n_q={int(n_q_raw[idx].item())})")
                    raise ValueError(f"SoftCapacityOTv2 received empty video or query: {', '.join(bad_msgs)}")

            valid_2d = v_mask_b.unsqueeze(2) & q_mask_b.unsqueeze(1)
            valid_2d_f = valid_2d.float()

            # 1. 无偏置残差投影 + 余弦相似度 S_raw
            v_res = v0_f + F.linear(v0_f, self.ot_v_proj.weight.float(), None)
            q_res = q0_f + F.linear(q0_f, self.ot_q_proj.weight.float(), None)
            v_hat = F.normalize(v_res, p=2, dim=-1, eps=self.eps)
            q_hat = F.normalize(q_res, p=2, dim=-1, eps=self.eps)
            S_raw = (torch.bmm(v_hat, q_hat.transpose(1, 2)) / self.tau_ot) * valid_2d_f

            # 2. 可选掩码归一化 1D 高斯平滑得到 S
            if len(self.sigmas) > 0:
                smooth_sum = torch.zeros_like(S_raw)
                for idx in range(len(self.sigmas)):
                    kernel = getattr(self, f"gauss_kernel_{idx}")
                    smooth_sum = smooth_sum + masked_gaussian_smooth_1d(S_raw, v_mask_f, kernel, eps=self.eps)
                S = (smooth_sum / float(len(self.sigmas))) * valid_2d_f
            else:
                S = S_raw

            # 3. 共享吸收槽 z = ot_rho * mean_valid(S) + b_z
            valid_pairs = valid_2d_f.sum(dim=(1, 2)).clamp(min=1.0)
            mean_valid_S = (S * valid_2d_f).sum(dim=(1, 2)) / valid_pairs
            z = self.ot_rho * mean_valid_S + self.dustbin_bias.float()

            # 4. 查询边缘 c_j
            unif_q = q_mask_f / n_q.unsqueeze(1)
            alpha_masked = (word_alpha_f * q_mask_f).clamp(min=0.0)
            alpha_sum = alpha_masked.sum(dim=1, keepdim=True)
            alpha_norm = torch.where(alpha_sum > 1e-8, alpha_masked / alpha_sum.clamp(min=1e-8), unif_q)

            if self.query_weight_mode == "uniform":
                c = unif_q
            elif self.query_weight_mode == "mixed_sg":
                c = (
                    self.query_uniform_ratio * unif_q
                    + (1.0 - self.query_uniform_ratio) * alpha_norm.detach()
                ) * q_mask_f
            elif self.query_weight_mode == "mixed_grad":
                c = (
                    self.query_uniform_ratio * unif_q
                    + (1.0 - self.query_uniform_ratio) * alpha_norm
                ) * q_mask_f
            else:
                raise ValueError(f"Unknown query_weight_mode: {self.query_weight_mode}")
            c = c / c.sum(dim=1, keepdim=True).clamp(min=1e-12)
            c = c * q_mask_f

            # 5. 视觉参考测度 r_t = 1/n 与软容量 kappa_t
            r = v_mask_f / n_v.unsqueeze(1)
            a_masked = (fg_prob_f * v_mask_f).clamp(min=0.0)
            a_sum = a_masked.sum(dim=1, keepdim=True)
            a_bar = torch.where(a_sum >= 1e-8, a_masked / a_sum.clamp(min=1e-8), r)

            if self.capacity_mode == "uniform":
                kappa = (self.capacity_scale / n_v.unsqueeze(1)) * v_mask_f
            elif self.capacity_mode == "adaptive":
                kappa = self.capacity_scale * (
                    self.capacity_floor * r + (1.0 - self.capacity_floor) * a_bar.detach()
                ) * v_mask_f
            else:
                raise ValueError(f"Unknown capacity_mode: {self.capacity_mode}")

            # 6. FP32 对数域求解（4 种控制变量模式）
            Z = S / self.ot_eps
            z_eps = z / self.ot_eps
            log_r = torch.where(v_mask_b, -torch.log(n_v).unsqueeze(1).expand(B, Lv), torch.zeros_like(r))
            log_c = torch.where(q_mask_b, torch.log(c.clamp(min=1e-12)), torch.zeros_like(c))
            log_kappa = torch.where(v_mask_b, torch.log(kappa.clamp(min=1e-12)), torch.zeros_like(kappa))

            def _col_update(u_cur: torch.Tensor) -> torch.Tensor:
                real_terms = (log_r.unsqueeze(2) + Z + u_cur.unsqueeze(2)).masked_fill(
                    ~v_mask_b.unsqueeze(2), float("-inf")
                )
                dust_terms = z_eps.view(B, 1, 1).expand(B, 1, Lq)
                lse_c = torch.logsumexp(torch.cat([real_terms, dust_terms], dim=1), dim=1)
                return torch.where(q_mask_b, log_c - lse_c, torch.zeros_like(log_c))

            def _row_update(v_cur: torch.Tensor, rho_val: float) -> torch.Tensor:
                # 已拒绝空查询，每样本至少存在一个有效列 j，dim=2 绝无全 -inf 切片
                col_terms = (Z + v_cur.unsqueeze(1)).masked_fill(~q_mask_b.unsqueeze(1), float("-inf"))
                lse_r = torch.logsumexp(col_terms, dim=2)
                u_upd = -rho_val * F.relu(log_r + lse_r - log_kappa)
                return torch.where(v_mask_b, u_upd, torch.zeros_like(log_r))

            if self.ot_mode in ("independent", "posthoc_penalty"):
                T, d, _ = self._solve_independent_softmax(
                    Z=Z, z_eps=z_eps, log_r=log_r, log_c=log_c, c=c,
                    v_mask_b=v_mask_b, q_mask_b=q_mask_b, valid_2d=valid_2d,
                )
                u = torch.zeros_like(log_r)
                row_fixed_point_residual = torch.zeros(B, dtype=torch.float32, device=v0.device)
            elif self.ot_mode == "static_bias":
                # A2: 在真实帧 Z_{tj} 上加 eta * log(kappa_t / (gamma_c * r_t))，不动 dustbin，rho=0
                static_bias = self.static_bias_eta * (
                    log_kappa - math.log(self.capacity_scale) - log_r
                ) * v_mask_f
                Z_biased = Z + static_bias.unsqueeze(2)
                T, d, _ = self._solve_independent_softmax(
                    Z=Z_biased, z_eps=z_eps, log_r=log_r, log_c=log_c, c=c,
                    v_mask_b=v_mask_b, q_mask_b=q_mask_b, valid_2d=valid_2d,
                )
                u = torch.zeros_like(log_r)
                row_fixed_point_residual = torch.zeros(B, dtype=torch.float32, device=v0.device)
            elif self.ot_mode == "dynamic_ot":
                rho_val = float(self.uot_lambda)
                u, v = _sinkhorn_dynamic_loop_jit(
                    Z=Z, z_eps=z_eps, log_r=log_r, log_c=log_c, log_kappa=log_kappa,
                    v_mask_b=v_mask_b, q_mask_b=q_mask_b,
                    rho_val=rho_val, sinkhorn_iters=int(self.sinkhorn_iters),
                )

                log_T = log_r.unsqueeze(2) + Z + u.unsqueeze(2) + v.unsqueeze(1)
                log_T_safe = torch.where(valid_2d, log_T, torch.zeros_like(log_T))
                T = torch.exp(log_T_safe) * valid_2d_f

                log_d = z_eps.unsqueeze(1) + v
                log_d_safe = torch.where(q_mask_b, log_d, torch.zeros_like(log_d))
                d = torch.exp(log_d_safe) * q_mask_f

                if compute_diagnostics:
                    with torch.no_grad():
                        u_next = _row_update(v, rho_val)
                        row_fixed_point_residual = ((u_next - u).abs() * v_mask_f).max(dim=1)[0]
                else:
                    row_fixed_point_residual = torch.zeros(B, dtype=torch.float32, device=v0.device)
            else:
                raise ValueError(f"Unsupported ot_mode: {self.ot_mode}")

            # 7. 聚合质量与诊断量
            m = T.sum(dim=2) * v_mask_f
            D = (d * q_mask_f).sum(dim=1)
            overload_t = F.relu(m - kappa) * v_mask_f
            overload_mass = overload_t.sum(dim=1)
            overload_rate = ((m > kappa) & v_mask_b).float().sum(dim=1) / n_v
            posthoc_overload_t = _one_sided_kl(m, kappa, v_mask_b)

            if compute_diagnostics:
                with torch.no_grad():
                    col_sum = T.sum(dim=1) + d
                    col_residual = ((col_sum - c).abs() * q_mask_f).max(dim=1)[0]

                    if self.ot_mode in ("independent", "posthoc_penalty"):
                        transport_l1_shift = torch.zeros(B, dtype=torch.float32, device=v0.device)
                    else:
                        T_ind, _, _ = self._solve_independent_softmax(
                            Z=Z, z_eps=z_eps, log_r=log_r, log_c=log_c, c=c,
                            v_mask_b=v_mask_b, q_mask_b=q_mask_b, valid_2d=valid_2d,
                        )
                        transport_l1_shift = (T.detach() - T_ind).abs().sum(dim=(1, 2))
            else:
                col_residual = torch.zeros(B, dtype=torch.float32, device=v0.device)
                transport_l1_shift = torch.zeros(B, dtype=torch.float32, device=v0.device)

        return {
            "T": T,
            "d": d,
            "m": m,
            "D": D,
            "c": c,
            "r": r,
            "kappa": kappa,
            "S_raw": S_raw,
            "S": S,
            "z": z,
            "overload_t": overload_t,
            "overload_mass": overload_mass,
            "overload_rate": overload_rate,
            "posthoc_overload_t": posthoc_overload_t,
            "col_residual": col_residual,
            "row_fixed_point_residual": row_fixed_point_residual,
            "transport_l1_shift": transport_l1_shift,
        }


def _extract_record_tokens(record: Dict) -> Tuple[str, Tuple[str, ...]]:
    """从数据记录中提取规范化查询键与小写词序列。"""
    if "words" in record and record["words"] is not None:
        raw_tokens = [str(w).strip().lower() for w in record["words"] if str(w).strip()]
    elif "sentence" in record and record["sentence"] is not None:
        raw_tokens = [w.strip().lower() for w in str(record["sentence"]).split() if w.strip()]
    else:
        raw_tokens = []
    q_key = " ".join(raw_tokens)
    clean_tokens = tuple(t for t in raw_tokens if any(ch.isalnum() for ch in t))
    return q_key, clean_tokens


@torch.no_grad()
def sample_negative_indices_v2(
    records: Optional[Sequence[Dict]],
    raw_vfeats: torch.Tensor,
    v_mask: torch.Tensor,
    known_pos_vids_by_query: Optional[Dict[str, Set[str]]] = None,
    train_word_df: Optional[Dict[str, int]] = None,
    total_train_queries: int = 0,
    overlap_weight_floor: float = 0.25,
    rare_df_thresh: float = 0.05,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
    """
    GDD-OT v2 第 5.2 节负采样（仅使用训练集信息）：
      1. 基于 derangement 批内随机错排；
      2. 核验真实 vid 字符串与特征签名，排除自身及同视频；
      3. 根据 known_pos_vids_by_query 排除同查询已知正视频（确切假负例）；
      4. 仅依据训练集词频 train_word_df / total_train_queries，对存在低频语义词重合的负对降权至 [overlap_weight_floor, 1.0]；
      5. 若对某样本找不到任何可靠负例，将该样本 pair_weights 置 0（由损失跳过）。
    返回 (neg_idx, pair_weights, neg_stats)。
    """
    B = raw_vfeats.shape[0]
    device = raw_vfeats.device
    if B <= 1:
        return (
            torch.zeros(B, dtype=torch.long, device=device),
            torch.zeros(B, dtype=torch.float32, device=device),
            {
                "rule": f"derangement_vid_knownpos_raredf<={rare_df_thresh}_floor={overlap_weight_floor}",
                "batch_size": float(B),
                "num_valid": 0.0,
                "num_skipped": float(B),
                "num_overlap_downweighted": 0.0,
                "overlap_hit_rate": 0.0,
                "mean_pair_weight": 0.0,
                "num_false_neg_excluded": 0.0,
            },
        )

    eye_mask = torch.eye(B, dtype=torch.bool, device=device)
    same_feat_mask = _detect_same_video(raw_vfeats, v_mask)
    forbidden = eye_mask | same_feat_mask

    vids = []
    q_keys = []
    rare_token_sets = []
    false_neg_excluded = 0

    if records is not None:
        for i, rec in enumerate(records):
            vid_i = str(rec.get("vid", f"__idx_{i}"))
            vids.append(vid_i)
            q_key_i, tokens_i = _extract_record_tokens(rec)
            q_keys.append(q_key_i)

            if train_word_df is not None and total_train_queries > 0:
                rare_set = set()
                denom = float(max(1, total_train_queries))
                for tok in tokens_i:
                    df_val = train_word_df.get(tok, 0)
                    if (float(df_val) / denom) <= rare_df_thresh:
                        rare_set.add(tok)
                rare_token_sets.append(rare_set)
            else:
                rare_token_sets.append(set())

        for i in range(B):
            known_vids = known_pos_vids_by_query.get(q_keys[i], set()) if known_pos_vids_by_query is not None else set()
            for j in range(B):
                if i == j:
                    continue
                if vids[i] == vids[j]:
                    forbidden[i, j] = True
                elif vids[j] in known_vids:
                    if not forbidden[i, j]:
                        false_neg_excluded += 1
                    forbidden[i, j] = True
    else:
        vids = [f"__idx_{i}" for i in range(B)]
        rare_token_sets = [set() for _ in range(B)]

    arange_b = torch.arange(B, device=device)
    neg_idx = None

    # 优先尝试无冲突全错排
    for _ in range(32):
        perm = torch.randperm(B, device=device)
        if not forbidden[arange_b, perm].any():
            neg_idx = perm
            break

    if neg_idx is None:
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
                    valid_cands = torch.where(~forbidden[i])[0]
                    if valid_cands.numel() > 0:
                        perm[i] = valid_cands[torch.randint(0, valid_cands.numel(), (1,), device=device)[0]]
                    else:
                        perm[i] = (i + 1) % B
        neg_idx = perm

    pair_weights = torch.ones(B, dtype=torch.float32, device=device)
    num_valid = 0
    num_skipped = 0
    num_overlap_hits = 0

    neg_list = neg_idx.tolist()
    for i in range(B):
        j = neg_list[i]
        if forbidden[i, j]:
            pair_weights[i] = 0.0
            num_skipped += 1
            continue
        num_valid += 1
        if train_word_df is not None and total_train_queries > 0:
            r_i = rare_token_sets[i]
            r_j = rare_token_sets[j]
            if r_i and r_j:
                inter = r_i & r_j
                if inter:
                    union_len = float(len(r_i | r_j))
                    overlap_ratio = float(len(inter)) / union_len
                    w = max(float(overlap_weight_floor), 1.0 - (1.0 - float(overlap_weight_floor)) * overlap_ratio)
                    pair_weights[i] = w
                    num_overlap_hits += 1

    neg_stats = {
        "rule": f"derangement_vid_knownpos_raredf<={rare_df_thresh}_floor={overlap_weight_floor}",
        "batch_size": float(B),
        "num_valid": float(num_valid),
        "num_skipped": float(num_skipped),
        "num_overlap_downweighted": float(num_overlap_hits),
        "overlap_hit_rate": float(num_overlap_hits) / float(max(1, num_valid)),
        "mean_pair_weight": float(pair_weights.mean().item()),
        "num_false_neg_excluded": float(false_neg_excluded),
    }
    return neg_idx, pair_weights, neg_stats
