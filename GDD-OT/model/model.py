import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AdamW, get_linear_schedule_with_warmup
from model.model_components import (
    FusionModule, ForegroundSigmoidBranch, QueryEncoder, TrainablePositionalEncoding,
    FeatureEncoder, WeightedPool, DynamicRNN, BCE_loss,
    Back_forward_ground_loss, VisualProjection, CQAttention,
    BalancedForegroundBCELoss, IntervalEvidenceScorer, ExpectedIntervalIoULoss
)
from model.gdd_ot import (
    GaussianDualDustbinOT, DualDustbinOTLoss,
    ForegroundInfoNCELoss, sample_negative_indices,
    SoftCapacityOTv2, sample_negative_indices_v2, sample_derangement_negative_indices
)


def normalize_model_version(version):
    if version is None:
        return "v1"
    v = str(version).strip().lower()
    if v in ("v2", "v3"):
        return "v2"
    if v == "v1":
        return "v1"
    raise ValueError(f"Unknown model_version: {version}")


def build_optimizer_and_scheduler(model, configs):
    no_decay = [
        'bias', 'layer_norm', 'LayerNorm', 'signal_ln',
        'ot_mod_alpha', 'dustbin_bias', 'ot_loc_beta'
    ]

    optimizer_grouped_parameters = [
        {
            'params': [
                p for n, p in model.named_parameters()
                if p.requires_grad and not any(nd in n for nd in no_decay)
            ],
            'weight_decay': 0.01,
        },
        {
            'params': [
                p for n, p in model.named_parameters()
                if p.requires_grad and any(nd in n for nd in no_decay)
            ],
            'weight_decay': 0.0,
        },
    ]

    optimizer = AdamW(optimizer_grouped_parameters, lr=configs.init_lr)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        configs.num_train_steps * configs.warmup_proportion,
        configs.num_train_steps,
    )
    return optimizer, scheduler


def mask_logits(inputs, mask, mask_value=-1e30):
    mask = mask.type(torch.float32)
    return inputs + (1.0 - mask) * mask_value


def _parse_sigmas(sigmas_cfg):
    if sigmas_cfg is None:
        return ()
    if isinstance(sigmas_cfg, (int, float)):
        return (float(sigmas_cfg),) if float(sigmas_cfg) > 0.0 else ()
    if isinstance(sigmas_cfg, str):
        s = sigmas_cfg.strip().lower()
        if s in ("", "none", "off", "0"):
            return ()
        return tuple(float(x) for x in s.split(",") if x.strip() and float(x.strip()) > 0.0)
    return tuple(float(x) for x in sigmas_cfg if float(x) > 0.0)


def discrete_span_iou_1based(span_a, span_b):
    s1, e1 = int(span_a[0]), int(span_a[1])
    s2, e2 = int(span_b[0]), int(span_b[1])
    if e1 < s1 or e2 < s2:
        return 0.0
    inter = max(0, min(e1, e2) - max(s1, s2) + 1)
    if inter <= 0:
        return 0.0
    union = (e1 - s1 + 1) + (e2 - s2 + 1) - inter
    return float(inter) / float(max(1, union))


def generate_candidate_perturbations_v2(s_gt, e_gt, v_len, known_pos_spans=None):
    """
    第 5.1 节候选扰动生成器 N(G)（1-based 闭区间 [1, v_len]）：
      1. 截断：从左、右分别删除 20%-50% 长度（单帧 GT 跳过）；
      2. 扩张：以原中心为基准扩至 1.5x、2.0x，越界时向内整体平移（全片 GT 跳过）；
      3. 等宽错位：左右平移 0.5x、1.0x GT 宽度（贴边/全片 GT 跳过不适用的方向）；
      4. 贴尾：保留起点，终点延至 v_len（已贴尾/全片 GT 跳过）。
    统一做边界截断、去重、剔除 GT 与空区间、以及剔除同视频同查询其他已知正确区间。
    """
    n = int(v_len)
    s_gt = int(s_gt)
    e_gt = int(e_gt)
    if n <= 1 or s_gt < 1 or e_gt > n or s_gt > e_gt:
        return []
    L = e_gt - s_gt + 1
    raw_cands = []

    # 1. 截断（左/右删除 20%–50%）
    if L >= 2:
        trim_lo = max(1, min(L - 1, int(round(0.25 * L))))
        trim_hi = max(1, min(L - 1, int(math.floor(0.50 * L))))
        for trim in (trim_lo, trim_hi):
            raw_cands.append((s_gt + trim, e_gt))
            raw_cands.append((s_gt, e_gt - trim))

    # 2. 扩张（1.5x、2x 中心扩张，越界内移）
    if L < n:
        center = 0.5 * (s_gt + e_gt)
        for scale in (1.5, 2.0):
            L_new = min(n, max(L + 1, int(round(scale * L))))
            s_new = int(round(center - 0.5 * (L_new - 1)))
            e_new = s_new + L_new - 1
            if s_new < 1:
                e_new += (1 - s_new)
                s_new = 1
            if e_new > n:
                s_new -= (e_new - n)
                e_new = n
            s_new = max(1, s_new)
            e_new = min(n, e_new)
            raw_cands.append((s_new, e_new))

    # 3. 等宽错位（0.5x、1.0x 左右平移）
    if L < n:
        for shift_ratio in (0.5, 1.0):
            shift = max(1, int(round(shift_ratio * L)))
            if s_gt > 1:
                s_l = s_gt - shift
                e_l = e_gt - shift
                if s_l < 1:
                    e_l += (1 - s_l)
                    s_l = 1
                raw_cands.append((s_l, e_l))
            if e_gt < n:
                s_r = s_gt + shift
                e_r = e_gt + shift
                if e_r > n:
                    s_r -= (e_r - n)
                    e_r = n
                raw_cands.append((s_r, e_r))

    # 4. 贴尾（保留起点，终点延至 n）
    if e_gt < n:
        raw_cands.append((s_gt, n))

    other_pos = []
    if known_pos_spans:
        for sp in known_pos_spans:
            ps, pe = int(sp[0]), int(sp[1])
            if 1 <= ps <= pe <= n and (ps, pe) != (s_gt, e_gt):
                other_pos.append((ps, pe))

    seen = set()
    filtered = []
    for cs, ce in raw_cands:
        cs = max(1, int(cs))
        ce = min(n, int(ce))
        if cs > ce:
            continue
        if (cs, ce) == (s_gt, e_gt):
            continue
        if (cs, ce) in seen:
            continue
        if other_pos and any(discrete_span_iou_1based((cs, ce), op) >= 0.5 for op in other_pos):
            continue
        seen.add((cs, ce))
        filtered.append((cs, ce))
    return filtered


class RaTSG(nn.Module):
    def __init__(self, configs, word_vectors):
        super(RaTSG, self).__init__()
        self.configs = configs
        self.model_version = normalize_model_version(getattr(configs, "model_version", "v1"))

        if self.model_version == "v1":
            self.ot_marginal_mode = getattr(configs, "ot_marginal_mode", "length_coupled")
            self.ot_dustbin_mass = float(getattr(configs, "ot_dustbin_mass", 1.0))
            self.ot_pool_mode = getattr(configs, "ot_pool_mode", "replace")
            self.inject_ot_stats = bool(getattr(configs, "inject_ot_stats", False))
            self.dustbin_gate = bool(getattr(configs, "dustbin_gate", False))
            self.nce_proj_head = bool(getattr(configs, "nce_proj_head", False))
            self.neg_sample_mode = getattr(configs, "neg_sample_mode", "clean_glove")
        else:
            self.v2_variant = str(getattr(configs, "v2_variant", "custom"))
            self.use_ot_v2 = bool(getattr(configs, "use_ot_v2", True))
            self.ot_mode = str(getattr(configs, "ot_mode", "dynamic_ot" if self.use_ot_v2 else "none"))
            self.capacity_mode = str(getattr(configs, "capacity_mode", "adaptive"))
            self.bilstm_decoder = bool(getattr(configs, "bilstm_decoder", False))
            self.joint_span_decode = bool(getattr(configs, "joint_span_decode", True))
            self.balanced_bf_loss = bool(getattr(configs, "balanced_bf_loss", True))
            self.use_signal_ln = bool(getattr(configs, "use_signal_ln", True))
            self.ablate_loc_residual = bool(getattr(configs, "ablate_loc_residual", False))
            self.ablate_rank_loss = bool(getattr(configs, "ablate_rank_loss", False))
            self.ablate_pair_loss = bool(getattr(configs, "ablate_pair_loss", False))
            self.rank_margin = float(getattr(configs, "rank_margin", 0.2))
            self.support_margin = float(getattr(configs, "support_margin", 0.4))
            self.pair_margin = float(getattr(configs, "pair_margin", 0.15))
            self.lambda_ce = float(getattr(configs, "lambda_ce", 1.0))
            self.lambda_bf = float(getattr(configs, "beta", 4.0))
            self.lambda_rel = float(getattr(configs, "gama", 3.0))
            self.lambda_iou = float(getattr(configs, "lambda_iou", 0.5))
            self.lambda_rank = 0.0 if self.ablate_rank_loss else float(getattr(configs, "lambda_rank", 1.0))
            self.lambda_support = float(getattr(configs, "lambda_support", 0.25))
            self.lambda_pair = 0.0 if self.ablate_pair_loss else float(getattr(configs, "lambda_pair", 0.5))
            self.freeze_backbone = bool(getattr(configs, "freeze_backbone", False))
            self.inject_ot_stats = False
            self.dustbin_gate = False
            self.neg_sample_mode = getattr(configs, "neg_sample_mode", "derangement")

        self.word_char_encoder = QueryEncoder(
            num_words=configs.word_size, num_chars=configs.char_size, out_dim=configs.dim,
            word_dim=configs.word_dim, char_dim=configs.char_dim, word_vectors=word_vectors, drop_rate=configs.drop_rate
        )
        self.video_affine = VisualProjection(visual_dim=configs.video_feature_dim, dim=configs.dim, drop_rate=configs.drop_rate)
        self.query_pos_embed = TrainablePositionalEncoding(
            max_position_embeddings=configs.max_desc_len, hidden_size=configs.dim, dropout=configs.input_drop_rate
        )
        self.video_pos_embed = TrainablePositionalEncoding(
            max_position_embeddings=configs.max_pos_len, hidden_size=configs.dim, dropout=configs.input_drop_rate
        )
        self.feature_encoder = FeatureEncoder(
            dim=configs.dim, num_heads=configs.n_heads, kernel_size=7, num_layers=4, drop_rate=configs.drop_rate
        )

        self.cq_attention = CQAttention(dim=configs.dim, drop_rate=configs.drop_rate)
        self.sentence_gennerator = WeightedPool(configs.dim)

        sig_in_dim = configs.dim * 2 + (3 if self.inject_ot_stats else 0)
        self.signal_gennerator = nn.Sequential(
            nn.Linear(in_features=sig_in_dim, out_features=configs.dim),
            nn.ReLU(),
            nn.Dropout(configs.drop_rate),
            nn.Linear(in_features=configs.dim, out_features=configs.dim)
        )
        if self.model_version == "v2" and self.use_signal_ln:
            self.signal_ln = nn.LayerNorm(configs.dim)
        else:
            self.signal_ln = None
        self.score_metrics = nn.Linear(configs.dim, 1)

        if self.model_version == "v1":
            if self.ot_pool_mode == "residual_mod":
                self.feature_fusion = FusionModule(configs.dim)
                self.ot_mod_alpha = nn.Parameter(torch.zeros(1, dtype=torch.float32))
            elif self.ot_pool_mode == "replace":
                self.feature_fusion = ForegroundSigmoidBranch(configs.dim)
                self.ot_mod_alpha = None
            else:
                raise ValueError(f"Unknown ot_pool_mode: {self.ot_pool_mode}")

            sigmas = _parse_sigmas(getattr(configs, "aca_sigmas", "1,2,4"))
            self.gdd_ot = GaussianDualDustbinOT(
                tau_ot=configs.tau_ot,
                rho=configs.ot_rho,
                eps_ot=configs.ot_eps,
                sinkhorn_iters=configs.sinkhorn_iters,
                sigmas=sigmas,
                marginal_mode=self.ot_marginal_mode,
                dustbin_mass=self.ot_dustbin_mass,
                nce_proj_head=self.nce_proj_head,
                dim=configs.dim,
            )
            self.ot_loss_fn = DualDustbinOTLoss(margin_mu=configs.mu_ot, marginal_mode=self.ot_marginal_mode)
            self.fg_nce_loss_fn = ForegroundInfoNCELoss(tau_nce=configs.tau_nce)

            if word_vectors is not None:
                glove_mean = torch.tensor(word_vectors, dtype=torch.float32).mean(dim=0, keepdim=True)
            else:
                glove_mean = torch.zeros((1, configs.word_dim), dtype=torch.float32)
            self.register_buffer("glove_mean", glove_mean)

            self.start_lstm = DynamicRNN(dim=configs.dim)
            self.end_lstm = DynamicRNN(dim=configs.dim)
            self.gdd_ot_v2 = None
            self.interval_scorer = None
            self.ot_loc_beta = None
            self.bf_loss_v2 = None
            self.expected_iou_loss = None
        else:
            self.feature_fusion = FusionModule(configs.dim)
            self.ot_mod_alpha = None
            self.gdd_ot = None
            self.ot_loss_fn = None
            self.fg_nce_loss_fn = None

            self.start_lstm = DynamicRNN(dim=configs.dim, bidirectional=self.bilstm_decoder)
            self.end_lstm = DynamicRNN(dim=configs.dim, bidirectional=self.bilstm_decoder)
            self.bf_loss_v2 = BalancedForegroundBCELoss()
            self.expected_iou_loss = ExpectedIntervalIoULoss()

            if self.use_ot_v2:
                sigmas = _parse_sigmas(getattr(configs, "aca_sigmas", "1"))
                self.gdd_ot_v2 = SoftCapacityOTv2(
                    dim=configs.dim,
                    ot_mode=self.ot_mode,
                    tau_ot=float(getattr(configs, "tau_ot", 0.5)),
                    ot_eps=float(getattr(configs, "ot_eps", 0.10)),
                    uot_lambda=float(getattr(configs, "uot_lambda", 0.4)),
                    sinkhorn_iters=int(getattr(configs, "sinkhorn_iters", 12)),
                    ot_rho=float(getattr(configs, "ot_rho", 0.3)),
                    sigmas=sigmas,
                    query_weight_mode=str(getattr(configs, "query_weight_mode", "mixed_sg")),
                    query_uniform_ratio=float(getattr(configs, "query_uniform_ratio", 0.5)),
                    capacity_mode=self.capacity_mode,
                    capacity_floor=float(getattr(configs, "capacity_floor", 0.2)),
                    capacity_scale=float(getattr(configs, "capacity_scale", 1.5)),
                    static_bias_eta=float(getattr(configs, "static_bias_eta", 1.0)),
                )
                self.interval_scorer = IntervalEvidenceScorer(
                    smooth_eps=float(getattr(configs, "smooth_eps", 1e-12)),
                    ablate_smooth_sqrt=bool(getattr(configs, "ablate_smooth_sqrt", False)),
                    ablate_semantic_cov=bool(getattr(configs, "ablate_semantic_cov", False)),
                    ablate_temporal_cov=bool(getattr(configs, "ablate_temporal_cov", False)),
                    posthoc_penalty_eta=float(getattr(configs, "posthoc_penalty_eta", 1.0)),
                )
                self.ot_loc_beta_max = max(0.0, float(getattr(configs, "ot_loc_beta_max", 4.0)))
                init_beta = max(0.0, min(self.ot_loc_beta_max, float(getattr(configs, "ot_loc_beta", 0.5))))
                self.ot_loc_beta = nn.Parameter(torch.tensor([init_beta], dtype=torch.float32))
            else:
                self.ot_loc_beta_max = float(getattr(configs, "ot_loc_beta_max", 4.0))
                self.gdd_ot_v2 = None
                self.interval_scorer = None
                self.ot_loc_beta = None

        self.start_layer = nn.Sequential(
            nn.Linear(in_features=configs.dim * 2, out_features=configs.dim, bias=True),
            nn.ReLU(),
            nn.Linear(in_features=configs.dim, out_features=1, bias=True)
        )
        self.end_layer = nn.Sequential(
            nn.Linear(in_features=configs.dim * 2, out_features=configs.dim, bias=True),
            nn.ReLU(),
            nn.Linear(in_features=configs.dim, out_features=1, bias=True)
        )

        self.softmax = nn.Softmax(dim=-1)
        self.sigmoid = nn.Sigmoid()
        self.ce_loss = nn.CrossEntropyLoss(reduction='mean')
        self.bce_loss = BCE_loss(reduction="mean")
        self.bf_loss = Back_forward_ground_loss(reduction='mean')
        self.init_parameters()
        if self.model_version == "v2" and self.gdd_ot_v2 is not None:
            self.gdd_ot_v2.reset_residual_projections()
        if self.model_version == "v2" and self.freeze_backbone:
            self.apply_freeze_backbone()
        self.use_great_negative = False

    def init_parameters(self):
        def init_weights(m):
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.Conv1d) or isinstance(m, nn.Linear):
                torch.nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    torch.nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LSTM):
                m.reset_parameters()
        self.apply(init_weights)

    def apply_freeze_backbone(self):
        if self.gdd_ot_v2 is None:
            raise ValueError("freeze_backbone=True requires use_ot_v2=True")
        for p in self.parameters():
            p.requires_grad = False
        for p in self.gdd_ot_v2.ot_v_proj.parameters():
            p.requires_grad = True
        for p in self.gdd_ot_v2.ot_q_proj.parameters():
            p.requires_grad = True
        self.gdd_ot_v2.dustbin_bias.requires_grad = True
        if self.ot_loc_beta is not None and not self.ablate_loc_residual:
            self.ot_loc_beta.requires_grad = True

    def _forward_single_branch(self, v0, q0, h_q, v_mask, q_mask):
        vq = self.cq_attention(v0, q0, v_mask, q_mask)
        ot_out = self.gdd_ot(v0=v0, q0=q0, vq=vq, h_q=h_q, v_mask=v_mask, q_mask=q_mask)

        if self.ot_pool_mode == "residual_mod":
            sigmoid_scores, _, raw_logits3 = self.feature_fusion(vq, h_q, v_mask, return_logits=True)
            ot_log_prior = torch.log(ot_out["m_fg_tilde"].clamp(min=1e-4))
            mod_logits3 = mask_logits(raw_logits3 + self.ot_mod_alpha * ot_log_prior, v_mask)
            pool_weights = self.softmax(mod_logits3)
            fg_video_feat = torch.sum(vq * pool_weights.unsqueeze(2), dim=1)
            ot_out["pool_weights"] = pool_weights
        else:
            sigmoid_scores = self.feature_fusion(vq, h_q, v_mask)
            fg_video_feat = ot_out["v_fg"]
            ot_out["pool_weights"] = ot_out["m_aca"]

        if self.dustbin_gate:
            fg_video_feat = fg_video_feat * (1.0 - ot_out["m_dust_bar"]).unsqueeze(-1)

        enh_features = vq * sigmoid_scores.unsqueeze(2)
        bf_max_score, _ = torch.max(sigmoid_scores, dim=1)

        if self.inject_ot_stats:
            sig_input = torch.cat([
                h_q,
                fg_video_feat,
                ot_out["s_fg_cos"].unsqueeze(-1),
                ot_out["m_dust_bar"].unsqueeze(-1),
                ot_out["m_unmatched_q_bar"].unsqueeze(-1),
            ], dim=-1)
        else:
            sig_input = torch.cat([h_q, fg_video_feat], dim=-1)

        signal_feature = self.signal_gennerator(sig_input)
        score_logit = self.score_metrics(signal_feature).squeeze(1)
        score_max = 1.0 - bf_max_score

        B = v_mask.shape[0]
        v2t_with_signal = torch.cat([signal_feature.unsqueeze(1), enh_features], dim=1)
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
        ot_out["s_rel"] = self.sigmoid(score_logit)
        ot_out["s_max"] = score_max
        return start_logits, end_logits, score_logit, score_max, sigmoid_scores, signal_feature, ot_out

    def _forward_single_branch_v2(
        self, v0, q0, h_q, word_alpha, v_mask, q_mask, ot_scale=1.0, sample_ids=None,
        check_empty=True, compute_diagnostics=True,
    ):
        vq = self.cq_attention(v0, q0, v_mask, q_mask)
        sigmoid_scores, pool_weights, _, raw_logits2 = self.feature_fusion(
            vq, h_q, v_mask, return_logits=True, return_raw_logits2=True
        )
        fg_video_feat = torch.sum(vq * pool_weights.unsqueeze(2), dim=1)
        enh_features = vq * sigmoid_scores.unsqueeze(2)
        bf_max_score, _ = torch.max(sigmoid_scores, dim=1)

        signal_feature = self.signal_gennerator(torch.cat([h_q, fg_video_feat], dim=-1))
        if self.signal_ln is not None:
            z_rel = self.score_metrics(self.signal_ln(signal_feature)).squeeze(1)
        else:
            z_rel = self.score_metrics(signal_feature).squeeze(1)
        score_max = 1.0 - bf_max_score

        B, Lv = v_mask.shape
        v2t_with_signal = torch.cat([signal_feature.unsqueeze(1), enh_features], dim=1)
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

        v_mask_b = v_mask > 0.5
        if not v_mask_b.any(dim=1).all():
            bad_idxs = torch.where(~v_mask_b.any(dim=1))[0].tolist()
            bad_sids = [
                sample_ids[idx] if (sample_ids is not None and idx < len(sample_ids)) else f"batch_idx={idx}"
                for idx in bad_idxs
            ]
            raise ValueError(f"RaTSG v2 received empty video in batch: {bad_sids}")

        a_frames = start_logits[:, 1:].float().masked_fill(~v_mask_b, float("-inf"))
        b_frames = end_logits[:, 1:].float().masked_fill(~v_mask_b, float("-inf"))
        lse_start = torch.logsumexp(a_frames, dim=1)
        lse_end = torch.logsumexp(b_frames, dim=1)
        ell_0 = 0.5 * ((start_logits[:, 0].float() - lse_start) + (end_logits[:, 0].float() - lse_end))

        triu_mask = torch.triu(torch.ones((Lv, Lv), device=v_mask.device, dtype=torch.bool), diagonal=0).unsqueeze(0)
        span_mask = triu_mask & v_mask_b.unsqueeze(2) & v_mask_b.unsqueeze(1)
        L_base_raw = a_frames.unsqueeze(2) + b_frames.unsqueeze(1)
        L_base = torch.where(span_mask, L_base_raw, torch.full_like(L_base_raw, float("-inf")))
        P_base = torch.softmax(L_base.reshape(B, -1), dim=-1).reshape(B, Lv, Lv) * span_mask.float()

        if self.use_ot_v2 and self.gdd_ot_v2 is not None and self.interval_scorer is not None:
            ot_res = self.gdd_ot_v2(
                v0=v0,
                q0=q0,
                v_mask=v_mask,
                q_mask=q_mask,
                fg_prob=sigmoid_scores,
                word_alpha=word_alpha,
                sample_ids=sample_ids,
                check_empty=check_empty,
                compute_diagnostics=compute_diagnostics,
            )
            ev_res = self.interval_scorer(
                T=ot_res["T"],
                c=ot_res["c"],
                m=ot_res["m"],
                v_mask=v_mask,
                posthoc_overload_t=ot_res.get("posthoc_overload_t"),
                ot_mode=self.ot_mode,
                check_empty=check_empty,
            )
            beta_clamped = self.ot_loc_beta.clamp(min=0.0, max=getattr(self, "ot_loc_beta_max", 4.0))
            if self.ablate_loc_residual:
                effective_beta = beta_clamped * 0.0
            else:
                effective_beta = beta_clamped * float(ot_scale)
            L_loc = torch.where(
                span_mask,
                L_base_raw + effective_beta * ev_res["R"],
                torch.full_like(L_base_raw, float("-inf")),
            )
            E_video = torch.sum(P_base.detach() * ev_res["E"], dim=(1, 2))
        else:
            ot_res = None
            ev_res = None
            effective_beta = z_rel.new_zeros(())
            L_loc = L_base
            E_video = z_rel.new_zeros((B,))

        return {
            "start_logits": start_logits,
            "end_logits": end_logits,
            "raw_logits2": raw_logits2,
            "sigmoid_scores": sigmoid_scores,
            "signal_feature": signal_feature,
            "z_rel": z_rel,
            "ell_0": ell_0,
            "s_rel": self.sigmoid(z_rel),
            "s_max": score_max,
            "L_base": L_base,
            "L_loc": L_loc,
            "P_base": P_base,
            "span_mask": span_mask,
            "E_video": E_video,
            "effective_beta": effective_beta,
            "ot_res": ot_res,
            "ev_res": ev_res,
        }

    def forward(
        self, word_ids, char_ids, video_features, v_mask, q_mask,
        loc_starts=None, loc_ends=None, f_labels=None, h_labels=None,
        return_signal=False, return_gdd_stats=False, is_train=False,
        return_v2_stats=False, ot_scale=1.0, neg_idx=None, pair_weights=None,
        known_pos_spans=None, records=None
    ):
        if self.model_version == "v1":
            raw_query_features = self.word_char_encoder(word_ids, char_ids)
            raw_video_features = self.video_affine(video_features)
            q0 = self.feature_encoder(self.query_pos_embed(raw_query_features), q_mask)
            v0 = self.feature_encoder(self.video_pos_embed(raw_video_features), v_mask)
            h_q = self.sentence_gennerator(q0, q_mask)

            (
                pos_start_logits, pos_end_logits, pos_score,
                pos_score_max, pos_sigmoid_scores, pos_signal_feature, pos_ot
            ) = self._forward_single_branch(v0, q0, h_q, v_mask, q_mask)

            if is_train:
                neg_idx = sample_negative_indices(
                    mode=self.neg_sample_mode,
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

                dustbin_loss = self.ot_loss_fn(
                    pos_m_fg_tilde=pos_ot["m_fg_tilde"],
                    pos_m_unmatched_q=pos_ot["m_unmatched_q_bar"],
                    pos_h_labels=h_labels,
                    pos_v_mask=v_mask,
                    neg_m_dust_bar=neg_ot["m_dust_bar"],
                    neg_m_unmatched_q=neg_ot["m_unmatched_q_bar"],
                )
                fg_nce_loss = self.fg_nce_loss_fn(pos_ot["v_fg_0_nce"], pos_ot["h_q_nce"])

                return ce_loss, bce_loss, bf_loss, dustbin_loss, fg_nce_loss

            score_after = (self.sigmoid(pos_score) + pos_score_max) / 2.0
            if return_signal:
                return pos_signal_feature
            if return_gdd_stats:
                return self.softmax(pos_start_logits), self.softmax(pos_end_logits), score_after, pos_ot
            return self.softmax(pos_start_logits), self.softmax(pos_end_logits), score_after

        # ======================= v2 forward path =======================
        raw_query_features = self.word_char_encoder(word_ids, char_ids)
        raw_video_features = self.video_affine(video_features)
        q0 = self.feature_encoder(self.query_pos_embed(raw_query_features), q_mask)
        v0 = self.feature_encoder(self.video_pos_embed(raw_video_features), v_mask)
        h_q, word_alpha = self.sentence_gennerator(q0, q_mask, return_weights=True)

        B = v_mask.shape[0]
        if records is not None:
            pos_sample_ids = [r.get("sample_id", f"pos_{i}") for i, r in enumerate(records)]
        else:
            pos_sample_ids = [f"pos_{i}" for i in range(B)]

        if is_train:
            neg_stats = None
            if neg_idx is None:
                if records is not None:
                    neg_idx, pair_weights, neg_stats = sample_negative_indices_v2(
                        records=records, raw_vfeats=video_features, v_mask=v_mask
                    )
                else:
                    neg_idx = sample_derangement_negative_indices(raw_vfeats=video_features, v_mask=v_mask)
                    pair_weights = torch.ones((B,), dtype=torch.float32, device=v_mask.device)
            elif pair_weights is None:
                pair_weights = torch.ones((B,), dtype=torch.float32, device=v_mask.device)

            neg_v0 = v0[neg_idx]
            neg_v_mask = v_mask[neg_idx]
            v0_2 = torch.cat([v0, neg_v0], dim=0)
            vm_2 = torch.cat([v_mask, neg_v_mask], dim=0)
            q0_2 = torch.cat([q0, q0], dim=0)
            hq_2 = torch.cat([h_q, h_q], dim=0)
            wa_2 = torch.cat([word_alpha, word_alpha], dim=0)
            qm_2 = torch.cat([q_mask, q_mask], dim=0)

            out_2b = self._forward_single_branch_v2(
                v0=v0_2, q0=q0_2, h_q=hq_2, word_alpha=wa_2,
                v_mask=vm_2, q_mask=qm_2, ot_scale=ot_scale, sample_ids=None,
                check_empty=(records is None),
                compute_diagnostics=(records is None),
            )

            start_logits = out_2b["start_logits"]
            end_logits = out_2b["end_logits"]
            ce_loss = self.ce_loss(start_logits, loc_starts) + self.ce_loss(end_logits, loc_ends)

            z_rel_all = out_2b["z_rel"]
            rel_targets = torch.where(
                f_labels < 0.5,
                torch.full_like(f_labels, 0.05),
                torch.full_like(f_labels, 0.95),
            )
            rel_loss = F.binary_cross_entropy_with_logits(z_rel_all.float(), rel_targets.float())

            if self.balanced_bf_loss:
                bf_loss = self.bf_loss_v2(
                    pos_logits2=out_2b["raw_logits2"][:B],
                    pos_h_labels=h_labels,
                    pos_v_mask=v_mask,
                    neg_logits2=out_2b["raw_logits2"][B:],
                    neg_v_mask=neg_v_mask,
                )
            else:
                h_scores = out_2b["sigmoid_scores"]
                neg_h_labels = torch.zeros_like(h_labels, device=h_labels.device)
                all_h_labels = torch.cat([h_labels, neg_h_labels], dim=0)
                bf_loss = self.bf_loss(h_scores, all_h_labels, vm_2, weight=2.0)

            pos_s_gt = loc_starts[:B]
            pos_e_gt = loc_ends[:B]
            if self.lambda_iou > 0.0:
                iou_loss = self.expected_iou_loss(
                    out_2b["L_loc"][:B], out_2b["span_mask"][:B], pos_s_gt, pos_e_gt
                )
            else:
                iou_loss = ce_loss.new_zeros(())

            if self.use_ot_v2 and out_2b["ev_res"] is not None:
                pos_R = out_2b["ev_res"]["R"][:B]
                pos_C = out_2b["ev_res"]["C"][:B]
                Lv = v_mask.shape[1]

                if self.lambda_rank > 0.0 and not self.ablate_rank_loss:
                    s_list = pos_s_gt.detach().cpu().tolist()
                    e_list = pos_e_gt.detach().cpu().tolist()
                    vl_list = (v_mask > 0.5).sum(dim=1).detach().cpu().tolist()
                    all_b, all_s, all_e, all_gt_s, all_gt_e, all_iou, all_w = [], [], [], [], [], [], []
                    for b_i in range(B):
                        s_gt = int(s_list[b_i])
                        e_gt = int(e_list[b_i])
                        v_len_i = int(vl_list[b_i])
                        kp_i = known_pos_spans[b_i] if known_pos_spans is not None else None
                        cands = generate_candidate_perturbations_v2(
                            s_gt, e_gt, v_len_i, known_pos_spans=kp_i
                        )
                        if cands:
                            w_inv = 1.0 / float(len(cands))
                            for cs, ce in cands:
                                all_b.append(b_i)
                                all_s.append(cs - 1)
                                all_e.append(ce - 1)
                                all_gt_s.append(s_gt - 1)
                                all_gt_e.append(e_gt - 1)
                                all_iou.append(discrete_span_iou_1based((cs, ce), (s_gt, e_gt)))
                                all_w.append(w_inv)
                    if all_b:
                        idx_t = torch.tensor([all_b, all_s, all_e, all_gt_s, all_gt_e], dtype=torch.long, device=pos_R.device)
                        iou_t = torch.tensor(all_iou, dtype=pos_R.dtype, device=pos_R.device)
                        w_t = torch.tensor(all_w, dtype=pos_R.dtype, device=pos_R.device)
                        R_gt = pos_R[idx_t[0], idx_t[3], idx_t[4]]
                        R_cands = pos_R[idx_t[0], idx_t[1], idx_t[2]]
                        rank_loss = (
                            F.relu(self.rank_margin * (1.0 - iou_t) - R_gt + R_cands) * w_t
                        ).sum() / float(B)
                    else:
                        rank_loss = ce_loss.new_zeros(())
                else:
                    rank_loss = ce_loss.new_zeros(())

                if self.lambda_support > 0.0:
                    b_idx = torch.arange(B, device=pos_C.device)
                    s_idx_c = (pos_s_gt - 1).clamp(min=0, max=Lv - 1)
                    e_idx_c = (pos_e_gt - 1).clamp(min=0, max=Lv - 1)
                    C_gt = pos_C[b_idx, s_idx_c, e_idx_c]
                    support_loss = F.relu(self.support_margin - C_gt).mean()
                else:
                    support_loss = ce_loss.new_zeros(())

                if self.lambda_pair > 0.0 and not self.ablate_pair_loss:
                    raw_pair = F.relu(self.pair_margin - out_2b["E_video"][:B] + out_2b["E_video"][B:])
                    w = pair_weights.to(device=raw_pair.device, dtype=raw_pair.dtype).clamp(min=0.0)
                    w_sum = w.sum()
                    if w_sum > 0.0:
                        pair_loss = (raw_pair * w).sum() / w_sum
                    else:
                        pair_loss = raw_pair.sum() * 0.0
                else:
                    pair_loss = ce_loss.new_zeros(())
            else:
                rank_loss = ce_loss.new_zeros(())
                support_loss = ce_loss.new_zeros(())
                pair_loss = ce_loss.new_zeros(())

            return {
                "ce_loss": ce_loss,
                "bf_loss": bf_loss,
                "rel_loss": rel_loss,
                "iou_loss": iou_loss,
                "rank_loss": rank_loss,
                "support_loss": support_loss,
                "pair_loss": pair_loss,
                "neg_stats": neg_stats,
                "pos_ot": {k: (v[:B] if torch.is_tensor(v) and v.dim() > 0 else v) for k, v in out_2b["ot_res"].items()} if out_2b["ot_res"] is not None else None,
                "neg_ot": {k: (v[B:] if torch.is_tensor(v) and v.dim() > 0 else v) for k, v in out_2b["ot_res"].items()} if out_2b["ot_res"] is not None else None,
                "pos_ev": {k: (v[:B] if torch.is_tensor(v) and v.dim() > 0 else v) for k, v in out_2b["ev_res"].items()} if out_2b["ev_res"] is not None else None,
                "neg_ev": {k: (v[B:] if torch.is_tensor(v) and v.dim() > 0 else v) for k, v in out_2b["ev_res"].items()} if out_2b["ev_res"] is not None else None,
                "effective_beta": out_2b["effective_beta"],
            }

        pos_out = self._forward_single_branch_v2(
            v0=v0, q0=q0, h_q=h_q, word_alpha=word_alpha,
            v_mask=v_mask, q_mask=q_mask, ot_scale=ot_scale, sample_ids=pos_sample_ids,
        )
        score_after = (pos_out["s_rel"] + pos_out["s_max"]) / 2.0
        if return_v2_stats:
            return {
                "start_probs": self.softmax(pos_out["start_logits"]),
                "end_probs": self.softmax(pos_out["end_logits"]),
                "start_logits": pos_out["start_logits"],
                "end_logits": pos_out["end_logits"],
                "L_base": pos_out["L_base"],
                "L_loc": pos_out["L_loc"],
                "P_base": pos_out["P_base"],
                "span_mask": pos_out["span_mask"],
                "z_rel": pos_out["z_rel"],
                "ell_0": pos_out["ell_0"],
                "s_rel": pos_out["s_rel"],
                "s_max": pos_out["s_max"],
                "score_after": score_after,
                "E_video": pos_out["E_video"],
                "C_V": pos_out["ev_res"]["C_V"] if pos_out["ev_res"] is not None else pos_out["z_rel"].new_zeros((B,)),
                "D": pos_out["ot_res"]["D"] if pos_out["ot_res"] is not None else pos_out["z_rel"].new_zeros((B,)),
                "E_mat": pos_out["ev_res"]["E"] if pos_out["ev_res"] is not None else None,
                "R_mat": pos_out["ev_res"]["R"] if pos_out["ev_res"] is not None else None,
                "ot_res": pos_out["ot_res"],
                "ev_res": pos_out["ev_res"],
                "effective_beta": pos_out["effective_beta"],
            }
        if return_signal:
            return pos_out["signal_feature"]
        if return_gdd_stats:
            return self.softmax(pos_out["start_logits"]), self.softmax(pos_out["end_logits"]), score_after, pos_out["ot_res"]
        return self.softmax(pos_out["start_logits"]), self.softmax(pos_out["end_logits"]), score_after

    @staticmethod
    def extract_start_end_index_with_case_score(pos_start_logits, pos_end_logits, score_after, threshold):
        outer = pos_start_logits.unsqueeze(dim=2) + pos_end_logits.unsqueeze(dim=1)
        outer = torch.triu(outer)

        outer_small = outer[:, 1:, 1:]
        _, start_index = torch.max(torch.max(outer_small, dim=2)[0], dim=1)
        _, end_index = torch.max(torch.max(outer_small, dim=1)[0], dim=1)

        mask = (score_after < threshold)
        start_index = (start_index + 1) * mask
        end_index = (end_index + 1) * mask
        return start_index, end_index

    @staticmethod
    def extract_joint_span_v2(L_loc, span_mask, refuse_mask=None):
        """在合法上三角 1 <= s <= e <= n 上对 L_loc 一次联合 argmax，返回 1-based (s_idx, e_idx)；拒答返回 0。"""
        B, Lv, _ = L_loc.shape
        span_mask_b = span_mask > 0.5
        safe_mask = span_mask_b.clone()
        has_valid = safe_mask.any(dim=2).any(dim=1)
        if (~has_valid).any():
            safe_mask[~has_valid, 0, 0] = True
        masked_scores = L_loc.float().masked_fill(~safe_mask, float("-inf")).reshape(B, Lv * Lv)
        best_flat = torch.argmax(masked_scores, dim=1)
        s_idx = (best_flat // Lv) + 1
        e_idx = (best_flat % Lv) + 1
        if refuse_mask is not None:
            keep = (~(refuse_mask > 0.5)).to(dtype=s_idx.dtype)
            s_idx = s_idx * keep
            e_idx = e_idx * keep
        if (~has_valid).any():
            s_idx = torch.where(has_valid, s_idx, torch.zeros_like(s_idx))
            e_idx = torch.where(has_valid, e_idx, torch.zeros_like(e_idx))
        return s_idx, e_idx
