import torch
import torch.nn as nn
from transformers import AdamW, get_linear_schedule_with_warmup
from model.model_components import (
    ForegroundSigmoidBranch, QueryEncoder, TrainablePositionalEncoding,
    FeatureEncoder, WeightedPool, DynamicRNN, BCE_loss,
    Back_forward_ground_loss, VisualProjection, CQAttention
)
from model.gdd_ot import (
    GaussianDualDustbinOT, DualDustbinOTLoss,
    ForegroundInfoNCELoss, sample_clean_negative_indices
)

def build_optimizer_and_scheduler(model, configs):
    no_decay = ['bias', 'layer_norm', 'LayerNorm']  # no decay for parameters of layer norm and bias
  
    optimizer_grouped_parameters = [
        {'params': [p for n, p in model.named_parameters() if p.requires_grad and not any(nd in n for nd in no_decay)],
         'weight_decay': 0.01},
        {'params': [p for n, p in model.named_parameters() if p.requires_grad and any(nd in n for nd in no_decay)],
         'weight_decay': 0.0}]
     
    optimizer = AdamW(optimizer_grouped_parameters, lr=configs.init_lr)
    scheduler = get_linear_schedule_with_warmup(optimizer, configs.num_train_steps * configs.warmup_proportion,
                                                configs.num_train_steps)
    return optimizer, scheduler

def mask_logits(inputs, mask, mask_value=-1e30):
    mask = mask.type(torch.float32)
    return inputs + (1.0 - mask) * mask_value


class RaTSG(nn.Module):
    def __init__(self, configs, word_vectors):
        super(RaTSG, self).__init__()
        self.configs = configs

        self.word_char_encoder = QueryEncoder(num_words=configs.word_size, num_chars=configs.char_size, out_dim=configs.dim, 
                                          word_dim=configs.word_dim, char_dim=configs.char_dim, word_vectors=word_vectors, drop_rate=configs.drop_rate)
        self.video_affine = VisualProjection(visual_dim=configs.video_feature_dim, dim=configs.dim, drop_rate=configs.drop_rate)
        # position embedding
        self.query_pos_embed = TrainablePositionalEncoding(max_position_embeddings=configs.max_desc_len,
                                                           hidden_size=configs.dim, dropout=configs.input_drop_rate)
        self.video_pos_embed = TrainablePositionalEncoding(max_position_embeddings=configs.max_pos_len,
                                                           hidden_size=configs.dim, dropout=configs.input_drop_rate)
        # transformer encoder
        self.feature_encoder = FeatureEncoder(dim=configs.dim, num_heads=configs.n_heads, kernel_size=7, num_layers=4, drop_rate=configs.drop_rate)

        #text-video fusion
        self.cq_attention = CQAttention(dim=configs.dim, drop_rate=configs.drop_rate)


        #self-attention pooling
        self.sentence_gennerator = WeightedPool(configs.dim)
        
        #signal-genneration
        self.signal_gennerator = nn.Sequential(
            nn.Linear(in_features= configs.dim * 2, out_features=configs.dim),
            nn.ReLU(),
            nn.Dropout(configs.drop_rate),
            nn.Linear(in_features= configs.dim , out_features=configs.dim)
        )
       

        #score-genneration
        self.score_metrics = nn.Linear(configs.dim , 1)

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
        
         #Predictor-layer
        self.start_lstm = DynamicRNN(dim=configs.dim)
        self.end_lstm = DynamicRNN(dim=configs.dim)
     
        self.start_layer = nn.Sequential(
            nn.Linear(in_features= configs.dim * 2, out_features=configs.dim, bias=True),
            nn.ReLU(),
            nn.Linear(in_features= configs.dim, out_features=1, bias=True)
        )
        self.end_layer = nn.Sequential(
            nn.Linear(in_features= configs.dim * 2, out_features=configs.dim, bias=True),
            nn.ReLU(),
            nn.Linear(in_features= configs.dim, out_features=1, bias=True)
        )

        #inference and loss
        self.softmax = nn.Softmax(dim=-1)
        self.sigmoid = nn.Sigmoid()
        self.ce_loss = nn.CrossEntropyLoss(reduction='mean')
        self.bce_loss = BCE_loss(reduction="mean")
        self.bf_loss = Back_forward_ground_loss(reduction='mean')
        self.init_parameters()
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
    

    @staticmethod
    def extract_start_end_index_with_case_score(pos_start_logits, pos_end_logits, score_after, threshold):
        # Time points are considered discrete
        outer = pos_start_logits.unsqueeze(dim=2) + pos_end_logits.unsqueeze(dim=1)
        outer = torch.triu(outer,)

        outer_small = outer[:,1:,1:]
        _, start_index = torch.max(torch.max(outer_small, dim=2)[0], dim=1)  # (batch_size, )
        _, end_index = torch.max(torch.max(outer_small, dim=1)[0], dim=1)  # (batch_size, )
       
        mask = (score_after < threshold)
      
        start_index = (start_index + 1) * mask
        end_index = (end_index + 1) * mask

        return start_index, end_index

   