import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from nncore.nn import MODELS, build_model

from .ncps import masked_mean_pool


def mask_logits(inputs, mask, mask_value=-1e30):
    mask = mask.type(torch.float32)
    return inputs + (1.0 - mask) * mask_value


class Conv1D(nn.Module):
    def __init__(self, in_dim, out_dim, kernel_size=1, stride=1, padding=0, bias=True):
        super(Conv1D, self).__init__()
        self.conv1d = nn.Conv1d(
            in_channels=in_dim,
            out_channels=out_dim,
            kernel_size=kernel_size,
            padding=padding,
            stride=stride,
            bias=bias,
        )

    def forward(self, x):
        x = x.transpose(1, 2)
        x = self.conv1d(x)
        return x.transpose(1, 2)


class CQAttention(nn.Module):
    def __init__(self, dim, drop_rate=0.0):
        super(CQAttention, self).__init__()
        w4C = torch.empty(dim, 1)
        w4Q = torch.empty(dim, 1)
        w4mlu = torch.empty(1, 1, dim)
        nn.init.xavier_uniform_(w4C)
        nn.init.xavier_uniform_(w4Q)
        nn.init.xavier_uniform_(w4mlu)
        self.w4C = nn.Parameter(w4C, requires_grad=True)
        self.w4Q = nn.Parameter(w4Q, requires_grad=True)
        self.w4mlu = nn.Parameter(w4mlu, requires_grad=True)
        self.dropout = nn.Dropout(p=drop_rate)
        self.cqa_linear = Conv1D(in_dim=4 * dim, out_dim=dim, kernel_size=1, stride=1, padding=0, bias=True)

    def forward(self, context, query, c_mask, q_mask):
        score = self.trilinear_attention(context, query)
        score_ = nn.Softmax(dim=2)(mask_logits(score, q_mask.unsqueeze(1)))
        score_t = nn.Softmax(dim=1)(mask_logits(score, c_mask.unsqueeze(2)))
        score_t = score_t.transpose(1, 2)
        c2q = torch.matmul(score_, query)
        q2c = torch.matmul(torch.matmul(score_, score_t), context)
        output = torch.cat([context, c2q, torch.mul(context, c2q), torch.mul(context, q2c)], dim=2)
        output = self.cqa_linear(output)
        return output * c_mask.to(dtype=output.dtype).unsqueeze(-1)

    def trilinear_attention(self, context, query):
        _, c_seq_len, _ = context.shape
        _, q_seq_len, _ = query.shape
        context = self.dropout(context)
        query = self.dropout(query)
        subres0 = torch.matmul(context, self.w4C).expand([-1, -1, q_seq_len])
        subres1 = torch.matmul(query, self.w4Q).transpose(1, 2).expand([-1, c_seq_len, -1])
        subres2 = torch.matmul(context * self.w4mlu, query.transpose(1, 2))
        return subres0 + subres1 + subres2


class SelfAttention(nn.Module):
    """Note: FrontDoorEncoder.self_attn1 is unused in baseline fusion; mask fix is code hygiene only."""

    def __init__(self, hidden_size, num_heads=8, dropout=0.1):
        super(SelfAttention, self).__init__()
        self.num_heads = num_heads
        self.hidden_size = hidden_size
        self.head_dim = hidden_size // num_heads
        self.query = nn.Linear(hidden_size, hidden_size)
        self.key = nn.Linear(hidden_size, hidden_size)
        self.value = nn.Linear(hidden_size, hidden_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, attention_mask=None):
        batch_size, seq_len, hidden_size = x.size()
        Q = self.query(x).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.key(x).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.value(x).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.head_dim ** 0.5)
        if attention_mask is not None:
            key_mask = attention_mask.unsqueeze(1).unsqueeze(2)
            fill_val = -1e4 if scores.dtype == torch.float16 else -1e9
            scores = scores.masked_fill(key_mask == 0, fill_val)
        attention_weights = self.dropout(F.softmax(scores, dim=-1))
        out = torch.matmul(attention_weights, V).transpose(1, 2).contiguous().view(batch_size, seq_len, hidden_size)
        return out


class CrossAttention(nn.Module):
    def __init__(self, hidden_size, num_heads=8, dropout=0.1):
        super(CrossAttention, self).__init__()
        self.num_heads = num_heads
        self.hidden_size = hidden_size
        self.head_dim = hidden_size // num_heads
        self.query = nn.Linear(hidden_size, hidden_size)
        self.key = nn.Linear(hidden_size, hidden_size)
        self.value = nn.Linear(hidden_size, hidden_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, hidden_states, encoder_hidden_states, attention_mask=None):
        batch_size, seq_len, hidden_size = hidden_states.size()
        Q = self.query(hidden_states).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.key(encoder_hidden_states).view(1, -1, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.value(encoder_hidden_states).view(1, -1, self.num_heads, self.head_dim).transpose(1, 2)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.head_dim ** 0.5)
        attention_weights = self.dropout(F.softmax(scores, dim=-1))
        out = torch.matmul(attention_weights, V).transpose(1, 2).contiguous().view(batch_size, seq_len, hidden_size)
        return out


class FeatureFusion(nn.Module):
    def __init__(self, hidden_size):
        super(FeatureFusion, self).__init__()
        self.aug_linear = nn.Linear(hidden_size, 1)
        self.ori_linear = nn.Linear(hidden_size, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, local_feats, fused_feats):
        aug_weight = self.sigmoid(self.aug_linear(fused_feats) + self.ori_linear(local_feats))
        return torch.mul(aug_weight, fused_feats) + torch.mul((1 - aug_weight), local_feats)


class FrontDoorEncoder(nn.Module):
    def __init__(self, hidden_size, num_heads=1, dropout=0.1):
        super(FrontDoorEncoder, self).__init__()
        assert hidden_size % num_heads == 0
        self.self_attn1 = SelfAttention(hidden_size, num_heads, dropout)
        self.cross_attn2 = CrossAttention(hidden_size, num_heads, dropout)
        self.ln = nn.LayerNorm(hidden_size)
        self.fusion = FeatureFusion(hidden_size)

    def forward(self, local_feats, mean_pool_feats, local_masks=None):
        _ = self.self_attn1(local_feats, attention_mask=local_masks)
        local_mean_cross_attn = self.cross_attn2(
            hidden_states=local_feats,
            encoder_hidden_states=mean_pool_feats,
            attention_mask=local_masks,
        )
        out_feats = self.ln(self.fusion(local_feats, local_mean_cross_attn))
        if local_masks is not None:
            out_feats = out_feats * local_masks.to(dtype=out_feats.dtype).unsqueeze(-1)
        return out_feats


@MODELS.register()
class CausalAdapter(nn.Module):
    def __init__(
        self,
        dim_q,
        dim_v,
        hidden_dims,
        dropout=0.5,
        use_tef=True,
        pos_cfg=None,
        tem_cfg=None,
        video_cluster_path_list=None,
        query_cluster_path=None,
        num_clusters=256,
    ):
        super(CausalAdapter, self).__init__()
        self.video_map = nn.Sequential(
            nn.LayerNorm((dim_v + 2) if use_tef else dim_v),
            nn.Dropout(dropout),
            nn.Linear((dim_v + 2) if use_tef else dim_v, hidden_dims),
            nn.ReLU(inplace=True),
            nn.LayerNorm(hidden_dims),
            nn.Dropout(dropout),
            nn.Linear(hidden_dims, hidden_dims),
        )
        self.query_map = nn.Sequential(
            nn.LayerNorm(dim_q),
            nn.Dropout(dropout),
            nn.Linear(dim_q, hidden_dims),
            nn.ReLU(inplace=True),
            nn.LayerNorm(hidden_dims),
            nn.Dropout(dropout),
            nn.Linear(hidden_dims, hidden_dims),
        )
        self.pos = build_model(pos_cfg, dims=hidden_dims)
        self.tem = build_model(tem_cfg, dims=hidden_dims)
        self.dim_v = dim_v
        self.dim_q = dim_q
        self.hidden_dims = hidden_dims
        self.dropout = dropout
        self.use_tef = use_tef

        if video_cluster_path_list is not None and len(video_cluster_path_list) > 0:
            loaded_video_clusters = []
            for video_cluster_path in video_cluster_path_list:
                assert os.path.exists(video_cluster_path), f"Missing video cluster: {video_cluster_path}"
                npz_obj = np.load(video_cluster_path)
                arr = npz_obj["mean_pool_c"] if "mean_pool_c" in npz_obj else npz_obj
                loaded_video_clusters.append(torch.from_numpy(arr).float().unsqueeze(0))
            video_cluster_init = torch.cat(loaded_video_clusters, dim=-1)
        else:
            video_cluster_init = torch.randn(1, num_clusters, self.dim_v)
            nn.init.xavier_uniform_(video_cluster_init)
        video_cluster_in_dim = video_cluster_init.shape[-1]

        if query_cluster_path is not None and os.path.exists(query_cluster_path):
            query_npz = np.load(query_cluster_path)
            q_arr = query_npz["mean_pool_c"] if "mean_pool_c" in query_npz else query_npz
            query_cluster_init = torch.from_numpy(q_arr).float().unsqueeze(0)
        else:
            query_cluster_init = torch.randn(1, num_clusters, self.dim_q)
            nn.init.xavier_uniform_(query_cluster_init)
        query_cluster_in_dim = query_cluster_init.shape[-1]

        self.video_map_cluster_mean = nn.Sequential(
            nn.LayerNorm(video_cluster_in_dim),
            nn.Dropout(dropout),
            nn.Linear(video_cluster_in_dim, hidden_dims),
            nn.ReLU(inplace=True),
            nn.LayerNorm(hidden_dims),
            nn.Dropout(dropout),
            nn.Linear(hidden_dims, hidden_dims),
        )
        self.query_map_cluster_mean = nn.Sequential(
            nn.LayerNorm(query_cluster_in_dim),
            nn.Dropout(dropout),
            nn.Linear(query_cluster_in_dim, hidden_dims),
            nn.ReLU(inplace=True),
            nn.LayerNorm(hidden_dims),
            nn.Dropout(dropout),
            nn.Linear(hidden_dims, hidden_dims),
        )

        with torch.no_grad():
            video_memory_init = self.video_map_cluster_mean(video_cluster_init)
            query_memory_init = self.query_map_cluster_mean(query_cluster_init)
        self.register_buffer("video_memory", video_memory_init)
        self.register_buffer("query_memory", query_memory_init)

        self.video_front_door_encoder = FrontDoorEncoder(hidden_size=hidden_dims, num_heads=8, dropout=0.1)
        self.query_front_door_encoder = FrontDoorEncoder(hidden_size=hidden_dims, num_heads=8, dropout=0.1)
        self.cq_attention = CQAttention(dim=hidden_dims, drop_rate=dropout)

    def forward(self, video_emb, query_emb, video_msk, query_msk, mode=None, return_prefusion=False):
        _, t, _ = video_emb.size()
        v_m = video_msk.to(dtype=video_emb.dtype).unsqueeze(-1)  # [B, T, 1]
        q_m = query_msk.to(dtype=query_emb.dtype).unsqueeze(-1)  # [B, Lq, 1]
        video_emb1 = (video_emb * v_m).clone()

        if self.use_tef:
            # Batch-padding invariant TEF: divide strictly by each video's own valid length and zero invalid frames.
            v_len = video_msk.sum(dim=1, keepdim=True).to(dtype=video_emb.dtype).clamp(min=1.0)  # [B, 1]
            idx = torch.arange(0, t, device=video_emb.device, dtype=video_emb.dtype).unsqueeze(0)  # [1, T]
            tef_s = idx / v_len
            tef_e = (idx + 1.0) / v_len
            tef = torch.stack((tef_s, tef_e), dim=-1) * v_m
            video_emb = torch.cat((video_emb * v_m, tef), dim=-1)
        else:
            video_emb = video_emb * v_m

        v_emb = self.video_map(video_emb) * v_m
        q_emb = self.query_map(query_emb * q_m) * q_m

        pooled_v = masked_mean_pool(video_emb1, video_msk)
        pooled_q = masked_mean_pool(query_emb, query_msk)
        pooled_v_mapped = self.video_map_cluster_mean(pooled_v)
        pooled_q_mapped = self.query_map_cluster_mean(pooled_q)

        if mode == "train" and self.training:
            with torch.no_grad():
                v_memory = self.video_memory.squeeze(0)
                v_sim = torch.matmul(F.normalize(pooled_v_mapped, p=2, dim=1), F.normalize(v_memory, p=2, dim=1).T)
                v_max_sim_idx = torch.argmax(v_sim, dim=1)
                for i, idx_m in enumerate(v_max_sim_idx):
                    v_memory[idx_m] = (v_memory[idx_m] + pooled_v_mapped[i]) / 2.0
                self.video_memory = v_memory.unsqueeze(0)

                q_memory = self.query_memory.squeeze(0)
                q_sim = torch.matmul(F.normalize(pooled_q_mapped, p=2, dim=1), F.normalize(q_memory, p=2, dim=1).T)
                q_max_sim_idx = torch.argmax(q_sim, dim=1)
                for i, idx_m in enumerate(q_max_sim_idx):
                    q_memory[idx_m] = (q_memory[idx_m] + pooled_q_mapped[i]) / 2.0
                self.query_memory = q_memory.unsqueeze(0)

        # Single-modal features strictly BEFORE cross-modal fusion (explicitly zero-masked on padded frames)
        v_pre = self.video_front_door_encoder(v_emb, self.video_memory, video_msk)
        q_pre = self.query_front_door_encoder(q_emb, self.query_memory, query_msk)

        fused_features = self.cq_attention(v_pre, q_pre, c_mask=video_msk, q_mask=query_msk)
        # Pass video_msk to PositionalEncoding so normalize=True divides by per-video valid length, not batch T.
        v_pe = self.pos(fused_features, mask=video_msk) * v_m
        v_fused = self.tem(fused_features, q_pre, q_pe=v_pe, q_mask=video_msk, k_mask=query_msk) * v_m

        if return_prefusion:
            return v_fused, q_pre, v_pre, q_pre
        return v_fused, q_pre
