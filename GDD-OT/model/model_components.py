import math
from contextlib import nullcontext
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.layers import trunc_normal_


def _fp32_autocast_guard(tensor: torch.Tensor):
    """在开启 AMP 混合精度训练时强制退出 autocast 以保证前缀和/BCE/IoU 处于 FP32。"""
    if not tensor.is_cuda:
        return nullcontext()
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast("cuda", enabled=False)
    return torch.cuda.amp.autocast(enabled=False)


def mask_logits(inputs, mask, mask_value=-1e30):
    mask = mask.type(torch.float32)
    # print(mask.shape)
    return inputs + (1.0 - mask) * mask_value

def onehot(indexes, N=None):
    """
    Creates a one-representation of indexes with N possible entries
    if N is not specified, it will suit the maximum index appearing.
    indexes is a long-tensor of indexes
    """
    if N is None:
        N = indexes.max() + 1
    sz = list(indexes.size())
    output = indexes.new().long().resize_(*sz, N).zero_()
    output.scatter_(-1, indexes.unsqueeze(-1), 1)
    return output

######################################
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
        score = self.trilinear_attention(context, query)  # (batch_size, c_seq_len, q_seq_len)
        score_ = nn.Softmax(dim=2)(mask_logits(score, q_mask.unsqueeze(1)))  # (batch_size, c_seq_len, q_seq_len)
        score_t = nn.Softmax(dim=1)(mask_logits(score, c_mask.unsqueeze(2)))  # (batch_size, c_seq_len, q_seq_len)
        score_t = score_t.transpose(1, 2)  # (batch_size, q_seq_len, c_seq_len)
        c2q = torch.matmul(score_, query)  # (batch_size, c_seq_len, dim)
        q2c = torch.matmul(torch.matmul(score_, score_t), context)  # (batch_size, c_seq_len, dim)
        output = torch.cat([context, c2q, torch.mul(context, c2q), torch.mul(context, q2c)], dim=2)
        output = self.cqa_linear(output)  # (batch_size, c_seq_len, dim)
        return output

    def trilinear_attention(self, context, query):
        batch_size, c_seq_len, dim = context.shape
        batch_size, q_seq_len, dim = query.shape
        context = self.dropout(context)
        query = self.dropout(query)
        subres0 = torch.matmul(context, self.w4C).expand([-1, -1, q_seq_len])  # (batch_size, c_seq_len, q_seq_len)
        subres1 = torch.matmul(query, self.w4Q).transpose(1, 2).expand([-1, c_seq_len, -1])
        subres2 = torch.matmul(context * self.w4mlu, query.transpose(1, 2))
        res = subres0 + subres1 + subres2  # (batch_size, c_seq_len, q_seq_len)
        return res

#####################################
class VisualProjection(nn.Module):
    def __init__(self, visual_dim, dim, drop_rate=0.0):
        super(VisualProjection, self).__init__()
        self.drop = nn.Dropout(p=drop_rate)
        self.linear = Conv1D(in_dim=visual_dim, out_dim=dim, kernel_size=1, stride=1, bias=True, padding=0)

    def forward(self, visual_features):
        # the input visual feature with shape (batch_size, seq_len, visual_dim)
        visual_features = self.drop(visual_features)
        output = self.linear(visual_features)  # (batch_size, seq_len, dim)
        return output

#####################################
class Conv1D(nn.Module):
    def __init__(self, in_dim, out_dim, kernel_size=1, stride=1, padding=0, bias=True):
        super(Conv1D, self).__init__()
        self.conv1d = nn.Conv1d(in_channels=in_dim, out_channels=out_dim, kernel_size=kernel_size, padding=padding,
                                stride=stride, bias=bias)

    def forward(self, x):
        # suppose all the input with shape (batch_size, seq_len, dim)
        x = x.transpose(1, 2)  # (batch_size, dim, seq_len)
        x = self.conv1d(x)
        return x.transpose(1, 2)  # (batch_size, seq_len, dim)

#####################################
class QueryEncoder(nn.Module):
    '''
    对query text进行encoder
    '''
    def __init__(self, num_words, num_chars, word_dim, char_dim, drop_rate, out_dim, word_vectors=None):
        super(QueryEncoder, self).__init__()
        self.word_emb = WordEmbedding(num_words, word_dim, drop_rate, word_vectors=word_vectors)
        self.char_emb = CharacterEmbedding(num_chars, char_dim, drop_rate)
        # output linear layer
        self.linear = Conv1D(in_dim = word_dim + 100, out_dim=out_dim, kernel_size=1, stride=1, padding=0, bias=True)

    def forward(self, word_ids, char_ids):
        word_emb = self.word_emb(word_ids)  # (batch_size, w_seq_len, word_dim)
        char_emb = self.char_emb(char_ids)  # (batch_size, w_seq_len, 100)
        emb = torch.cat([word_emb, char_emb], dim=2)  # (batch_size, w_seq_len, word_dim + 100)
        emb = self.linear(emb)  # (batch_size, w_seq_len, dim)
        return emb
    
#####################################
class WordEmbedding(nn.Module):
    def __init__(self, num_words, word_dim, drop_rate, word_vectors=None):
        super(WordEmbedding, self).__init__()
        self.is_pretrained = False if word_vectors is None else True # TRUE
        if self.is_pretrained:
            self.pad_vec = nn.Parameter(torch.zeros(size=(1, word_dim), dtype=torch.float32), requires_grad=False)
            unk_vec = torch.empty(size=(1, word_dim), requires_grad=True, dtype=torch.float32)
            nn.init.xavier_uniform_(unk_vec)
            self.unk_vec = nn.Parameter(unk_vec, requires_grad=True)
            self.glove_vec = nn.Parameter(torch.tensor(word_vectors, dtype=torch.float32), requires_grad=False)
        else:
            self.word_emb = nn.Embedding(num_words, word_dim, padding_idx=0)
        self.dropout = nn.Dropout(p=drop_rate)

    def forward(self, word_ids):
        if self.is_pretrained:
            word_emb = F.embedding(word_ids, torch.cat([self.pad_vec, self.unk_vec, self.glove_vec], dim=0),
                                   padding_idx=0)
        else:
            word_emb = self.word_emb(word_ids)
        return self.dropout(word_emb)
    
#####################################
class CharacterEmbedding(nn.Module):
    def __init__(self, num_chars, char_dim, drop_rate):
        super(CharacterEmbedding, self).__init__()
        self.char_emb = nn.Embedding(num_chars, char_dim, padding_idx=0)
        kernels, channels = [1, 2, 3, 4], [10, 20, 30, 40]
        self.char_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_channels=char_dim, out_channels=channel, kernel_size=(1, kernel), stride=(1, 1), padding=0,
                          bias=True),
                nn.ReLU()
            ) for kernel, channel in zip(kernels, channels)
        ])
        self.dropout = nn.Dropout(p=drop_rate)

    def forward(self, char_ids):
        char_emb = self.char_emb(char_ids)  # (batch_size, w_seq_len, c_seq_len, char_dim)
        char_emb = self.dropout(char_emb)
        char_emb = char_emb.permute(0, 3, 1, 2)  # (batch_size, char_dim, w_seq_len, c_seq_len)
        char_outputs = []
        for conv_layer in self.char_convs:
            output = conv_layer(char_emb)
            output, _ = torch.max(output, dim=3, keepdim=False)  # reduce max (batch_size, channel, w_seq_len)
            char_outputs.append(output)
        char_output = torch.cat(char_outputs, dim=1)  # (batch_size, sum(channels), w_seq_len)
        return char_output.permute(0, 2, 1)  # (batch_size, w_seq_len, sum(channels))


#####################################
class DynamicRNN(nn.Module):
    def __init__(self, dim, bidirectional=False):
        super(DynamicRNN, self).__init__()
        self.bidirectional = bool(bidirectional)
        if self.bidirectional:
            if dim % 2 != 0:
                raise ValueError(f"DynamicRNN(bidirectional=True) requires even dim, got {dim}")
            self.lstm = nn.LSTM(
                input_size=dim,
                hidden_size=dim // 2,
                num_layers=1,
                bias=True,
                batch_first=True,
                bidirectional=True,
            )
        else:
            self.lstm = nn.LSTM(
                input_size=dim,
                hidden_size=dim,
                num_layers=1,
                bias=True,
                batch_first=True,
                bidirectional=False,
            )

    def forward(self, x, mask):
        '''
        x(B, L, C)
        mask(B, L)
        '''
        if self.bidirectional:
            B, L, _ = x.shape
            mask_b = mask > 0.5
            lengths = mask_b.sum(dim=1).long().clamp(min=1).cpu()
            packed = nn.utils.rnn.pack_padded_sequence(
                x, lengths, batch_first=True, enforce_sorted=False
            )
            packed_out, _ = self.lstm(packed)
            out, _ = nn.utils.rnn.pad_packed_sequence(
                packed_out, batch_first=True, total_length=L
            )
            out = out * mask_b.to(dtype=out.dtype).unsqueeze(2)
            return out

        out, _ = self.lstm(x)  # (bsz, seq_len, dim)
        mask = mask.type(torch.float32)
        mask = mask.unsqueeze(2)
        out = out * mask
        return out


######################################
class TrainablePositionalEncoding(nn.Module):
    """Construct the embeddings from word, position and token_type embeddings."""
    def __init__(self, max_position_embeddings, hidden_size, dropout=0.1):
        super(TrainablePositionalEncoding, self).__init__()
        self.position_embeddings = nn.Embedding(max_position_embeddings, hidden_size)
        self.LayerNorm = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, input_feat):
        bsz, seq_length = input_feat.shape[:2]
        position_ids = torch.arange(seq_length, dtype=torch.long, device=input_feat.device)
        position_ids = position_ids.unsqueeze(0).repeat(bsz, 1)  # (N, L)
        position_embeddings = self.position_embeddings(position_ids)
        embeddings = self.LayerNorm(input_feat + position_embeddings)
        embeddings = self.dropout(embeddings)
        return embeddings

    def add_position_emb(self, input_feat):
        bsz, seq_length = input_feat.shape[:2]
        position_ids = torch.arange(seq_length, dtype=torch.long, device=input_feat.device)
        position_ids = position_ids.unsqueeze(0).repeat(bsz, 1)  # (N, L)
        position_embeddings = self.position_embeddings(position_ids)
        return input_feat + position_embeddings

#####################################
class WeightedPool(nn.Module):
    def __init__(self, dim):
        super(WeightedPool, self).__init__()
        weight = torch.empty(dim, 1)
        nn.init.xavier_uniform_(weight)
        self.weight = nn.Parameter(weight, requires_grad=True)

    def forward(self, x, mask, return_weights=False):
        alpha = torch.tensordot(x, self.weight, dims=1)  # shape = (batch_size, seq_length, 1)
        alpha = mask_logits(alpha, mask=mask.unsqueeze(2))
        alphas = nn.Softmax(dim=1)(alpha)
        pooled_x = torch.matmul(x.transpose(1, 2), alphas)  # (batch_size, dim, 1)
        pooled_x = pooled_x.squeeze(2)
        if return_weights:
            return pooled_x, alphas.squeeze(-1)
        return pooled_x
    
    
#####################################
class FusionModule(nn.Module):
    def __init__(self, dim):
        super(FusionModule, self).__init__()
        self.fc1 = nn.Linear(dim * 2, dim)
        self.fc2 = nn.Linear(dim * 2, dim)

        self.fc3 = nn.Linear(dim, 1)
        self.fc4 = nn.Linear(dim, 1)
        self.sigmoid = nn.Sigmoid()
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, video_features, sentence_feature, v_mask, return_logits=False, return_raw_logits2=False):
        sentence_feature = sentence_feature[:,None,:] #[B,1,C]
        sentence_feature = sentence_feature.expand_as(video_features) #[B,L,C]
        fusion_feature = torch.cat([video_features,sentence_feature],dim=-1)
        v_s_concat_1 = self.fc1(fusion_feature) # B,L,C

        raw_logits2 = self.fc3(v_s_concat_1).squeeze(2)   # B,L
        logits2 = mask_logits(raw_logits2, v_mask)
        scores2 = self.sigmoid(logits2)
        
        v_s_concat_2 = self.fc2(fusion_feature) # B,L,C
        
        raw_logits3 = self.fc4(v_s_concat_2).squeeze(2)   # B,L
        logits3 = mask_logits(raw_logits3, v_mask)
        
        scores3 = self.softmax(logits3)
        if return_logits and return_raw_logits2:
            return scores2, scores3, raw_logits3, raw_logits2
        if return_logits:
            return scores2, scores3, raw_logits3
        if return_raw_logits2:
            return scores2, scores3, raw_logits2
        return scores2, scores3


#####################################
class ForegroundSigmoidBranch(nn.Module):
    """单独嵌入模块一 (GDD-OT) 时使用：仅保留原 FusionModule 的帧级 Sigmoid 前景分支，
    原无约束 Softmax 视频池化分支 (fc2 -> fc4 -> scores3) 由 GDD-OT 的 m_aca 完全接管。"""
    def __init__(self, dim):
        super(ForegroundSigmoidBranch, self).__init__()
        self.fc1 = nn.Linear(dim * 2, dim)
        self.fc3 = nn.Linear(dim, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, video_features, sentence_feature, v_mask, return_raw_logits2=False):
        sentence_feature = sentence_feature[:, None, :].expand_as(video_features)
        fusion_feature = torch.cat([video_features, sentence_feature], dim=-1)
        raw_logits2 = self.fc3(self.fc1(fusion_feature)).squeeze(2)
        logits2 = mask_logits(raw_logits2, v_mask)
        scores2 = self.sigmoid(logits2)
        if return_raw_logits2:
            return scores2, raw_logits2
        return scores2

#####################################
class DepthwiseSeparableConvBlock(nn.Module):
    def __init__(self, dim, kernel_size, drop_rate, num_layers=4):
        super(DepthwiseSeparableConvBlock, self).__init__()
        self.depthwise_separable_conv = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(in_channels=dim, out_channels=dim, kernel_size=kernel_size, groups=dim,
                          padding=kernel_size // 2, bias=False),
                nn.Conv1d(in_channels=dim, out_channels=dim, kernel_size=1, padding=0, bias=True),
                nn.ReLU(),
            ) for _ in range(num_layers)])
        self.layer_norms = nn.ModuleList([nn.LayerNorm(dim, eps=1e-6) for _ in range(num_layers)])
        self.dropout = nn.Dropout(p=drop_rate)

    def forward(self, x):
        output = x  # (batch_size, seq_len, dim)
        for idx, conv_layer in enumerate(self.depthwise_separable_conv):
            residual = output
            output = self.layer_norms[idx](output)  # (batch_size, seq_len, dim)
            output = output.transpose(1, 2)  # (batch_size, dim, seq_len)
            output = conv_layer(output)
            output = self.dropout(output)
            output = output.transpose(1, 2) + residual  # (batch_size, seq_len, dim)
        return output

#####################################
class MultiHeadAttentionBlock(nn.Module):
    def __init__(self, dim, num_heads, drop_rate):
        super(MultiHeadAttentionBlock, self).__init__()
        assert dim % num_heads == 0, 'The channels (%d) is not a multiple of attention heads (%d)' % (dim, num_heads)
        self.head_size, self.num_heads, self.dim = int(dim / num_heads), num_heads, dim
        self.dropout = nn.Dropout(p=drop_rate)
        self.query = Conv1D(in_dim=dim, out_dim=dim, kernel_size=1, stride=1, padding=0, bias=True)
        self.key = Conv1D(in_dim=dim, out_dim=dim, kernel_size=1, stride=1, padding=0, bias=True)
        self.value = Conv1D(in_dim=dim, out_dim=dim, kernel_size=1, stride=1, padding=0, bias=True)
        self.layer_norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.layer_norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.out_layer = Conv1D(in_dim=dim, out_dim=dim, kernel_size=1, stride=1, padding=0, bias=True)

    def transpose_for_scores(self, x):
        new_x_shape = x.size()[:-1] + (self.num_heads, self.head_size)
        x = x.view(*new_x_shape)
        return x.permute(0, 2, 1, 3)  # (batch_size, num_heads, w_seq_len, head_size)

    @staticmethod
    def combine_last_two_dim(x):
        old_shape = list(x.size())
        new_shape = old_shape[:-2] + [old_shape[-2] * old_shape[-1]]
        return x.reshape(shape=new_shape)

    def forward(self, x, mask=None):
        output = self.layer_norm1(x)  # (batch_size, seq_len, dim)
        output = self.dropout(output)
        # multi-head attention layer
        query = self.transpose_for_scores(self.query(output))  # (batch_size, num_heads, seq_len, head_size)
        key = self.transpose_for_scores(self.key(output))
        value = self.transpose_for_scores(self.value(output))
        attention_scores = torch.matmul(query, key.transpose(-1, -2))  # (batch_size, num_heads, seq_len, seq_len)
        attention_scores = attention_scores / math.sqrt(self.head_size)
        if mask is not None:  # masking
            mask = mask.unsqueeze(1).unsqueeze(2)  # (batch_size, 1, 1, seq_len)
            attention_scores = mask_logits(attention_scores, mask)
        attention_probs = nn.Softmax(dim=-1)(attention_scores)  # (batch_size, num_heads, seq_len, seq_len)
        attention_probs = self.dropout(attention_probs)
        value = torch.matmul(attention_probs, value)  # (batch_size, num_heads, seq_len, head_size)
        value = self.combine_last_two_dim(value.permute(0, 2, 1, 3))  # (batch_size, seq_len, dim)
        # intermediate layer
        output = self.dropout(value)
        residual = output + x
        output = self.layer_norm2(residual)
        output = self.dropout(output)
        output = self.out_layer(output)
        output = self.dropout(output) + residual
        return output

#####################################
class FeatureEncoder(nn.Module):
    def __init__(self, dim, num_heads, kernel_size=7, num_layers=4, drop_rate=0.0):
        super(FeatureEncoder, self).__init__()
        self.conv_block = DepthwiseSeparableConvBlock(dim=dim, kernel_size=kernel_size, drop_rate=drop_rate,
                                                      num_layers=num_layers)
        self.attention_block = MultiHeadAttentionBlock(dim=dim, num_heads=num_heads, drop_rate=drop_rate)

    def forward(self, x, mask=None):
        features = self.conv_block(x)  # (batch_size, seq_len, dim)
        # print(mask.shape)
        features = self.attention_block(features, mask=mask)  # (batch_size, seq_len, dim)
        return features

        
#####################################
class BCE_loss(nn.Module):
    def __init__(self, reduction='mean'):
        super(BCE_loss, self).__init__()
        self.reduction = reduction
        self.sigmoid = nn.Sigmoid()
        self.bce_loss_func = torch.nn.BCELoss(reduction='none')
    def forward(self,score_logits ,label, sigmoid = True, weight = None):
        '''
        score_logits:[B] 
        label:[B]
        '''
        # print(score_logits.shape)
        # print(label.shape)
        weights = torch.where(label == 1.0, label, label + weight) if weight is not None else None
        loss = self.bce_loss_func(self.sigmoid(score_logits),label) if sigmoid else self.bce_loss_func(score_logits,label)
        loss_mean = torch.mean(loss*weights) if weight is not None else torch.mean(loss)
        return loss_mean
    

#####################################
class Back_forward_ground_loss(nn.Module):
    def __init__(self, reduction='mean'):
        super(Back_forward_ground_loss, self).__init__()
        self.reduction = reduction
        self.bce_loss_func = torch.nn.BCELoss(reduction='none')
    def forward(self, scores, labels, v_mask, topk = None, weight = 2.0):
        if topk != None:
            weight_hot = torch.zeros_like(labels, device=labels.device)
            # _, index = torch.max(scores, dim=1)
            _, indexs = torch.topk(scores, dim=1,k=topk)
            # weights_max = torch.scatter(weight_hot,1,index.unsqueeze(1), 50.)
            weights_max = torch.scatter(weight_hot,1,indexs, 10.)
            # print(indexs)
            # print(weights_max)
            weights = torch.where(labels == 0.0, labels + 1.0, weight * labels) + weights_max
        else:
            weights = torch.where(labels == 0.0, labels + 1.0, weight * labels)
        loss_per_location = self.bce_loss_func(scores, labels) # B,L
        loss_per_location = loss_per_location * weights #B,L
        loss_per_location_mask = loss_per_location * v_mask #B L
        loss_all_location = torch.sum(loss_per_location_mask,dim=1) #B
        v_len = torch.sum(v_mask,dim=1) # B
        loss_all_batch = loss_all_location / v_len
        if self.reduction == "mean":
            return  torch.mean(loss_all_batch)
        else:
            return loss_all_batch


#####################################
# GDD-OT v2 新增底层组件
#####################################
class BalancedForegroundBCELoss(nn.Module):
    """
    GDD-OT v2 第 5.3 节平衡帧级前景 BCEWithLogits 损失：
      - 仅计算有效帧 (v_mask > 0.5)
      - 正例内部 FG/BG 分别求均值后等权合并；若全片前景（无 BG）则仅取 FG
      - 负例仅在有效帧上求均值（目标全 0）
      - 正负视频 1:1 等权平均
    """

    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = float(eps)

    def forward(
        self,
        pos_logits2: torch.Tensor,
        pos_h_labels: torch.Tensor,
        pos_v_mask: torch.Tensor,
        neg_logits2: torch.Tensor,
        neg_v_mask: torch.Tensor,
        neg_weights: torch.Tensor = None,
    ) -> torch.Tensor:
        with _fp32_autocast_guard(pos_logits2):
            pos_v = (pos_v_mask > 0.5).float()
            pos_tgt = (pos_h_labels > 0.5).float()
            fg_mask = pos_tgt * pos_v
            bg_mask = (1.0 - pos_tgt) * pos_v

            fg_count = fg_mask.sum(dim=1)
            bg_count = bg_mask.sum(dim=1)

            pos_bce = F.binary_cross_entropy_with_logits(
                pos_logits2.float(), pos_tgt, reduction="none"
            )
            fg_mean = (pos_bce * fg_mask).sum(dim=1) / fg_count.clamp(min=1.0)
            bg_mean = (pos_bce * bg_mask).sum(dim=1) / bg_count.clamp(min=1.0)

            has_fg = fg_count > 0.5
            has_bg = bg_count > 0.5
            both = has_fg & has_bg
            loss_pos_per_sample = torch.where(
                both,
                0.5 * (fg_mean + bg_mean),
                torch.where(has_fg, fg_mean, torch.where(has_bg, bg_mean, torch.zeros_like(fg_mean))),
            )
            valid_pos = (has_fg | has_bg).float()
            loss_pos = (loss_pos_per_sample * valid_pos).sum() / valid_pos.sum().clamp(min=1.0)

            neg_v = (neg_v_mask > 0.5).float()
            neg_tgt = torch.zeros_like(neg_logits2, dtype=torch.float32)
            neg_bce = F.binary_cross_entropy_with_logits(
                neg_logits2.float(), neg_tgt, reduction="none"
            )
            neg_count = neg_v.sum(dim=1)
            loss_neg_per_sample = (neg_bce * neg_v).sum(dim=1) / neg_count.clamp(min=1.0)

            valid_neg = (neg_count > 0.5).float()
            if neg_weights is not None:
                w = neg_weights.float().clamp(min=0.0) * valid_neg
                w_sum = w.sum()
                if w_sum > 0.0:
                    loss_neg = (loss_neg_per_sample * w).sum() / w_sum
                else:
                    loss_neg = loss_neg_per_sample.sum() * 0.0
            else:
                loss_neg = (loss_neg_per_sample * valid_neg).sum() / valid_neg.sum().clamp(min=1.0)

            return 0.5 * (loss_pos + loss_neg)


class IntervalEvidenceScorer(nn.Module):
    """
    GDD-OT v2 第 4.1 / 4.4 节分块前缀和连续区间核验评分器：
      - 输入已剥离 token-0 的真实帧序列 T (B, Lv, Lq), c (B, Lq), m (B, Lv), v_mask (B, Lv)
      - FP32 下对 T 与 sqrt(m) 做左补零前缀和，按起点分块计算所有合法闭区间 0 <= s <= e < n
      - 计算 x_j(I), M_I, C(I), B(I), E(I), C_V, R(I) = E(I) - (l/n)*C_V
      - 支持单因素消融 (ablate_semantic_cov, ablate_temporal_cov, ablate_smooth_sqrt) 与 A3 过载扣罚
    """

    def __init__(
        self,
        smooth_eps: float = 1e-12,
        ablate_smooth_sqrt: bool = False,
        ablate_semantic_cov: bool = False,
        ablate_temporal_cov: bool = False,
        posthoc_penalty_eta: float = 1.0,
        chunk_size: int = 64,
    ):
        super().__init__()
        self.smooth_eps = float(smooth_eps)
        self.ablate_smooth_sqrt = bool(ablate_smooth_sqrt)
        self.ablate_semantic_cov = bool(ablate_semantic_cov)
        self.ablate_temporal_cov = bool(ablate_temporal_cov)
        self.posthoc_penalty_eta = float(posthoc_penalty_eta)
        self.chunk_size = max(1, int(chunk_size))
        self._grid_cache = {}

    def _safe_sqrt(self, x: torch.Tensor) -> torch.Tensor:
        x_nonneg = x.clamp(min=0.0)
        if not self.ablate_smooth_sqrt and self.smooth_eps > 0.0:
            return torch.sqrt(x_nonneg + self.smooth_eps) - math.sqrt(self.smooth_eps)
        return torch.where(
            x_nonneg > 1e-12,
            torch.sqrt(x_nonneg.clamp(min=1e-12)),
            torch.zeros_like(x_nonneg),
        )

    def forward(
        self,
        T: torch.Tensor,
        c: torch.Tensor,
        m: torch.Tensor,
        v_mask: torch.Tensor,
        posthoc_overload_t: torch.Tensor = None,
        ot_mode: str = "dynamic_ot",
        check_empty: bool = True,
    ):
        if T.dim() != 3:
            raise ValueError(f"IntervalEvidenceScorer expects 3D T, got {tuple(T.shape)}")
        B, Lv, Lq = T.shape
        if Lv == 0:
            raise ValueError("IntervalEvidenceScorer received Lv=0")
        if m.shape[:2] != (B, Lv) or v_mask.shape[:2] != (B, Lv) or c.shape[:2] != (B, Lq):
            raise ValueError(
                f"IntervalEvidenceScorer shape mismatch: T={tuple(T.shape)}, c={tuple(c.shape)}, "
                f"m={tuple(m.shape)}, v_mask={tuple(v_mask.shape)}"
            )

        with _fp32_autocast_guard(T):
            device = T.device
            v_mask_b = v_mask > 0.5
            v_mask_f = v_mask_b.float()
            n_v = v_mask_f.sum(dim=1)
            if check_empty and (n_v < 0.5).any():
                raise ValueError("IntervalEvidenceScorer received empty video in batch")
            n_v = n_v.clamp(min=1.0)

            T_f = T.float().clamp(min=0.0) * v_mask_f.unsqueeze(2)
            c_f = c.float().clamp(min=0.0)
            m_f = m.float().clamp(min=0.0) * v_mask_f

            # 左补零前缀和
            prefix_T = torch.cat(
                [torch.zeros((B, 1, Lq), dtype=torch.float32, device=device), torch.cumsum(T_f, dim=1)],
                dim=1,
            )  # (B, Lv + 1, Lq)

            sqrt_m = self._safe_sqrt(m_f) * v_mask_f
            prefix_sqrt_m = torch.cat(
                [torch.zeros((B, 1), dtype=torch.float32, device=device), torch.cumsum(sqrt_m, dim=1)],
                dim=1,
            )  # (B, Lv + 1)

            apply_posthoc = (ot_mode == "posthoc_penalty") and (posthoc_overload_t is not None)
            if apply_posthoc:
                o_f = posthoc_overload_t.float().clamp(min=0.0) * v_mask_f
                prefix_o = torch.cat(
                    [torch.zeros((B, 1), dtype=torch.float32, device=device), torch.cumsum(o_f, dim=1)],
                    dim=1,
                )
            else:
                prefix_o = None

            # 全视频语义覆盖 C_V
            x_V = T_f.sum(dim=1).clamp(min=0.0)  # (B, Lq)
            if self.ablate_semantic_cov:
                C_V = x_V.sum(dim=1)
            else:
                C_V = (self._safe_sqrt(c_f * x_V).sum(dim=1)) ** 2  # (B,)

            cache_key = (Lv, device)
            upper = self._grid_cache.get(cache_key)
            if upper is None:
                upper = torch.triu(torch.ones((Lv, Lv), dtype=torch.bool, device=device), diagonal=0).unsqueeze(0)
                self._grid_cache[cache_key] = upper
            span_mask = v_mask_b.unsqueeze(2) & v_mask_b.unsqueeze(1) & upper  # (B, Lv, Lv)

            E_chunks = []
            R_chunks = []
            C_chunks = []
            clamp_counts = torch.zeros((B,), dtype=torch.float32, device=device)

            zero_tol = 1e-12
            c_view = c_f.view(B, 1, 1, Lq)
            n_v_view = n_v.view(B, 1, 1)
            C_V_view = C_V.view(B, 1, 1)

            for s0 in range(0, Lv, self.chunk_size):
                s1 = min(Lv, s0 + self.chunk_size)
                K = s1 - s0

                pref_s_T = prefix_T[:, s0:s1, :].unsqueeze(2)          # (B, K, 1, Lq)
                pref_e_T = prefix_T[:, s0 + 1 : Lv + 1, :].unsqueeze(1)  # (B, 1, Lv - s0, Lq)
                x_sub = (pref_e_T - pref_s_T).clamp(min=0.0)            # (B, K, Lv - s0, Lq)
                M_sub = x_sub.sum(dim=-1)                               # (B, K, Lv - s0)

                if self.ablate_semantic_cov:
                    C_sub = M_sub
                else:
                    C_sub = (self._safe_sqrt(c_view * x_sub).sum(dim=-1)) ** 2

                s_idx = torch.arange(s0, s1, device=device).view(1, K, 1)
                e_idx = torch.arange(s0, Lv, device=device).view(1, 1, Lv - s0)
                l_sub = (e_idx - s_idx + 1).clamp(min=1).float()        # (1, K, Lv - s0)

                valid_sub = span_mask[:, s0:s1, s0:Lv]
                has_mass = valid_sub & (M_sub > zero_tol)

                if self.ablate_temporal_cov:
                    B_sub = torch.where(has_mass, torch.ones_like(M_sub), torch.zeros_like(M_sub))
                else:
                    U_sub = (
                        prefix_sqrt_m[:, s0 + 1 : Lv + 1].unsqueeze(1)
                        - prefix_sqrt_m[:, s0:s1].unsqueeze(2)
                    ).clamp(min=0.0)
                    denom_sub = (l_sub * M_sub).clamp(min=zero_tol)
                    B_raw = (U_sub * U_sub) / denom_sub
                    B_sub = torch.where(has_mass, B_raw, torch.zeros_like(B_raw))

                E_sub = torch.where(has_mass, C_sub * B_sub, torch.zeros_like(C_sub))
                C_sub = C_sub * valid_sub.float()

                if apply_posthoc:
                    O_sub = (
                        prefix_o[:, s0 + 1 : Lv + 1].unsqueeze(1)
                        - prefix_o[:, s0:s1].unsqueeze(2)
                    ).clamp(min=0.0)
                    E_pen_raw = E_sub - self.posthoc_penalty_eta * O_sub
                    is_clamped = valid_sub & ((E_pen_raw < 0.0) | (E_pen_raw > 1.0))
                    clamp_counts = clamp_counts + is_clamped.float().sum(dim=(1, 2))
                    E_sub = E_pen_raw.clamp(0.0, 1.0) * valid_sub.float()

                R_sub = (E_sub - (l_sub / n_v_view) * C_V_view) * valid_sub.float()

                if s0 > 0:
                    pad_spec = (s0, 0)
                    E_sub = F.pad(E_sub, pad_spec)
                    R_sub = F.pad(R_sub, pad_spec)
                    C_sub = F.pad(C_sub, pad_spec)

                E_chunks.append(E_sub)
                R_chunks.append(R_sub)
                C_chunks.append(C_sub)

            E = torch.cat(E_chunks, dim=1)
            R = torch.cat(R_chunks, dim=1)
            C = torch.cat(C_chunks, dim=1)

            valid_span_count = span_mask.float().sum(dim=(1, 2)).clamp(min=1.0)
            posthoc_clamp_rate = clamp_counts / valid_span_count

        return {
            "E": E,
            "R": R,
            "C": C,
            "C_V": C_V,
            "span_mask": span_mask,
            "posthoc_clamp_rate": posthoc_clamp_rate,
        }


class ExpectedIntervalIoULoss(nn.Module):
    """
    GDD-OT v2 第 5.1 节合法区间期望 IoU 损失：
      L_IoU = 1 - sum_{I in I_valid} P_loc(I) * IoU(I, G)
    loc_starts, loc_ends 为正例 1-based 闭区间 [1..v_len]，长度与交集均精确带 +1。
    """

    def __init__(self):
        super().__init__()
        self._grid_cache = {}

    def forward(
        self,
        loc_logits_mat: torch.Tensor,
        span_mask: torch.Tensor,
        loc_starts: torch.Tensor,
        loc_ends: torch.Tensor,
    ) -> torch.Tensor:
        with _fp32_autocast_guard(loc_logits_mat):
            B, Lv, _ = loc_logits_mat.shape
            device = loc_logits_mat.device
            span_mask_b = span_mask > 0.5

            ls = loc_starts.long()
            le = loc_ends.long()
            valid_gt = (ls >= 1) & (le >= ls) & (le <= Lv)
            has_valid = valid_gt & span_mask_b.any(dim=2).any(dim=1)

            gs = (ls - 1).clamp(min=0, max=Lv - 1).view(B, 1, 1)
            ge = (le - 1).clamp(min=0, max=Lv - 1).view(B, 1, 1)

            cache_key = (Lv, device)
            cached = self._grid_cache.get(cache_key)
            if cached is None:
                s_grid = torch.arange(Lv, device=device).view(1, Lv, 1)
                e_grid = torch.arange(Lv, device=device).view(1, 1, Lv)
                len_pred = (e_grid - s_grid + 1).clamp(min=1).float()
                cached = (s_grid, e_grid, len_pred)
                self._grid_cache[cache_key] = cached
            s_grid, e_grid, len_pred = cached

            inter = (torch.minimum(e_grid, ge) - torch.maximum(s_grid, gs) + 1).clamp(min=0).float()
            len_gt = (ge - gs + 1).clamp(min=1).float()
            union = (len_pred + len_gt - inter).clamp(min=1.0)
            iou_mat = (inter / union) * span_mask_b.float()

            safe_mask = span_mask_b.clone()
            safe_mask[:, 0, 0] = safe_mask[:, 0, 0] | (~has_valid)

            masked_logits = loc_logits_mat.float().masked_fill(~safe_mask, float("-inf"))
            probs = F.softmax(masked_logits.reshape(B, -1), dim=-1).reshape(B, Lv, Lv)
            probs = probs * span_mask_b.float()

            expected_iou = (probs * iou_mat).sum(dim=(1, 2))
            loss_per_sample = (1.0 - expected_iou) * has_valid.float()
            return loss_per_sample.sum() / has_valid.float().sum().clamp(min=1.0)
