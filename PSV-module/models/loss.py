import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from nncore.nn import LOSSES, Parameter, build_loss

from .ncps import _fp32_autocast_guard, compute_negative_peak_loss


def _get_has_answer(data, batch_size, device):
    """Return bool tensor [B]: True where sample has a valid answer."""
    if "no_answer" in data and data["no_answer"] is not None:
        na = data["no_answer"]
        if not torch.is_tensor(na):
            na = torch.tensor(na, device=device)
        return ~na.to(device=device, dtype=torch.bool).view(-1)
    return torch.ones(batch_size, dtype=torch.bool, device=device)


@LOSSES.register()
class SampledNCELoss(nn.Module):
    def __init__(self, temperature=0.07, max_scale=100, learnable=False, direction=("row", "col"), loss_weight=1.0):
        super(SampledNCELoss, self).__init__()
        scale = torch.Tensor([math.log(1 / temperature)])
        if learnable:
            self.scale = Parameter(scale)
        else:
            self.register_buffer("scale", scale)
        self.temperature = temperature
        self.max_scale = max_scale
        self.learnable = learnable
        self.direction = (direction,) if isinstance(direction, str) else direction
        self.loss_weight = loss_weight

    def extra_repr(self):
        return (
            f"temperature={self.temperature}, max_scale={self.max_scale}, "
            f"learnable={self.learnable}, direction={self.direction}, loss_weight={self.loss_weight}"
        )

    def forward(self, video_emb, query_emb, video_msk, saliency, pos_clip):
        batch_inds = torch.arange(video_emb.size(0), device=video_emb.device)
        pos_scores = saliency[batch_inds, pos_clip].unsqueeze(-1)
        loss_msk = (saliency <= pos_scores) * video_msk
        scale = self.scale.exp().clamp(max=self.max_scale)
        i_sim = F.cosine_similarity(video_emb, query_emb, dim=-1) * scale
        i_sim = i_sim.masked_fill(loss_msk <= 0, float("-inf"))
        loss = (video_emb.sum() + query_emb.sum()) * 0.0
        if "row" in self.direction:
            row_valid = (loss_msk > 0).any(dim=1)
            if row_valid.any():
                i_met = F.log_softmax(i_sim[row_valid], dim=1)[
                    torch.arange(int(row_valid.sum().item()), device=i_sim.device),
                    pos_clip[row_valid],
                ]
                loss = loss - i_met.mean()
        if "col" in self.direction:
            # Select only the pos_clip rows BEFORE log_softmax so all-(-inf) padded/masked
            # columns never enter LogSoftmaxBackward0 (prevents 0 * nan = nan gradient poisoning).
            j_sim_sel = i_sim.t()[pos_clip]
            col_valid = torch.isfinite(j_sim_sel).any(dim=1)
            if col_valid.any():
                j_met = F.log_softmax(j_sim_sel[col_valid], dim=1)[
                    torch.arange(int(col_valid.sum().item()), device=i_sim.device),
                    batch_inds[col_valid],
                ]
                loss = loss - j_met.mean()
        return loss * self.loss_weight


@LOSSES.register()
class BundleLoss(nn.Module):
    def __init__(
        self,
        sample_radius=1.5,
        loss_cls=None,
        loss_reg=None,
        loss_sal=None,
        loss_video_cal=None,
        loss_layer_cal=None,
        loss_neg=None,
        loss_peak_weight=0.0,
        neg_peak_mode="peak",
    ):
        super(BundleLoss, self).__init__()
        self._loss_cls = build_loss(loss_cls)
        self._loss_reg = build_loss(loss_reg)
        self._loss_sal = build_loss(loss_sal)
        self._loss_video_cal = build_loss(loss_video_cal)
        self._loss_layer_cal = build_loss(loss_layer_cal)
        self._loss_neg = build_loss(loss_neg)
        self.sample_radius = sample_radius
        self.loss_peak_weight = float(loss_peak_weight)
        self.neg_peak_mode = str(neg_peak_mode)
        if self.neg_peak_mode not in ("peak", "all_valid_mean"):
            raise ValueError(
                f"Unsupported neg_peak_mode: {self.neg_peak_mode!r} (expected 'peak' or 'all_valid_mean')"
            )
        self.last_peak_diag = None

    def get_target_single(self, point, gt_bnd, gt_cls):
        num_pts, num_gts = point.size(0), gt_bnd.size(0)
        lens = (gt_bnd[:, 1] - gt_bnd[:, 0])[None, :].repeat(num_pts, 1)
        gt_seg = gt_bnd[None].expand(num_pts, num_gts, 2)
        s = point[:, 0, None] - gt_seg[:, :, 0]
        e = gt_seg[:, :, 1] - point[:, 0, None]
        r_tgt = torch.stack((s, e), dim=-1)

        if self.sample_radius > 0:
            center = (gt_seg[:, :, 0] + gt_seg[:, :, 1]) / 2
            t_mins = center - point[:, 3, None] * self.sample_radius
            t_maxs = center + point[:, 3, None] * self.sample_radius
            dist_s = point[:, 0, None] - torch.maximum(t_mins, gt_seg[:, :, 0])
            dist_e = torch.minimum(t_maxs, gt_seg[:, :, 1]) - point[:, 0, None]
            center = torch.stack((dist_s, dist_e), dim=-1)
            cls_msk = center.min(-1)[0] >= 0
        else:
            cls_msk = r_tgt.min(-1)[0] >= 0

        reg_dist = r_tgt.max(-1)[0]
        reg_msk = torch.logical_and((reg_dist >= point[:, 1, None]), (reg_dist <= point[:, 2, None]))
        lens.masked_fill_(cls_msk == 0, float("inf"))
        lens.masked_fill_(reg_msk == 0, float("inf"))
        min_len, min_len_inds = lens.min(dim=1)
        min_len_mask = torch.logical_and((lens <= (min_len[:, None] + 1e-3)), (lens < float("inf"))).to(r_tgt.dtype)
        label = F.one_hot(gt_cls[:, 0], 2).to(r_tgt.dtype)
        c_tgt = torch.matmul(min_len_mask, label).clamp(min=0.0, max=1.0)[:, 1]
        r_tgt = r_tgt[range(num_pts), min_len_inds] / point[:, 3, None]
        return c_tgt, r_tgt

    def get_target(self, data):
        point = data["point"]
        num_pts = point.size(0)
        batch_size = data["boundary"].size(0)
        has_answer = _get_has_answer(data, batch_size, point.device)

        cls_tgt, reg_tgt = [], []
        for i in range(batch_size):
            bnd_i = data["boundary"][i]
            valid_gt = torch.isfinite(bnd_i).all(dim=-1)
            if (not bool(has_answer[i].item())) or (not bool(valid_gt.any().item())):
                cls_tgt.append(point.new_zeros((num_pts,), dtype=torch.float32))
                reg_tgt.append(point.new_zeros((num_pts, 2), dtype=torch.float32))
                continue
            fps_i = data["fps"][i]
            if torch.is_tensor(fps_i):
                fps_i = float(fps_i.item())
            gt_bnd = bnd_i[valid_gt] * float(fps_i)
            gt_cls = gt_bnd.new_ones(gt_bnd.size(0), 1).long()
            c_tgt, r_tgt = self.get_target_single(point, gt_bnd, gt_cls)
            cls_tgt.append(c_tgt)
            reg_tgt.append(r_tgt)
        return torch.stack(cls_tgt), torch.stack(reg_tgt)

    def loss_cls(self, data, output, cls_tgt):
        src = data["out_class"].squeeze(-1)
        has_answer = _get_has_answer(data, src.size(0), src.device)
        msk = torch.cat(data["pymid_msk"], dim=1).float() * has_answer.float().unsqueeze(1)
        if msk.sum() == 0:
            output["loss_cls"] = src.sum() * 0.0
        else:
            output["loss_cls"] = self._loss_cls(src, cls_tgt, weight=msk, avg_factor=msk.sum().clamp(min=1.0))
        return output

    def loss_reg(self, data, output, cls_tgt, reg_tgt):
        src = data["out_coord"]
        has_answer = _get_has_answer(data, src.size(0), src.device)
        valid = torch.cat(data["pymid_msk"], dim=1).bool()
        positive = cls_tgt.bool() & valid & has_answer[:, None]
        msk = positive.unsqueeze(-1).expand_as(src)
        if not msk.any():
            output["loss_reg"] = src.sum() * 0.0
        else:
            output["loss_reg"] = self._loss_reg(src, reg_tgt, weight=msk, avg_factor=msk.sum().clamp(min=1.0))
        return output

    def loss_sal(self, data, output):
        video_emb = data["video_emb"]
        query_emb = data["query_emb"]
        has_answer = _get_has_answer(data, video_emb.size(0), video_emb.device)
        if not has_answer.any():
            output["loss_sal"] = (video_emb.sum() + query_emb.sum()) * 0.0
            return output
        output["loss_sal"] = self._loss_sal(
            video_emb[has_answer],
            query_emb[has_answer],
            data["video_msk"][has_answer],
            data["saliency"][has_answer],
            data["pos_clip"][has_answer, 0],
        )
        return output

    def loss_neg(self, data, output):
        """Skip collided/invalid negatives via weight=0; handle no_answer positives safely."""
        pos_pred = data["relavent_score"]
        neg_pred = data["neg_relavent_score"]
        has_answer = _get_has_answer(data, pos_pred.size(0), pos_pred.device)
        pred = torch.cat([pos_pred, neg_pred], dim=0)
        pos_tgt = has_answer.to(device=pos_pred.device, dtype=pos_pred.dtype).unsqueeze(-1)
        neg_tgt = torch.zeros_like(neg_pred)
        target = torch.cat([pos_tgt, neg_tgt], dim=0)
        pos_w = torch.ones_like(pos_pred)
        neg_w = 0.5 * data["neg_mask"].to(device=pred.device, dtype=pred.dtype).unsqueeze(-1)
        weight = torch.cat([pos_w, neg_w], dim=0)
        output["loss_neg"] = self._loss_neg(pred, target, weight=weight, avg_factor=weight.sum().clamp(min=1.0))
        return output

    def loss_peak(self, data, output):
        if self.loss_peak_weight > 0.0 and "neg_cls_logits" in data:
            neg_cls_logits = data["neg_cls_logits"]
            with _fp32_autocast_guard(neg_cls_logits):
                raw_loss, diag = compute_negative_peak_loss(
                    neg_cls_logits=neg_cls_logits,
                    neg_valid_cand=data["neg_pymid_msk"],
                    neg_valid_pair=data["neg_pair_valid"],
                    neg_pair_weight=data["neg_pair_weight"],
                    mode=self.neg_peak_mode,
                    strides=data.get("neg_strides"),
                    pyd_shapes=data.get("neg_pyd_shapes"),
                )
                weighted = raw_loss * self.loss_peak_weight
            output["loss_peak"] = weighted
            self.last_peak_diag = {
                **diag,
                "loss_weight": self.loss_peak_weight,
                "loss_weighted": float(weighted.detach().item()),
            }
        else:
            self.last_peak_diag = None
        return output

    def forward(self, data, output):
        if self._loss_reg is not None:
            cls_tgt, reg_tgt = self.get_target(data)
            output = self.loss_reg(data, output, cls_tgt, reg_tgt)
        else:
            cls_tgt = data["saliency"]

        if self._loss_cls is not None:
            output = self.loss_cls(data, output, cls_tgt)

        if self._loss_sal is not None:
            output = self.loss_sal(data, output)

        if self._loss_neg is not None and "neg_relavent_score" in data:
            output = self.loss_neg(data, output)

        output = self.loss_peak(data, output)
        return output
