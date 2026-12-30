"""NCPS-VTG: Negative-video Candidate Peak Supervision utilities.

Clean, self-contained module with zero hyperbolic/Lorentz/HCEM dependencies.
Provides:
  - _fp32_autocast_guard
  - masked_mean_pool
  - normalize_query_text
  - build_query_conflict_table
  - build_batch_conflict_matrix
  - compute_conflict_breakdown
  - decode_candidates_unified
  - compute_negative_peak_loss
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple, Union

import torch
import torch.nn.functional as F
from torch import Tensor


def _fp32_autocast_guard(tensor: Tensor):
    """Disable CUDA autocast when tensor is on CUDA; nullcontext on CPU."""
    if not tensor.is_cuda:
        return nullcontext()
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast("cuda", enabled=False)
    return torch.cuda.amp.autocast(enabled=False)


def masked_mean_pool(x: Tensor, mask: Tensor, eps: float = 1e-6) -> Tensor:
    """FP32-safe masked mean pooling over dim=1.

    Accumulates numerator and denominator in float32, returning input dtype.
    """
    x_f = x.float()
    mask_f = mask.to(device=x.device, dtype=torch.float32).unsqueeze(-1)
    pooled = (x_f * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=eps)
    return pooled.to(dtype=x.dtype)


def normalize_query_text(q: str) -> str:
    """Canonical query normalization: lowercase, strip, collapse whitespace."""
    return " ".join(str(q).strip().lower().split())


def build_query_conflict_table(
    label_path: Optional[str],
    min_video_len: float = 5.0,
    strict: bool = True,
) -> Dict[str, Set[str]]:
    """Map normalized query text -> set of positive vid strings.

    Skips rows with no_answer=True or duration < min_video_len (if min_video_len > 0).
    """
    table: Dict[str, Set[str]] = defaultdict(set)
    if label_path is None:
        return table
    if not str(label_path).strip():
        if strict:
            raise ValueError("Empty label_path passed to build_query_conflict_table with strict=True")
        return table
    p = Path(label_path)
    if not p.exists():
        if strict:
            raise FileNotFoundError(f"Conflict table annotation file not found: {p}")
        return table
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if min_video_len > 0 and float(row.get("duration", min_video_len)) < min_video_len:
                continue
            if row.get("no_answer", False):
                continue
            q, v = row.get("query"), row.get("vid")
            if q is not None and v is not None:
                table[normalize_query_text(q)].add(str(v))
    return table


def build_batch_conflict_matrix(
    labels: Sequence[Dict],
    conflict_table: Optional[Dict[str, Set[str]]],
    device: torch.device,
) -> Tensor:
    """Directed bool matrix C[i, j]: True iff query i is known to match video j."""
    b = len(labels)
    vids = [str(item.get("vid", idx)) for idx, item in enumerate(labels)]
    mat = torch.zeros((b, b), dtype=torch.bool, device=device)
    for i, item in enumerate(labels):
        pos_vids = {vids[i]}
        if conflict_table and "query" in item:
            pos_vids = pos_vids | conflict_table.get(normalize_query_text(item["query"]), set())
        for j in range(b):
            if vids[j] in pos_vids:
                mat[i, j] = True
    return mat


def compute_conflict_breakdown(
    labels: Sequence[Dict],
    conflict_table: Optional[Dict[str, Set[str]]],
    neg_indices: Sequence[int],
) -> Tuple[int, int]:
    """Count mutually exclusive (same_vid_blocks, same_text_blocks) for assigned negatives.

    same_vid_blocks: query i assigned to a video j with vid[i] == vid[j].
    same_text_blocks: vid[i] != vid[j] AND vid[j] is a known positive for norm(query[i]).
    """
    vids = [str(item.get("vid", idx)) for idx, item in enumerate(labels)]
    same_vid_blocks = 0
    same_text_blocks = 0
    for i, j in enumerate(neg_indices):
        j_int = int(j)
        if vids[i] == vids[j_int]:
            same_vid_blocks += 1
        elif conflict_table and "query" in labels[i]:
            if vids[j_int] in conflict_table.get(normalize_query_text(labels[i]["query"]), ()):
                same_text_blocks += 1
    return same_vid_blocks, same_text_blocks


def _temporal_iou_1d(seg: Tensor, segs: Tensor) -> Tensor:
    """1D temporal IoU between a single segment [1, 2] and N segments [N, 2]."""
    inter_s = torch.maximum(seg[:, 0], segs[:, 0])
    inter_e = torch.minimum(seg[:, 1], segs[:, 1])
    inter = (inter_e - inter_s).clamp(min=0.0)
    len_a = (seg[:, 1] - seg[:, 0]).clamp(min=1e-6)
    len_b = (segs[:, 1] - segs[:, 0]).clamp(min=1e-6)
    union = (len_a + len_b - inter).clamp(min=1e-6)
    return inter / union


def _deterministic_nms(
    spans: Tensor,
    scores: Tensor,
    orig_cand_idx: Tensor,
    nms_cfg: Dict,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Deterministic temporal NMS with ascending candidate-index tie-breaking.

    Expects inputs pre-sorted by (-score, +orig_cand_idx).
    Returns (kept_spans, kept_scores, kept_orig_cand_idx).
    """
    ntype = nms_cfg.get("type", "normal")
    if ntype not in ("normal", "linear", "gaussian"):
        raise ValueError(f"Unsupported NMS type: {ntype}")

    k = spans.size(0)
    if k == 0:
        return spans, scores, orig_cand_idx

    pre_topk = nms_cfg.get("pre_topk", None)
    if isinstance(pre_topk, int) and pre_topk > 0 and k > pre_topk:
        spans = spans[:pre_topk]
        scores = scores[:pre_topk]
        orig_cand_idx = orig_cand_idx[:pre_topk]
        k = pre_topk

    th = float(nms_cfg.get("thres", 0.7))
    sigma = float(nms_cfg.get("sigma", 0.5))

    if ntype == "normal":
        keep = []
        remaining = torch.arange(k, device=spans.device, dtype=torch.long)
        while remaining.numel() > 0:
            cur = int(remaining[0].item())
            keep.append(cur)
            if remaining.numel() == 1:
                break
            rest = remaining[1:]
            iou = _temporal_iou_1d(spans[cur : cur + 1], spans[rest])
            remaining = rest[iou < th]
        keep_t = torch.tensor(keep, device=spans.device, dtype=torch.long)
        # Preserve exact (-score, +orig_cand_idx) deterministic order
        return spans[keep_t], scores[keep_t], orig_cand_idx[keep_t]

    # linear / gaussian soft-NMS: decay scores iteratively, breaking ties by ascending orig_cand_idx
    cur_scores = scores.clone()
    processed = torch.zeros(k, dtype=torch.bool, device=spans.device)
    neg_inf = torch.tensor(float("-inf"), device=spans.device, dtype=cur_scores.dtype)
    for _ in range(k):
        avail = ~processed
        if not avail.any():
            break
        masked_s = torch.where(avail, cur_scores, neg_inf)
        best_val = masked_s.max()
        tied = (masked_s == best_val).nonzero(as_tuple=False).squeeze(1)
        if tied.numel() == 1:
            cur_pos = int(tied[0].item())
        else:
            min_tie = int(orig_cand_idx[tied].argmin().item())
            cur_pos = int(tied[min_tie].item())
        processed[cur_pos] = True

        rest_idx = (~processed).nonzero(as_tuple=False).squeeze(1)
        if rest_idx.numel() > 0:
            iou = _temporal_iou_1d(spans[cur_pos : cur_pos + 1], spans[rest_idx])
            if ntype == "linear":
                cur_scores[rest_idx] = cur_scores[rest_idx] * (1.0 - iou)
            else:
                cur_scores[rest_idx] = cur_scores[rest_idx] * torch.exp(-(iou ** 2) / sigma)

    # Final deterministic sort: (-cur_scores, +orig_cand_idx)
    _, idx_ord = orig_cand_idx.sort(descending=False, stable=True)
    _, final_sub = cur_scores[idx_ord].sort(descending=True, stable=True)
    final_ord = idx_ord[final_sub]
    return spans[final_ord], cur_scores[final_ord], orig_cand_idx[final_ord]


def _to_float_list(val: Union[float, int, Tensor, Sequence], batch_size: int) -> List[Optional[float]]:
    if val is None:
        return [None] * batch_size
    if torch.is_tensor(val):
        return [float(x.item()) for x in val.view(-1)]
    if isinstance(val, (int, float)):
        return [float(val)] * batch_size
    out: List[Optional[float]] = []
    for item in val:
        if item is None:
            out.append(None)
        elif torch.is_tensor(item):
            out.append(float(item.item()))
        else:
            out.append(float(item))
    return out


def decode_candidates_unified(
    point: Tensor,
    out_coord: Optional[Tensor],
    out_class: Tensor,
    pymid_msk: Union[Tensor, Sequence[Tensor]],
    valid_lens: Union[Tensor, Sequence[int]],
    fps_list: Union[float, int, Tensor, Sequence[float]],
    durations: Optional[Sequence[Optional[float]]] = None,
    max_num_moment: int = 50,
    min_width_frames: float = 0.5,
    round_unit: Optional[float] = None,
    nms_cfg: Optional[Dict] = None,
) -> List[Dict]:
    """Canonical unified candidate decoder.

    Enforces the exact order:
        valid_len -> min_width -> fps -> duration -> rounding -> NMS -> ties.

    Returns a list of B dicts containing:
      - boundary: Tensor [min(len, max_num_moment), 3] ([s, e, score_prob])
      - all_valid_boundary: Tensor [n_valid, 3] (pre-NMS, sorted by (-logit, +cand_idx))
      - top1_cand_idx: int (flattened pyramid index of final top-1 candidate, -1 if none)
      - top1_span: [float, float] (exact final [s, e] in seconds used for IoU)
      - p_logit: float (raw FP32 max over valid candidates BEFORE NMS; -inf if none)
      - n_valid_cands: int
    """
    cls_raw = out_class[:, :, 0] if out_class.dim() == 3 else out_class
    cls_logits = cls_raw.float()  # [B, M]
    b, _ = cls_logits.shape
    device = cls_logits.device

    win_valid = (
        torch.cat(list(pymid_msk), dim=1) if isinstance(pymid_msk, (list, tuple)) else pymid_msk
    ).to(device=device) > 0
    rank_logits = cls_logits.masked_fill(~win_valid, float("-inf"))
    scores_prob = cls_logits.sigmoid()

    pts_pos = point[:, 0].to(device=device, dtype=torch.float32)  # [M]
    pts_str = point[:, 3].to(device=device, dtype=torch.float32)  # [M]
    oc_f = out_coord.float().to(device=device) if out_coord is not None else None

    vlen_list = _to_float_list(valid_lens, b)
    fps_vals = _to_float_list(fps_list, b)
    dur_vals = _to_float_list(durations, b)

    results: List[Dict] = []
    for i in range(b):
        vlen_i = max(float(vlen_list[i]) if vlen_list[i] is not None else 0.0, 0.0)
        fps_i = float(fps_vals[i]) if fps_vals[i] is not None else 1.0
        dur_raw = dur_vals[i]
        dur_i = float(dur_raw) if (dur_raw is not None and math.isfinite(float(dur_raw))) else None

        # 1. Decode in frame units and clamp to [0, valid_len_i]
        if oc_f is not None:
            s = pts_pos - oc_f[i, :, 0] * pts_str
            e = pts_pos + oc_f[i, :, 1] * pts_str
        else:
            s = pts_pos - pts_str
            e = pts_pos + pts_str

        s = s.clamp(min=0.0, max=vlen_i)
        e = e.clamp(min=0.0, max=vlen_i)
        s_min = torch.minimum(s, e)
        e_max = torch.maximum(s, e)

        # 2. Enforce minimum width in frames (clamped to [0, valid_len_i])
        mw = float(min_width_frames) if min_width_frames is not None else 0.0
        if mw > 0.0 and vlen_i >= mw:
            need_widen = (e_max - s_min) < mw
            center = 0.5 * (s_min + e_max)
            s_w = (center - 0.5 * mw).clamp(min=0.0)
            e_w = (s_w + mw).clamp(max=vlen_i)
            s_w = (e_w - mw).clamp(min=0.0)
            s_min = torch.where(need_widen, s_w, s_min)
            e_max = torch.where(need_widen, e_w, e_max)

        # 3. Convert frames -> seconds via fps
        s_sec = s_min / fps_i
        e_sec = e_max / fps_i

        # 4. Clamp to [0, duration_i]
        if dur_i is not None:
            round_mask = e_sec < dur_i
            s_sec = s_sec.clamp(min=0.0, max=dur_i)
            e_sec = e_sec.clamp(min=0.0, max=dur_i)
        else:
            round_mask = torch.ones_like(e_sec, dtype=torch.bool)
            s_sec = s_sec.clamp(min=0.0)
            e_sec = e_sec.clamp(min=0.0)

        # 5. Optional rounding (default None = full float precision)
        if round_unit is not None and float(round_unit) > 0.0:
            u = float(round_unit)
            s_sec = torch.where(round_mask, torch.round(s_sec / u) * u, s_sec)
            e_sec = torch.where(round_mask, torch.round(e_sec / u) * u, e_sec)
            if dur_i is not None:
                s_sec = s_sec.clamp(min=0.0, max=dur_i)
                e_sec = e_sec.clamp(min=0.0, max=dur_i)
            else:
                s_sec = s_sec.clamp(min=0.0)
                e_sec = e_sec.clamp(min=0.0)

        # Valid finite candidates, stable descending sort on raw FP32 logits (ties -> ascending idx)
        valid_finite = win_valid[i] & torch.isfinite(cls_logits[i])
        _, sorted_inds = rank_logits[i].sort(descending=True, stable=True)
        valid_inds = sorted_inds[valid_finite[sorted_inds]]
        n_valid = int(valid_inds.numel())

        if n_valid == 0:
            empty_bnd = torch.zeros((0, 3), device=device, dtype=torch.float32)
            results.append(
                dict(
                    boundary=empty_bnd,
                    all_valid_boundary=empty_bnd,
                    top1_cand_idx=-1,
                    top1_span=[0.0, 0.0],
                    p_logit=float("-inf"),
                    n_valid_cands=0,
                )
            )
            continue

        # Raw FP32 max over valid candidates BEFORE NMS
        p_logit = float(cls_logits[i, valid_inds[0]].item())

        spans_v = torch.stack((s_sec[valid_inds], e_sec[valid_inds]), dim=-1)
        probs_v = scores_prob[i, valid_inds]
        all_valid_boundary = torch.cat((spans_v, probs_v.unsqueeze(-1)), dim=-1)

        # 6 & 7. Optional deterministic NMS -> ascending candidate index tie-breaking
        if nms_cfg is not None:
            kept_spans, kept_probs, kept_cands = _deterministic_nms(
                spans_v, probs_v, valid_inds, nms_cfg
            )
            final_table = torch.cat((kept_spans, kept_probs.unsqueeze(-1)), dim=-1)
        else:
            kept_spans, kept_cands = spans_v, valid_inds
            final_table = all_valid_boundary

        boundary = final_table[:max_num_moment]
        top1_cand_idx = int(kept_cands[0].item())
        top1_span = [float(kept_spans[0, 0].item()), float(kept_spans[0, 1].item())]

        results.append(
            dict(
                boundary=boundary,
                all_valid_boundary=all_valid_boundary,
                top1_cand_idx=top1_cand_idx,
                top1_span=top1_span,
                p_logit=p_logit,
                n_valid_cands=n_valid,
            )
        )

    return results


def compute_negative_peak_loss(
    neg_cls_logits: Tensor,
    neg_valid_cand: Tensor,
    neg_valid_pair: Tensor,
    neg_pair_weight: Tensor,
    mode: str = "peak",
    strides: Optional[Sequence[int]] = None,
    pyd_shapes: Optional[Sequence[int]] = None,
) -> Tuple[Tensor, Dict]:
    """Compute Negative-video Candidate Peak Supervision loss (FP32-safe).

    Args:
        neg_cls_logits: [N, M] raw classification logits (fp16/fp32 -> cast to fp32).
        neg_valid_cand: [N, M] bool/int valid candidate mask.
        neg_valid_pair: [N] bool/int valid negative pair mask.
        neg_pair_weight: [N] float relative weights (e.g., 0.5 for shift & hard).
        mode: "peak" (softplus of max valid logit) or "all_valid_mean" (mean of softplus over valid cands).
        strides: optional sequence of pyramid strides matching pyd_shapes.
        pyd_shapes: optional sequence of pyramid level lengths summing to M.

    Returns:
        (loss, diag_dict) where diag_dict contains only detached JSON-serializable Python scalars/dicts.
    """
    if mode not in ("peak", "all_valid_mean"):
        raise ValueError(f"Unsupported neg_peak_mode: {mode!r} (expected 'peak' or 'all_valid_mean')")

    with _fp32_autocast_guard(neg_cls_logits):
        logits = neg_cls_logits.float()
        valid_cand = neg_valid_cand.to(device=logits.device, dtype=torch.bool)
        valid_pair = neg_valid_pair.to(device=logits.device, dtype=torch.bool).view(-1)
        w = neg_pair_weight.to(device=logits.device, dtype=torch.float32).view(-1)

        n_total = int(logits.size(0))
        active = valid_pair & valid_cand.any(dim=1) & (w > 0)
        n_active = int(active.sum().item())

        if n_active == 0:
            zero_loss = logits.sum() * 0.0
            win_counts = {str(s): 0 for s in strides} if strides is not None else {}
            diag = dict(
                mode=mode,
                loss_raw=0.0,
                n_active=0,
                n_total=n_total,
                p_neg_mean=None,
                p_neg_p50=None,
                p_neg_p90=None,
                p_neg_max=None,
                n_valid_cands_mean=0.0,
                win_scale_counts=win_counts,
            )
            return zero_loss, diag

        # Slice active rows FIRST so masked max never touches all-invalid rows
        logits_act = logits[active]
        vc_act = valid_cand[active]
        w_act = w[active]
        w_sum = w_act.sum().clamp(min=1e-12)

        masked = logits_act.masked_fill(~vc_act, float("-inf"))
        p_max, peak_idx = masked.max(dim=1)
        # Symmetric subgradient across tied maxima: forward value == p_max exactly,
        # backward splits gradient evenly across all valid tiedargmax candidates.
        is_max = vc_act & (logits_act == p_max.unsqueeze(1))
        tie_w = is_max.float() / is_max.float().sum(dim=1, keepdim=True).clamp(min=1.0)
        p_neg = (logits_act.masked_fill(~is_max, 0.0) * tie_w).sum(dim=1)

        if mode == "peak":
            loss = (w_act * F.softplus(p_neg)).sum() / w_sum
        else:
            vc_f = vc_act.float()
            safe_logits = logits_act.masked_fill(~vc_act, 0.0)
            sp = F.softplus(safe_logits) * vc_f
            row_mean = sp.sum(dim=1) / vc_f.sum(dim=1).clamp(min=1.0)
            loss = (w_act * row_mean).sum() / w_sum

        # Detached JSON-serializable diagnostics
        p_det = p_neg.detach().float()
        win_scale_counts: Dict[str, int] = {}
        if strides is not None and pyd_shapes is not None and len(strides) == len(pyd_shapes):
            win_scale_counts = {str(s): 0 for s in strides}
            peak_cpu = peak_idx.detach().cpu().tolist()
            cum = 0
            bounds = []
            for s, sh in zip(strides, pyd_shapes):
                cum += int(sh)
                bounds.append((cum, str(s)))
            for idx_val in peak_cpu:
                for end, s_key in bounds:
                    if idx_val < end:
                        win_scale_counts[s_key] += 1
                        break

        diag = dict(
            mode=mode,
            loss_raw=float(loss.detach().item()),
            n_active=n_active,
            n_total=n_total,
            p_neg_mean=float(p_det.mean().item()),
            p_neg_p50=float(torch.quantile(p_det, 0.50).item()),
            p_neg_p90=float(torch.quantile(p_det, 0.90).item()),
            p_neg_max=float(p_det.max().item()),
            n_valid_cands_mean=float(vc_act.sum(dim=1).float().mean().item()),
            win_scale_counts=win_scale_counts,
        )
        return loss, diag
