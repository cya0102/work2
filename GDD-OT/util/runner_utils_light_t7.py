import glob
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.data
import torch.backends.cudnn
from tqdm import tqdm

from util.data_util import index_to_time


# =============================================================================
# Core & v1-Compatible Utilities (DO NOT BREAK v1 BEHAVIOUR)
# =============================================================================

def set_th_config(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def filter_checkpoints(model_dir, suffix='t7', max_to_keep=5):
    model_paths = glob.glob(os.path.join(model_dir, '*.{}'.format(suffix)))
    if len(model_paths) > max_to_keep:
        model_file_dict = dict()
        suffix_len = len(suffix) + 1
        for model_path in model_paths:
            step = int(os.path.basename(model_path).split('_')[-1][0:-suffix_len])
            model_file_dict[step] = model_path
        sorted_tuples = sorted(model_file_dict.items())
        unused_tuples = sorted_tuples[0:-max_to_keep]
        for _, model_path in unused_tuples:
            os.remove(model_path)


def get_last_checkpoint(model_dir, suffix='t7'):
    model_filenames = glob.glob(os.path.join(model_dir, '*.{}'.format(suffix)))
    print(model_dir)

    model_file_dict = dict()
    suffix_len = len(suffix) + 1
    for model_filename in model_filenames:
        step = int(os.path.basename(model_filename).split('_')[-1][0:-suffix_len])
        model_file_dict[step] = model_filename
    sorted_tuples = sorted(model_file_dict.items())
    print(sorted_tuples)
    last_checkpoint = sorted_tuples[-1]
    return last_checkpoint[1]


def convert_length_to_mask(lengths, max_len=None):
    if max_len is None:
        max_len = lengths.max().item()
    mask = torch.arange(max_len, device=lengths.device).expand(lengths.size()[0], max_len) < lengths.unsqueeze(1)
    mask = mask.float()
    return mask


def calculate_iou_accuracy(ious, threshold):
    total_size = float(len(ious))
    if total_size == 0:
        return 0.0
    count = 0
    for iou in ious:
        if iou >= threshold:
            count += 1
    return float(count) / total_size * 100.0


def calculate_degrade_iou_accuracy(ious, threshold, a_ses):
    total_size = float(len(ious))
    if total_size == 0:
        return 0.0
    s = 0
    for iou, a_se in zip(ious, a_ses):
        if iou >= threshold:
            s += (a_se[0] * a_se[1])
    return float(s) / total_size * 100.0


def calculate_iou(i0, i1):
    if i0[0] is None or i1[0] is None:
        if i0[0] is None and i0[1] is None and i1[0] is None and i1[1] is None:
            return 1.0
        return 0.0
    union = (min(i0[0], i1[0]), max(i0[1], i1[1]))
    inter = (max(i0[0], i1[0]), min(i0[1], i1[1]))
    denom = union[1] - union[0]
    if denom <= 0:
        return 0.0
    iou = 1.0 * (inter[1] - inter[0]) / denom
    return max(0.0, iou)


def calculate_acc(pre, gt):
    return pre & gt


def calculate_absolute_distance(i0, i1, duration):
    p = [item / duration for item in i0]
    g = [item / duration for item in i1]
    a_s = 1 - abs(p[0] - g[0])
    a_e = 1 - abs(p[1] - g[1])
    return a_s, a_e


def _binary_auroc(y_true, y_score):
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    if y_true.size == 0 or y_true.sum() == 0 or y_true.sum() == y_true.size:
        return 0.5
    order = np.argsort(-y_score, kind="mergesort")
    y_true = y_true[order]
    y_score = y_score[order]
    distinct = np.where(np.diff(y_score))[0]
    thr_idx = np.r_[distinct, y_true.size - 1]
    tps = np.cumsum(y_true)[thr_idx]
    fps = (1 + thr_idx) - tps
    tps = np.r_[0, tps]
    fps = np.r_[0, fps]
    fpr = fps / max(fps[-1], 1)
    tpr = tps / max(tps[-1], 1)
    return float(np.trapz(tpr, fpr))


def normalize_model_version(model_version):
    if model_version is None:
        return "v1"
    v = str(model_version).strip().lower()
    if v == "v3":
        return "v2"
    if v not in ("v1", "v2"):
        raise ValueError("Unsupported model_version: {}".format(model_version))
    return v


def _model_eval_v1(model, data_loader, device, max_pos_len, threshold, mode='test', epoch=None, global_step=None, return_health=False):
    ious = []
    pos_only_ious = []
    acc_noans = []
    acc_hasans = []
    accs = []
    y_noans = []
    scores_comb, scores_srel, scores_smax = [], [], []
    scores_dust, scores_neg_cos = [], []

    with torch.no_grad():
        for idx, (records, vfeats, vfeat_lens, word_ids, char_ids) in tqdm(enumerate(data_loader), total=len(data_loader), desc='evaluate {}'.format(mode)):
            vfeats, vfeat_lens = vfeats.to(device), vfeat_lens.to(device)
            word_ids, char_ids = word_ids.to(device), char_ids.to(device)
            query_mask = (torch.zeros_like(word_ids) != word_ids).float().to(device)
            video_mask = convert_length_to_mask(vfeat_lens, max_len=max_pos_len).to(device)

            pos_start_logits, pos_end_logits, case_score, ot_out = model(
                word_ids, char_ids, vfeats, video_mask, query_mask, return_gdd_stats=True
            )
            start_indices, end_indices = model.extract_start_end_index_with_case_score(
                pos_start_logits, pos_end_logits, case_score, threshold
            )
            pos_s_only, pos_e_only = model.extract_start_end_index_with_case_score(
                pos_start_logits, pos_end_logits, torch.zeros_like(case_score), threshold=1.0
            )

            start_indices = start_indices.cpu().numpy()
            end_indices = end_indices.cpu().numpy()
            pos_s_only = pos_s_only.cpu().numpy()
            pos_e_only = pos_e_only.cpu().numpy()

            scores_comb.extend(case_score.cpu().numpy().tolist())
            scores_srel.extend(ot_out["s_rel"].cpu().numpy().tolist())
            scores_smax.extend(ot_out["s_max"].cpu().numpy().tolist())
            scores_dust.extend(ot_out["m_dust_bar"].cpu().numpy().tolist())
            scores_neg_cos.extend((-ot_out["s_fg_cos"]).cpu().numpy().tolist())

            for record, start_index, end_index, ps_i, pe_i in zip(records, start_indices, end_indices, pos_s_only, pos_e_only):
                if start_index == 0 or end_index == 0:
                    start_time, end_time = None, None
                    pre = True
                else:
                    start_time, end_time = index_to_time(start_index, end_index, record["v_len"], record["duration"])
                    pre = False

                iou = calculate_iou(i0=[start_time, end_time], i1=[record["s_time"], record["e_time"]])
                acc = 1.0 if pre == record["noanswer"] else 0.0
                y_noans.append(1 if record["noanswer"] else 0)
                if record["noanswer"]:
                    acc_noans.append(acc)
                else:
                    acc_hasans.append(acc)
                    pst, pet = index_to_time(ps_i, pe_i, record["v_len"], record["duration"])
                    pos_only_ious.append(calculate_iou(i0=[pst, pet], i1=[record["s_time"], record["e_time"]]))
                ious.append(iou)
                accs.append(acc)

    r1i3_ans = calculate_iou_accuracy(ious, threshold=0.3)
    r1i5_ans = calculate_iou_accuracy(ious, threshold=0.5)
    r1i7_ans = calculate_iou_accuracy(ious, threshold=0.7)
    mi_ans = float(np.mean(ious) * 100.0)
    mi_acc_ans = float(np.mean(acc_hasans) * 100.0) if acc_hasans else 0.0
    mi_acc_noans = float(np.mean(acc_noans) * 100.0) if acc_noans else 0.0
    mi_accs = float(np.mean(accs) * 100.0)

    y_arr = np.asarray(y_noans, dtype=np.int64)
    dust_arr = np.asarray(scores_dust, dtype=np.float64)
    pos_only_miou = float(np.mean(pos_only_ious) * 100.0) if pos_only_ious else 0.0
    health = {
        "pos_only_miou": pos_only_miou,
        "acc_has": mi_acc_ans,
        "acc_no": mi_acc_noans,
        "auc_comb": _binary_auroc(y_arr, scores_comb),
        "auc_srel": _binary_auroc(y_arr, scores_srel),
        "auc_smax": _binary_auroc(y_arr, scores_smax),
        "auc_dust": _binary_auroc(y_arr, dust_arr),
        "auc_cos": _binary_auroc(y_arr, scores_neg_cos),
        "pos_dust": float(dust_arr[y_arr == 0].mean()) if (y_arr == 0).any() else 0.0,
        "neg_dust": float(dust_arr[y_arr == 1].mean()) if (y_arr == 1).any() else 0.0,
    }

    score_str = "Epoch {}, Step {}:\n".format(epoch, global_step)
    score_str += "Rank@1, IoU_ans=0.3: {:.2f}\t".format(r1i3_ans)
    score_str += "Rank@1, IoU_ans=0.5: {:.2f}\t".format(r1i5_ans)
    score_str += "Rank@1, IoU_ans=0.7: {:.2f}\t".format(r1i7_ans)
    score_str += "mean IoU_ans: {:.2f}\n".format(mi_ans)
    score_str += "Noanswer Accuracy Rate: {:.2f}\n".format(mi_acc_noans)
    score_str += "Hasanswer Accuracy Rate: {:.2f}\n".format(mi_acc_ans)
    score_str += "ACC Rate: {:.2f}\n".format(mi_accs)
    score_str += (
        "Health | PosOnly-mIoU: {:.2f} | AUROC(comb/srel/smax/dust/cos): "
        "{:.4f}/{:.4f}/{:.4f}/{:.4f}/{:.4f} | m_dust(Pos/Neg): {:.3f}/{:.3f}\n"
    ).format(
        health["pos_only_miou"], health["auc_comb"], health["auc_srel"],
        health["auc_smax"], health["auc_dust"], health["auc_cos"],
        health["pos_dust"], health["neg_dust"],
    )

    if return_health:
        return r1i3_ans, r1i5_ans, r1i7_ans, mi_ans, mi_accs, score_str, health
    return r1i3_ans, r1i5_ans, r1i7_ans, mi_ans, mi_accs, score_str


# =============================================================================
# v2 Group Split, Same-Sentence Pairing & Offline Non-Negative Calibrator
# =============================================================================

def _extract_source_vid(record):
    sid = record.get("sentence_id")
    if sid is not None and "-" in str(sid):
        return str(sid).rsplit("-", 1)[0]
    return str(record.get("vid", ""))


def find_same_sentence_pairs(records):
    """Find (pos_idx, neg_idx) same-sentence pairs in val/test records.

    Matches Charades-RF / ActivityNet-RF convention `prefix-0xxx` <-> `prefix-1xxx`
    with identical `words` and distinct `vid`, with fallback by `(source_vid, words)`.
    """
    pos_by_sid = {}
    pos_by_key = {}
    for idx, rec in enumerate(records):
        if rec.get("noanswer", False):
            continue
        sid = rec.get("sentence_id")
        if sid is not None:
            pos_by_sid.setdefault(str(sid), []).append(idx)
        key = (_extract_source_vid(rec), tuple(rec.get("words", [])))
        pos_by_key.setdefault(key, []).append(idx)

    pairs = []
    for neg_idx, rec in enumerate(records):
        if not rec.get("noanswer", False):
            continue
        matched_pos = None
        sid = rec.get("sentence_id")
        if sid is not None and "-" in str(sid):
            prefix, suffix = str(sid).rsplit("-", 1)
            if suffix.startswith("1"):
                cand_sid = "{}-0{}".format(prefix, suffix[1:])
                for p_idx in pos_by_sid.get(cand_sid, []):
                    if (
                        records[p_idx].get("words") == rec.get("words")
                        and str(records[p_idx].get("vid")) != str(rec.get("vid"))
                    ):
                        matched_pos = p_idx
                        break
        if matched_pos is None:
            key = (_extract_source_vid(rec), tuple(rec.get("words", [])))
            for p_idx in pos_by_key.get(key, []):
                if str(records[p_idx].get("vid")) != str(rec.get("vid")):
                    matched_pos = p_idx
                    break
        if matched_pos is not None:
            pairs.append((matched_pos, neg_idx))
    return pairs


def build_val_group_split(records, cal_ratio=0.5, seed=12345, n_folds=2):
    """Deterministically split validation records by query source video.

    - Same-sentence positive/negative pairs share source video, so they stay
      in the exact same split.
    - Tracks cross-group negative target video reuse.
    - Never touches test_set.
    """
    if not records:
        raise ValueError("build_val_group_split received empty records")

    groups = {}
    for idx, rec in enumerate(records):
        g = _extract_source_vid(rec)
        groups.setdefault(g, []).append(idx)

    group_keys = sorted(groups.keys())
    rng = random.Random(int(seed))
    rng.shuffle(group_keys)

    if len(group_keys) == 1:
        n_cal_groups = 1
    else:
        n_cal_groups = int(round(len(group_keys) * float(cal_ratio)))
        n_cal_groups = max(1, min(len(group_keys) - 1, n_cal_groups))

    cal_groups = sorted(group_keys[:n_cal_groups])
    select_groups = sorted(group_keys[n_cal_groups:])
    cal_group_set = set(cal_groups)

    cal_indices = []
    select_indices = []
    for g in cal_groups:
        cal_indices.extend(groups[g])
    for g in select_groups:
        select_indices.extend(groups[g])
    cal_indices.sort()
    select_indices.sort()

    n_folds = max(2, int(n_folds))
    fold_indices = [[] for _ in range(n_folds)]
    for g_pos, g in enumerate(group_keys):
        fold_indices[g_pos % n_folds].extend(groups[g])
    for f in range(n_folds):
        fold_indices[f].sort()

    same_pairs = find_same_sentence_pairs(records)
    split_pair_violations = 0
    for p_idx, n_idx in same_pairs:
        p_in_cal = _extract_source_vid(records[p_idx]) in cal_group_set
        n_in_cal = _extract_source_vid(records[n_idx]) in cal_group_set
        if p_in_cal != n_in_cal:
            split_pair_violations += 1

    cal_target_vids = set(str(records[i].get("vid", "")) for i in cal_indices)
    select_target_vids = set(str(records[i].get("vid", "")) for i in select_indices)
    shared_target_vids = cal_target_vids & select_target_vids

    cal_neg_in_select_vids = [
        str(records[i].get("vid", ""))
        for i in cal_indices
        if records[i].get("noanswer", False) and str(records[i].get("vid", "")) in select_target_vids
    ]
    select_neg_in_cal_vids = [
        str(records[i].get("vid", ""))
        for i in select_indices
        if records[i].get("noanswer", False) and str(records[i].get("vid", "")) in cal_target_vids
    ]

    return {
        "seed": int(seed),
        "cal_ratio": float(cal_ratio),
        "n_folds": n_folds,
        "cal_indices": cal_indices,
        "select_indices": select_indices,
        "fold_indices": fold_indices,
        "cal_groups": cal_groups,
        "select_groups": select_groups,
        "stats": {
            "total_samples": len(records),
            "n_cal": len(cal_indices),
            "n_select": len(select_indices),
            "n_groups_total": len(group_keys),
            "n_groups_cal": len(cal_groups),
            "n_groups_select": len(select_groups),
            "same_sentence_pairs_total": len(same_pairs),
            "split_pair_violations": int(split_pair_violations),
            "cal_neg_in_select_count": len(cal_neg_in_select_vids),
            "cal_neg_in_select_unique_vids": len(set(cal_neg_in_select_vids)),
            "select_neg_in_cal_count": len(select_neg_in_cal_vids),
            "select_neg_in_cal_unique_vids": len(set(select_neg_in_cal_vids)),
            "shared_target_vids_count": len(shared_target_vids),
        },
    }


def _clip_prob_offline(probs, eps=1e-6):
    arr = np.asarray(probs, dtype=np.float64)
    return np.clip(arr, float(eps), 1.0 - float(eps))


def extract_calibration_features(cache, feature_names, clip_eps=1e-6):
    """Build offline calibration feature matrix (N, K) in float64.

    Probability protection `[1e-6, 1 - 1e-6]` is applied strictly here on
    offline calibration features (`E_video -> ell_support`), never inside
    training OT losses.
    """
    cols = []
    for name in feature_names:
        if name == "z_rel":
            cols.append(np.asarray(cache["z_rel"], dtype=np.float64))
        elif name == "ell_0":
            cols.append(np.asarray(cache["ell_0"], dtype=np.float64))
        elif name == "ell_support":
            p = _clip_prob_offline(cache["E_video"], eps=clip_eps)
            cols.append(-np.log(p / (1.0 - p)))
        else:
            raise ValueError("Unknown calibration feature: {}".format(name))
    if not cols:
        raise ValueError("feature_names must not be empty")
    return np.stack(cols, axis=1)


def _compute_ece(y_true, y_prob, n_bins=10):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    if y_true.size == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, int(n_bins) + 1)
    ece = 0.0
    n = float(y_true.size)
    for b_idx in range(int(n_bins)):
        lo, hi = bins[b_idx], bins[b_idx + 1]
        if b_idx == int(n_bins) - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        if not np.any(mask):
            continue
        acc = float(y_true[mask].mean())
        conf = float(y_prob[mask].mean())
        ece += (float(np.sum(mask)) / n) * abs(acc - conf)
    return float(ece)


def fit_nonneg_logistic_calibrator(
    X_cal,
    y_cal,
    feature_names,
    l2_reg=1e-3,
    max_iter=300,
    tol=1e-10,
    init_w=None,
):
    """Fit constrained non-negative logistic regression (w >= 0, b in R) in PyTorch float64.

    Uses active-set damped Newton with Armijo backtracking so `w_k == 0` is
    exact under KKT optimality and 2-way / 3-way calibrators share the exact
    same optimization budget without scipy/sklearn dependencies.
    """
    X_np = np.asarray(X_cal, dtype=np.float64)
    y_np = np.asarray(y_cal, dtype=np.float64)
    if X_np.ndim != 2 or X_np.shape[0] == 0:
        raise ValueError("X_cal must be non-empty 2D array, got {}".format(X_np.shape))
    if y_np.shape[0] != X_np.shape[0]:
        raise ValueError("Mismatched X_cal and y_cal lengths")

    n_samples, k_dim = X_np.shape
    mean = X_np.mean(axis=0)
    std = np.maximum(X_np.std(axis=0), 1e-6)
    Z_np = (X_np - mean) / std

    Z = torch.from_numpy(Z_np).to(dtype=torch.float64)
    y = torch.from_numpy(y_np).to(dtype=torch.float64)
    ones = torch.ones((n_samples, 1), dtype=torch.float64)
    Z_aug = torch.cat([Z, ones], dim=1)  # (N, K+1)

    if init_w is not None:
        w0 = np.asarray(init_w, dtype=np.float64)
    else:
        w0 = np.array(
            [1e-4 if name == "ell_support" else 0.5 for name in feature_names],
            dtype=np.float64,
        )
    w0 = np.maximum(w0, 0.0)
    y_mean = float(np.clip(y_np.mean(), 1e-4, 1.0 - 1e-4))
    b0 = float(np.log(y_mean / (1.0 - y_mean)))
    theta = torch.tensor(np.concatenate([w0, [b0]]), dtype=torch.float64)

    reg_vec = torch.tensor([float(l2_reg)] * k_dim + [0.0], dtype=torch.float64)

    def _eval_obj_grad_hess(th):
        logits = Z_aug.matmul(th)
        loss_bce = F.binary_cross_entropy_with_logits(logits, y, reduction="mean")
        loss_reg = 0.5 * torch.sum(reg_vec * (th * th))
        obj = loss_bce + loss_reg
        probs = torch.sigmoid(logits)
        diff = (probs - y) / float(n_samples)
        grad = Z_aug.t().matmul(diff) + reg_vec * th
        weights_h = probs * (1.0 - probs) / float(n_samples)
        Zw = Z_aug * weights_h.unsqueeze(1)
        hess = Z_aug.t().matmul(Zw) + torch.diag(reg_vec)
        return obj, grad, hess

    converged = False
    n_iter = 0
    kkt_res = float("inf")
    obj = torch.tensor(0.0, dtype=torch.float64)

    for it in range(1, int(max_iter) + 1):
        n_iter = it
        obj, grad, hess = _eval_obj_grad_hess(theta)
        w_part = theta[:k_dim]
        g_w = grad[:k_dim]
        g_b = grad[k_dim]

        active = (w_part <= 1e-12) & (g_w >= 0.0)
        kkt_w = torch.where(
            w_part <= 1e-12,
            torch.clamp(-g_w, min=0.0),
            torch.abs(g_w),
        )
        kkt_res = float(max(torch.abs(g_b).item(), torch.max(kkt_w).item() if k_dim > 0 else 0.0))
        if kkt_res <= float(tol):
            converged = True
            break

        free_mask = torch.cat([~active, torch.tensor([True])])
        free_idx = torch.nonzero(free_mask, as_tuple=False).squeeze(1)
        H_ff = hess.index_select(0, free_idx).index_select(1, free_idx)
        H_ff = H_ff + 1e-9 * torch.eye(H_ff.shape[0], dtype=torch.float64)
        g_f = grad.index_select(0, free_idx)

        try:
            d_f = torch.linalg.solve(H_ff, -g_f)
        except RuntimeError:
            d_f = -g_f

        d = torch.zeros_like(theta)
        d[free_idx] = d_f
        if torch.dot(grad, d).item() >= 0.0:
            d = -grad

        alpha = 1.0
        accepted = False
        obj_val = obj.item()
        for _ in range(30):
            cand = theta + alpha * d
            cand[:k_dim] = torch.clamp(cand[:k_dim], min=0.0)
            cand_obj, _, _ = _eval_obj_grad_hess(cand)
            step_vec = cand - theta
            if cand_obj.item() <= obj_val + 1e-4 * torch.dot(grad, step_vec).item():
                theta = cand
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            cand = theta - 1e-3 * grad
            cand[:k_dim] = torch.clamp(cand[:k_dim], min=0.0)
            theta = cand

    obj, grad, _ = _eval_obj_grad_hess(theta)
    w_final = torch.clamp(theta[:k_dim], min=0.0)
    w_final = torch.where(w_final <= 1e-12, torch.zeros_like(w_final), w_final)
    b_final = theta[k_dim]
    g_w = grad[:k_dim]
    g_b = grad[k_dim]
    kkt_w = torch.where(
        w_final <= 1e-12,
        torch.clamp(-g_w, min=0.0),
        torch.abs(g_w),
    )
    kkt_res = float(max(torch.abs(g_b).item(), torch.max(kkt_w).item() if k_dim > 0 else 0.0))
    if kkt_res <= float(tol):
        converged = True

    return {
        "feature_names": list(feature_names),
        "mean": [float(v) for v in mean],
        "std": [float(v) for v in std],
        "weights": [float(v) for v in w_final.tolist()],
        "bias": float(b_final.item()),
        "l2_reg": float(l2_reg),
        "max_iter": int(max_iter),
        "tol": float(tol),
        "n_samples": int(n_samples),
        "n_iter": int(n_iter),
        "converged": bool(converged),
        "kkt_residual": float(kkt_res),
        "loss": float(obj.item()),
    }


def predict_calibrator(calibrator, cache, indices=None, clip_eps=1e-6):
    X = extract_calibration_features(cache, calibrator["feature_names"], clip_eps=clip_eps)
    if indices is not None:
        X = X[np.asarray(indices, dtype=np.int64)]
    mean = np.asarray(calibrator["mean"], dtype=np.float64)
    std = np.maximum(np.asarray(calibrator["std"], dtype=np.float64), 1e-6)
    w = np.asarray(calibrator["weights"], dtype=np.float64)
    b = float(calibrator["bias"])
    logits = ((X - mean) / std) @ w + b
    logits = np.clip(logits, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-logits))


def fit_calibrator_pair(
    cache,
    split_manifest,
    l2_reg=1e-3,
    max_iter=300,
    tol=1e-10,
    cross_fit=False,
):
    """Fit both 2-way (z_rel + ell_0) and 3-way (z_rel + ell_0 + ell_support)
    calibrators on the exact same calibration split and identical optimizer budget.
    """
    cal_idx = np.asarray(split_manifest["cal_indices"], dtype=np.int64)
    y_all = np.asarray(cache["noanswer"], dtype=np.float64)
    y_cal = y_all[cal_idx]

    f_two = ["z_rel", "ell_0"]
    f_three = ["z_rel", "ell_0", "ell_support"]

    X2_cal = extract_calibration_features(cache, f_two)[cal_idx]
    X3_cal = extract_calibration_features(cache, f_three)[cal_idx]

    cal_two = fit_nonneg_logistic_calibrator(
        X2_cal, y_cal, f_two, l2_reg=l2_reg, max_iter=max_iter, tol=tol
    )
    cal_three = fit_nonneg_logistic_calibrator(
        X3_cal, y_cal, f_three, l2_reg=l2_reg, max_iter=max_iter, tol=tol
    )

    out = {"two_way": cal_two, "three_way": cal_three}
    if cross_fit and "fold_indices" in split_manifest:
        n_total = len(y_all)
        oof_two = np.zeros(n_total, dtype=np.float64)
        oof_three = np.zeros(n_total, dtype=np.float64)
        X2_all = extract_calibration_features(cache, f_two)
        X3_all = extract_calibration_features(cache, f_three)
        all_idx_set = set(range(n_total))
        for f_idxs in split_manifest["fold_indices"]:
            if not f_idxs:
                continue
            val_f = np.asarray(f_idxs, dtype=np.int64)
            tr_f = np.asarray(sorted(all_idx_set - set(f_idxs)), dtype=np.int64)
            if tr_f.size == 0:
                continue
            m2 = fit_nonneg_logistic_calibrator(X2_all[tr_f], y_all[tr_f], f_two, l2_reg=l2_reg, max_iter=max_iter, tol=tol)
            m3 = fit_nonneg_logistic_calibrator(X3_all[tr_f], y_all[tr_f], f_three, l2_reg=l2_reg, max_iter=max_iter, tol=tol)
            oof_two[val_f] = predict_calibrator(m2, cache, indices=val_f)
            oof_three[val_f] = predict_calibrator(m3, cache, indices=val_f)
        out["oof_p_no"] = {"two_way": oof_two, "three_way": oof_three}
    return out


# =============================================================================
# Perturbation Candidates & Proxy Pair Helpers (Section 5.1 / 6.3 / 7)
# =============================================================================

def generate_perturbation_candidates_by_family(s, e, n, known_pos_spans=None):
    """Generate Section 5.1 candidate perturbations grouped by family.

    All indices are 1-based closed intervals `[s, e]` in `[1, n]`.
    """
    s = int(s)
    e = int(e)
    n = int(n)
    length = e - s + 1
    excl = set()
    excl.add((s, e))
    if known_pos_spans:
        for sp in known_pos_spans:
            excl.add((int(sp[0]), int(sp[1])))

    families = {
        "truncated": [],
        "expanded": [],
        "shifted": [],
        "tail_extended": [],
    }

    # 1. Truncated (left/right cut 20% - 50%)
    if length > 1:
        for ratio in (0.2, 0.35, 0.5):
            cut = max(1, int(round(length * ratio)))
            if s + cut <= e:
                cand = (s + cut, e)
                if cand not in excl and cand not in families["truncated"]:
                    families["truncated"].append(cand)
            if s <= e - cut:
                cand = (s, e - cut)
                if cand not in excl and cand not in families["truncated"]:
                    families["truncated"].append(cand)

    # 2. Expanded (1.5x / 2x around center, shifted inside [1, n] if needed)
    if length < n:
        center = 0.5 * (s + e)
        for factor in (1.5, 2.0):
            new_len = min(n, max(length + 1, int(round(length * factor))))
            ns = int(round(center - 0.5 * (new_len - 1)))
            ne = ns + new_len - 1
            if ns < 1:
                ns = 1
                ne = min(n, ns + new_len - 1)
            if ne > n:
                ne = n
                ns = max(1, ne - new_len + 1)
            cand = (ns, ne)
            if cand not in excl and cand not in families["expanded"]:
                families["expanded"].append(cand)

    # 3. Equal-width shifted (0.5x / 1.0x width left & right)
    if length < n:
        for ratio in (0.5, 1.0):
            shift = max(1, int(round(length * ratio)))
            if s - shift >= 1:
                cand = (s - shift, e - shift)
                if cand not in excl and cand not in families["shifted"]:
                    families["shifted"].append(cand)
            if e + shift <= n:
                cand = (s + shift, e + shift)
                if cand not in excl and cand not in families["shifted"]:
                    families["shifted"].append(cand)

    # 4. Tail-extended ([s, n] when e < n)
    if e < n:
        cand = (s, n)
        if cand not in excl:
            families["tail_extended"].append(cand)

    return families


def _span_iou_1d(a, b):
    s1, e1 = int(a[0]), int(a[1])
    s2, e2 = int(b[0]), int(b[1])
    inter = max(0, min(e1, e2) - max(s1, s2) + 1)
    union = max(e1, e2) - min(s1, s2) + 1
    if union <= 0:
        return 0.0
    return float(inter) / float(union)


def compute_partial_word_overlap_proxy_pairs(
    records,
    train_word_df=None,
    total_train_queries=0,
    rare_df_thresh=0.05,
    max_iou=0.1,
):
    """Find same-video positive pairs with IoU <= max_iou and partial rare-word overlap.

    Uses only train_word_df (computed strictly from train_set) when provided.
    Returns list of dicts with `(i, j, vid, span_i, span_j, shared_words)`.
    """
    by_vid = {}
    for idx, rec in enumerate(records):
        if rec.get("noanswer", False):
            continue
        vid = str(rec.get("vid", ""))
        by_vid.setdefault(vid, []).append(idx)

    def _rare_words(rec):
        words = [str(w).lower() for w in rec.get("words", []) if str(w).isalpha()]
        if train_word_df is not None and total_train_queries > 0:
            return set(
                w for w in words
                if (float(train_word_df.get(w, 0)) / float(total_train_queries)) <= float(rare_df_thresh)
            )
        return set(w for w in words if len(w) >= 3)

    pairs = []
    for vid, idxs in by_vid.items():
        if len(idxs) < 2:
            continue
        rare_map = {idx: _rare_words(records[idx]) for idx in idxs}
        for a_pos in range(len(idxs)):
            i = idxs[a_pos]
            ri = records[i]
            si, ei = int(ri.get("s_ind", 0)), int(ri.get("e_ind", 0))
            if si <= 0 or ei <= 0:
                continue
            wi = rare_map[i]
            if len(wi) < 2:
                continue
            for b_pos in range(a_pos + 1, len(idxs)):
                j = idxs[b_pos]
                rj = records[j]
                sj, ej = int(rj.get("s_ind", 0)), int(rj.get("e_ind", 0))
                if sj <= 0 or ej <= 0:
                    continue
                if _span_iou_1d((si, ei), (sj, ej)) > float(max_iou):
                    continue
                wj = rare_map[j]
                if len(wj) < 2:
                    continue
                shared = wi & wj
                if len(shared) >= 1 and len(wi - wj) >= 1 and len(wj - wi) >= 1:
                    pairs.append({
                        "i": i,
                        "j": j,
                        "vid": vid,
                        "span_i": (si, ei),
                        "span_j": (sj, ej),
                        "shared_words": sorted(shared),
                    })
    return pairs


# =============================================================================
# v2 Cached Output Collection (O(1) Matrix RAM via Batch-Wise Stress Testing)
# =============================================================================

def _to_np_1d(val, fallback_len, fill_val=0.0):
    if val is None:
        return np.full((fallback_len,), fill_val, dtype=np.float64)
    if torch.is_tensor(val):
        return val.detach().cpu().to(dtype=torch.float64).reshape(-1).numpy()
    arr = np.asarray(val, dtype=np.float64).reshape(-1)
    return arr


def collect_v2_eval_outputs(
    model,
    data_loader,
    device,
    max_pos_len,
    mode="val",
    compute_stress_tests=False,
    known_pos_spans=None,
    query_eval_spans_map=None,
):
    """Run forward inference on `data_loader` and cache compact 1D outputs.

    Never stores `(N, Lv, Lv)` matrices across batches so ActivityNet 35K val
    never blows up RAM. Stress tests (`R(G) > R(I)`) and requested proxy-pair
    point lookups (`query_eval_spans_map`) are computed batch-by-batch.
    """
    was_training = model.training
    model.eval()

    if torch.cuda.is_available() and device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t_start = time.perf_counter()

    records_all = []
    z_rel_list, ell0_list, srel_list, smax_list = [], [], [], []
    e_video_list, cv_list, d_list = [], [], []
    ov_rate_list, ov_mass_list, l1_shift_list, clamp_rate_list = [], [], [], []
    base_s_list, base_e_list, loc_s_list, loc_e_list = [], [], [], []
    raw_ref_list = []

    stress_counts = {
        fam: {"win": 0, "tie": 0, "loss": 0, "total": 0}
        for fam in ("truncated", "expanded", "shifted", "tail_extended")
    }
    has_r_mat = False
    proxy_span_scores = {}  # sample_idx -> {(s, e): {"R": float, "E": float}}

    sample_cursor = 0
    joint_span_decode = bool(getattr(model, "joint_span_decode", True))

    with torch.no_grad():
        for _, (records, vfeats, vfeat_lens, word_ids, char_ids) in tqdm(
            enumerate(data_loader), total=len(data_loader), desc="collect v2 {}".format(mode)
        ):
            bsz = len(records)
            vfeats, vfeat_lens = vfeats.to(device), vfeat_lens.to(device)
            word_ids, char_ids = word_ids.to(device), char_ids.to(device)
            query_mask = (torch.zeros_like(word_ids) != word_ids).float().to(device)
            video_mask = convert_length_to_mask(vfeat_lens, max_len=max_pos_len).to(device)

            out = model(
                word_ids,
                char_ids,
                vfeats,
                video_mask,
                query_mask,
                return_v2_stats=True,
            )

            start_probs = out.get("start_probs")
            end_probs = out.get("end_probs")
            L_base = out.get("L_base")
            L_loc = out.get("L_loc")
            span_mask = out.get("span_mask")

            if joint_span_decode and L_loc is not None and span_mask is not None and hasattr(model, "extract_joint_span_v2"):
                loc_s, loc_e = model.extract_joint_span_v2(L_loc, span_mask, refuse_mask=None)
                if L_base is not None:
                    base_s, base_e = model.extract_joint_span_v2(L_base, span_mask, refuse_mask=None)
                else:
                    base_s, base_e = loc_s, loc_e
            else:
                zero_ref = torch.zeros((bsz,), device=device, dtype=torch.float32)
                base_s, base_e = model.extract_start_end_index_with_case_score(
                    start_probs, end_probs, zero_ref, threshold=1.0
                )
                loc_s, loc_e = base_s, base_e

            base_s_list.extend(base_s.cpu().numpy().tolist())
            base_e_list.extend(base_e.cpu().numpy().tolist())
            loc_s_list.extend(loc_s.cpu().numpy().tolist())
            loc_e_list.extend(loc_e.cpu().numpy().tolist())

            z_rel = _to_np_1d(out.get("z_rel"), bsz, 0.0)
            s_rel = _to_np_1d(out.get("s_rel"), bsz, 0.5)
            s_max = _to_np_1d(out.get("s_max"), bsz, 0.5)
            ell_0 = _to_np_1d(out.get("ell_0"), bsz, 0.0)
            e_video = _to_np_1d(out.get("E_video"), bsz, 0.0)
            c_v = _to_np_1d(out.get("C_V"), bsz, 0.0)
            d_val = _to_np_1d(out.get("D"), bsz, 0.0)

            z_rel_list.extend(z_rel.tolist())
            ell0_list.extend(ell_0.tolist())
            srel_list.extend(s_rel.tolist())
            smax_list.extend(s_max.tolist())
            e_video_list.extend(e_video.tolist())
            cv_list.extend(c_v.tolist())
            d_list.extend(d_val.tolist())

            if joint_span_decode:
                raw_ref = 1.0 / (1.0 + np.exp(-np.clip(z_rel, -60.0, 60.0)))
            else:
                raw_ref = 0.5 * (s_rel + s_max)
            raw_ref_list.extend(raw_ref.tolist())

            ot_res = out.get("ot_res") or {}
            ev_res = out.get("ev_res") or {}
            ov_rate_list.extend(_to_np_1d(ot_res.get("overload_rate"), bsz, 0.0).tolist())
            ov_mass_list.extend(_to_np_1d(ot_res.get("overload_mass"), bsz, 0.0).tolist())
            l1_shift_list.extend(_to_np_1d(ot_res.get("transport_l1_shift"), bsz, 0.0).tolist())
            clamp_rate_list.extend(_to_np_1d(ev_res.get("posthoc_clamp_rate"), bsz, 0.0).tolist())

            R_mat = out.get("R_mat")
            E_mat = out.get("E_mat")
            if R_mat is not None:
                has_r_mat = True
                if compute_stress_tests or query_eval_spans_map is not None:
                    R_np = R_mat.detach().cpu().numpy()
                    E_np = E_mat.detach().cpu().numpy() if E_mat is not None else None
                    for b_i, rec in enumerate(records):
                        g_idx = sample_cursor + b_i
                        if query_eval_spans_map is not None and g_idx in query_eval_spans_map:
                            entry = {}
                            v_len = int(rec.get("v_len", R_np.shape[1]))
                            for sp in query_eval_spans_map[g_idx]:
                                s1, e1 = int(sp[0]), int(sp[1])
                                if 1 <= s1 <= e1 <= v_len and e1 <= R_np.shape[1]:
                                    r_val = float(R_np[b_i, s1 - 1, e1 - 1])
                                    e_val = float(E_np[b_i, s1 - 1, e1 - 1]) if E_np is not None else 0.0
                                    entry[(s1, e1)] = {"R": r_val, "E": e_val}
                            proxy_span_scores[g_idx] = entry

                        if compute_stress_tests and not rec.get("noanswer", False):
                            s_gt = int(rec.get("s_ind", 0))
                            e_gt = int(rec.get("e_ind", 0))
                            v_len = int(rec.get("v_len", 0))
                            if 1 <= s_gt <= e_gt <= v_len and e_gt <= R_np.shape[1]:
                                r_gt = float(R_np[b_i, s_gt - 1, e_gt - 1])
                                kp = None
                                if known_pos_spans is not None:
                                    q_key = (str(rec.get("vid", "")), tuple(rec.get("words", [])))
                                    kp = known_pos_spans.get(q_key)
                                fams = generate_perturbation_candidates_by_family(s_gt, e_gt, v_len, known_pos_spans=kp)
                                for fam, cands in fams.items():
                                    for cs, ce in cands:
                                        r_c = float(R_np[b_i, cs - 1, ce - 1])
                                        stress_counts[fam]["total"] += 1
                                        diff = r_gt - r_c
                                        if abs(diff) <= 1e-9:
                                            stress_counts[fam]["tie"] += 1
                                        elif diff > 0.0:
                                            stress_counts[fam]["win"] += 1
                                        else:
                                            stress_counts[fam]["loss"] += 1

            records_all.extend(records)
            sample_cursor += bsz

    eval_time_sec = float(time.perf_counter() - t_start)
    peak_mem_mb = 0.0
    if torch.cuda.is_available() and device.type == "cuda":
        peak_mem_mb = float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)

    if was_training:
        model.train()

    stress_summary = {}
    if compute_stress_tests and has_r_mat:
        tot_w = tot_t = tot_l = tot_n = 0
        for fam, cnt in stress_counts.items():
            n_f = cnt["total"]
            tot_w += cnt["win"]
            tot_t += cnt["tie"]
            tot_l += cnt["loss"]
            tot_n += n_f
            stress_summary[fam] = {
                "total": n_f,
                "win": cnt["win"],
                "tie": cnt["tie"],
                "loss": cnt["loss"],
                "win_rate": float(cnt["win"]) / n_f * 100.0 if n_f > 0 else 0.0,
                "tie_rate": float(cnt["tie"]) / n_f * 100.0 if n_f > 0 else 0.0,
            }
        stress_summary["overall"] = {
            "total": tot_n,
            "win": tot_w,
            "tie": tot_t,
            "loss": tot_l,
            "win_rate": float(tot_w) / tot_n * 100.0 if tot_n > 0 else 0.0,
            "tie_rate": float(tot_t) / tot_n * 100.0 if tot_n > 0 else 0.0,
        }

    return {
        "mode": mode,
        "joint_span_decode": joint_span_decode,
        "records": records_all,
        "sample_ids": [str(r.get("sample_id", i)) for i, r in enumerate(records_all)],
        "vids": [str(r.get("vid", "")) for r in records_all],
        "sentence_ids": [r.get("sentence_id") for r in records_all],
        "noanswer": np.asarray([1 if r.get("noanswer", False) else 0 for r in records_all], dtype=np.int64),
        "s_time": [r.get("s_time") for r in records_all],
        "e_time": [r.get("e_time") for r in records_all],
        "duration": np.asarray([float(r.get("duration", 1.0)) for r in records_all], dtype=np.float64),
        "v_len": np.asarray([int(r.get("v_len", 1)) for r in records_all], dtype=np.int64),
        "gt_s_ind": np.asarray([int(r.get("s_ind", 0)) for r in records_all], dtype=np.int64),
        "gt_e_ind": np.asarray([int(r.get("e_ind", 0)) for r in records_all], dtype=np.int64),
        "z_rel": np.asarray(z_rel_list, dtype=np.float64),
        "ell_0": np.asarray(ell0_list, dtype=np.float64),
        "s_rel": np.asarray(srel_list, dtype=np.float64),
        "s_max": np.asarray(smax_list, dtype=np.float64),
        "E_video": np.asarray(e_video_list, dtype=np.float64),
        "C_V": np.asarray(cv_list, dtype=np.float64),
        "D": np.asarray(d_list, dtype=np.float64),
        "overload_rate": np.asarray(ov_rate_list, dtype=np.float64),
        "overload_mass": np.asarray(ov_mass_list, dtype=np.float64),
        "transport_l1_shift": np.asarray(l1_shift_list, dtype=np.float64),
        "posthoc_clamp_rate": np.asarray(clamp_rate_list, dtype=np.float64),
        "base_s_ind": np.asarray(base_s_list, dtype=np.int64),
        "base_e_ind": np.asarray(base_e_list, dtype=np.int64),
        "loc_s_ind": np.asarray(loc_s_list, dtype=np.int64),
        "loc_e_ind": np.asarray(loc_e_list, dtype=np.int64),
        "raw_refusal_score": np.asarray(raw_ref_list, dtype=np.float64),
        "stress_tests": stress_summary,
        "proxy_span_scores": proxy_span_scores,
        "eval_time_sec": eval_time_sec,
        "peak_mem_mb": peak_mem_mb,
    }


# =============================================================================
# Section 6.3 Full Diagnostics, Buckets, Same-Sentence Pairs & 2x2 Cross Eval
# =============================================================================

def _subset_cache(cache, indices):
    if indices is None:
        return cache
    idx = np.asarray(indices, dtype=np.int64)
    idx_list = idx.tolist()
    sub = dict(cache)
    sub["records"] = [cache["records"][i] for i in idx_list]
    sub["sample_ids"] = [cache["sample_ids"][i] for i in idx_list]
    sub["vids"] = [cache["vids"][i] for i in idx_list]
    sub["sentence_ids"] = [cache["sentence_ids"][i] for i in idx_list]
    sub["s_time"] = [cache["s_time"][i] for i in idx_list]
    sub["e_time"] = [cache["e_time"][i] for i in idx_list]
    for k in (
        "noanswer", "duration", "v_len", "gt_s_ind", "gt_e_ind",
        "z_rel", "ell_0", "s_rel", "s_max", "E_video", "C_V", "D",
        "overload_rate", "overload_mass", "transport_l1_shift", "posthoc_clamp_rate",
        "base_s_ind", "base_e_ind", "loc_s_ind", "loc_e_ind", "raw_refusal_score",
    ):
        sub[k] = cache[k][idx]
    return sub


def _compute_same_sentence_pair_metrics(records, signal_dict):
    pairs = find_same_sentence_pairs(records)
    if not pairs:
        return {"n_pairs": 0, "signals": {}}
    out = {}
    for name, (arr, higher_means_pos) in signal_dict.items():
        wins = ties = losses = 0
        for p_idx, n_idx in pairs:
            vp = float(arr[p_idx])
            vn = float(arr[n_idx])
            diff = (vp - vn) if higher_means_pos else (vn - vp)
            if abs(diff) <= 1e-9:
                ties += 1
            elif diff > 0.0:
                wins += 1
            else:
                losses += 1
        n_p = float(len(pairs))
        out[name] = {
            "win_rate": wins / n_p * 100.0,
            "tie_rate": ties / n_p * 100.0,
            "loss_rate": losses / n_p * 100.0,
            "wins": wins,
            "ties": ties,
            "losses": losses,
        }
    return {"n_pairs": len(pairs), "signals": out}


def _compute_bucket_metrics(
    mask,
    pos_only_ious,
    joint_ious,
    has_accs,
    loc_e_ind,
    v_len,
):
    cnt = int(np.sum(mask))
    if cnt == 0:
        return {
            "count": 0,
            "pos_only_miou": 0.0,
            "pos_only_r1_05": 0.0,
            "has_ans_acc": 0.0,
            "joint_miou": 0.0,
            "pred_tail_rate": 0.0,
        }
    piou = pos_only_ious[mask]
    jiou = joint_ious[mask]
    hacc = has_accs[mask]
    pe = loc_e_ind[mask]
    vl = v_len[mask]
    return {
        "count": cnt,
        "pos_only_miou": float(np.mean(piou) * 100.0),
        "pos_only_r1_05": float(np.mean(piou >= 0.5) * 100.0),
        "has_ans_acc": float(np.mean(hacc) * 100.0),
        "joint_miou": float(np.mean(jiou) * 100.0),
        "pred_tail_rate": float(np.mean(pe == vl) * 100.0),
    }


def build_proxy_span_eval_map(proxy_pairs):
    """Build `{sample_idx: [(s, e), ...]}` map for O(1)-RAM proxy pair scoring."""
    span_map = {}
    for pair in proxy_pairs:
        i, j = pair["i"], pair["j"]
        si, sj = pair["span_i"], pair["span_j"]
        span_map.setdefault(i, [])
        for sp in (si, sj):
            if sp not in span_map[i]:
                span_map[i].append(sp)
        span_map.setdefault(j, [])
        for sp in (sj, si):
            if sp not in span_map[j]:
                span_map[j].append(sp)
    return span_map


def evaluate_partial_word_overlap_proxy(cache, proxy_pairs):
    """Evaluate Section 6.3 same-video partial-word-overlap proxy pairs."""
    scores_map = cache.get("proxy_span_scores", {})
    r_win = r_tie = r_loss = 0
    e_win = e_tie = e_loss = 0
    evaluated_dirs = 0

    for pair in proxy_pairs:
        i, j = pair["i"], pair["j"]
        si, sj = pair["span_i"], pair["span_j"]
        for q_idx, own_sp, oth_sp in ((i, si, sj), (j, sj, si)):
            ent = scores_map.get(q_idx)
            if not ent or own_sp not in ent or oth_sp not in ent:
                continue
            evaluated_dirs += 1
            dr = ent[own_sp]["R"] - ent[oth_sp]["R"]
            if abs(dr) <= 1e-9:
                r_tie += 1
            elif dr > 0.0:
                r_win += 1
            else:
                r_loss += 1

            de = ent[own_sp]["E"] - ent[oth_sp]["E"]
            if abs(de) <= 1e-9:
                e_tie += 1
            elif de > 0.0:
                e_win += 1
            else:
                e_loss += 1

    return {
        "n_pairs": len(proxy_pairs),
        "n_evaluated_directions": evaluated_dirs,
        "R_win_rate": float(r_win) / evaluated_dirs * 100.0 if evaluated_dirs > 0 else 0.0,
        "R_tie_rate": float(r_tie) / evaluated_dirs * 100.0 if evaluated_dirs > 0 else 0.0,
        "E_win_rate": float(e_win) / evaluated_dirs * 100.0 if evaluated_dirs > 0 else 0.0,
        "E_tie_rate": float(e_tie) / evaluated_dirs * 100.0 if evaluated_dirs > 0 else 0.0,
    }


def evaluate_v2_from_cache(
    cache,
    threshold,
    calibrator=None,
    calibrator_bundle=None,
    calibrator_mode=None,
    p_no_override=None,
    baseline_p_no=None,
    indices=None,
    proxy_pairs=None,
):
    """Compute complete Section 6.3 metrics & diagnostics from cached outputs."""
    sub = _subset_cache(cache, indices)
    n_total = len(sub["records"])
    if n_total == 0:
        raise ValueError("Cannot evaluate empty cache subset")

    if p_no_override is not None:
        p_no = np.asarray(p_no_override, dtype=np.float64)
        if indices is not None and p_no.shape[0] == len(cache["records"]):
            p_no = p_no[np.asarray(indices, dtype=np.int64)]
    elif calibrator is not None:
        p_no = predict_calibrator(calibrator, sub)
    elif calibrator_bundle is not None:
        mode_key = calibrator_mode or calibrator_bundle.get("calibrator_mode", "three_way")
        cals = calibrator_bundle.get("calibrators", {})
        if mode_key in cals:
            p_no = predict_calibrator(cals[mode_key], sub)
        else:
            p_no = sub["raw_refusal_score"]
    else:
        p_no = sub["raw_refusal_score"]

    if threshold is None and calibrator_bundle is not None:
        threshold = float(calibrator_bundle.get("t_B", 0.5))
    thr = float(0.5 if threshold is None else threshold)

    y_noans = sub["noanswer"]
    pred_noans = p_no >= thr

    ious = np.zeros(n_total, dtype=np.float64)
    accs = (pred_noans == (y_noans == 1)).astype(np.float64)

    pos_mask = y_noans == 0
    neg_mask = y_noans == 1

    pos_only_ious = np.zeros(n_total, dtype=np.float64)
    base_only_ious = np.zeros(n_total, dtype=np.float64)
    start_err_norm = []
    end_err_norm = []
    width_ratios = []

    for i in range(n_total):
        is_no = bool(y_noans[i] == 1)
        gt_pair = [sub["s_time"][i], sub["e_time"][i]]
        v_len_i = int(sub["v_len"][i])
        dur_i = max(float(sub["duration"][i]), 1e-6)

        if pred_noans[i]:
            pred_pair = [None, None]
        else:
            ls, le = int(sub["loc_s_ind"][i]), int(sub["loc_e_ind"][i])
            if ls <= 0 or le <= 0:
                pred_pair = [None, None]
            else:
                st, et = index_to_time(ls, le, v_len_i, dur_i)
                pred_pair = [st, et]

        ious[i] = calculate_iou(pred_pair, gt_pair)

        if not is_no:
            ls, le = int(sub["loc_s_ind"][i]), int(sub["loc_e_ind"][i])
            bs, be = int(sub["base_s_ind"][i]), int(sub["base_e_ind"][i])
            pst, pet = index_to_time(max(1, ls), max(1, le), v_len_i, dur_i)
            bst, bet = index_to_time(max(1, bs), max(1, be), v_len_i, dur_i)
            pos_only_ious[i] = calculate_iou([pst, pet], gt_pair)
            base_only_ious[i] = calculate_iou([bst, bet], gt_pair)
            gt_s, gt_e = float(gt_pair[0]), float(gt_pair[1])
            start_err_norm.append(abs(float(pst) - gt_s) / dur_i)
            end_err_norm.append(abs(float(pet) - gt_e) / dur_i)
            gt_w = max(gt_e - gt_s, 1e-6)
            width_ratios.append(max(0.0, float(pet) - float(pst)) / gt_w)

    # Joint metrics
    r1_03 = float(np.mean(ious >= 0.3) * 100.0)
    r1_05 = float(np.mean(ious >= 0.5) * 100.0)
    r1_07 = float(np.mean(ious >= 0.7) * 100.0)
    miou = float(np.mean(ious) * 100.0)
    acc = float(np.mean(accs) * 100.0)
    acc_has = float(np.mean(accs[pos_mask]) * 100.0) if pos_mask.any() else 0.0
    acc_no = float(np.mean(accs[neg_mask]) * 100.0) if neg_mask.any() else 0.0

    miou_contrib_noans = float(np.sum(ious[neg_mask]) / float(n_total) * 100.0) if neg_mask.any() else 0.0
    miou_contrib_hasans = float(np.sum(ious[pos_mask]) / float(n_total) * 100.0) if pos_mask.any() else 0.0

    pos_hit_05 = float(np.mean((~pred_noans[pos_mask]) & (ious[pos_mask] >= 0.5)) * 100.0) if pos_mask.any() else 0.0
    pos_hit_07 = float(np.mean((~pred_noans[pos_mask]) & (ious[pos_mask] >= 0.7)) * 100.0) if pos_mask.any() else 0.0

    # Pure localization metrics
    pos_only_miou = float(np.mean(pos_only_ious[pos_mask]) * 100.0) if pos_mask.any() else 0.0
    pos_only_r1_03 = float(np.mean(pos_only_ious[pos_mask] >= 0.3) * 100.0) if pos_mask.any() else 0.0
    pos_only_r1_05 = float(np.mean(pos_only_ious[pos_mask] >= 0.5) * 100.0) if pos_mask.any() else 0.0
    pos_only_r1_07 = float(np.mean(pos_only_ious[pos_mask] >= 0.7) * 100.0) if pos_mask.any() else 0.0

    # Refusal AUROC, ECE, and OT correction vs base/2-way
    ece = _compute_ece(y_noans, p_no, n_bins=10)
    auroc = {
        "p_no": _binary_auroc(y_noans, p_no),
        "z_rel": _binary_auroc(y_noans, sub["z_rel"]),
        "ell_0": _binary_auroc(y_noans, sub["ell_0"]),
        "ell_support": _binary_auroc(y_noans, -np.log(_clip_prob_offline(sub["E_video"]) / (1.0 - _clip_prob_offline(sub["E_video"])))),
        "D": _binary_auroc(y_noans, sub["D"]),
        "one_minus_D": _binary_auroc(y_noans, -(1.0 - sub["D"])),
        "neg_C_V": _binary_auroc(y_noans, -sub["C_V"]),
        "s_max": _binary_auroc(y_noans, sub["s_max"]),
    }

    if calibrator_bundle is not None and "calibrators" in calibrator_bundle:
        cals = calibrator_bundle["calibrators"]
        if "two_way" in cals:
            p2 = predict_calibrator(cals["two_way"], sub)
            auroc["two_way"] = _binary_auroc(y_noans, p2)
            if baseline_p_no is None:
                baseline_p_no = p2
        if "three_way" in cals:
            p3 = predict_calibrator(cals["three_way"], sub)
            auroc["three_way"] = _binary_auroc(y_noans, p3)

    if baseline_p_no is None:
        baseline_p_no = 1.0 / (1.0 + np.exp(-np.clip(sub["ell_0"], -60.0, 60.0)))
    else:
        baseline_p_no = np.asarray(baseline_p_no, dtype=np.float64)
        if indices is not None and baseline_p_no.shape[0] == len(cache["records"]):
            baseline_p_no = baseline_p_no[np.asarray(indices, dtype=np.int64)]
    base_ref_acc = (baseline_p_no >= thr) == (y_noans == 1)
    ref_fix_count = int(np.sum((~base_ref_acc) & (accs == 1.0)))
    ref_break_count = int(np.sum(base_ref_acc & (accs == 0.0)))

    # Same-sentence pair accuracy & tie rates
    same_pairs = _compute_same_sentence_pair_metrics(
        sub["records"],
        {
            "p_no": (p_no, False),
            "z_rel": (sub["z_rel"], False),
            "ell_0": (sub["ell_0"], False),
            "1_minus_D": (1.0 - sub["D"], True),
            "E_video": (sub["E_video"], True),
            "C_V": (sub["C_V"], True),
        },
    )

    # Mechanism & R ranking changes vs L_base
    pos_idx = np.where(pos_mask)[0]
    if pos_idx.size > 0:
        changed = (sub["loc_s_ind"][pos_idx] != sub["base_s_ind"][pos_idx]) | (
            sub["loc_e_ind"][pos_idx] != sub["base_e_ind"][pos_idx]
        )
        improved = changed & (pos_only_ious[pos_idx] > base_only_ious[pos_idx] + 1e-9)
        worsened = changed & (pos_only_ious[pos_idx] + 1e-9 < base_only_ious[pos_idx])
        fix_05 = (base_only_ious[pos_idx] < 0.5) & (pos_only_ious[pos_idx] >= 0.5)
        break_05 = (base_only_ious[pos_idx] >= 0.5) & (pos_only_ious[pos_idx] < 0.5)
        r_change_rate = float(np.mean(changed) * 100.0)
        r_fix_rate = float(np.mean(improved) * 100.0)
        r_break_rate = float(np.mean(worsened) * 100.0)
        loc_fix_count = int(np.sum(fix_05))
        loc_break_count = int(np.sum(break_05))
    else:
        r_change_rate = r_fix_rate = r_break_rate = 0.0
        loc_fix_count = loc_break_count = 0

    def _split_mean(arr):
        return {
            "all": float(np.mean(arr)) if arr.size else 0.0,
            "pos": float(np.mean(arr[pos_mask])) if pos_mask.any() else 0.0,
            "neg": float(np.mean(arr[neg_mask])) if neg_mask.any() else 0.0,
        }

    mechanism = {
        "D": _split_mean(sub["D"]),
        "one_minus_D": _split_mean(1.0 - sub["D"]),
        "C_V": _split_mean(sub["C_V"]),
        "E_video": _split_mean(sub["E_video"]),
        "overload_rate": _split_mean(sub["overload_rate"]),
        "overload_mass": _split_mean(sub["overload_mass"]),
        "transport_l1_shift": _split_mean(sub["transport_l1_shift"]),
        "posthoc_clamp_rate": _split_mean(sub["posthoc_clamp_rate"]),
        "R_rank_change_rate": r_change_rate,
        "R_fix_rate": r_fix_rate,
        "R_break_rate": r_break_rate,
        "loc_fix_at_05_count": loc_fix_count,
        "loc_break_at_05_count": loc_break_count,
        "eval_time_sec": float(cache.get("eval_time_sec", 0.0)),
        "peak_mem_mb": float(cache.get("peak_mem_mb", 0.0)),
    }

    # Buckets on positives
    gt_s = sub["gt_s_ind"]
    gt_e = sub["gt_e_ind"]
    vl = sub["v_len"]
    gt_len = np.maximum(gt_e - gt_s + 1, 0)
    span_ratio = gt_len.astype(np.float64) / np.maximum(vl.astype(np.float64), 1.0)
    end_ratio = gt_e.astype(np.float64) / np.maximum(vl.astype(np.float64), 1.0)

    buckets = {
        "p_fg_lt_015": _compute_bucket_metrics(
            pos_mask & (span_ratio < 0.15), pos_only_ious, ious, accs, sub["loc_e_ind"], vl
        ),
        "single_frame": _compute_bucket_metrics(
            pos_mask & (gt_len == 1), pos_only_ious, ious, accs, sub["loc_e_ind"], vl
        ),
        "full_video": _compute_bucket_metrics(
            pos_mask & (gt_s == 1) & (gt_e == vl), pos_only_ious, ious, accs, sub["loc_e_ind"], vl
        ),
        "v_len_le_32": _compute_bucket_metrics(
            pos_mask & (vl <= 32), pos_only_ious, ious, accs, sub["loc_e_ind"], vl
        ),
        "v_len_33_96": _compute_bucket_metrics(
            pos_mask & (vl >= 33) & (vl <= 96), pos_only_ious, ious, accs, sub["loc_e_ind"], vl
        ),
        "v_len_97_127": _compute_bucket_metrics(
            pos_mask & (vl >= 97) & (vl <= 127), pos_only_ious, ious, accs, sub["loc_e_ind"], vl
        ),
        "v_len_eq_128": _compute_bucket_metrics(
            pos_mask & (vl >= 128), pos_only_ious, ious, accs, sub["loc_e_ind"], vl
        ),
        "mid_end": _compute_bucket_metrics(
            pos_mask & (end_ratio >= 0.33) & (end_ratio <= 0.67), pos_only_ious, ious, accs, sub["loc_e_ind"], vl
        ),
        "true_tail": _compute_bucket_metrics(
            pos_mask & (gt_e == vl), pos_only_ious, ious, accs, sub["loc_e_ind"], vl
        ),
        "non_tail": _compute_bucket_metrics(
            pos_mask & (gt_e < vl), pos_only_ious, ious, accs, sub["loc_e_ind"], vl
        ),
    }

    non_tail_mask = pos_mask & (gt_e < vl)
    true_tail_mask = pos_mask & (gt_e == vl)
    tail_stats = {
        "false_tail_rate_forced": float(np.mean(sub["loc_e_ind"][non_tail_mask] == vl[non_tail_mask]) * 100.0)
        if non_tail_mask.any() else 0.0,
        "false_tail_rate_accepted": float(
            np.mean((~pred_noans[non_tail_mask]) & (sub["loc_e_ind"][non_tail_mask] == vl[non_tail_mask])) * 100.0
        ) if non_tail_mask.any() else 0.0,
        "true_tail_recall_forced": float(np.mean(sub["loc_e_ind"][true_tail_mask] == vl[true_tail_mask]) * 100.0)
        if true_tail_mask.any() else 0.0,
        "true_tail_recall_accepted": float(
            np.mean((~pred_noans[true_tail_mask]) & (sub["loc_e_ind"][true_tail_mask] == vl[true_tail_mask])) * 100.0
        ) if true_tail_mask.any() else 0.0,
    }

    diagnostics = {
        "threshold": thr,
        "n_total": n_total,
        "n_pos": int(np.sum(pos_mask)),
        "n_neg": int(np.sum(neg_mask)),
        "pure_loc": {
            "pos_only_miou": pos_only_miou,
            "pos_only_r1_03": pos_only_r1_03,
            "pos_only_r1_05": pos_only_r1_05,
            "pos_only_r1_07": pos_only_r1_07,
            "start_abs_err_norm": float(np.mean(start_err_norm)) if start_err_norm else 0.0,
            "end_abs_err_norm": float(np.mean(end_err_norm)) if end_err_norm else 0.0,
            "pred_gt_width_ratio": float(np.mean(width_ratios)) if width_ratios else 0.0,
        },
        "refusal": {
            "acc": acc,
            "acc_has": acc_has,
            "acc_no": acc_no,
            "ece": ece,
            "auroc": auroc,
            "same_sentence_pair": same_pairs,
            "refusal_fix_count_vs_base": ref_fix_count,
            "refusal_break_count_vs_base": ref_break_count,
        },
        "joint": {
            "miou": miou,
            "r1_03": r1_03,
            "r1_05": r1_05,
            "r1_07": r1_07,
            "selection_score": 0.5 * (miou + acc),
            "pos_hit_05_rate": pos_hit_05,
            "pos_hit_07_rate": pos_hit_07,
            "miou_contrib_noans": miou_contrib_noans,
            "miou_contrib_hasans": miou_contrib_hasans,
        },
        "mechanism": mechanism,
        "buckets": buckets,
        "tail_stats": tail_stats,
        "stress_tests": cache.get("stress_tests", {}),
        "partial_word_overlap_proxy": (
            evaluate_partial_word_overlap_proxy(cache, proxy_pairs) if proxy_pairs is not None else {}
        ),
    }

    health = {
        "pos_only_miou": pos_only_miou,
        "acc_has": acc_has,
        "acc_no": acc_no,
        "auc_comb": auroc["p_no"],
        "auc_srel": auroc["z_rel"],
        "auc_smax": auroc["s_max"],
        "auc_dust": auroc["D"],
        "auc_cos": auroc["ell_0"],
        "pos_dust": mechanism["D"]["pos"],
        "neg_dust": mechanism["D"]["neg"],
        "selection_score": diagnostics["joint"]["selection_score"],
        "ece": ece,
        "diagnostics": diagnostics,
    }

    return {
        "r1_03": r1_03,
        "r1_05": r1_05,
        "r1_07": r1_07,
        "miou": miou,
        "acc": acc,
        "health": health,
        "diagnostics": diagnostics,
        "p_no": p_no,
    }


def scan_thresholds_on_select(
    cache,
    select_indices,
    calibrator=None,
    p_no_override=None,
    t_min=0.10,
    t_max=0.90,
    step=0.02,
):
    """Scan thresholds `[0.10, 0.90]` step `0.02` on select split using `0.5*(mIoU + Acc)`.

    Tie-breaker: closest to `0.5` (then smaller threshold).
    """
    n_steps = int(round((float(t_max) - float(t_min)) / float(step))) + 1
    thresholds = [round(float(t_min) + i * float(step), 4) for i in range(n_steps)]

    sub = _subset_cache(cache, select_indices)
    if p_no_override is not None:
        p_no = np.asarray(p_no_override, dtype=np.float64)
        if p_no.shape[0] == len(cache["records"]):
            p_no = p_no[np.asarray(select_indices, dtype=np.int64)]
    elif calibrator is not None:
        p_no = predict_calibrator(calibrator, sub)
    else:
        p_no = sub["raw_refusal_score"]

    best_key = None
    best_row = None
    curve = []
    for t in thresholds:
        ev = evaluate_v2_from_cache(sub, threshold=t, p_no_override=p_no)
        sel = 0.5 * (ev["miou"] + ev["acc"])
        row = {
            "threshold": float(t),
            "selection_score": float(sel),
            "miou": float(ev["miou"]),
            "acc": float(ev["acc"]),
            "acc_has": float(ev["health"]["acc_has"]),
            "acc_no": float(ev["health"]["acc_no"]),
            "r1_05": float(ev["r1_05"]),
        }
        curve.append(row)
        # Round selection score to 1e-9 so floating noise doesn't break ties arbitrarily
        key = (-round(sel, 9), abs(float(t) - 0.5), float(t))
        if best_key is None or key < best_key:
            best_key = key
            best_row = row

    return best_row, curve


def select_checkpoint_and_threshold(
    candidates,
    split_manifest,
    calibrator_mode="three_way",
    l2_reg=1e-3,
    max_iter=300,
    tol=1e-10,
    cross_fit=False,
):
    """Select best checkpoint & single frozen threshold `t_B` strictly on val_select.

    Each item in `candidates` is a dict:
      `{"epoch": int, "global_step": int, "ckpt_path": str, "model_tag": str, "cache": dict}`
    Tie-breaker: higher `0.5*(mIoU+Acc)` -> earlier `epoch` -> earlier `global_step` -> `|t-0.5|`.
    """
    if not candidates:
        raise ValueError("No candidates passed to select_checkpoint_and_threshold")

    best_key = None
    best_entry = None
    history = []

    for cand in candidates:
        cache = cand["cache"]
        cals = fit_calibrator_pair(
            cache, split_manifest, l2_reg=l2_reg, max_iter=max_iter, tol=tol, cross_fit=cross_fit
        )
        active_cal = cals[calibrator_mode] if calibrator_mode in ("two_way", "three_way") else None
        best_thr_row, curve = scan_thresholds_on_select(
            cache, split_manifest["select_indices"], calibrator=active_cal
        )
        epoch = int(cand.get("epoch", 0))
        step = int(cand.get("global_step", 0))
        sel_score = float(best_thr_row["selection_score"])
        thr = float(best_thr_row["threshold"])

        history.append({
            "epoch": epoch,
            "global_step": step,
            "ckpt_path": cand.get("ckpt_path", ""),
            "t_B": thr,
            "selection_score": sel_score,
            "miou": best_thr_row["miou"],
            "acc": best_thr_row["acc"],
        })

        key = (-round(sel_score, 9), epoch, step, abs(thr - 0.5), thr)
        if best_key is None or key < best_key:
            best_key = key
            best_entry = {
                "cand": cand,
                "calibrators": cals,
                "best_thr_row": best_thr_row,
                "curve": curve,
            }

    chosen_cand = best_entry["cand"]
    cals = best_entry["calibrators"]
    bundle = {
        "model_version": "v2",
        "model_tag": chosen_cand.get("model_tag", ""),
        "ckpt_path": chosen_cand.get("ckpt_path", ""),
        "ckpt_epoch": int(chosen_cand.get("epoch", 0)),
        "ckpt_step": int(chosen_cand.get("global_step", 0)),
        "calibrator_mode": calibrator_mode,
        "t_B": float(best_entry["best_thr_row"]["threshold"]),
        "selection_score": float(best_entry["best_thr_row"]["selection_score"]),
        "select_metrics": best_entry["best_thr_row"],
        "calibrators": {
            "two_way": cals["two_way"],
            "three_way": cals["three_way"],
        },
        "split_manifest": {
            "seed": split_manifest["seed"],
            "cal_ratio": split_manifest["cal_ratio"],
            "n_folds": split_manifest["n_folds"],
            "cal_indices": split_manifest["cal_indices"],
            "select_indices": split_manifest["select_indices"],
            "stats": split_manifest["stats"],
        },
        "configs": chosen_cand.get("configs", {}),
        "selection_history": history,
    }
    return bundle


def save_calibrator_bundle(path, bundle):
    parent = os.path.dirname(path)
    if parent and not os.path.exists(parent):
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(bundle, f, indent=2, sort_keys=True)


def load_calibrator_bundle(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def cross_evaluate_localization_refusal(
    cache_a,
    p_no_a,
    thr_a,
    cache_b,
    p_no_b,
    thr_b,
    label_a="B2",
    label_b="O2/O3",
):
    """2x2 cross-recomputation separating localization vs refusal vs interaction.

    Evaluates on identical aligned samples:
      - (loc=A, ref=A): pure A
      - (loc=B, ref=A): A's refusal decision + B's localization boxes
      - (loc=A, ref=B): A's localization boxes + B's refusal decision
      - (loc=B, ref=B): pure B
    """
    if len(cache_a["records"]) != len(cache_b["records"]):
        raise ValueError("Mismatched sample count in 2x2 cross evaluation")
    if cache_a["sample_ids"] != cache_b["sample_ids"]:
        raise ValueError("Mismatched sample_ids in 2x2 cross evaluation")

    def _run_combo(loc_cache, p_no, thr):
        ev = evaluate_v2_from_cache(loc_cache, threshold=thr, p_no_override=p_no)
        return {
            "miou": ev["miou"],
            "r1_03": ev["r1_03"],
            "r1_05": ev["r1_05"],
            "r1_07": ev["r1_07"],
            "acc": ev["acc"],
            "acc_has": ev["health"]["acc_has"],
            "acc_no": ev["health"]["acc_no"],
            "pos_only_miou": ev["diagnostics"]["pure_loc"]["pos_only_miou"],
            "selection_score": ev["diagnostics"]["joint"]["selection_score"],
        }

    aa = _run_combo(cache_a, p_no_a, thr_a)
    ba = _run_combo(cache_b, p_no_a, thr_a)
    ab = _run_combo(cache_a, p_no_b, thr_b)
    bb = _run_combo(cache_b, p_no_b, thr_b)

    decomp = {}
    for k in ("miou", "r1_05", "r1_07", "acc", "acc_has", "acc_no", "selection_score"):
        decomp[k] = {
            "total_delta": bb[k] - aa[k],
            "loc_delta": ba[k] - aa[k],
            "ref_delta": ab[k] - aa[k],
            "interaction_delta": bb[k] - ba[k] - ab[k] + aa[k],
        }

    return {
        "labels": {"A": label_a, "B": label_b},
        "loc_A_ref_A": aa,
        "loc_B_ref_A": ba,
        "loc_A_ref_B": ab,
        "loc_B_ref_B": bb,
        "decomposition": decomp,
    }


def format_v2_report(eval_res, epoch=None, global_step=None, tag="v2"):
    d = eval_res["diagnostics"]
    pl = d["pure_loc"]
    rf = d["refusal"]
    jt = d["joint"]
    mc = d["mechanism"]
    ts = d["tail_stats"]
    auc = rf["auroc"]

    lines = [
        "Epoch {}, Step {} [{} @thr={:.2f}]:".format(epoch, global_step, tag, d["threshold"]),
        "Rank@1, IoU_ans=0.3: {:.2f}\tRank@1, IoU_ans=0.5: {:.2f}\tRank@1, IoU_ans=0.7: {:.2f}\tmean IoU_ans: {:.2f}".format(
            jt["r1_03"], jt["r1_05"], jt["r1_07"], jt["miou"]
        ),
        "Noanswer Accuracy Rate: {:.2f}\tHasanswer Accuracy Rate: {:.2f}\tACC Rate: {:.2f}\t0.5(mIoU+Acc): {:.2f}".format(
            rf["acc_no"], rf["acc_has"], rf["acc"], jt["selection_score"]
        ),
        "mIoU Contrib (NoAns/HasAns): {:.2f}/{:.2f} | PosHit@0.5/0.7: {:.2f}%/{:.2f}%".format(
            jt["miou_contrib_noans"], jt["miou_contrib_hasans"], jt["pos_hit_05_rate"], jt["pos_hit_07_rate"]
        ),
        "PureLoc | PosOnly-mIoU: {:.2f} | R1@0.3/0.5/0.7: {:.2f}/{:.2f}/{:.2f} | |ds|/D: {:.4f} | |de|/D: {:.4f} | W_ratio: {:.3f}".format(
            pl["pos_only_miou"], pl["pos_only_r1_03"], pl["pos_only_r1_05"], pl["pos_only_r1_07"],
            pl["start_abs_err_norm"], pl["end_abs_err_norm"], pl["pred_gt_width_ratio"],
        ),
        "Refusal | ECE: {:.4f} | AUROC(p_no/z_rel/ell0/ell_sup/1-D/smax): {:.4f}/{:.4f}/{:.4f}/{:.4f}/{:.4f}/{:.4f} | Fix/Break: {}/{}".format(
            rf["ece"], auc["p_no"], auc["z_rel"], auc["ell_0"], auc["ell_support"],
            auc["D"], auc["s_max"], rf["refusal_fix_count_vs_base"], rf["refusal_break_count_vs_base"],
        ),
        "Mech | D(Pos/Neg): {:.3f}/{:.3f} | C_V(Pos/Neg): {:.3f}/{:.3f} | E_video(Pos/Neg): {:.3f}/{:.3f} | OverRate(Pos/Neg): {:.3f}/{:.3f} | L1Shift: {:.3f}".format(
            mc["D"]["pos"], mc["D"]["neg"], mc["C_V"]["pos"], mc["C_V"]["neg"],
            mc["E_video"]["pos"], mc["E_video"]["neg"], mc["overload_rate"]["pos"],
            mc["overload_rate"]["neg"], mc["transport_l1_shift"]["all"],
        ),
        "Tail | FalseTail(forced/acc): {:.2f}%/{:.2f}% | TrueTailRecall(forced/acc): {:.2f}%/{:.2f}% | R_chg/fix/brk: {:.2f}%/{:.2f}%/{:.2f}%".format(
            ts["false_tail_rate_forced"], ts["false_tail_rate_accepted"],
            ts["true_tail_recall_forced"], ts["true_tail_recall_accepted"],
            mc["R_rank_change_rate"], mc["R_fix_rate"], mc["R_break_rate"],
        ),
    ]
    if d.get("stress_tests"):
        st = d["stress_tests"]
        lines.append(
            "Stress R(G)>R(I) | trunc: {:.2f}% | expand: {:.2f}% | shift: {:.2f}% | tail: {:.2f}% | overall: {:.2f}%".format(
                st.get("truncated", {}).get("win_rate", 0.0),
                st.get("expanded", {}).get("win_rate", 0.0),
                st.get("shifted", {}).get("win_rate", 0.0),
                st.get("tail_extended", {}).get("win_rate", 0.0),
                st.get("overall", {}).get("win_rate", 0.0),
            )
        )
    return "\n".join(lines) + "\n"


def evaluate_v2_epoch_with_split(
    cache,
    split_manifest,
    calibrator_mode="three_way",
    l2_reg=1e-3,
    max_iter=300,
    tol=1e-10,
):
    """Convenience helper for epoch validation: fit 2-way/3-way on cal, scan t_B on select."""
    cals = None
    active_cal = None
    if calibrator_mode in ("two_way", "three_way"):
        cals = fit_calibrator_pair(cache, split_manifest, l2_reg=l2_reg, max_iter=max_iter, tol=tol)
        active_cal = cals[calibrator_mode]
    best_thr_row, _ = scan_thresholds_on_select(
        cache, split_manifest["select_indices"], calibrator=active_cal
    )
    select_eval = evaluate_v2_from_cache(
        cache,
        threshold=best_thr_row["threshold"],
        calibrator=active_cal,
        indices=split_manifest["select_indices"],
    )
    return select_eval, best_thr_row, cals


def model_eval(
    model,
    data_loader,
    device,
    max_pos_len,
    threshold,
    mode='test',
    epoch=None,
    global_step=None,
    return_health=False,
    model_version='v1',
    calibrator_bundle=None,
    calibrator_mode=None,
    return_diagnostics=False,
    compute_stress_tests=False,
    train_word_df=None,
    total_train_queries=0,
    known_pos_spans=None,
):
    version = normalize_model_version(model_version)
    if version == "v1":
        return _model_eval_v1(
            model=model,
            data_loader=data_loader,
            device=device,
            max_pos_len=max_pos_len,
            threshold=threshold,
            mode=mode,
            epoch=epoch,
            global_step=global_step,
            return_health=return_health,
        )

    proxy_pairs = None
    query_eval_spans_map = None
    if train_word_df is not None and total_train_queries > 0:
        raw_records = getattr(getattr(data_loader, "dataset", None), "dataset", None)
        if raw_records is not None:
            proxy_pairs = compute_partial_word_overlap_proxy_pairs(
                raw_records, train_word_df=train_word_df, total_train_queries=total_train_queries
            )
            query_eval_spans_map = build_proxy_span_eval_map(proxy_pairs)

    cache = collect_v2_eval_outputs(
        model=model,
        data_loader=data_loader,
        device=device,
        max_pos_len=max_pos_len,
        mode=mode,
        compute_stress_tests=compute_stress_tests,
        known_pos_spans=known_pos_spans,
        query_eval_spans_map=query_eval_spans_map,
    )
    if proxy_pairs is None and train_word_df is not None and total_train_queries > 0:
        proxy_pairs = compute_partial_word_overlap_proxy_pairs(
            cache["records"], train_word_df=train_word_df, total_train_queries=total_train_queries
        )

    eval_res = evaluate_v2_from_cache(
        cache=cache,
        threshold=threshold,
        calibrator_bundle=calibrator_bundle,
        calibrator_mode=calibrator_mode,
        proxy_pairs=proxy_pairs,
    )
    score_str = format_v2_report(eval_res, epoch=epoch, global_step=global_step, tag="v2")
    if return_diagnostics:
        return (
            eval_res["r1_03"],
            eval_res["r1_05"],
            eval_res["r1_07"],
            eval_res["miou"],
            eval_res["acc"],
            score_str,
            eval_res["health"],
            eval_res["diagnostics"],
        )
    if return_health:
        return (
            eval_res["r1_03"],
            eval_res["r1_05"],
            eval_res["r1_07"],
            eval_res["miou"],
            eval_res["acc"],
            score_str,
            eval_res["health"],
        )
    return (
        eval_res["r1_03"],
        eval_res["r1_05"],
        eval_res["r1_07"],
        eval_res["miou"],
        eval_res["acc"],
        score_str,
    )
