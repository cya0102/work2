import hashlib
import math
import re
from collections import defaultdict

import numpy as np
from sklearn.metrics import roc_auc_score

from .utils import compute_temporal_iou_batch_cross

PROXY_STOPWORDS = frozenset({
    "the", "and", "for", "with", "from", "into", "onto", "that", "this",
    "they", "their", "them", "then", "than", "there", "here", "while",
    "where", "when", "what", "who", "whom", "whose", "which", "are",
    "was", "were", "been", "being", "has", "have", "had", "does", "did",
    "not", "but", "out", "off", "over", "under", "again", "after",
    "before", "about", "around", "through", "during", "some", "one",
    "two", "man", "woman", "person", "people", "guy", "girl", "boy",
    "his", "her", "its", "him", "she", "he", "begins", "begin", "starts",
    "start", "continues", "continue", "another", "other", "then",
})
PROXY_TOKEN_REGEX = r"[a-z]+"
PROXY_MIN_TOKEN_LEN = 3
PROXY_RULE_NAME = "video_pos_query_content_token_overlap"
PROXY_RULE_VERSION = "1.0"


def _to_float(val):
    if val is None:
        return None
    if hasattr(val, "detach"):
        return float(val.detach().cpu().item())
    return float(val)


def _logit_from_prob(p, eps=1e-6):
    p = min(max(float(p), eps), 1.0 - eps)
    return float(math.log(p / (1.0 - p)))


def compute_max_iou(pred_span, gt_windows):
    """Compute max temporal IoU between a single [s, e] span and GT windows using IoU only."""
    if pred_span is None or gt_windows is None or len(gt_windows) == 0:
        return 0.0
    p = np.asarray([pred_span[:2]], dtype=np.float64)
    g = np.asarray([w[:2] for w in gt_windows], dtype=np.float64)
    if p.shape != (1, 2) or g.ndim != 2 or g.shape[1] != 2:
        return 0.0
    if not (np.isfinite(p).all() and np.isfinite(g).all()):
        return 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        iou_mat = compute_temporal_iou_batch_cross(p, g)[0]
    iou_mat = np.nan_to_num(iou_mat, nan=0.0, posinf=0.0, neginf=0.0)
    return float(np.max(iou_mat)) if iou_mat.size > 0 else 0.0


def assign_video_folds(vids, n_folds=5, seed=42):
    """Deterministic video-grouped fold assignment (all copies of a vid share one fold)."""
    if n_folds < 2:
        raise ValueError(f"n_folds must be >= 2, got {n_folds}")
    unique_vids = sorted(set(str(v) for v in vids))
    if len(unique_vids) < n_folds:
        raise ValueError(
            f"Cannot create {n_folds} video-grouped folds from only {len(unique_vids)} unique videos."
        )
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(unique_vids))
    vid_to_fold = {}
    for rank, idx in enumerate(perm):
        vid_to_fold[unique_vids[idx]] = int(rank % n_folds)
    return np.asarray([vid_to_fold[str(v)] for v in vids], dtype=np.int64)


def _validate_binary_inputs(scores, y, ious=None, strict=False):
    scores = np.asarray(scores, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    if scores.ndim != 1 or y.ndim != 1 or len(scores) != len(y):
        msg = f"Invalid shapes: scores={scores.shape}, y={y.shape}"
        if strict:
            raise ValueError(msg)
        return False, msg, None, None, None
    if ious is not None:
        ious = np.asarray(ious, dtype=np.float64)
        if ious.ndim != 1 or len(ious) != len(y):
            msg = f"Invalid ious shape: ious={ious.shape}, y={y.shape}"
            if strict:
                raise ValueError(msg)
            return False, msg, None, None, None
        if not np.isfinite(ious).all():
            msg = "non_finite_ious"
            if strict:
                raise ValueError(msg)
            return False, msg, None, None, None
    if len(y) == 0:
        msg = "empty_input"
        if strict:
            raise ValueError(msg)
        return False, msg, None, None, None
    if not np.isfinite(scores).all():
        msg = "non_finite_scores"
        if strict:
            raise ValueError(msg)
        return False, msg, None, None, None
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        msg = f"missing_class(n_pos={n_pos}, n_neg={n_neg})"
        if strict:
            raise ValueError(msg)
        return False, msg, scores, y, ious
    if np.all(scores == scores[0]):
        return True, "all_equal", scores, y, ious
    return True, "ok", scores, y, ious


def safe_auroc(scores, y, strict=False):
    """Compute AUROC with explicit status; return None when undefined."""
    ok, status, s, yy, _ = _validate_binary_inputs(scores, y, strict=strict)
    if not ok or status == "all_equal":
        if strict and status == "all_equal":
            raise ValueError("all_equal_scores")
        return None, status
    return float(roc_auc_score(yy, s)), "ok"


def _compute_accept_metrics(accept, y, ious, status="ok"):
    """Compute decoupled open-set metrics using boolean acceptance mask."""
    pos = y == 1
    neg = y == 0
    n_pos = int(np.sum(pos))
    n_neg = int(np.sum(neg))
    n_pos_acc = int(np.sum(accept & pos))
    n_neg_acc = int(np.sum(accept & neg))

    actual_tpr = float(n_pos_acc / n_pos) if n_pos > 0 else None
    actual_fpr = float(n_neg_acc / n_neg) if n_neg > 0 else None
    pre50 = float(np.mean(ious[pos] >= 0.5)) if n_pos > 0 else None
    pre70 = float(np.mean(ious[pos] >= 0.7)) if n_pos > 0 else None
    e2e50 = float(np.mean(accept[pos] & (ious[pos] >= 0.5))) if n_pos > 0 else None
    e2e70 = float(np.mean(accept[pos] & (ious[pos] >= 0.7))) if n_pos > 0 else None
    acchit50 = float(np.mean(ious[pos & accept] >= 0.5)) if n_pos_acc > 0 else None
    acchit70 = float(np.mean(ious[pos & accept] >= 0.7)) if n_pos_acc > 0 else None
    pair50 = float((np.sum(pos & accept & (ious >= 0.5)) + np.sum(neg & (~accept))) / len(y))
    pair70 = float((np.sum(pos & accept & (ious >= 0.7)) + np.sum(neg & (~accept))) / len(y))

    return {
        "status": status,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "n_pos_acc": n_pos_acc,
        "n_neg_acc": n_neg_acc,
        "actual_tpr": actual_tpr,
        "actual_fpr": actual_fpr,
        "Pre@0.5": pre50,
        "Pre@0.7": pre70,
        "E2E@0.5": e2e50,
        "E2E@0.7": e2e70,
        "AccHit@0.5": acchit50,
        "AccHit@0.7": acchit70,
        "Pair-R1@0.5": pair50,
        "Pair-R1@0.7": pair70,
    }


def _empty_metrics(status, y=None):
    n_pos = int(np.sum(np.asarray(y) == 1)) if y is not None else 0
    n_neg = int(np.sum(np.asarray(y) == 0)) if y is not None else 0
    return {
        "status": status,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "n_pos_acc": None,
        "n_neg_acc": None,
        "actual_tpr": None,
        "actual_fpr": None,
        "Pre@0.5": None,
        "Pre@0.7": None,
        "E2E@0.5": None,
        "E2E@0.7": None,
        "AccHit@0.5": None,
        "AccHit@0.7": None,
        "Pair-R1@0.5": None,
        "Pair-R1@0.7": None,
    }


def calibrate_fpr_threshold(neg_scores, alpha=0.15, strict_budget=False):
    """Calibrate strict `>=` threshold targeting FPR <= alpha on negative calibration scores."""
    neg_scores = np.asarray(neg_scores, dtype=np.float64)
    if len(neg_scores) == 0 or not np.isfinite(neg_scores).all():
        raise ValueError("neg_scores must be non-empty and finite")
    thr = float(np.quantile(neg_scores, 1.0 - float(alpha)))
    while strict_budget and float(np.mean(neg_scores >= thr)) > float(alpha):
        greater = np.sort(np.unique(neg_scores[neg_scores > thr]))
        if len(greater) > 0:
            thr = float(greater[0])
        else:
            thr = float(np.nextafter(thr, np.inf))
            break
    return thr


def calibrate_best_pair_threshold(scores, y, ious, iou_thr=0.5):
    """Exact threshold maximizing Pair-R1@iou_thr under strict `score >= thr` acceptance."""
    scores = np.asarray(scores, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    ious = np.asarray(ious, dtype=np.float64)

    hit_pos_scores = np.sort(scores[(y == 1) & (ious >= iou_thr)])
    neg_scores = np.sort(scores[y == 0])
    n_hit = len(hit_pos_scores)
    n_neg = len(neg_scores)

    uniq = np.unique(scores)
    # Also consider rejecting all samples.
    candidates = np.append(uniq, float(np.nextafter(uniq[-1], np.inf)))

    # Strict `>=`: count >= thr = N - searchsorted(sorted_arr, thr, side='left')
    tp_hits = n_hit - np.searchsorted(hit_pos_scores, candidates, side="left")
    tn_cnt = np.searchsorted(neg_scores, candidates, side="left")
    pair_correct = tp_hits + tn_cnt
    best_idx = int(np.argmax(pair_correct))
    return float(candidates[best_idx])


def eval_dev_tpr(scores, y, ious, target_tpr=0.80, strict=False):
    """In-sample operating point: dev@TPR{target_tpr*100} with strict `score >= thr`."""
    ok, status, s, yy, ii = _validate_binary_inputs(scores, y, ious, strict=strict)
    if not ok:
        out = _empty_metrics(status, y)
        out["target_tpr"] = float(target_tpr)
        out["threshold"] = None
        return out
    pos_scores = s[yy == 1]
    thr = float(np.quantile(pos_scores, 1.0 - float(target_tpr)))
    accept = s >= thr
    out = _compute_accept_metrics(accept, yy, ii, status=status)
    out["target_tpr"] = float(target_tpr)
    out["threshold"] = thr
    return out


def eval_oof_tpr(scores, y, ious, folds, target_tpr=0.80, strict=False):
    """Out-of-fold operating point: OOF@TPR{target_tpr*100} with strict `score >= thr`."""
    ok, status, s, yy, ii = _validate_binary_inputs(scores, y, ious, strict=strict)
    folds = np.asarray(folds, dtype=np.int64)
    if not ok:
        out = _empty_metrics(status, y)
        out["target_tpr"] = float(target_tpr)
        out["fold_thresholds"] = {}
        return out
    if len(folds) != len(yy):
        raise ValueError(f"folds length {len(folds)} != y length {len(yy)}")

    unique_folds = sorted(int(f) for f in np.unique(folds))
    accept = np.zeros(len(yy), dtype=bool)
    fold_thresholds = {}
    for f in unique_folds:
        cal_pos = s[(folds != f) & (yy == 1)]
        if len(cal_pos) == 0:
            msg = f"fold_{f}_no_calibration_positives"
            if strict:
                raise ValueError(msg)
            out = _empty_metrics(msg, yy)
            out["target_tpr"] = float(target_tpr)
            out["fold_thresholds"] = fold_thresholds
            return out
        thr_f = float(np.quantile(cal_pos, 1.0 - float(target_tpr)))
        fold_thresholds[str(f)] = thr_f
        val_mask = folds == f
        accept[val_mask] = s[val_mask] >= thr_f

    out = _compute_accept_metrics(accept, yy, ii, status=status)
    out["target_tpr"] = float(target_tpr)
    out["fold_thresholds"] = fold_thresholds
    return out


def eval_oof_fpr(scores, y, ious, folds, alpha=0.15, strict_budget=False, strict=False):
    """Out-of-fold operating point: OOF@FPR{alpha*100} with strict `score >= thr`."""
    ok, status, s, yy, ii = _validate_binary_inputs(scores, y, ious, strict=strict)
    folds = np.asarray(folds, dtype=np.int64)
    if not ok:
        out = _empty_metrics(status, y)
        out["alpha"] = float(alpha)
        out["strict_budget"] = bool(strict_budget)
        out["fpr_overshoot"] = None
        out["fold_thresholds"] = {}
        return out
    if len(folds) != len(yy):
        raise ValueError(f"folds length {len(folds)} != y length {len(yy)}")

    unique_folds = sorted(int(f) for f in np.unique(folds))
    accept = np.zeros(len(yy), dtype=bool)
    fold_thresholds = {}
    for f in unique_folds:
        cal_neg = s[(folds != f) & (yy == 0)]
        if len(cal_neg) == 0:
            msg = f"fold_{f}_no_calibration_negatives"
            if strict:
                raise ValueError(msg)
            out = _empty_metrics(msg, yy)
            out["alpha"] = float(alpha)
            out["strict_budget"] = bool(strict_budget)
            out["fpr_overshoot"] = None
            out["fold_thresholds"] = fold_thresholds
            return out
        thr_f = calibrate_fpr_threshold(cal_neg, alpha=alpha, strict_budget=strict_budget)
        fold_thresholds[str(f)] = thr_f
        val_mask = folds == f
        accept[val_mask] = s[val_mask] >= thr_f

    out = _compute_accept_metrics(accept, yy, ii, status=status)
    out["alpha"] = float(alpha)
    out["strict_budget"] = bool(strict_budget)
    out["fpr_overshoot"] = float(out["actual_fpr"] - alpha) if out["actual_fpr"] is not None else None
    out["fold_thresholds"] = fold_thresholds
    return out


def eval_oof_best_pair(scores, y, ious, folds, strict=False):
    """Out-of-fold operating point maximizing Pair-R1@0.5 on calibration folds."""
    ok, status, s, yy, ii = _validate_binary_inputs(scores, y, ious, strict=strict)
    folds = np.asarray(folds, dtype=np.int64)
    if not ok:
        out = _empty_metrics(status, y)
        out["fold_thresholds"] = {}
        return out
    if len(folds) != len(yy):
        raise ValueError(f"folds length {len(folds)} != y length {len(yy)}")

    unique_folds = sorted(int(f) for f in np.unique(folds))
    accept = np.zeros(len(yy), dtype=bool)
    fold_thresholds = {}
    for f in unique_folds:
        cal_mask = folds != f
        if not (np.any(yy[cal_mask] == 1) and np.any(yy[cal_mask] == 0)):
            msg = f"fold_{f}_missing_calibration_class"
            if strict:
                raise ValueError(msg)
            out = _empty_metrics(msg, yy)
            out["fold_thresholds"] = fold_thresholds
            return out
        thr_f = calibrate_best_pair_threshold(s[cal_mask], yy[cal_mask], ii[cal_mask], iou_thr=0.5)
        fold_thresholds[str(f)] = thr_f
        val_mask = folds == f
        accept[val_mask] = s[val_mask] >= thr_f

    out = _compute_accept_metrics(accept, yy, ii, status=status)
    out["fold_thresholds"] = fold_thresholds
    return out


def eval_frozen_threshold(scores, y, ious, threshold, strict=False):
    """Evaluate a frozen scalar threshold on held-out test data using strict `score >= thr`."""
    ok, status, s, yy, ii = _validate_binary_inputs(scores, y, ious, strict=strict)
    thr = float(threshold)
    if not ok:
        out = _empty_metrics(status, y)
        out["threshold"] = thr
        return out
    if not math.isfinite(thr):
        msg = "non_finite_threshold"
        if strict:
            raise ValueError(msg)
        out = _empty_metrics(msg, yy)
        out["threshold"] = thr
        return out
    accept = s >= thr
    out = _compute_accept_metrics(accept, yy, ii, status=status)
    out["threshold"] = thr
    return out


def _tokenize_query(query_text):
    tokens = re.findall(PROXY_TOKEN_REGEX, str(query_text).lower())
    return {t for t in tokens if len(t) >= PROXY_MIN_TOKEN_LEN and t not in PROXY_STOPWORDS}


def build_shared_word_proxy_mask(rows):
    """Identify negative samples whose query shares content tokens with a positive query on the same video.

    Returns:
        (mask_bool_np, metadata_dict)
    """
    vid_pos_tokens = defaultdict(set)
    for r in rows:
        if int(r["y"]) == 1:
            vid_pos_tokens[str(r["vid"])].update(_tokenize_query(r.get("query", "")))

    mask = np.zeros(len(rows), dtype=bool)
    shared_keys = []
    shared_vids = set()
    n_other_neg = 0

    for i, r in enumerate(rows):
        if int(r["y"]) != 0:
            continue
        vid = str(r["vid"])
        q_tokens = _tokenize_query(r.get("query", ""))
        pos_tokens = vid_pos_tokens.get(vid)
        if pos_tokens and (q_tokens & pos_tokens):
            mask[i] = True
            shared_keys.append(f"{vid}::{r.get('qid', i)}")
            shared_vids.add(vid)
        else:
            n_other_neg += 1

    shared_keys_sorted = sorted(shared_keys)
    sha = hashlib.sha256("\n".join(shared_keys_sorted).encode("utf-8")).hexdigest()
    meta = {
        "rule_name": PROXY_RULE_NAME,
        "version": PROXY_RULE_VERSION,
        "stopwords": sorted(PROXY_STOPWORDS),
        "min_token_len": PROXY_MIN_TOKEN_LEN,
        "token_regex": PROXY_TOKEN_REGEX,
        "n_shared_neg": int(np.sum(mask)),
        "n_other_neg": int(n_other_neg),
        "n_shared_videos": len(shared_vids),
        "sample_keys_sha256": sha,
    }
    return mask, meta


def _occurrence_key_map(items):
    counts = defaultdict(int)
    mapping = {}
    for item in items:
        base = (str(item["vid"]), str(item["qid"]))
        occ = counts[base]
        counts[base] += 1
        mapping[(base[0], base[1], occ)] = item
    return mapping


def submission_to_rows(submission, ground_truth):
    """Align submission and ground_truth strictly by (vid, qid, occurrence) into unified row dicts."""
    sub_map = _occurrence_key_map(submission)
    gt_map = _occurrence_key_map(ground_truth)
    if set(sub_map.keys()) != set(gt_map.keys()):
        missing_in_sub = len(set(gt_map.keys()) - set(sub_map.keys()))
        missing_in_gt = len(set(sub_map.keys()) - set(gt_map.keys()))
        raise ValueError(
            f"Submission/GT (vid, qid, occ) key mismatch: "
            f"missing_in_sub={missing_in_sub}, missing_in_gt={missing_in_gt}"
        )

    rows = []
    for key in sorted(gt_map.keys()):
        gt = gt_map[key]
        pred = sub_map[key]
        is_no_answer = bool(gt.get("no_answer", False))
        y = 0 if is_no_answer else 1
        gt_windows = [] if y == 0 else gt.get("relevant_windows", [])

        if "top1_span" in pred and pred["top1_span"] is not None:
            top1_span = [float(x) for x in pred["top1_span"][:2]]
        elif "pred_relevant_windows" in pred and len(pred["pred_relevant_windows"]) > 0:
            top1_span = [float(x) for x in pred["pred_relevant_windows"][0][:2]]
        else:
            top1_span = [0.0, 0.0]

        top1_iou = 0.0 if y == 0 else compute_max_iou(top1_span, gt_windows)

        g_logit = _to_float(pred.get("g_logit"))
        p_logit = _to_float(pred.get("p_logit"))
        gp_logit = _to_float(pred.get("gp_logit"))

        if g_logit is None and "relavent_score" in pred and pred["relavent_score"] is not None:
            g_logit = _logit_from_prob(_to_float(pred["relavent_score"]))

        if gp_logit is None and g_logit is not None and p_logit is not None:
            gp_logit = float(g_logit + p_logit)

        row = {
            "vid": gt["vid"],
            "qid": gt["qid"],
            "query": gt.get("query", ""),
            "y": y,
            "duration": float(gt.get("duration", 0.0)),
            "gt": gt_windows,
            "top1_cand_idx": int(pred["top1_cand_idx"]) if "top1_cand_idx" in pred else -1,
            "top1_span": top1_span,
            "top1_iou": top1_iou,
            "n_valid_cands": int(pred["n_valid_cands"]) if "n_valid_cands" in pred else -1,
        }
        if g_logit is not None:
            row["g_logit"] = g_logit
        if p_logit is not None:
            row["p_logit"] = p_logit
        if gp_logit is not None:
            row["gp_logit"] = gp_logit
        rows.append(row)
    return rows


def eval_openset_unified(rows_or_sub,
                         ground_truth=None,
                         n_folds=5,
                         seed=42,
                         alpha=0.15,
                         strict_budget=False,
                         strict=False):
    """Unified decoupled open-set evaluation across available readouts (g, p, gp)."""
    rows = submission_to_rows(rows_or_sub, ground_truth) if ground_truth is not None else list(rows_or_sub)
    if len(rows) == 0:
        return {"status": "empty_input", "readouts": {}}

    vids = [r["vid"] for r in rows]
    y = np.asarray([int(r["y"]) for r in rows], dtype=np.int64)
    ious = np.asarray([float(r["top1_iou"]) for r in rows], dtype=np.float64)
    folds = assign_video_folds(vids, n_folds=n_folds, seed=seed)

    pos_mask = y == 1
    pre50 = float(np.mean(ious[pos_mask] >= 0.5)) if np.any(pos_mask) else None
    pre70 = float(np.mean(ious[pos_mask] >= 0.7)) if np.any(pos_mask) else None

    readout_map = [("g", "g_logit"), ("p", "p_logit"), ("gp", "gp_logit")]
    readout_results = {}
    for name, key in readout_map:
        if not all(key in r and r[key] is not None for r in rows):
            continue
        scores = np.asarray([float(r[key]) for r in rows], dtype=np.float64)
        auroc, auroc_status = safe_auroc(scores, y, strict=strict)
        dev_tpr80 = eval_dev_tpr(scores, y, ious, target_tpr=0.80, strict=strict)
        oof_tpr80 = eval_oof_tpr(scores, y, ious, folds, target_tpr=0.80, strict=strict)
        oof_fpr = eval_oof_fpr(
            scores, y, ious, folds, alpha=alpha, strict_budget=strict_budget, strict=strict
        )
        oof_best = eval_oof_best_pair(scores, y, ious, folds, strict=strict)
        readout_results[name] = {
            "AUROC": auroc,
            "AUROC_status": auroc_status,
            "Pre@0.5": pre50,
            "Pre@0.7": pre70,
            "dev@TPR80": dev_tpr80,
            "OOF@TPR80": oof_tpr80,
            f"OOF@FPR{int(round(alpha * 100))}": oof_fpr,
            "OOF@bestPair": oof_best,
        }

    return {
        "status": "ok",
        "n_total": len(rows),
        "n_pos": int(np.sum(y == 1)),
        "n_neg": int(np.sum(y == 0)),
        "n_videos": len(set(str(v) for v in vids)),
        "n_folds": n_folds,
        "fold_seed": seed,
        "alpha": float(alpha),
        "Pre@0.5": pre50,
        "Pre@0.7": pre70,
        "readouts": readout_results,
    }


def eval_openset_brief(submission, ground_truth, n_folds=5, seed=42, alpha=0.15):
    """Flat numeric summary dict for EvalHook in evaluation.py."""
    res = eval_openset_unified(submission, ground_truth, n_folds=n_folds, seed=seed, alpha=alpha)
    brief = {}
    tag = f"OOF@FPR{int(round(alpha * 100))}"
    ro = res.get("readouts", {})

    def _put(k, v):
        if v is not None and math.isfinite(float(v)):
            brief[k] = round(float(v) * 100.0 if ("AUROC" not in k) else float(v) * 100.0, 4)

    _put("Pre@0.5", res.get("Pre@0.5"))
    _put("Pre@0.7", res.get("Pre@0.7"))

    for name in ("g", "p", "gp"):
        if name not in ro:
            continue
        _put(f"AUROC_{name}", ro[name].get("AUROC"))

    if "g" in ro:
        _put(f"{tag}_g_E2E50", ro["g"][tag].get("E2E@0.5"))
        _put("dev@TPR80_g_FPR80", ro["g"]["dev@TPR80"].get("actual_fpr"))

    if "gp" in ro:
        _put(f"{tag}_gp_E2E50", ro["gp"][tag].get("E2E@0.5"))
        _put(f"{tag}_gp_FPR", ro["gp"][tag].get("actual_fpr"))
        _put("dev@TPR80_gp_FPR80", ro["gp"]["dev@TPR80"].get("actual_fpr"))
        _put("dev@TPR80_gp_E2E50", ro["gp"]["dev@TPR80"].get("E2E@0.5"))

    return brief
