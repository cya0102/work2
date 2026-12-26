import json, math, os, re, glob
from collections import defaultdict
import numpy as np

ROOT = "/data/chenyuan/videogrounding/work2/NCPS-VTG"

STOPWORDS = {
    "a","an","the","is","are","was","were","be","been","being","in","on","at","to","for",
    "of","with","by","from","as","into","through","during","before","after","above","below",
    "between","under","again","further","then","once","here","there","when","where","why",
    "how","all","any","both","each","few","more","most","other","some","such","no","nor",
    "not","only","own","same","so","than","too","very","can","will","just","should","now",
    "and","or","but","if","about","up","down","out","off","over","it","its","he","she",
    "they","them","their","his","her","this","that","these","those","who","whom","which",
    "person","someone","man","woman","people","boy","girl","video","camera","shown","shows",
    "another","while","then","begins","starts","continues","keeps","standing","sitting"
}

def tokenize(q):
    toks = re.findall(r"[a-z0-9]+", q.lower())
    return {t for t in toks if len(t) > 2 and t not in STOPWORDS}

def fast_auroc(scores, labels):
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    # handle ties with average rank
    sorted_s = scores[order]
    n = len(scores)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_s[j] == sorted_s[i]:
            j += 1
        avg_r = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_r
        i = j
    n_pos = len(pos)
    n_neg = len(neg)
    sum_pos_ranks = ranks[labels == 1].sum()
    return float((sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))

def load_preds(path):
    rows = json.load(open(path))
    n = len(rows)
    y = np.array([r["y"] for r in rows], dtype=np.int32)
    iou = np.array([r["top1_iou"] for r in rows], dtype=np.float64)
    g = np.array([r["g_logit"] for r in rows], dtype=np.float64)
    p = np.array([r["p_logit"] for r in rows], dtype=np.float64)
    gp = np.array([r["gp_logit"] for r in rows], dtype=np.float64)
    dur = np.array([r["duration"] for r in rows], dtype=np.float64)
    all05 = np.array([r.get("all_cand_cov_05", 0) for r in rows], dtype=np.float64)
    all07 = np.array([r.get("all_cand_cov_07", 0) for r in rows], dtype=np.float64)
    t50_05 = np.array([r.get("top50_cov_05", 0) for r in rows], dtype=np.float64)
    t50_07 = np.array([r.get("top50_cov_07", 0) for r in rows], dtype=np.float64)
    gt_len = np.array([
        max([max(0.0, seg[1] - seg[0]) for seg in r["gt"]], default=0.0) if r["y"] == 1 and r.get("gt") else 0.0
        for r in rows
    ], dtype=np.float64)
    pred_len = np.array([
        max(0.0, r["top1_span"][1] - r["top1_span"][0]) if r.get("top1_span") else 0.0
        for r in rows
    ], dtype=np.float64)
    vids = [r["vid"] for r in rows]
    queries = [r["query"] for r in rows]
    # Shared-word hard negative flag: shares >=1 content token with any positive query of the SAME video
    vid_pos_toks = defaultdict(set)
    for r in rows:
        if r["y"] == 1:
            vid_pos_toks[r["vid"]].update(tokenize(r["query"]))
    is_sw_neg = np.array([
        (r["y"] == 0) and (len(tokenize(r["query"]) & vid_pos_toks[r["vid"]]) > 0)
        for r in rows
    ], dtype=bool)
    return {
        "n": n, "y": y, "iou": iou, "g": g, "p": p, "gp": gp,
        "dur": dur, "gt_len": gt_len, "pred_len": pred_len,
        "all05": all05, "all07": all07, "t50_05": t50_05, "t50_07": t50_07,
        "vids": vids, "queries": queries, "is_sw_neg": is_sw_neg,
    }

def eval_at_thr(d, head, thr):
    s = d[head]
    y = d["y"]
    iou = d["iou"]
    acc_pred = (s >= thr)
    pos = (y == 1)
    neg = (y == 0)
    n = d["n"]
    n_pos = pos.sum()
    n_neg = neg.sum()
    tp = (acc_pred & pos).sum()
    tn = ((~acc_pred) & neg).sum()
    fp = (acc_pred & neg).sum()
    fn = ((~acc_pred) & pos).sum()
    fpr = fp / n_neg
    tpr = tp / n_pos
    # CausalVTG Table 3 exact protocol:
    # Negatives correctly rejected contribute 1.0 to Acc, R1@0.3, R1@0.5, R1@0.7, mIoU;
    # Negatives falsely accepted contribute 0.0.
    # Positives accepted contribute 1[iou >= t] (or iou for mIoU); Positives rejected contribute 0.0.
    acc = (tp + tn) / n
    hit03 = (acc_pred & pos & (iou >= 0.3)).sum()
    hit05 = (acc_pred & pos & (iou >= 0.5)).sum()
    hit07 = (acc_pred & pos & (iou >= 0.7)).sum()
    sum_iou_tp = iou[acc_pred & pos].sum()
    r1_03 = (tn + hit03) / n
    r1_05 = (tn + hit05) / n
    r1_07 = (tn + hit07) / n
    miou = (tn + sum_iou_tp) / n
    e2e03 = hit03 / n_pos
    e2e05 = hit05 / n_pos
    e2e07 = hit07 / n_pos
    # Selective acceptance rates
    pos_hit05 = pos & (iou >= 0.5)
    pos_miss05 = pos & (iou < 0.5)
    p_acc_given_hit05 = (acc_pred & pos_hit05).sum() / max(1, pos_hit05.sum())
    p_acc_given_miss05 = (acc_pred & pos_miss05).sum() / max(1, pos_miss05.sum())
    # Exact additive error decomposition of R1@0.5 (in percentage points):
    # 100 - 100*R1@0.5 = 100*(fp/n) + 100*(pos_miss05/n) + 100*((~acc_pred & pos_hit05)/n)
    err_fp = 100.0 * fp / n
    err_loc_miss05 = 100.0 * pos_miss05.sum() / n
    err_fn_hit05 = 100.0 * ((~acc_pred) & pos_hit05).sum() / n
    err_fn_total = 100.0 * fn / n
    # Hard vs easy negative FPR
    sw = d["is_sw_neg"]
    easy_neg = neg & (~sw)
    fpr_sw = (acc_pred & sw).sum() / max(1, sw.sum())
    fpr_easy = (acc_pred & easy_neg).sum() / max(1, easy_neg.sum())
    fp_share_sw = (acc_pred & sw).sum() / max(1, fp)
    return {
        "thr": float(thr),
        "Acc": 100.0 * acc, "R1@0.3": 100.0 * r1_03, "R1@0.5": 100.0 * r1_05,
        "R1@0.7": 100.0 * r1_07, "mIoU": 100.0 * miou,
        "FPR": 100.0 * fpr, "TPR": 100.0 * tpr,
        "E2E@0.3": 100.0 * e2e03, "E2E@0.5": 100.0 * e2e05, "E2E@0.7": 100.0 * e2e07,
        "P_acc_hit05": 100.0 * p_acc_given_hit05,
        "P_acc_miss05": 100.0 * p_acc_given_miss05,
        "sel_gap_05": 100.0 * (p_acc_given_hit05 - p_acc_given_miss05),
        "err_fp": float(err_fp), "err_fn_total": float(err_fn_total),
        "err_loc_miss05": float(err_loc_miss05), "err_fn_hit05": float(err_fn_hit05),
        "FPR_sw": 100.0 * fpr_sw, "FPR_easy": 100.0 * fpr_easy,
        "FP_share_sw": 100.0 * fp_share_sw,
    }

def find_dev_thresholds(d, head):
    s = d[head]
    y = d["y"]
    iou = d["iou"]
    neg_s = np.sort(s[y == 0])
    # candidate thresholds across quantiles + exact best Acc / best R1@0.5
    order = np.argsort(s)
    s_sorted = s[order]
    y_sorted = y[order]
    iou_sorted = iou[order]
    n = len(s)
    # prefix rejected (s < thr), suffix accepted (s >= thr)
    cum_tn = np.concatenate([[0], np.cumsum(y_sorted == 0)])
    cum_tp = (y_sorted == 1).sum() - np.concatenate([[0], np.cumsum(y_sorted == 1)])
    cum_hit05 = ((y_sorted == 1) & (iou_sorted >= 0.5)).sum() - np.concatenate([[0], np.cumsum((y_sorted == 1) & (iou_sorted >= 0.5))])
    acc_arr = (cum_tn + cum_tp) / n
    r105_arr = (cum_tn + cum_hit05) / n
    # avoid duplicate s ties when indexing threshold
    valid = np.ones(n + 1, dtype=bool)
    valid[1:n] = (s_sorted[1:n] > s_sorted[0:n-1])
    def idx_to_thr(idx):
        if idx <= 0: return float(s_sorted[0] - 1e-6)
        if idx >= n: return float(s_sorted[-1] + 1e-6)
        return float(0.5 * (s_sorted[idx - 1] + s_sorted[idx]))
    best_acc_idx = np.where(valid, acc_arr, -1.0).argmax()
    best_r105_idx = np.where(valid, r105_arr, -1.0).argmax()
    # strict FPR budgets on dev full_set: alpha in {0.15, 0.10, 0.05, 0.02, 0.01}
    fpr_thrs = {}
    n_neg = len(neg_s)
    for a in [0.15, 0.10, 0.05, 0.02, 0.01]:
        # allow at most floor(a * n_neg) false positives -> reject at least n_neg - floor(a*n_neg)
        k_fp = int(math.floor(a * n_neg))
        idx = n_neg - k_fp
        if idx >= n_neg:
            thr = float(neg_s[-1] + 1e-6)
        elif idx <= 0:
            thr = float(neg_s[0] - 1e-6)
        else:
            thr = float(neg_s[idx])
            while (neg_s >= thr).mean() > a + 1e-12 and idx < n_neg - 1:
                idx += 1
                thr = float(neg_s[idx])
            if (neg_s >= thr).mean() > a + 1e-12:
                thr = float(neg_s[-1] + 1e-6)
        fpr_thrs[f"fpr{int(round(a*100)):02d}"] = thr
    return {
        "bestAcc": idx_to_thr(best_acc_idx),
        "bestR1_05": idx_to_thr(best_r105_idx),
        **fpr_thrs,
    }

def static_diagnostics(d):
    pos = (d["y"] == 1)
    neg = (d["y"] == 0)
    sw = d["is_sw_neg"]
    easy_neg = neg & (~sw)
    iou = d["iou"][pos]
    out = {
        "n_total": int(d["n"]), "n_pos": int(pos.sum()), "n_neg": int(neg.sum()),
        "n_sw_neg": int(sw.sum()), "sw_neg_pct": 100.0 * sw.sum() / neg.sum(),
        "Pre@0.3": 100.0 * (iou >= 0.3).mean(),
        "Pre@0.5": 100.0 * (iou >= 0.5).mean(),
        "Pre@0.7": 100.0 * (iou >= 0.7).mean(),
        "Pre_mIoU": 100.0 * iou.mean(),
        "all_cand_cov_05": 100.0 * d["all05"][pos].mean(),
        "all_cand_cov_07": 100.0 * d["all07"][pos].mean(),
        "top50_cov_05": 100.0 * d["t50_05"][pos].mean(),
        "top50_cov_07": 100.0 * d["t50_07"][pos].mean(),
        "iou_buckets_pct": {
            "<0.1": 100.0 * (iou < 0.1).mean(),
            "0.1-0.3": 100.0 * ((iou >= 0.1) & (iou < 0.3)).mean(),
            "0.3-0.5": 100.0 * ((iou >= 0.3) & (iou < 0.5)).mean(),
            "0.5-0.7": 100.0 * ((iou >= 0.5) & (iou < 0.7)).mean(),
            ">=0.7": 100.0 * (iou >= 0.7).mean(),
        },
        "span_stats": {
            "mean_dur": float(d["dur"][pos].mean()),
            "median_dur": float(np.median(d["dur"][pos])),
            "mean_gt_ratio": float((d["gt_len"][pos] / np.maximum(d["dur"][pos], 1e-6)).mean()),
            "mean_pred_ratio": float((d["pred_len"][pos] / np.maximum(d["dur"][pos], 1e-6)).mean()),
            "pred_gt_len_ratio_median": float(np.median(d["pred_len"][pos] / np.maximum(d["gt_len"][pos], 1e-6))),
            "pred_gt_len_ratio_gt1_5_pct": 100.0 * (d["pred_len"][pos] / np.maximum(d["gt_len"][pos], 1e-6) > 1.5).mean(),
            "pred_gt_len_ratio_lt0_67_pct": 100.0 * (d["pred_len"][pos] / np.maximum(d["gt_len"][pos], 1e-6) < 0.67).mean(),
        },
        "scores": {},
    }
    for h in ["g", "p", "gp"]:
        s = d[h]
        auroc_all = 100.0 * fast_auroc(s, d["y"])
        # pos vs sw_neg
        m_sw = pos | sw
        auroc_sw = 100.0 * fast_auroc(s[m_sw], d["y"][m_sw])
        m_easy = pos | easy_neg
        auroc_easy = 100.0 * fast_auroc(s[m_easy], d["y"][m_easy])
        out["scores"][h] = {
            "AUROC": auroc_all, "AUROC_sw": auroc_sw, "AUROC_easy": auroc_easy,
            "pos_mean": float(s[pos].mean()), "pos_std": float(s[pos].std()),
            "neg_mean": float(s[neg].mean()), "neg_std": float(s[neg].std()),
            "sw_neg_mean": float(s[sw].mean()), "easy_neg_mean": float(s[easy_neg].mean()),
            "corr_with_iou_pos": float(np.corrcoef(s[pos], iou)[0, 1]),
        }
    out["corr_gp_pos"] = float(np.corrcoef(d["g"][pos], d["p"][pos])[0, 1])
    out["corr_gp_neg"] = float(np.corrcoef(d["g"][neg], d["p"][neg])[0, 1])
    # Stratify positives by GT relative length & video duration tertiles
    gt_r = d["gt_len"] / np.maximum(d["dur"], 1e-6)
    bins_r = [(0.0, 0.15, "<0.15"), (0.15, 0.35, "0.15-0.35"), (0.35, 0.60, "0.35-0.60"), (0.60, 1.01, ">=0.60")]
    out["by_gt_ratio"] = {}
    for lo, hi, lbl in bins_r:
        m = pos & (gt_r >= lo) & (gt_r < hi)
        if m.sum() > 0:
            out["by_gt_ratio"][lbl] = {
                "n": int(m.sum()), "pct": 100.0 * m.sum() / pos.sum(),
                "Pre@0.5": 100.0 * (d["iou"][m] >= 0.5).mean(),
                "Pre@0.7": 100.0 * (d["iou"][m] >= 0.7).mean(),
                "top50_cov_05": 100.0 * d["t50_05"][m].mean(),
                "mean_pred_ratio": float((d["pred_len"][m] / np.maximum(d["dur"][m], 1e-6)).mean()),
            }
    q33, q67 = np.quantile(d["dur"][pos], [1/3, 2/3])
    bins_d = [(0.0, q33, f"short(<{q33:.0f}s)"), (q33, q67, f"mid({q33:.0f}-{q67:.0f}s)"), (q67, 1e9, f"long(>={q67:.0f}s)")]
    out["by_dur_tertile"] = {}
    for lo, hi, lbl in bins_d:
        m = pos & (d["dur"] >= lo) & (d["dur"] < hi)
        if m.sum() > 0:
            out["by_dur_tertile"][lbl] = {
                "n": int(m.sum()),
                "Pre@0.5": 100.0 * (d["iou"][m] >= 0.5).mean(),
                "Pre@0.7": 100.0 * (d["iou"][m] >= 0.7).mean(),
                "top50_cov_05": 100.0 * d["t50_05"][m].mean(),
            }
    return out

def paired_bootstrap(pairs_A, pairs_B, headA, headB, thrA_list, thrB_list, n_boot=2000, seed=42):
    """
    Fast vectorized video-cluster & query-group paired bootstrap across 1 or more seeds.
    pairs_A, pairs_B: lists of pred dicts (one per seed, identical row order).
    Computes delta = B - A on Acc, R1@0.5, R1@0.7, mIoU, FPR, TPR, E2E@0.5, Pre@0.5, Pre@0.7.
    """
    n_seeds = len(pairs_A)
    n = pairs_A[0]["n"]
    y = pairs_A[0]["y"]
    pos = (y == 1).astype(np.float64)
    neg = (y == 0).astype(np.float64)
    # Precompute per-row seed-averaged indicators (linearity of expectation across seeds!)
    def row_vecs(pairs, head, thrs):
        acc_v = np.zeros(n); r05_v = np.zeros(n); r07_v = np.zeros(n); miou_v = np.zeros(n)
        fp_v = np.zeros(n); tp_v = np.zeros(n); e05_v = np.zeros(n)
        pre05_v = np.zeros(n); pre07_v = np.zeros(n)
        for d, thr in zip(pairs, thrs):
            a = (d[head] >= thr)
            iou = d["iou"]
            p_m = (d["y"] == 1)
            n_m = (d["y"] == 0)
            acc_v += ((a & p_m) | ((~a) & n_m))
            r05_v += (((~a) & n_m) | (a & p_m & (iou >= 0.5)))
            r07_v += (((~a) & n_m) | (a & p_m & (iou >= 0.7)))
            miou_v += ((~a) & n_m).astype(np.float64) + np.where(a & p_m, iou, 0.0)
            fp_v += (a & n_m)
            tp_v += (a & p_m)
            e05_v += (a & p_m & (iou >= 0.5))
            pre05_v += (p_m & (iou >= 0.5))
            pre07_v += (p_m & (iou >= 0.7))
        return {
            "acc": acc_v / n_seeds, "r05": r05_v / n_seeds, "r07": r07_v / n_seeds,
            "miou": miou_v / n_seeds, "fp": fp_v / n_seeds, "tp": tp_v / n_seeds,
            "e05": e05_v / n_seeds, "pre05": pre05_v / n_seeds, "pre07": pre07_v / n_seeds,
        }
    vA = row_vecs(pairs_A, headA, thrA_list)
    vB = row_vecs(pairs_B, headB, thrB_list)
    res = {}
    for gname, keys in [("vid", pairs_A[0]["vids"]), ("qry", pairs_A[0]["queries"])]:
        # Group rows into G clusters
        g2idx = {}
        gid = np.empty(n, dtype=np.int32)
        for i, k in enumerate(keys):
            if k not in g2idx:
                g2idx[k] = len(g2idx)
            gid[i] = g2idx[k]
        G = len(g2idx)
        c_n = np.bincount(gid, minlength=G).astype(np.float64)
        c_pos = np.bincount(gid, weights=pos, minlength=G)
        c_neg = np.bincount(gid, weights=neg, minlength=G)
        # Difference arrays per cluster
        diffs = {m: np.bincount(gid, weights=(vB[m] - vA[m]), minlength=G) for m in vA}
        rng = np.random.default_rng(seed)
        # Sample cluster weights: (n_boot, G) using multinomial or randint bincount in chunks
        # Fast chunked matrix multiply:
        chunk = 250
        out_boot = {m: np.empty(n_boot, dtype=np.float64) for m in vA}
        for start in range(0, n_boot, chunk):
            bs = min(chunk, n_boot - start)
            # generate counts matrix W of shape (bs, G)
            draws = rng.integers(0, G, size=(bs, G))
            W = np.zeros((bs, G), dtype=np.float64)
            for bi in range(bs):
                W[bi] = np.bincount(draws[bi], minlength=G)
            tot_n = W @ c_n
            tot_pos = W @ c_pos
            tot_neg = W @ c_neg
            for m in ["acc", "r05", "r07", "miou"]:
                out_boot[m][start:start+bs] = 100.0 * (W @ diffs[m]) / tot_n
            for m in ["tp", "e05", "pre05", "pre07"]:
                out_boot[m][start:start+bs] = 100.0 * (W @ diffs[m]) / tot_pos
            out_boot["fp"][start:start+bs] = 100.0 * (W @ diffs["fp"]) / tot_neg
        g_res = {}
        for m, arr in out_boot.items():
            # point estimate
            if m in ["acc", "r05", "r07", "miou"]:
                pt = 100.0 * diffs[m].sum() / n
            elif m == "fp":
                pt = 100.0 * diffs[m].sum() / neg.sum()
            else:
                pt = 100.0 * diffs[m].sum() / pos.sum()
            lo, hi = np.quantile(arr, [0.025, 0.975])
            p_two = float(2.0 * min((arr <= 0).mean(), (arr >= 0).mean()))
            p_two = min(1.0, p_two)
            g_res[m] = {"delta": float(pt), "ci95": [float(lo), float(hi)], "p": p_two}
        res[gname] = g_res
    return res

def parse_train_losses(work_dir):
    logs = sorted(glob.glob(os.path.join(work_dir, "*.log")))
    if not logs: return {}
    pat = re.compile(r"Epoch \[(\d+)\].*loss_reg: ([\d.]+), loss_cls: ([\d.]+), loss_sal: ([\d.]+), loss_neg: ([\d.]+), loss_peak: ([\d.]+), loss: ([\d.]+)")
    by_ep = defaultdict(list)
    with open(logs[-1]) as f:
        for line in f:
            m = pat.search(line)
            if m:
                ep = int(m.group(1))
                by_ep[ep].append([float(m.group(i)) for i in range(2, 8)])
    if not by_ep: return {}
    last_ep = max(by_ep.keys())
    arr = np.array(by_ep[last_ep])
    out = {
        "log_file": logs[-1],
        "last_epoch": last_ep,
        "loss_reg": float(arr[:,0].mean()), "loss_cls": float(arr[:,1].mean()),
        "loss_sal": float(arr[:,2].mean()), "loss_neg": float(arr[:,3].mean()),
        "loss_peak": float(arr[:,4].mean()), "loss_total": float(arr[:,5].mean()),
    }
    nt = os.path.join(work_dir, "neg_trace.jsonl")
    if os.path.exists(nt):
        # read last 200 lines
        with open(nt) as f:
            lines = f.readlines()[-200:]
        recs = [json.loads(l)["peak_diag"] for l in lines if l.strip()]
        if recs:
            wsc = defaultdict(int)
            for r in recs:
                for k, v in r.get("win_scale_counts", {}).items():
                    wsc[k] += v
            tot_w = sum(wsc.values()) or 1
            out["neg_trace_tail200"] = {
                "loss_raw": float(np.mean([r["loss_raw"] for r in recs])),
                "p_neg_mean": float(np.mean([r["p_neg_mean"] for r in recs])),
                "p_neg_p50": float(np.mean([r["p_neg_p50"] for r in recs])),
                "p_neg_p90": float(np.mean([r["p_neg_p90"] for r in recs])),
                "p_neg_max": float(np.mean([r["p_neg_max"] for r in recs])),
                "win_scale_pct": {k: round(100.0 * v / tot_w, 2) for k, v in sorted(wsc.items(), key=lambda kv: int(kv[0]))},
            }
    return out

def main():
    report = {"activitynet": {}, "charades": {}, "bootstrap": {}, "train_losses": {}}

    # 1. ActivityNet-RF: all 6 runs
    anet_runs = ["b_s42", "m_lam0005_s42", "m_lam001_s42", "m_lam002_s42", "b_s100", "m_lam002_s100"]
    anet_dev = {}
    anet_test = {}
    anet_thrs = {}
    for run in anet_runs:
        dev_p = load_preds(f"{ROOT}/work_dirs/anet_eval_dev_{run}/predictions.json")
        test_p = load_preds(f"{ROOT}/work_dirs/anet_eval_test_{run}/predictions.json")
        thr_json = json.load(open(f"{ROOT}/work_dirs/anet_eval_dev_{run}/thresholds.json"))
        dev_m = json.load(open(f"{ROOT}/work_dirs/anet_eval_dev_{run}/metrics.json"))
        anet_dev[run] = dev_p
        anet_test[run] = test_p
        thrs = {}
        for h in ["g", "p", "gp"]:
            dt = find_dev_thresholds(dev_p, h)
            dt["oof_fpr15_fold_mean"] = thr_json["readouts"][h]["fold_mean"]
            dt["oof_fpr15_full_set"] = thr_json["readouts"][h]["full_set"]
            thrs[h] = dt
        anet_thrs[run] = thrs
        entry = {
            "dev_static": static_diagnostics(dev_p),
            "test_static": static_diagnostics(test_p),
            "dev_oof_fpr15": {h: dev_m["readouts"][h]["OOF@FPR15"] for h in ["g", "p", "gp"]},
            "dev_thresholds": thrs,
            "test_eval": {},
        }
        for h in ["g", "p", "gp"]:
            entry["test_eval"][h] = {
                "thr0": eval_at_thr(test_p, h, 0.0),
                "dev_bestAcc": eval_at_thr(test_p, h, thrs[h]["bestAcc"]),
                "dev_bestR1_05": eval_at_thr(test_p, h, thrs[h]["bestR1_05"]),
                "dev_fpr15_fm": eval_at_thr(test_p, h, thrs[h]["oof_fpr15_fold_mean"]),
                "dev_fpr15_fs": eval_at_thr(test_p, h, thrs[h]["oof_fpr15_full_set"]),
                "dev_fpr10": eval_at_thr(test_p, h, thrs[h]["fpr10"]),
                "dev_fpr05": eval_at_thr(test_p, h, thrs[h]["fpr05"]),
                "dev_fpr02": eval_at_thr(test_p, h, thrs[h]["fpr02"]),
            }
        report["activitynet"][run] = entry
        report["train_losses"][f"anet_{run}"] = parse_train_losses(f"{ROOT}/work_dirs/anet_{run}")

    # 2. Charades-RF: 3 seeds of B and M(lam=0.02)
    ch_seeds = [42, 100, 2026]
    ch_dev = {"b": [], "m": []}
    ch_test = {"b": [], "m": []}
    ch_thrs = {"b": [], "m": []}
    for tag, prefix in [("b", "b"), ("m", "m_lam002")]:
        runs_entry = {}
        for s in ch_seeds:
            dev_p = load_preds(f"{ROOT}/work_dirs/formal_eval_dev_{prefix}_s{s}/predictions.json")
            test_p = load_preds(f"{ROOT}/work_dirs/formal_eval_test_{prefix}_s{s}/predictions.json")
            thr_json = json.load(open(f"{ROOT}/work_dirs/formal_eval_dev_{prefix}_s{s}/thresholds.json"))
            ch_dev[tag].append(dev_p)
            ch_test[tag].append(test_p)
            thrs = {}
            for h in ["g", "p", "gp"]:
                dt = find_dev_thresholds(dev_p, h)
                dt["oof_fpr15_fold_mean"] = thr_json["readouts"][h]["fold_mean"]
                dt["oof_fpr15_full_set"] = thr_json["readouts"][h]["full_set"]
                thrs[h] = dt
            ch_thrs[tag].append(thrs)
            te = {}
            for h in ["g", "p", "gp"]:
                te[h] = {
                    "thr0": eval_at_thr(test_p, h, 0.0),
                    "dev_bestAcc": eval_at_thr(test_p, h, thrs[h]["bestAcc"]),
                    "dev_bestR1_05": eval_at_thr(test_p, h, thrs[h]["bestR1_05"]),
                    "dev_fpr15_fm": eval_at_thr(test_p, h, thrs[h]["oof_fpr15_fold_mean"]),
                }
            runs_entry[f"s{s}"] = {
                "test_static": static_diagnostics(test_p),
                "test_eval": te,
            }
            report["train_losses"][f"charades_{prefix}_s{s}"] = parse_train_losses(f"{ROOT}/work_dirs/formal_{prefix}_s{s}")
        report["charades"][tag] = runs_entry

    # 3. Paired Bootstraps (2000x Video & Query) on ActivityNet-RF test_rf
    for name, rA, rB in [
        ("anet_s42_lam0005_vs_b", ["b_s42"], ["m_lam0005_s42"]),
        ("anet_s42_lam001_vs_b", ["b_s42"], ["m_lam001_s42"]),
        ("anet_s42_lam002_vs_b", ["b_s42"], ["m_lam002_s42"]),
        ("anet_2seed_lam002_vs_b", ["b_s42", "b_s100"], ["m_lam002_s42", "m_lam002_s100"]),
    ]:
        pA = [anet_test[r] for r in rA]
        pB = [anet_test[r] for r in rB]
        report["bootstrap"][name] = {
            "gp_thr0_vs_g_thr0": paired_bootstrap(pA, pB, "g", "gp", [0.0]*len(rA), [0.0]*len(rB)),
            "gp_bestAcc_vs_g_bestAcc": paired_bootstrap(
                pA, pB, "g", "gp",
                [anet_thrs[r]["g"]["bestAcc"] for r in rA],
                [anet_thrs[r]["gp"]["bestAcc"] for r in rB]
            ),
            "gp_fpr15_vs_g_fpr15": paired_bootstrap(
                pA, pB, "g", "gp",
                [anet_thrs[r]["g"]["oof_fpr15_fold_mean"] for r in rA],
                [anet_thrs[r]["gp"]["oof_fpr15_fold_mean"] for r in rB]
            ),
            "gp_fpr05_vs_g_fpr05": paired_bootstrap(
                pA, pB, "g", "gp",
                [anet_thrs[r]["g"]["fpr05"] for r in rA],
                [anet_thrs[r]["gp"]["fpr05"] for r in rB]
            ),
            "p_bestAcc_vs_p_bestAcc": paired_bootstrap(
                pA, pB, "p", "p",
                [anet_thrs[r]["p"]["bestAcc"] for r in rA],
                [anet_thrs[r]["p"]["bestAcc"] for r in rB]
            ),
        }

    # Charades 3-seed Table 3 bootstrap (M3 gp vs B0 g at thr=0 and dev_bestAcc)
    report["bootstrap"]["charades_3seed_m_vs_b"] = {
        "gp_thr0_vs_g_thr0": paired_bootstrap(ch_test["b"], ch_test["m"], "g", "gp", [0.0]*3, [0.0]*3),
        "gp_bestAcc_vs_g_bestAcc": paired_bootstrap(
            ch_test["b"], ch_test["m"], "g", "gp",
            [t["g"]["bestAcc"] for t in ch_thrs["b"]],
            [t["gp"]["bestAcc"] for t in ch_thrs["m"]],
        ),
        "gp_bestR1_05_vs_g_bestR1_05": paired_bootstrap(
            ch_test["b"], ch_test["m"], "g", "gp",
            [t["g"]["bestR1_05"] for t in ch_thrs["b"]],
            [t["gp"]["bestR1_05"] for t in ch_thrs["m"]],
        ),
    }

    out_path = f"{ROOT}/work_dirs/two_dataset_full_analysis.json"
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print("WROTE", out_path)

if __name__ == "__main__":
    main()
