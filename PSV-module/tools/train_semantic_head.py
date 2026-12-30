"""Train the R01 clip-level semantic rejection head and fit 6-dim calibration from scratch.

Supports both Charades-STA-RF (fps=1.0) and ActivityNet-RF (fps=0.5) via explicit
--video_dir, --text_dir, --fps, and --device flags while remaining 100% backward
compatible with the original Charades defaults.
"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _load_video_raw(path, vid):
    arr = torch.load(path, weights_only=True, map_location="cpu").float().numpy()
    if arr.ndim < 2 or arr.shape[0] < 1:
        raise ValueError(f"Invalid video feature for vid={vid}: shape={arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError(f"Non-finite video feature for vid={vid}: shape={arr.shape}")
    return arr.reshape(arr.shape[0], -1)


def _load_text_stat(path, qid):
    arr = torch.load(path, weights_only=True, map_location="cpu").float().numpy()
    if arr.ndim < 2 or arr.shape[0] < 2:
        raise ValueError(f"Invalid text feature (<2 tokens) for qid={qid}: shape={arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError(f"Non-finite text feature for qid={qid}: shape={arr.shape}")
    arr = arr.reshape(arr.shape[0], -1)
    # Fixed R01 order: last token first, then mean of tokens[1:] -> [2, 4096]
    return np.stack([arr[-1], arr[1:].mean(axis=0)], axis=0).astype(np.float32)


def _build_or_load_cache(train_rows, dev_rows, video_dir, text_dir, cache_dir, num_workers):
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    v_dir = Path(video_dir)
    t_dir = Path(text_dir)
    v_path = cache_dir / "v.npz"
    t_path = cache_dir / "text.npz"

    if not v_path.exists():
        vids = sorted({str(r["vid"]) for r in train_rows + dev_rows})
        print(f"[train_semantic_head] Caching {len(vids)} videos from {v_dir} -> {v_path}")
        with ThreadPoolExecutor(max_workers=num_workers) as pool:
            vals = list(pool.map(lambda vid: _load_video_raw(v_dir / f"{vid}.pt", vid), vids))
        with v_path.open("wb") as stream:
            np.savez(
                stream,
                keys=np.array(vids),
                lengths=np.array([len(x) for x in vals], dtype=np.int64),
                vec=np.concatenate(vals, axis=0).astype(np.float32),
            )

    if not t_path.exists():
        qids = sorted({r["qid"] for r in train_rows + dev_rows})
        print(f"[train_semantic_head] Caching {len(qids)} queries from {t_dir} -> {t_path}")
        with ThreadPoolExecutor(max_workers=num_workers) as pool:
            vals = list(pool.map(lambda qid: _load_text_stat(t_dir / f"qid{qid}.pt", qid), qids))
        with t_path.open("wb") as stream:
            np.savez(
                stream,
                keys=np.array(qids),
                lengths=np.array([len(x) for x in vals], dtype=np.int64),
                vec=np.concatenate(vals, axis=0).astype(np.float32),
            )

    return np.load(v_path), np.load(t_path)


def _prepare_tensors(train_rows, dev_rows, video_npz, text_npz, fps):
    clip_sec = 1.0 / float(fps)
    frames_all = F.normalize(torch.from_numpy(video_npz["vec"]).float(), dim=-1)
    v_keys = [str(k) for k in video_npz["keys"].tolist()]
    videos = dict(zip(v_keys, frames_all.split(video_npz["lengths"].tolist())))

    segments = []
    n_swapped = 0
    n_fallback = 0
    for row in train_rows:
        if bool(row.get("no_answer", False)) or not row.get("relevant_windows"):
            raise ValueError(f"Training row must be positive with relevant_windows: vid={row.get('vid')} qid={row.get('qid')}")
        v = videos[str(row["vid"])]
        max_time = len(v) * clip_sec
        start, end = float(row["relevant_windows"][0][0]), float(row["relevant_windows"][0][1])
        if end < start:
            start, end = end, start
            n_swapped += 1
        start = min(max(start, 0.0), max_time)
        end = min(max(end, 0.0), max_time)

        t = torch.arange(len(v), dtype=torch.float32)
        w = (torch.minimum((t + 1.0) * clip_sec, torch.tensor(end)) - torch.maximum(t * clip_sec, torch.tensor(start))).clamp_min(0.0)
        if float(w.sum().item()) <= 0.0:
            center_idx = int(round(0.5 * (start + end) / clip_sec))
            center_idx = min(max(center_idx, 0), len(v) - 1)
            segments.append(v[center_idx])
            n_fallback += 1
        else:
            segments.append((w @ v) / w.sum())

    if n_swapped or n_fallback:
        print(f"[train_semantic_head] GT window adjustments: swapped={n_swapped}, nearest_frame_fallback={n_fallback}")

    t_keys = text_npz["keys"].tolist()
    dim_t = int(text_npz["vec"].shape[-1]) * 2
    t_vecs = torch.from_numpy(text_npz["vec"]).float().view(-1, dim_t)
    tokens = dict(zip(t_keys, t_vecs))
    x_all = torch.stack([tokens[r["qid"]] for r in train_rows + dev_rows], dim=0)
    seg_t = torch.stack(segments, dim=0)
    dev_frames = [videos[str(r["vid"])] for r in dev_rows]
    return x_all, seg_t, dev_frames, {"n_swapped": n_swapped, "n_fallback": n_fallback}


def _eval_dev_cv(dev_rows, curves, glob_scores, c_reg, primary_thr):
    y = np.array([r["y"] for r in dev_rows], dtype=bool)
    iou = np.array([r["top1_iou"] for r in dev_rows], dtype=np.float64)
    gp = np.array([r["gp_logit"] for r in dev_rows], dtype=np.float64)
    avg = np.array([c.mean() for c in curves], dtype=np.float64)
    smooth = np.array([np.convolve(np.pad(c, 2), np.ones(5) / 5.0, "valid").max() for c in curves], dtype=np.float64)
    peak = np.array([c.max() for c in curves], dtype=np.float64)
    x_full = np.c_[gp, np.clip(gp, -1.0, 1.0), avg, smooth, glob_scores, peak]
    x_gp = np.c_[gp, np.clip(gp, -1.0, 1.0)]
    x_sem = np.c_[avg, smooth, glob_scores, peak]

    def _score(accept):
        s = np.where(y, accept * iou, ~accept)
        return {
            "Acc": float(100.0 * np.mean(accept == y)),
            "R1@0.3": float(100.0 * np.mean(s >= 0.3)),
            "R1@0.5": float(100.0 * np.mean(s >= 0.5)),
            "R1@0.7": float(100.0 * np.mean(s >= 0.7)),
            "mIoU": float(100.0 * np.mean(s)),
            "CR": float(100.0 * np.mean((~accept) & (~y))),
            "PosIoU": float(100.0 * np.mean(accept * iou * y)),
            "FPR": float(np.mean(accept[~y])) if np.any(~y) else 0.0,
            "TPR": float(np.mean(accept[y])) if np.any(y) else 0.0,
        }

    base = _score(gp >= 0.0)
    sweep_thrs = sorted({-0.6, -0.3, 0.0, 0.3, 0.6, 0.9, float(primary_thr)})
    summary = {"n_dev": len(dev_rows), "primary_threshold": float(primary_thr), "base_gp_ge_0": base, "cv": {}, "full6_thr_sweep": {}}

    for split_kind in ("vid", "query"):
        keys = [
            r[split_kind].strip().lower() if split_kind == "vid" else " ".join(r[split_kind].lower().split())
            for r in dev_rows
        ]
        uniq, idx = np.unique(keys, return_inverse=True)

        # Evaluate at primary_thr and 0.0 for gp_cal / sem4 / full6
        for mname, x in (("gp_cal", x_gp), ("sem4", x_sem), ("full6", x_full)):
            oof_logits_list = []
            for fseed in range(42, 47):
                folds = np.argsort(np.random.RandomState(fseed).permutation(len(uniq)))[idx] % 5
                oof_logits = np.zeros(len(y), dtype=np.float64)
                for j in range(5):
                    tr = folds != j
                    sc = StandardScaler().fit(x[tr])
                    lr = LogisticRegression(C=c_reg, max_iter=500).fit(sc.transform(x[tr]), y[tr])
                    oof_logits[~tr] = lr.decision_function(sc.transform(x[~tr]))
                oof_logits_list.append(oof_logits)

            for thr in (float(primary_thr), 0.0):
                vals = [_score(lg >= thr) for lg in oof_logits_list]
                key = f"{split_kind}__{mname}__thr_{thr:.2f}"
                summary["cv"][key] = {k: float(np.mean([v[k] for v in vals])) for k in vals[0]}
                summary["cv"][key]["delta_mIoU_vs_base"] = float(summary["cv"][key]["mIoU"] - base["mIoU"])

            if mname == "full6":
                sweep_out = {}
                for thr in sweep_thrs:
                    vals = [_score(lg >= thr) for lg in oof_logits_list]
                    entry = {k: float(np.mean([v[k] for v in vals])) for k in vals[0]}
                    entry["delta_mIoU_vs_base"] = float(entry["mIoU"] - base["mIoU"])
                    sweep_out[f"{thr:.2f}"] = entry
                summary["full6_thr_sweep"][split_kind] = sweep_out

    return x_full, y, summary


def parse_args():
    p = argparse.ArgumentParser(description="Train R01 NCPSSemanticHead + fit 6-dim calibration")
    p.add_argument("--train_jsonl", default=str(REPO_ROOT / "data/charades/charades_sta_train_sub.jsonl"))
    p.add_argument("--dev_predictions", required=True, help="Path to dev_rf predictions.json")
    p.add_argument("--features_dir", default=str(REPO_ROOT / "features/Charades"))
    p.add_argument("--video_dir", default=None, help="Explicit video feature dir override")
    p.add_argument("--text_dir", default=None, help="Explicit text feature dir override")
    p.add_argument("--fps", type=float, default=1.0, help="Frame rate of video features (1.0 Charades, 0.5 ActivityNet)")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--cache_dir", default=None, help="Optional cache dir (defaults to <out_dir>/cache)")
    p.add_argument("--device", default="auto", help="auto | cpu | cuda")
    p.add_argument("--epochs", type=int, default=16)
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--lr", type=float, default=2.5e-4)
    p.add_argument("--weight_decay", type=float, default=0.03)
    p.add_argument("--text_dropout", type=float, default=0.60)
    p.add_argument("--vision_dropout", type=float, default=0.40)
    p.add_argument("--proj_dim", type=int, default=384)
    p.add_argument("--logit_scale", type=float, default=18.0)
    p.add_argument("--c_reg", type=float, default=0.1)
    p.add_argument("--threshold", type=float, default=0.6)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num_workers", type=int, default=8)
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir).resolve() if args.cache_dir else out_dir / "cache"
    video_dir = args.video_dir if args.video_dir else str(Path(args.features_dir) / "internvideo2_videoclip_6b_w1s")
    text_dir = args.text_dir if args.text_dir else str(Path(args.features_dir) / "internvideo2_llama_text_feature")

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    train_rows = _load_jsonl(args.train_jsonl)
    dev_rows = json.loads(Path(args.dev_predictions).read_text(encoding="utf-8"))
    if not train_rows or not dev_rows:
        raise ValueError("Empty train_jsonl or dev_predictions")

    video_npz, text_npz = _build_or_load_cache(train_rows, dev_rows, video_dir, text_dir, cache_dir, args.num_workers)
    x_all, segments, dev_frames, win_meta = _prepare_tensors(train_rows, dev_rows, video_npz, text_npz, args.fps)
    n_train = len(train_rows)

    params = {}

    def _standardize(t, fit_data, name):
        m = fit_data.mean(dim=0)
        s = fit_data.std(dim=0).clamp_min(1e-7)
        params[f"{name}_mean"] = m.cpu()
        params[f"{name}_std"] = s.cpu()
        return ((t - m) / s).clamp(-6.0, 6.0)

    x_std = _standardize(x_all, x_all[:n_train], "text")
    v_std = _standardize(torch.cat([segments, *dev_frames], dim=0), segments, "visual")

    x_train_d = x_std[:n_train].to(device)
    v_train_d = v_std[:n_train].to(device)

    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    text_net = nn.Sequential(nn.Dropout(args.text_dropout), nn.Linear(x_std.shape[-1], args.proj_dim)).to(device)
    vision_net = nn.Sequential(nn.Dropout(args.vision_dropout), nn.Linear(v_std.shape[-1], args.proj_dim)).to(device)
    opt = torch.optim.AdamW([*text_net.parameters(), *vision_net.parameters()], lr=args.lr, weight_decay=args.weight_decay)

    print(f"[train_semantic_head] Training on {device} | n_train={n_train} n_dev={len(dev_rows)} fps={args.fps} epochs={args.epochs}")
    for epoch in range(args.epochs):
        total_loss = 0.0
        n_steps = 0
        perm = torch.randperm(n_train)
        for ids in perm.split(args.batch_size):
            ids_d = ids.to(device)
            q = F.normalize(text_net(x_train_d[ids_d]), dim=-1)
            h = F.normalize(vision_net(v_train_d[ids_d]), dim=-1)
            logits = args.logit_scale * (q @ h.T)
            labels = torch.arange(len(ids), device=device)
            loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch {epoch + 1}: {loss.item()}")
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += float(loss.item())
            n_steps += 1
        if (epoch + 1) in (1, 4, 8, 12, args.epochs):
            print(f"[train_semantic_head] epoch {epoch + 1:2d}/{args.epochs} loss={total_loss / max(n_steps, 1):.4f}")

    text_net.eval()
    vision_net.eval()
    dev_lens = [len(z) for z in dev_frames]
    with torch.no_grad():
        q_dev = F.normalize(text_net(x_std[n_train:].to(device)), dim=-1).cpu()
        f_dev_all = vision_net(v_std[n_train:].to(device)).cpu()
        f_dev = f_dev_all.split(dev_lens)
        curves_t = [args.logit_scale * (F.normalize(f, dim=-1) @ q) for f, q in zip(f_dev, q_dev)]
        glob_np = (args.logit_scale * F.normalize(torch.stack([z.sum(dim=0) for z in f_dev]), dim=-1) * q_dev).sum(dim=-1).numpy()

        params["text"] = {k: v.cpu() for k, v in text_net[1].state_dict().items()}
        params["vision"] = {k: v.cpu() for k, v in vision_net[1].state_dict().items()}
        torch.save(params, out_dir / "head.pt")
        np.savez(
            out_dir / "dev.npz",
            scores=torch.cat(curves_t).numpy(),
            lengths=np.array(dev_lens, dtype=np.int64),
            glob=glob_np,
        )

    curves_np = [c.numpy() for c in curves_t]
    x_full, y_dev, cv_summary = _eval_dev_cv(dev_rows, curves_np, glob_np, args.c_reg, args.threshold)
    cv_summary["window_meta"] = win_meta

    scaler = StandardScaler().fit(x_full)
    clf = LogisticRegression(C=args.c_reg, max_iter=500).fit(scaler.transform(x_full), y_dev)
    cal = {
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "weight": clf.coef_[0].tolist(),
        "bias": float(clf.intercept_[0]),
        "threshold": float(args.threshold),
    }
    (out_dir / "cal.json").write_text(json.dumps(cal, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (out_dir / "dev_cv_summary.json").write_text(json.dumps(cv_summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    print(f"[train_semantic_head] Saved head.pt, cal.json, dev.npz, dev_cv_summary.json -> {out_dir}")
    print(f"  dev base (gp>=0):        mIoU={cv_summary['base_gp_ge_0']['mIoU']:.4f} Acc={cv_summary['base_gp_ge_0']['Acc']:.2f}")
    k_p = f"vid__full6__thr_{args.threshold:.2f}"
    k_0 = "vid__full6__thr_0.00"
    print(f"  dev vid full6@{args.threshold:.2f}:     mIoU={cv_summary['cv'][k_p]['mIoU']:.4f} Acc={cv_summary['cv'][k_p]['Acc']:.2f} (d_mIoU={cv_summary['cv'][k_p]['delta_mIoU_vs_base']:+.4f})")
    print(f"  dev vid full6@0.00:     mIoU={cv_summary['cv'][k_0]['mIoU']:.4f} Acc={cv_summary['cv'][k_0]['Acc']:.2f} (d_mIoU={cv_summary['cv'][k_0]['delta_mIoU_vs_base']:+.4f})")


if __name__ == "__main__":
    main()
