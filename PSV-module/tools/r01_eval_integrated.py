"""R01 single-checkpoint bundler and strict FP32 evaluator for NCPS-VTG."""
import argparse
import concurrent.futures
import contextlib
import hashlib
import json
import os
import platform
import pprint
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import nncore
import numpy as np
import torch
from nncore.dataset import build_dataset
from nncore.nn import build_model
from nncore.parallel import DataContainer, collate
from torch.utils.data import DataLoader

import datasets  # noqa: F401
import models  # noqa: F401
from datasets.eval.openset_eval import compute_max_iou, safe_auroc


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return "unknown"


def _unwrap_dc(val, device):
    if isinstance(val, DataContainer):
        inner = val.data
        if isinstance(inner, list) and len(inner) == 1:
            inner = inner[0]
        if val.cpu_only:
            return inner
        if torch.is_tensor(inner):
            return inner.to(device, non_blocking=False)
        return inner
    if torch.is_tensor(val):
        return val.to(device, non_blocking=False)
    return val


def _prepare_batch(batch, device):
    return {k: _unwrap_dc(v, device) for k, v in batch.items()}


def _extract_sd(ckpt_path):
    raw = torch.load(ckpt_path, map_location="cpu")
    if isinstance(raw, dict):
        if "state_dict" in raw and isinstance(raw["state_dict"], dict):
            sd = raw["state_dict"]
        elif "model" in raw and isinstance(raw["model"], dict):
            sd = raw["model"]
        else:
            sd = raw
    else:
        raise ValueError(f"Unsupported checkpoint format in {ckpt_path}: {type(raw)}")
    return {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}


def _score_metrics(y, ious, accept, scores=None):
    y_b = np.asarray(y, dtype=bool)
    a_b = np.asarray(accept, dtype=bool)
    u = np.asarray(ious, dtype=np.float64)
    s = np.where(y_b, a_b * u, ~a_b)
    out = {
        "Acc": float(100.0 * np.mean(a_b == y_b)),
        "R1@0.3": float(100.0 * np.mean(s >= 0.3)),
        "R1@0.5": float(100.0 * np.mean(s >= 0.5)),
        "R1@0.7": float(100.0 * np.mean(s >= 0.7)),
        "mIoU": float(100.0 * np.mean(s)),
        "CR": float(100.0 * np.mean((~a_b) & (~y_b))),
        "PosIoU": float(100.0 * np.mean(a_b * u * y_b)),
        "FPR": float(np.mean(a_b[~y_b])) if np.any(~y_b) else None,
        "TPR": float(np.mean(a_b[y_b])) if np.any(y_b) else None,
        "n_accept": int(np.sum(a_b)),
        "n_reject": int(np.sum(~a_b)),
        "n_pos_rej": int(np.sum((~a_b) & y_b)),
        "n_neg_acc": int(np.sum(a_b & (~y_b))),
    }
    if scores is not None:
        auc, status = safe_auroc(np.asarray(scores, dtype=np.float64), y_b.astype(np.int64))
        out["AUROC"] = float(auc) if auc is not None else None
        out["AUROC_status"] = status
    return out


def _to_plain(obj):
    if isinstance(obj, dict):
        return {k: _to_plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        t = [_to_plain(v) for v in obj]
        return tuple(t) if isinstance(obj, tuple) else t
    return obj


def _write_config_py(cfg, path):
    plain = _to_plain(dict(cfg))
    lines = ["# Auto-materialized R01 single-model config\n"]
    for k, v in plain.items():
        lines.append(f"{k} = {pprint.pformat(v, width=100, sort_dicts=False)}\n\n")
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(lines)


def _bundle_checkpoint(cfg, base_ckpt, head_pt, cal_json, out_cfg_path, out_ckpt_path):
    cfg.model["semantic_head_cfg"] = dict(type="NCPSSemanticHead")
    cfg.data["val"]["provide_semantic_raw"] = True
    _write_config_py(cfg, out_cfg_path)

    wrapped = build_model(cfg.model, dist=False)
    model = wrapped.module if hasattr(wrapped, "module") else wrapped

    base_sd = _extract_sd(base_ckpt)
    model_sd = model.state_dict()
    expected_backbone_keys = sorted(k for k in model_sd if not k.startswith("semantic_head."))
    given_keys = sorted(base_sd.keys())
    if expected_backbone_keys != given_keys:
        missing = sorted(set(expected_backbone_keys) - set(given_keys))
        extra = sorted(set(given_keys) - set(expected_backbone_keys))
        raise RuntimeError(f"Backbone key mismatch when bundling: missing={missing}, extra={extra}")

    res = model.load_state_dict(base_sd, strict=False)
    bad_missing = [k for k in res.missing_keys if not k.startswith("semantic_head.")]
    if bad_missing or res.unexpected_keys:
        raise RuntimeError(f"Unexpected load_state_dict result: missing={bad_missing}, unexpected={res.unexpected_keys}")

    model.semantic_head.load_from_offline(head_pt, cal_json)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "meta": {
                "format": "ncps_vtg_single_r01",
                "base_checkpoint": os.path.abspath(base_ckpt),
                "head_pt": os.path.abspath(head_pt),
                "cal_json": os.path.abspath(cal_json),
                "bundled_at": datetime.now(timezone.utc).isoformat(),
            },
        },
        out_ckpt_path,
    )
    del model, wrapped


def _compute_upstream(rows, gt_path):
    upstream_ds_dir = str(Path(REPO_ROOT).parent / "CausalVTG-main" / "datasets")
    if upstream_ds_dir not in sys.path:
        sys.path.insert(0, upstream_ds_dir)
    from eval.evaluation import compute_mr_r1, eval_relevant

    gt = [json.loads(line) for line in open(gt_path, "r", encoding="utf-8")]
    by_id = {(str(r["vid"]), str(r["qid"])): r for r in rows}
    if len(by_id) != len(gt):
        raise AssertionError(f"Upstream row count mismatch: preds={len(by_id)} gt={len(gt)}")

    ordered = []
    for g in gt:
        k = (str(g["vid"]), str(g["qid"]))
        rec = by_id[k]
        assert g["query"] == rec["query"], f"Query mismatch for {k}"
        a, b = rec["top1_span"]
        ordered.append((g["qid"], [float(a), float(b), 1.0], bool(rec["gp_accept"]), bool(rec.get("accept", rec["gp_accept"]))))

    out = {"n_gt_rows": len(gt), "n_unique_qids": len({g["qid"] for g in gt})}
    for idx, name in [(2, "base"), (3, "single")]:
        pred_list = [dict(qid=r[0], pred_relevant_windows=[r[1]], relavent_score=float(r[idx])) for r in ordered]
        acc, sub = eval_relevant(pred_list, gt, verbose=False)
        r1, miou = compute_mr_r1(sub, gt, [0.3, 0.5, 0.7])
        out[name] = {
            "Acc": float(acc),
            "R1@0.3": float(r1["0.3"]),
            "R1@0.5": float(r1["0.5"]),
            "R1@0.7": float(r1["0.7"]),
            "mIoU": float(miou),
        }
    return out


def _compare_p0(rows, p0_preds_path, metrics):
    p0_rows = json.loads(Path(p0_preds_path).read_text(encoding="utf-8"))
    by_p0 = {(str(r["vid"]), str(r["qid"])): r for r in p0_rows}
    by_cur = {(str(r["vid"]), str(r["qid"])): r for r in rows}
    assert len(by_p0) == len(by_cur) == len(rows) == len(p0_rows), (
        f"Row count mismatch vs P0: cur={len(rows)} uniq={len(by_cur)} p0={len(p0_rows)} uniq={len(by_p0)}"
    )
    max_g, max_p, max_gp, max_span, max_iou = 0.0, 0.0, 0.0, 0.0, 0.0
    cand_diffs, gp_acc_diffs = 0, 0
    for k, cur in by_cur.items():
        ref = by_p0[k]
        max_g = max(max_g, abs(float(cur["g_logit"]) - float(ref["g_logit"])))
        max_p = max(max_p, abs(float(cur["p_logit"]) - float(ref["p_logit"])))
        max_gp = max(max_gp, abs(float(cur["gp_logit"]) - float(ref["gp_logit"])))
        max_iou = max(max_iou, abs(float(cur["top1_iou"]) - float(ref["top1_iou"])))
        max_span = max(
            max_span,
            abs(float(cur["top1_span"][0]) - float(ref["top1_span"][0])),
            abs(float(cur["top1_span"][1]) - float(ref["top1_span"][1])),
        )
        if int(cur["n_valid_cands"]) != int(ref["n_valid_cands"]):
            cand_diffs += 1
        if bool(cur["gp_accept"]) != (float(ref["gp_logit"]) >= 0.0):
            gp_acc_diffs += 1

    y = np.array([r["y"] for r in p0_rows], dtype=bool)
    u = np.array([r["top1_iou"] for r in p0_rows], dtype=np.float64)
    a = np.array([float(r["gp_logit"]) >= 0.0 for r in p0_rows], dtype=bool)
    p0_base = _score_metrics(y, u, a, [r["gp_logit"] for r in p0_rows])
    cur_base = metrics["base"]
    return {
        "p0_predictions_path": os.path.abspath(p0_preds_path),
        "n_rows": len(rows),
        "max_g_abs_diff": float(max_g),
        "max_p_abs_diff": float(max_p),
        "max_gp_abs_diff": float(max_gp),
        "max_top1_span_abs_diff": float(max_span),
        "max_top1_iou_abs_diff": float(max_iou),
        "n_valid_cands_diff_count": int(cand_diffs),
        "gp_accept_diff_count": int(gp_acc_diffs),
        "metric_diffs_vs_p0": {
            m: float(cur_base[m] - p0_base[m]) for m in ("Acc", "R1@0.3", "R1@0.5", "R1@0.7", "mIoU", "CR", "PosIoU")
        },
        "p0_base": p0_base,
    }


def _compare_offline(rows, offline_dir, seed_tag=None):
    off_dir = Path(offline_dir)
    if str(off_dir) not in sys.path:
        sys.path.insert(0, str(off_dir))
    import evaluate as off_eval

    head = off_eval.SingleHead()
    vids = sorted({str(r["vid"]) for r in rows})
    qids = sorted({int(r["qid"]) for r in rows})
    feat_root = Path(REPO_ROOT) / "features" / "Charades"
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        v_map = dict(zip(vids, pool.map(off_eval.load, [feat_root / "internvideo2_videoclip_6b_w1s" / f"{v}.pt" for v in vids])))
        t_map = dict(zip(qids, pool.map(off_eval.load, [feat_root / "internvideo2_llama_text_feature" / f"qid{q}.pt" for q in qids])))

    max_ev_diff = [0.0, 0.0, 0.0, 0.0]
    max_logit_diff = 0.0
    accept_diffs = 0
    near_boundary = []
    thr = float(head.cal["threshold"])
    for r in rows:
        ev_ref = head.evidence(v_map[str(r["vid"])], t_map[int(r["qid"])])
        lg_ref = head.logit(float(r["gp_logit"]), ev_ref)
        ac_ref = bool(lg_ref >= thr)
        ev_cur = r["semantic_evidence"]
        for j in range(4):
            max_ev_diff[j] = max(max_ev_diff[j], abs(float(ev_cur[j]) - float(ev_ref[j])))
        ld = abs(float(r["semantic_logit"]) - float(lg_ref))
        max_logit_diff = max(max_logit_diff, ld)
        if abs(lg_ref - thr) < 1e-3:
            near_boundary.append(dict(vid=r["vid"], qid=r["qid"], ref_logit=lg_ref, cur_logit=r["semantic_logit"]))
        if bool(r["accept"]) != ac_ref:
            accept_diffs += 1

    out = {
        "max_evidence_abs_diff_per_dim": [float(x) for x in max_ev_diff],
        "max_evidence_abs_diff": float(max(max_ev_diff)),
        "max_semantic_logit_abs_diff": float(max_logit_diff),
        "accept_diff_vs_offline": int(accept_diffs),
        "n_near_threshold_1e3": len(near_boundary),
        "near_threshold_samples": near_boundary[:10],
    }
    if seed_tag is not None:
        test_json = json.loads((off_dir / "raw" / "test.json").read_text(encoding="utf-8"))
        if str(seed_tag) in test_json:
            ref_single = test_json[str(seed_tag)]["single"]
            y = np.array([r["y"] for r in rows], dtype=bool)
            u = np.array([r["top1_iou"] for r in rows], dtype=np.float64)
            a = np.array([r["accept"] for r in rows], dtype=bool)
            cur = _score_metrics(y, u, a)
            out["offline_ref_mIoU"] = float(ref_single[4])
            out["integrated_mIoU"] = float(cur["mIoU"])
            out["mIoU_diff_pp_vs_offline_json"] = float(cur["mIoU"] - float(ref_single[4]))
            out["offline_ref_Acc"] = float(ref_single[0])
            out["Acc_diff_pp_vs_offline_json"] = float(cur["Acc"] - float(ref_single[0]))
    return out


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--base_checkpoint", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--split_path", required=True)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--mode", choices=("enable", "disable"), required=True)
    p.add_argument("--head_pt", default=None)
    p.add_argument("--cal_json", default=None)
    p.add_argument("--source_manifest", default=None)
    p.add_argument("--p0_predictions", default=None)
    p.add_argument("--offline_dir", default=None)
    p.add_argument("--offline_seed_tag", default=None)
    p.add_argument("--upstream_gt", default=None)
    p.add_argument("--seed", type=int, default=None)
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = os.path.abspath(args.out)
    if os.path.exists(out_dir):
        raise FileExistsError(f"Refusing to overwrite existing output dir: {out_dir}")
    os.makedirs(out_dir, exist_ok=False)

    t_start_wall = time.perf_counter()
    started_at = datetime.now(timezone.utc).isoformat()
    cfg = nncore.Config.from_file(args.config)
    orig_cfg_sha = _sha256(args.config)

    if args.source_manifest is not None:
        sm = json.loads(Path(args.source_manifest).read_text(encoding="utf-8"))
        if sm.get("config_sha256") and sm["config_sha256"] != orig_cfg_sha:
            raise RuntimeError(
                f"Config SHA-256 mismatch vs source_manifest: {orig_cfg_sha} != {sm['config_sha256']}"
            )

    if args.mode == "enable":
        if not args.head_pt or not args.cal_json:
            raise ValueError("--head_pt and --cal_json are required when --mode enable")
        active_cfg_path = os.path.join(out_dir, "config.py")
        active_ckpt_path = os.path.join(out_dir, "model.pth")
        _bundle_checkpoint(cfg, args.base_checkpoint, args.head_pt, args.cal_json, active_cfg_path, active_ckpt_path)
    else:
        active_cfg_path = os.path.abspath(args.config)
        active_ckpt_path = os.path.abspath(args.base_checkpoint)

    # Strict FP32 fresh load from single checkpoint
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda:0" if use_cuda else "cpu")
    autocast_ctx = (lambda: torch.autocast("cuda", enabled=False)) if use_cuda else contextlib.nullcontext

    run_cfg = nncore.Config.from_file(active_cfg_path)
    val_cfg = run_cfg.data.val.copy()
    val_cfg.pop("loader", None)
    val_cfg["label_path"] = args.split_path
    if args.mode == "enable":
        assert val_cfg.get("provide_semantic_raw", False) is True
    else:
        assert val_cfg.get("provide_semantic_raw", False) is False

    dataset = build_dataset(val_cfg)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=use_cuda,
        collate_fn=lambda b: collate(b, samples_per_gpu=len(b)),
    )

    wrapped = build_model(run_cfg.model, dist=False)
    model = wrapped.module if hasattr(wrapped, "module") else wrapped
    model.load_state_dict(_extract_sd(active_ckpt_path), strict=True)
    if args.mode == "enable":
        assert model.semantic_head is not None
    else:
        assert model.semantic_head is None
    model.to(device)
    model.eval()

    fwd_counts = {"model": 0, "adapter": 0, "pyramid": 0, "semantic_head": 0}
    hooks = [
        model.register_forward_pre_hook(lambda m, i: fwd_counts.__setitem__("model", fwd_counts["model"] + 1)),
        model.adapter.register_forward_pre_hook(lambda m, i: fwd_counts.__setitem__("adapter", fwd_counts["adapter"] + 1)),
        model.pyramid.register_forward_pre_hook(lambda m, i: fwd_counts.__setitem__("pyramid", fwd_counts["pyramid"] + 1)),
    ]
    if model.semantic_head is not None:
        hooks.append(
            model.semantic_head.register_forward_pre_hook(
                lambda m, i: fwd_counts.__setitem__("semantic_head", fwd_counts["semantic_head"] + 1)
            )
        )

    raw_rows = []
    n_batches = 0
    fwd_time_s = 0.0
    t_loop_start = time.perf_counter()
    with torch.no_grad():
        for batch in loader:
            n_batches += 1
            data = _prepare_batch(batch, device)
            if use_cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with autocast_ctx():
                output = model(data, mode="test")
            if use_cuda:
                torch.cuda.synchronize()
            fwd_time_s += time.perf_counter() - t0

            outs = output["_out"]
            if isinstance(outs, dict):
                outs = [outs]
            for blob in outs:
                lbl = blob["label"]
                is_neg = bool(lbl.get("no_answer", False))
                y = 0 if is_neg else 1
                gt_windows = [] if y == 0 else lbl.get("relevant_windows", [])
                top1_raw = blob["top1_span"]
                top1_span = [float(x) for x in (top1_raw.detach().cpu().tolist()[:2] if torch.is_tensor(top1_raw) else top1_raw[:2])]
                top1_iou = 0.0 if y == 0 else float(compute_max_iou(top1_span, gt_windows))
                gp = float(blob["gp_logit"])
                row = {
                    "vid": str(lbl["vid"]),
                    "qid": lbl["qid"],
                    "query": lbl.get("query", ""),
                    "y": int(y),
                    "duration": float(lbl.get("duration", 0.0)),
                    "gt": gt_windows,
                    "top1_cand_idx": int(blob["top1_cand_idx"]),
                    "top1_span": top1_span,
                    "top1_iou": top1_iou,
                    "n_valid_cands": int(blob["n_valid_cands"]),
                    "g_logit": float(blob["g_logit"]),
                    "p_logit": float(blob["p_logit"]),
                    "gp_logit": gp,
                    "gp_accept": bool(gp >= 0.0),
                }
                if args.mode == "enable":
                    row["semantic_logit"] = float(blob["semantic_logit"])
                    row["accept"] = bool(blob["semantic_accept"])
                    row["semantic_evidence"] = [float(x) for x in blob["semantic_evidence"]]
                    row["threshold"] = float(blob["semantic_threshold"])
                raw_rows.append(row)

    total_eval_s = time.perf_counter() - t_loop_start
    for h in hooks:
        h.remove()

    # Deterministic sort & strict unique (vid, qid) check
    rows = sorted(raw_rows, key=lambda r: (str(r["vid"]), str(r["qid"])))
    uniq_pairs = {(str(r["vid"]), str(r["qid"])) for r in rows}
    if len(uniq_pairs) != len(rows):
        raise AssertionError(f"Duplicate (vid, qid) detected: total={len(rows)} unique={len(uniq_pairs)}")

    with open(os.path.join(out_dir, "predictions.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n")

    y_arr = [r["y"] for r in rows]
    u_arr = [r["top1_iou"] for r in rows]
    metrics = {
        "n_rows": len(rows),
        "n_unique_pairs": len(uniq_pairs),
        "mode": args.mode,
        "base": _score_metrics(y_arr, u_arr, [r["gp_accept"] for r in rows], [r["gp_logit"] for r in rows]),
    }
    if args.mode == "enable":
        metrics["single"] = _score_metrics(
            y_arr, u_arr, [r["accept"] for r in rows], [r["semantic_logit"] for r in rows]
        )
        metrics["threshold"] = float(rows[0]["threshold"]) if rows else 0.6

    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, allow_nan=False)

    fwd_report = {
        "n_batches": n_batches,
        "n_samples": len(rows),
        "calls": fwd_counts,
        "single_forward_per_batch": (
            fwd_counts["model"] == n_batches
            and fwd_counts["adapter"] == n_batches
            and fwd_counts["pyramid"] == n_batches
            and (fwd_counts["semantic_head"] == n_batches if args.mode == "enable" else fwd_counts["semantic_head"] == 0)
        ),
    }
    with open(os.path.join(out_dir, "forward_count.json"), "w", encoding="utf-8") as f:
        json.dump(fwd_report, f, indent=2, allow_nan=False)

    latency = {
        "n_batches": n_batches,
        "n_samples": len(rows),
        "batch_size": args.batch_size,
        "total_eval_seconds": float(total_eval_s),
        "model_forward_seconds": float(fwd_time_s),
        "ms_per_batch_forward": float(1000.0 * fwd_time_s / max(n_batches, 1)),
        "ms_per_sample_forward": float(1000.0 * fwd_time_s / max(len(rows), 1)),
        "ms_per_sample_end_to_end": float(1000.0 * total_eval_s / max(len(rows), 1)),
    }
    with open(os.path.join(out_dir, "latency.json"), "w", encoding="utf-8") as f:
        json.dump(latency, f, indent=2, allow_nan=False)

    if args.upstream_gt is not None:
        upstream = _compute_upstream(rows, args.upstream_gt)
        with open(os.path.join(out_dir, "upstream.json"), "w", encoding="utf-8") as f:
            json.dump(upstream, f, indent=2, allow_nan=False)

    parity = {}
    if args.p0_predictions is not None:
        parity["vs_p0"] = _compare_p0(rows, args.p0_predictions, metrics)
    if args.mode == "enable" and args.offline_dir is not None:
        parity["vs_offline"] = _compare_offline(rows, args.offline_dir, seed_tag=args.offline_seed_tag)
    if parity:
        fname = "parity.json" if args.mode == "enable" else "baseline_diff.json"
        with open(os.path.join(out_dir, fname), "w", encoding="utf-8") as f:
            json.dump(parity, f, indent=2, allow_nan=False)

    manifest = {
        "started_at": started_at,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "wall_seconds": float(time.perf_counter() - t_start_wall),
        "command": sys.argv,
        "git_commit": _git_commit(),
        "host": socket.gethostname(),
        "gpu": torch.cuda.get_device_name(0) if use_cuda else "cpu",
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "seed": args.seed,
        "mode": args.mode,
        "config_path": os.path.abspath(args.config),
        "config_sha256": orig_cfg_sha,
        "active_config_path": active_cfg_path,
        "active_config_sha256": _sha256(active_cfg_path),
        "base_checkpoint_path": os.path.abspath(args.base_checkpoint),
        "base_checkpoint_sha256": _sha256(args.base_checkpoint),
        "active_checkpoint_path": active_ckpt_path,
        "active_checkpoint_sha256": _sha256(active_ckpt_path),
        "head_pt_sha256": _sha256(args.head_pt) if args.head_pt else None,
        "cal_json_sha256": _sha256(args.cal_json) if args.cal_json else None,
        "split_path": os.path.abspath(args.split_path),
        "split_sha256": _sha256(args.split_path),
        "cache_path": list(val_cfg.get("cache_path", [])),
        "query_path": val_cfg.get("query_path"),
        "fp32_flags": {
            "allow_tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
            "allow_tf32_cudnn": bool(torch.backends.cudnn.allow_tf32),
            "autocast_enabled": False,
        },
        "versions": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "numpy": np.__version__,
        },
    }
    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, allow_nan=False)

    print(f"[r01_eval] Done ({args.mode}) -> {out_dir} | rows={len(rows)} | fwd_ok={fwd_report['single_forward_per_batch']}")
    print(f"  base:   {metrics['base']}")
    if "single" in metrics:
        print(f"  single: {metrics['single']}")
    if "vs_p0" in parity:
        vp = parity["vs_p0"]
        print(f"  vs_p0:  max_gp={vp['max_gp_abs_diff']:.2e} max_span={vp['max_top1_span_abs_diff']:.2e} cand_diff={vp['n_valid_cands_diff_count']} gp_acc_diff={vp['gp_accept_diff_count']}")
    if "vs_offline" in parity:
        vo = parity["vs_offline"]
        print(f"  vs_off: max_ev={vo['max_evidence_abs_diff']:.2e} max_logit={vo['max_semantic_logit_abs_diff']:.2e} acc_diff={vo['accept_diff_vs_offline']}")


if __name__ == "__main__":
    main()
