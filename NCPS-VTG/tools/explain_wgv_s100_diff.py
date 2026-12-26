"""Read-only audit explaining Pre@0.5 / Pre@0.7 discrepancies on WGV-VTG s100.

Compares WGV-VTG's clean_bb35_s100/epoch_35.pth evaluated through:
  1. NewGrounding.evaluate path (NewVTG raw bnd_sec + clamp [0, duration] + unit=0.1 rounding)
  2. run_wgv_confirm.py A0 path (decode_and_clip_spans + min-width 0.5f + clamp [0, duration], no rounding)
  3. Saved confirm_bb35_s100/s42/predictions.json (A0)

Strictly read-only: NEVER writes to WGV-VTG or CausalVTG-main.
"""

import argparse
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path


def _overlap_max(span, targets):
    a, b = float(span[0]), float(span[1])
    best = 0.0
    for c, d in targets:
        c, d = float(c), float(d)
        inter = max(0.0, min(b, d) - max(a, c))
        union = max(1e-9, max(b, d) - min(a, c))
        best = max(best, inter / union)
    return best


def _run_wgv_readonly_inference(wgv_root, config_rel, ckpt_rel, split_rel, batch_size):
    """Run FP32 eval in an isolated subprocess with WGV-VTG on PYTHONPATH (read-only)."""
    worker_code = r'''
import json
import sys
import torch
import nncore
from nncore.engine import build_dataloader
from nncore.nn import build_model
from models.hcem import decode_and_clip_spans

wgv_root, config_rel, ckpt_rel, split_rel, batch_size = sys.argv[1:6]
batch_size = int(batch_size)

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
cfg = nncore.Config.from_file(config_rel)
cfg.data.val.label_path = split_rel
cfg.data.val.loader.batch_size = batch_size
cfg.data.val.loader.shuffle = False
unit = float(cfg.data.val.get("unit", 0.0) or 0.0)

model = build_model(cfg.model).to(device)
ckpt = torch.load(ckpt_rel, map_location=device)
sd = {(k[7:] if k.startswith("module.") else k): v for k, v in ckpt["state_dict"].items()}
model.load_state_dict(sd, strict=True)
model.eval()

loader = build_dataloader(cfg.data.val)

def unpack(raw):
    out = {}
    for k, v in raw.items():
        x = v.data[0] if hasattr(v, "data") else v
        out[k] = x.to(device) if torch.is_tensor(x) else x
    vid, q = out["video"], out["query"]
    vm = vid[:, :, 0].isfinite().long()
    qm = q[:, :, 0].isfinite().long()
    return out, vid.masked_fill(~vid.isfinite(), 0.0).float(), q.masked_fill(~q.isfinite(), 0.0).float(), vm, qm

records = []
with torch.no_grad():
    for raw in loader:
        b, x, q, vm, qm = unpack(raw)
        ve, qe, _, _ = model.adapter(x, q, vm, qm, mode=None, return_prefusion=True)
        pym, pmsk, pt, oc, ocd = model._run_pyramid_heads(ve, vm)
        vl = vm.sum(dim=1).long()
        win_valid = torch.cat(pmsk, dim=1) > 0
        rank_scores = oc[:, :, 0].masked_fill(~win_valid, float("-inf"))
        spans_confirm = decode_and_clip_spans(pt, ocd, vl, stop_grad=True)

        for i, lbl in enumerate(b["label"]):
            fps_i = float(b["fps"][i])
            dur = float(lbl["duration"])
            # NewVTG eval path ranking (stable sort descending, exclude -inf)
            valid_fin = torch.isfinite(rank_scores[i])
            _, inds = rank_scores[i].sort(descending=True, stable=True)
            valid_inds = inds[valid_fin[inds]]
            eval_idx = int(valid_inds[0].item()) if valid_inds.numel() > 0 else int(inds[0].item())
            # run_wgv_confirm.py argmax ranking
            confirm_idx = int(rank_scores[i].argmax().item())

            # Raw NewVTG boundary decode
            bnd_i = ocd[i].clone().float()
            bnd_i[:, 0] *= -1.0
            bnd_i = bnd_i * pt[:, 3, None].repeat(1, 2).float()
            bnd_i = bnd_i + pt[:, 0, None].repeat(1, 2).float()
            bnd_sec = bnd_i / fps_i

            # Apply NewGrounding.evaluate order: inds = bnd[:, 1] < duration; clamp; round(inds)
            bnd_raw = bnd_sec[eval_idx : eval_idx + 1].clone()
            was_lt_dur = bool((bnd_raw[0, 1] < dur).item())
            bnd_clamped = bnd_raw.clamp(min=0.0, max=dur)
            bnd_rounded = bnd_clamped.clone()
            if unit > 0 and was_lt_dur:
                bnd_rounded[0, :2] = torch.round(bnd_rounded[0, :2] / unit) * unit

            # run_wgv_confirm.py span decode
            sp_c = (spans_confirm[i, confirm_idx] / fps_i).clamp(min=0.0, max=dur)

            # Diagnostic flags for raw eval span
            raw_s, raw_e = float(bnd_raw[0, 0]), float(bnd_raw[0, 1])
            records.append(dict(
                vid=lbl["vid"],
                qid=int(lbl["qid"]),
                y=int(not lbl.get("no_answer", False)),
                gt=lbl["relevant_windows"],
                duration=dur,
                fps=fps_i,
                valid_len=int(vl[i].item()),
                unit=unit,
                eval_idx=eval_idx,
                confirm_idx=confirm_idx,
                eval_top1_logit=float(rank_scores[i, eval_idx].item()),
                confirm_top1_logit=float(rank_scores[i, confirm_idx].item()),
                eval_raw_unclamped=[raw_s, raw_e],
                eval_was_lt_dur=was_lt_dur,
                eval_no_round_span=[float(bnd_clamped[0, 0]), float(bnd_clamped[0, 1])],
                eval_round_span=[float(bnd_rounded[0, 0]), float(bnd_rounded[0, 1])],
                confirm_recomp_span=[float(sp_c[0]), float(sp_c[1])],
                raw_span_inverted=bool(raw_s > raw_e),
                raw_span_lt_half_frame=bool((raw_e - raw_s) < 0.5),
                raw_span_neg_or_over=bool(raw_s < 0.0 or raw_e > dur),
            ))

sys.stdout.write("___JSON_START___\n")
sys.stdout.write(json.dumps(records))
sys.stdout.write("\n___JSON_END___\n")
'''
    env = dict(os.environ)
    env["PYTHONPATH"] = str(wgv_root)
    proc = subprocess.run(
        [sys.executable, "-c", worker_code, str(wgv_root), config_rel, ckpt_rel, split_rel, str(batch_size)],
        cwd=str(wgv_root),
        env=env,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Read-only WGV-VTG inference subprocess failed (rc={proc.returncode}).\n"
            f"STDERR:\n{proc.stderr}\nSTDOUT tail:\n{proc.stdout[-1500:]}"
        )
    marker_s = "___JSON_START___\n"
    marker_e = "\n___JSON_END___"
    if marker_s not in proc.stdout or marker_e not in proc.stdout:
        raise RuntimeError(f"Could not find JSON output markers in subprocess stdout:\n{proc.stdout[-1500:]}")
    payload = proc.stdout.split(marker_s, 1)[1].split(marker_e, 1)[0]
    return json.loads(payload)


def _classify_reason(rec, eval_hit50, eval_hit70, raw_hit50, raw_hit70, conf_hit50, conf_hit70):
    reasons = []
    if rec["eval_idx"] != rec["confirm_idx"]:
        reasons.append("cand_idx_diff(tie_break_or_sort)")
    if (eval_hit50 != raw_hit50) or (eval_hit70 != raw_hit70):
        if not rec["eval_was_lt_dur"]:
            reasons.append("unit_round_skipped_ge_dur")
        else:
            reasons.append(f"unit_round_{rec['unit']:g}")
    if (raw_hit50 != conf_hit50) or (raw_hit70 != conf_hit70):
        sub = []
        if rec["raw_span_inverted"]:
            sub.append("inverted_span")
        if rec["raw_span_lt_half_frame"]:
            sub.append("min_width_0.5f")
        if rec["raw_span_neg_or_over"]:
            sub.append("clamp_order_or_valid_len")
        reasons.append("decode_clip(" + (",".join(sub) if sub else "span_diff") + ")")
    if not reasons:
        reasons.append("saved_vs_recomp_diff")
    return "+".join(reasons)


def main():
    parser = argparse.ArgumentParser(description="Read-only WGV-VTG s100 Pre@0.5/0.7 discrepancy auditor")
    parser.add_argument("--wgv_root", type=str, default="/data/chenyuan/videogrounding/work2/WGV-VTG")
    parser.add_argument("--config", type=str, default="configs/charades/wgv_clean_backbone_ep35.py")
    parser.add_argument("--checkpoint", type=str, default="work_dirs/clean_bb35_s100/epoch_35.pth")
    parser.add_argument("--predictions", type=str, default="work_dirs/confirm_bb35_s100/s42/predictions.json")
    parser.add_argument("--metrics_json", type=str, default="work_dirs/clean_bb35_s100/metrics.json")
    parser.add_argument("--split_path", type=str, default="data/charades/charades_sta_dev_rf.jsonl")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    wgv_root = Path(args.wgv_root)
    preds_path = wgv_root / args.predictions
    if not preds_path.exists():
        raise FileNotFoundError(f"Missing predictions.json: {preds_path}")
    saved_rows = json.loads(preds_path.read_text())
    saved_map = {(r["vid"], int(r["qid"])): r for r in saved_rows}

    metrics_path = wgv_root / args.metrics_json
    metrics_ref = None
    if metrics_path.exists():
        for line in metrics_path.read_text().splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            if obj.get("mode") == "val" and obj.get("epoch") == 35:
                metrics_ref = {
                    "Pos-Pre-R1@0.5": obj.get("Pos-Pre-R1@0.5"),
                    "Pos-Pre-R1@0.7": obj.get("Pos-Pre-R1@0.7"),
                }

    print(f"[INFO] Running read-only FP32 eval on {wgv_root / args.checkpoint} ...")
    records = _run_wgv_readonly_inference(wgv_root, args.config, args.checkpoint, args.split_path, args.batch_size)
    assert len(records) == len(saved_rows), f"Sample count mismatch: {len(records)} vs {len(saved_rows)}"

    counts = {
        "n_total": len(records),
        "n_pos": 0,
        "eval_round_hit50": 0,
        "eval_round_hit70": 0,
        "eval_noround_hit50": 0,
        "eval_noround_hit70": 0,
        "confirm_recomp_hit50": 0,
        "confirm_recomp_hit70": 0,
        "confirm_saved_hit50": 0,
        "confirm_saved_hit70": 0,
        "idx_diff_all": 0,
        "idx_diff_pos": 0,
        "saved_recomp_idx_diff": 0,
        "max_saved_recomp_span_diff": 0.0,
    }
    diffs = []
    reason_hist = Counter()

    for rec in records:
        key = (rec["vid"], rec["qid"])
        if key not in saved_map:
            raise KeyError(f"Key {key} missing in saved predictions.json")
        sr = saved_map[key]
        sa0 = sr["pred"]["A0"]

        if rec["eval_idx"] != rec["confirm_idx"]:
            counts["idx_diff_all"] += 1
        if rec["confirm_idx"] != int(sa0["idx"]):
            counts["saved_recomp_idx_diff"] += 1
        span_diff = max(
            abs(rec["confirm_recomp_span"][0] - float(sa0["span"][0])),
            abs(rec["confirm_recomp_span"][1] - float(sa0["span"][1])),
        )
        counts["max_saved_recomp_span_diff"] = max(counts["max_saved_recomp_span_diff"], span_diff)

        if rec["y"] != 1:
            continue
        counts["n_pos"] += 1
        if rec["eval_idx"] != rec["confirm_idx"]:
            counts["idx_diff_pos"] += 1

        gt = rec["gt"]
        eval_r_iou = _overlap_max(rec["eval_round_span"], gt)
        eval_nr_iou = _overlap_max(rec["eval_no_round_span"], gt)
        conf_rc_iou = _overlap_max(rec["confirm_recomp_span"], gt)
        conf_sv_iou = float(sa0["iou"])

        e_h50, e_h70 = eval_r_iou >= 0.5, eval_r_iou >= 0.7
        nr_h50, nr_h70 = eval_nr_iou >= 0.5, eval_nr_iou >= 0.7
        rc_h50, rc_h70 = conf_rc_iou >= 0.5, conf_rc_iou >= 0.7
        sv_h50, sv_h70 = conf_sv_iou >= 0.5, conf_sv_iou >= 0.7

        counts["eval_round_hit50"] += int(e_h50)
        counts["eval_round_hit70"] += int(e_h70)
        counts["eval_noround_hit50"] += int(nr_h50)
        counts["eval_noround_hit70"] += int(nr_h70)
        counts["confirm_recomp_hit50"] += int(rc_h50)
        counts["confirm_recomp_hit70"] += int(rc_h70)
        counts["confirm_saved_hit50"] += int(sv_h50)
        counts["confirm_saved_hit70"] += int(sv_h70)

        if (e_h50 != sv_h50) or (e_h70 != sv_h70):
            reason = _classify_reason(rec, e_h50, e_h70, nr_h50, nr_h70, sv_h50, sv_h70)
            reason_hist[reason] += 1
            diffs.append(dict(
                vid=rec["vid"],
                qid=rec["qid"],
                gt=gt,
                duration=rec["duration"],
                eval_idx=rec["eval_idx"],
                confirm_idx=int(sa0["idx"]),
                eval_round_span=[round(x, 6) for x in rec["eval_round_span"]],
                eval_no_round_span=[round(x, 6) for x in rec["eval_no_round_span"]],
                confirm_saved_span=[round(float(x), 6) for x in sa0["span"]],
                eval_round_iou=round(eval_r_iou, 6),
                eval_no_round_iou=round(eval_nr_iou, 6),
                confirm_saved_iou=round(conf_sv_iou, 6),
                eval_hit50=e_h50,
                confirm_hit50=sv_h50,
                eval_hit70=e_h70,
                confirm_hit70=sv_h70,
                eval_was_lt_dur=rec["eval_was_lt_dur"],
                reason=reason,
            ))

    n_pos = counts["n_pos"]
    pct = lambda k: 100.0 * counts[k] / max(1, n_pos)
    print("\n=== WGV-VTG s100 Pre@0.5 / Pre@0.7 Summary ===")
    print(f"Samples: total={counts['n_total']}, pos={n_pos}")
    if metrics_ref is not None:
        print(f"metrics.json (ep35)     : Pre@0.5={metrics_ref['Pos-Pre-R1@0.5']:.2f}%  Pre@0.7={metrics_ref['Pos-Pre-R1@0.7']:.2f}%")
    print(f"eval_with_round (u=0.1) : Pre@0.5={pct('eval_round_hit50'):.2f}% ({counts['eval_round_hit50']}/{n_pos})  Pre@0.7={pct('eval_round_hit70'):.2f}% ({counts['eval_round_hit70']}/{n_pos})")
    print(f"eval_no_round           : Pre@0.5={pct('eval_noround_hit50'):.2f}% ({counts['eval_noround_hit50']}/{n_pos})  Pre@0.7={pct('eval_noround_hit70'):.2f}% ({counts['eval_noround_hit70']}/{n_pos})")
    print(f"confirm_recomputed      : Pre@0.5={pct('confirm_recomp_hit50'):.2f}% ({counts['confirm_recomp_hit50']}/{n_pos})  Pre@0.7={pct('confirm_recomp_hit70'):.2f}% ({counts['confirm_recomp_hit70']}/{n_pos})")
    print(f"confirm_saved (s42 A0)  : Pre@0.5={pct('confirm_saved_hit50'):.2f}% ({counts['confirm_saved_hit50']}/{n_pos})  Pre@0.7={pct('confirm_saved_hit70'):.2f}% ({counts['confirm_saved_hit70']}/{n_pos})")
    print(f"Recomp vs saved checks  : idx_diff={counts['saved_recomp_idx_diff']}, max_span_diff={counts['max_saved_recomp_span_diff']:.3e}")
    print(f"Eval vs confirm idx_diff: all={counts['idx_diff_all']}, pos={counts['idx_diff_pos']}")

    print(f"\n=== Hit-Status Discrepancies (eval_with_round vs confirm_saved): {len(diffs)} samples ===")
    for r, c in reason_hist.most_common():
        print(f"  Reason [{r}]: {c}")
    if diffs:
        header = (
            f"{'vid':6s} {'qid':>4s} {'h50(E/C)':>8s} {'h70(E/C)':>8s} "
            f"{'idx(E/C)':>10s} {'IoU_E':>7s} {'IoU_NR':>7s} {'IoU_C':>7s} "
            f"{'GT':>15s} {'span_E':>15s} {'span_C':>15s}  reason"
        )
        print("\n" + header)
        print("-" * len(header))
        for d in diffs:
            gt_s = f"[{d['gt'][0][0]:.2f},{d['gt'][0][1]:.2f}]"
            se_s = f"[{d['eval_round_span'][0]:.2f},{d['eval_round_span'][1]:.2f}]"
            sc_s = f"[{d['confirm_saved_span'][0]:.2f},{d['confirm_saved_span'][1]:.2f}]"
            print(
                f"{d['vid']:6s} {d['qid']:4d} "
                f"{int(d['eval_hit50'])}/{int(d['confirm_hit50']):<6d} "
                f"{int(d['eval_hit70'])}/{int(d['confirm_hit70']):<6d} "
                f"{d['eval_idx']:4d}/{d['confirm_idx']:<5d} "
                f"{d['eval_round_iou']:7.4f} {d['eval_no_round_iou']:7.4f} {d['confirm_saved_iou']:7.4f} "
                f"{gt_s:>15s} {se_s:>15s} {sc_s:>15s}  {d['reason']}"
            )

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        report = dict(
            wgv_root=str(wgv_root),
            checkpoint=args.checkpoint,
            predictions=args.predictions,
            metrics_json_ref=metrics_ref,
            counts=counts,
            reason_histogram=dict(reason_hist),
            discrepancies=diffs,
        )
        out_path.write_text(json.dumps(report, indent=2))
        print(f"\n[INFO] Wrote audit report to {out_path}")


if __name__ == "__main__":
    main()
