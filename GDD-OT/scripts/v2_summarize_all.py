import os
import re
import glob
import json
import argparse


METRIC_PAT = re.compile(
    r"Rank@1, IoU_ans=0\.3:\s*([0-9.]+)\s+Rank@1, IoU_ans=0\.5:\s*([0-9.]+)\s+"
    r"Rank@1, IoU_ans=0\.7:\s*([0-9.]+)\s+mean IoU_ans:\s*([0-9.]+)\s+"
    r"Noanswer Accuracy Rate:\s*([0-9.]+)\s+Hasanswer Accuracy Rate:\s*([0-9.]+)\s+"
    r"ACC Rate:\s*([0-9.]+)\s+0\.5\(mIoU\+Acc\):\s*([0-9.]+)",
    re.S,
)
EPOCH_THR_PAT = re.compile(r"Epoch\s+(\d+),\s+Step\s+\d+\s+\[[^\]]*@thr=([0-9.]+)\]:")
PURELOC_PAT = re.compile(
    r"PureLoc \| PosOnly-mIoU:\s*([0-9.]+) \| R1@0\.3/0\.5/0\.7:\s*([0-9.]+)/([0-9.]+)/([0-9.]+)"
)
REFUSAL_PAT = re.compile(
    r"Refusal \| ECE:\s*([0-9.]+) \| AUROC\(p_no/z_rel/ell0/ell_sup/1-D/smax\):\s*([0-9.]+)/([0-9.]+)/([0-9.]+)/([0-9.]+)/([0-9.]+)/([0-9.]+)"
)
MECH_PAT = re.compile(
    r"Mech \| D\(Pos/Neg\):\s*([0-9.]+)/([0-9.]+) \| C_V\(Pos/Neg\):\s*([0-9.]+)/([0-9.]+)"
)
TAIL_PAT = re.compile(
    r"Tail \| FalseTail\(forced/acc\):\s*([0-9.]+)%/([0-9.]+)% \| TrueTailRecall\(forced/acc\):\s*([0-9.]+)%/([0-9.]+)%"
)
STRESS_PAT = re.compile(
    r"Stress R\(G\)>R\(I\) \| trunc:\s*([0-9.]+)% \| expand:\s*([0-9.]+)% \| shift:\s*([0-9.]+)% \| tail:\s*([0-9.]+)% \| overall:\s*([0-9.]+)%"
)


def parse_block(text):
    m = METRIC_PAT.search(text)
    if not m:
        return None
    out = {
        "r1_03": float(m.group(1)),
        "r1_05": float(m.group(2)),
        "r1_07": float(m.group(3)),
        "miou": float(m.group(4)),
        "acc_no": float(m.group(5)),
        "acc_has": float(m.group(6)),
        "acc": float(m.group(7)),
        "sel_score": float(m.group(8)),
    }
    em = EPOCH_THR_PAT.search(text)
    if em:
        out["ckpt_epoch"] = int(em.group(1))
        out["thr"] = float(em.group(2))
    pm = PURELOC_PAT.search(text)
    if pm:
        out["pos_miou"] = float(pm.group(1))
        out["pos_r1_03"] = float(pm.group(2))
        out["pos_r1_05"] = float(pm.group(3))
        out["pos_r1_07"] = float(pm.group(4))
    rm = REFUSAL_PAT.search(text)
    if rm:
        out["ece"] = float(rm.group(1))
        out["auroc_pno"] = float(rm.group(2))
        out["auroc_zrel"] = float(rm.group(3))
    mm = MECH_PAT.search(text)
    if mm:
        out["D_pos"] = float(mm.group(1))
        out["D_neg"] = float(mm.group(2))
        out["CV_pos"] = float(mm.group(3))
        out["CV_neg"] = float(mm.group(4))
    tm = TAIL_PAT.search(text)
    if tm:
        out["false_tail_forced"] = float(tm.group(1))
        out["false_tail_acc"] = float(tm.group(2))
        out["true_tail_forced"] = float(tm.group(3))
        out["true_tail_acc"] = float(tm.group(4))
    sm = STRESS_PAT.search(text)
    if sm:
        out["stress_overall"] = float(sm.group(5))
    return out


def parse_log(path):
    txt = open(path, "r", errors="replace").read()
    m_done = re.findall(r"=== \[([^\]]+)\] ALL DONE ([^\s]+) ===", txt)
    if not m_done:
        return None
    done_ts, tag = m_done[-1]
    idx_eval = txt.rfind("STARTING EVAL ===")
    if idx_eval < 0:
        idx_eval = txt.rfind("TRAIN DONE ")
    eval_sec = txt[idx_eval:] if idx_eval >= 0 else txt[-8000:]

    parts = re.split(r"(=== \[[^\n]+===\n)", eval_sec)
    blocks = {}
    saw_extra_3way = False
    for i in range(1, len(parts), 2):
        hdr = parts[i].strip()
        body = parts[i + 1] if i + 1 < len(parts) else ""
        if "EXTRA O2 EVAL (three_way)" in hdr:
            saw_extra_3way = True
            continue
        if "ALL DONE" in hdr:
            continue
        is_3way = ("(three_way)" in hdr) or saw_extra_3way
        cal_key = "three_way" if is_3way else "two_way"
        if "Frozen t_B" in hdr:
            key = f"{cal_key}_tB"
        elif "Fixed thr=" in hdr:
            key = f"{cal_key}_fixed"
        else:
            continue
        parsed = parse_block(body)
        if parsed:
            blocks[key] = parsed

    task = "activitynet_RF" if ("activitynet_RF" in txt or tag.startswith("an_")) else "charades_RF"
    return {
        "tag": tag,
        "task": task,
        "done_ts": done_ts,
        "blocks": blocks,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs_dir", default="logs_v2")
    ap.add_argument("--out_json", default="logs_v2/all_83_summary.json")
    args = ap.parse_args()

    results = {}
    for path in sorted(glob.glob(os.path.join(args.logs_dir, "*.log"))):
        base = os.path.basename(path)
        if base.endswith("_master.log"):
            continue
        parsed = parse_log(path)
        if parsed is not None:
            results[parsed["tag"]] = parsed

    with open(args.out_json, "w") as f:
        json.dump(results, f, indent=2, sort_keys=True)

    ch = sum(1 for v in results.values() if v["task"] == "charades_RF")
    an = sum(1 for v in results.values() if v["task"] == "activitynet_RF")
    print(f"Parsed {len(results)} completed logs (charades_RF={ch}, activitynet_RF={an}) -> {args.out_json}")

    for task in ("charades_RF", "activitynet_RF"):
        print(f"\n=== {task} ===")
        print(f"{'tag':18s} | {'mode':8s} | {'thr':5s} | {'ep':3s} | {'mIoU':6s} | {'Acc':6s} | {'Has/No':11s} | {'0.5(M+A)':8s} | {'PosM':6s} | {'AUC':6s}")
        for tag, info in sorted(results.items()):
            if info["task"] != task:
                continue
            b = info["blocks"].get("three_way_tB") or info["blocks"].get("two_way_tB") or info["blocks"].get("two_way_fixed")
            mname = "3way@tB" if "three_way_tB" in info["blocks"] else ("2way@tB" if "two_way_tB" in info["blocks"] else "2way@fix")
            if not b:
                print(f"{tag:18s} | NO_BLOCK")
                continue
            hn = f"{b['acc_has']:4.1f}/{b['acc_no']:4.1f}"
            print(
                f"{tag:18s} | {mname:8s} | {b.get('thr', 0.0):5.2f} | {b.get('ckpt_epoch', 0):3d} | "
                f"{b['miou']:6.2f} | {b['acc']:6.2f} | {hn:11s} | {b['sel_score']:8.2f} | "
                f"{b.get('pos_miou', 0.0):6.2f} | {b.get('auroc_pno', 0.0):6.4f}"
            )


if __name__ == "__main__":
    main()
