"""Compile unified dual-dataset 5-seed summary and ActivityNet threshold diagnostics."""
import json
from pathlib import Path
import numpy as np

root = Path("work_dirs/r01_scratch")
seeds = [7, 42, 100, 123, 2026]
metric_keys = ("Acc", "R1@0.3", "R1@0.5", "R1@0.7", "mIoU", "CR", "PosIoU", "FPR", "TPR")


def calc(y, u, a):
    s = np.where(y, a * u, ~a)
    return {
        "Acc": float(100.0 * np.mean(a == y)),
        "R1@0.3": float(100.0 * np.mean(s >= 0.3)),
        "R1@0.5": float(100.0 * np.mean(s >= 0.5)),
        "R1@0.7": float(100.0 * np.mean(s >= 0.7)),
        "mIoU": float(100.0 * np.mean(s)),
        "CR": float(100.0 * np.mean((~a) & (~y))),
        "PosIoU": float(100.0 * np.mean(a * u * y)),
        "FPR": float(np.mean(a[~y])),
        "TPR": float(np.mean(a[y])),
    }


def avg_d(lst):
    return {k: float(np.mean([m[k] for m in lst])) for k in metric_keys}


def main():
    # 1. Dev-only Bayes risk threshold: accept iff P(y=1|x)*mu >= 1-P(y=1|x) <=> logit >= log(1/mu)
    dev_anet = json.loads((root / "eval_dev_anet_e3_s42" / "predictions.json").read_text())
    dy = np.array([r["y"] for r in dev_anet], bool)
    du = np.array([r["top1_iou"] for r in dev_anet], float)
    mu_dev_anet = float(du[dy].mean())
    bayes_thr_anet = float(np.log(1.0 / mu_dev_anet))
    print(f"ANet dev E3 s42: mean_pos_IoU={mu_dev_anet:.4f} -> Bayes thr=log(1/mu)={bayes_thr_anet:.4f}")

    dev_ch = json.loads((root / "eval_dev_ch_e2_s42" / "predictions.json").read_text())
    cy = np.array([r["y"] for r in dev_ch], bool)
    cu = np.array([r["top1_iou"] for r in dev_ch], float)
    mu_dev_ch = float(cu[cy].mean())
    bayes_thr_ch = float(np.log(1.0 / mu_dev_ch))
    print(f"Charades dev E2 s42: mean_pos_IoU={mu_dev_ch:.4f} -> Bayes thr=log(1/mu)={bayes_thr_ch:.4f}")

    # 2. Verify ANet base parity & collect integrated predictions
    print("\n=== ANET TEST BASE PARITY & INTEGRATED (thr=0.60 vs Bayes dev thr) ===")
    an_base_list, an_s06_list, an_sbayes_list = [], [], []
    an_data = {}
    for s in seeds:
        ref = json.loads((root / f"eval_test_anet_s{s}" / "metrics.json").read_text())["base"]
        met = json.loads((root / f"integrated_anet_s{s}" / "metrics.json").read_text())
        fwd = json.loads((root / f"integrated_anet_s{s}" / "forward_count.json").read_text())
        assert fwd["single_forward_per_batch"] is True
        assert abs(met["base"]["mIoU"] - ref["mIoU"]) < 1e-4, f"Base drift on s{s}"
        rows = [json.loads(l) for l in open(root / f"integrated_anet_s{s}" / "predictions.jsonl")]
        y = np.array([r["y"] for r in rows], bool)
        u = np.array([r["top1_iou"] for r in rows], float)
        lg = np.array([r["semantic_logit"] for r in rows], float)
        gp = np.array([r["gp_logit"] for r in rows], float)
        an_data[s] = (y, u, lg, gp)
        an_base_list.append(met["base"])
        an_s06_list.append(met["single"])
        mb = calc(y, u, lg >= bayes_thr_anet)
        an_sbayes_list.append(mb)
        print(
            f"s{s:>4d}: base mIoU={met['base']['mIoU']:.4f} (Acc={met['base']['Acc']:.2f}, AUC={met['base']['AUROC']:.4f}) | "
            f"sem@0.60 mIoU={met['single']['mIoU']:.4f} (Acc={met['single']['Acc']:.2f}, AUC={met['single']['AUROC']:.4f}, FPR={met['single']['FPR']:.4f}) | "
            f"sem@bayes({bayes_thr_anet:.2f}) mIoU={mb['mIoU']:.4f} (Acc={mb['Acc']:.2f}, FPR={mb['FPR']:.4f})"
        )

    print(f"ANet test mean_pos_IoU (s42): {an_data[42][1][an_data[42][0]].mean():.4f}")

    # 3. Diagnostic threshold curve on ANet 5-seed mean
    print("\n=== ANET 5-SEED THRESHOLD DIAGNOSTIC CURVE ===")
    diag_curve = []
    for thr in (0.0, 0.3, 0.6, round(bayes_thr_anet, 4), 1.0, 1.2, 1.5, 1.8, 2.0, 2.2):
        ms = [calc(an_data[s][0], an_data[s][1], an_data[s][2] >= thr) for s in seeds]
        am = avg_d(ms)
        diag_curve.append({"thr": thr, **am})
        print(
            f"thr={thr:6.3f} | Acc={am['Acc']:.2f} R03={am['R1@0.3']:.2f} R05={am['R1@0.5']:.2f} "
            f"R07={am['R1@0.7']:.2f} mIoU={am['mIoU']:.4f} | CR={am['CR']:.2f} Pos={am['PosIoU']:.2f} "
            f"FPR={am['FPR']:.4f} TPR={am['TPR']:.4f}"
        )

    # 4. Matched-base-FPR diagnostic on ANet
    print("\n=== ANET 5-SEED MATCHED-BASE-FPR DIAGNOSTIC ===")
    mf_list = []
    for s in seeds:
        y, u, lg, gp = an_data[s]
        base_fpr = (gp[~y] >= 0.0).mean()
        thr_mf = float(np.quantile(lg[~y], 1.0 - base_fpr))
        mf_list.append(calc(y, u, lg >= thr_mf))
    mf_mean = avg_d(mf_list)
    print("Matched base FPR mean:", {k: round(v, 4) for k, v in mf_mean.items()})

    # 5. Symmetric Charades 5-seed at its own dev Bayes thr=log(1/mu_dev_ch)
    ch_base_list, ch_s06_list, ch_sbayes_list = [], [], []
    ch_mf_list = []
    for s in seeds:
        met = json.loads((root / f"integrated_charades_s{s}" / "metrics.json").read_text())
        rows = [json.loads(l) for l in open(root / f"integrated_charades_s{s}" / "predictions.jsonl")]
        y = np.array([r["y"] for r in rows], bool)
        u = np.array([r["top1_iou"] for r in rows], float)
        lg = np.array([r["semantic_logit"] for r in rows], float)
        gp = np.array([r["gp_logit"] for r in rows], float)
        ch_base_list.append(met["base"])
        ch_s06_list.append(met["single"])
        ch_sbayes_list.append(calc(y, u, lg >= bayes_thr_ch))
        base_fpr = (gp[~y] >= 0.0).mean()
        thr_mf = float(np.quantile(lg[~y], 1.0 - base_fpr))
        ch_mf_list.append(calc(y, u, lg >= thr_mf))

    summary = {
        "charades_5seed": {
            "base_gp_ge_0": avg_d(ch_base_list),
            "single_thr_0.60": avg_d(ch_s06_list),
            "single_bayes_dev_thr": {"thr": bayes_thr_ch, "mu_dev": mu_dev_ch, **avg_d(ch_sbayes_list)},
            "diagnostic_matched_base_fpr": avg_d(ch_mf_list),
            "AUROC_base_mean": float(np.mean([m["AUROC"] for m in ch_base_list])),
            "AUROC_single_mean": float(np.mean([m["AUROC"] for m in ch_s06_list])),
        },
        "activitynet_5seed": {
            "base_gp_ge_0": avg_d(an_base_list),
            "single_thr_0.60": avg_d(an_s06_list),
            "single_bayes_dev_thr": {"thr": bayes_thr_anet, "mu_dev": mu_dev_anet, **avg_d(an_sbayes_list)},
            "diagnostic_matched_base_fpr": mf_mean,
            "diagnostic_thr_curve": diag_curve,
            "AUROC_base_mean": float(np.mean([m["AUROC"] for m in an_base_list])),
            "AUROC_single_mean": float(np.mean([m["AUROC"] for m in an_s06_list])),
        },
    }
    (root / "summary_unified_r01_5seed.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print("\n=== SAVED work_dirs/r01_scratch/summary_unified_r01_5seed.json ===")
    print("Charades 5-seed summary:")
    for k in ("base_gp_ge_0", "single_thr_0.60", "single_bayes_dev_thr", "diagnostic_matched_base_fpr"):
        d = summary["charades_5seed"][k]
        print(f"  {k:28s}: Acc={d['Acc']:.2f} R03={d['R1@0.3']:.2f} R05={d['R1@0.5']:.2f} R07={d['R1@0.7']:.2f} mIoU={d['mIoU']:.4f}")
    print(f"  AUROC: base={summary['charades_5seed']['AUROC_base_mean']:.4f} -> single={summary['charades_5seed']['AUROC_single_mean']:.4f}")
    print("ActivityNet 5-seed summary:")
    for k in ("base_gp_ge_0", "single_thr_0.60", "single_bayes_dev_thr", "diagnostic_matched_base_fpr"):
        d = summary["activitynet_5seed"][k]
        print(f"  {k:28s}: Acc={d['Acc']:.2f} R03={d['R1@0.3']:.2f} R05={d['R1@0.5']:.2f} R07={d['R1@0.7']:.2f} mIoU={d['mIoU']:.4f}")
    print(f"  AUROC: base={summary['activitynet_5seed']['AUROC_base_mean']:.4f} -> single={summary['activitynet_5seed']['AUROC_single_mean']:.4f}")


if __name__ == "__main__":
    main()
