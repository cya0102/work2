import os
import sys
import json
import glob
import math
import argparse
import numpy as np
import torch
import torch.nn as nn

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import main as main_mod
from model.model import RaTSG, mask_logits
from model.model_components import (
    QueryEncoder, VisualProjection, TrainablePositionalEncoding,
    FeatureEncoder, CQAttention, WeightedPool, DynamicRNN
)
from util.data_util import load_video_features
from util.data_gen_light import gen_or_load_dataset
from util.data_loader_light_t7 import get_test_loader
from util.runner_utils_light_t7 import (
    set_th_config,
    convert_length_to_mask,
    build_val_group_split,
    collect_v2_eval_outputs,
    evaluate_v2_epoch_with_split,
    evaluate_v2_from_cache,
    predict_calibrator,
    cross_evaluate_localization_refusal,
    compute_partial_word_overlap_proxy_pairs,
    build_proxy_span_eval_map,
    load_calibrator_bundle,
    get_last_checkpoint,
)


class LegacyB0FusionModule(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc1 = nn.Linear(dim * 2, dim)
        self.fc2 = nn.Linear(dim * 2, dim)
        self.fc3 = nn.Linear(dim, 1)
        self.fc4 = nn.Linear(dim, 1)
        self.sigmoid = nn.Sigmoid()
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, video_features, sentence_feature, v_mask):
        sf = sentence_feature[:, None, :].expand_as(video_features)
        cat = torch.cat([video_features, sf], dim=-1)
        l2 = mask_logits(self.fc3(self.fc1(cat)).squeeze(2), v_mask)
        l3 = mask_logits(self.fc4(self.fc2(cat)).squeeze(2), v_mask)
        return self.sigmoid(l2), self.softmax(l3)


class LegacyB0Model(nn.Module):
    """Exact read-only inference reconstruction of RaTSG-main commit 160df0b (B0)."""
    def __init__(self, configs, word_vectors):
        super().__init__()
        self.configs = configs
        self.joint_span_decode = False
        self.word_char_encoder = QueryEncoder(
            num_words=configs.word_size, num_chars=configs.char_size, out_dim=configs.dim,
            word_dim=configs.word_dim, char_dim=configs.char_dim, word_vectors=word_vectors,
            drop_rate=configs.drop_rate
        )
        self.video_affine = VisualProjection(visual_dim=configs.video_feature_dim, dim=configs.dim, drop_rate=configs.drop_rate)
        self.query_pos_embed = TrainablePositionalEncoding(max_position_embeddings=configs.max_desc_len, hidden_size=configs.dim, dropout=configs.input_drop_rate)
        self.video_pos_embed = TrainablePositionalEncoding(max_position_embeddings=configs.max_pos_len, hidden_size=configs.dim, dropout=configs.input_drop_rate)
        self.feature_encoder = FeatureEncoder(dim=configs.dim, num_heads=configs.n_heads, kernel_size=7, num_layers=4, drop_rate=configs.drop_rate)
        self.cq_attention = CQAttention(dim=configs.dim, drop_rate=configs.drop_rate)
        self.fc = nn.Linear(configs.dim, configs.dim)
        self.sentence_gennerator = WeightedPool(configs.dim)
        self.signal_gennerator = nn.Sequential(
            nn.Linear(in_features=configs.dim * 2, out_features=configs.dim),
            nn.ReLU(),
            nn.Dropout(configs.drop_rate),
            nn.Linear(in_features=configs.dim, out_features=configs.dim),
        )
        self.score_metrics = nn.Linear(configs.dim, 1)
        self.feature_fusion = LegacyB0FusionModule(configs.dim)
        self.start_lstm = DynamicRNN(dim=configs.dim)
        self.end_lstm = DynamicRNN(dim=configs.dim)
        self.start_layer = nn.Sequential(
            nn.Linear(in_features=configs.dim * 2, out_features=configs.dim, bias=True),
            nn.ReLU(),
            nn.Linear(in_features=configs.dim, out_features=1, bias=True),
        )
        self.end_layer = nn.Sequential(
            nn.Linear(in_features=configs.dim * 2, out_features=configs.dim, bias=True),
            nn.ReLU(),
            nn.Linear(in_features=configs.dim, out_features=1, bias=True),
        )
        self.softmax = nn.Softmax(dim=-1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, word_ids, char_ids, video_features, v_mask, q_mask):
        rq = self.word_char_encoder(word_ids, char_ids)
        rv = self.video_affine(video_features)
        qf = self.feature_encoder(self.query_pos_embed(rq), q_mask)
        vf = self.feature_encoder(self.video_pos_embed(rv), v_mask)
        pf = self.cq_attention(vf, qf, v_mask, q_mask)
        sf = self.sentence_gennerator(qf, q_mask)
        psig, psoft = self.feature_fusion(pf, sf, v_mask)
        pclip = torch.sum(pf * psoft.unsqueeze(2), dim=1)
        pf = pf * psig.unsqueeze(2)
        pmax, _ = torch.max(psig, dim=1)
        sig_feat = self.signal_gennerator(torch.cat([sf, pclip], dim=-1))
        pos_score = self.score_metrics(sig_feat).squeeze(1)
        pos_score_max = 1.0 - pmax
        B = v_mask.shape[0]
        v2t = torch.cat([sig_feat.unsqueeze(1), pf], dim=1)
        ext_mask = torch.cat([torch.ones((B, 1), device=v_mask.device), v_mask], dim=1)
        sf_out = self.start_lstm(v2t, ext_mask)
        ef_out = self.end_lstm(sf_out, ext_mask)
        s_log = mask_logits(self.start_layer(torch.cat([sf_out, v2t], dim=2)).squeeze(2), ext_mask)
        e_log = mask_logits(self.end_layer(torch.cat([ef_out, v2t], dim=2)).squeeze(2), ext_mask)
        s_rel = self.sigmoid(pos_score)
        score_after = (s_rel + pos_score_max) / 2.0
        return self.softmax(s_log), self.softmax(e_log), score_after, s_rel, pos_score_max


def collect_legacy_v1_cache(model, data_loader, device, max_pos_len, mode, is_b0=False):
    model.eval()
    records_all = []
    base_s_list, base_e_list = [], []
    raw_ref_list, srel_list, smax_list, zrel_list, d_list = [], [], [], [], []
    with torch.no_grad():
        for records, vfeats, vfeat_lens, word_ids, char_ids in data_loader:
            bsz = len(records)
            vfeats, vfeat_lens = vfeats.to(device), vfeat_lens.to(device)
            word_ids, char_ids = word_ids.to(device), char_ids.to(device)
            q_mask = (torch.zeros_like(word_ids) != word_ids).float().to(device)
            v_mask = convert_length_to_mask(vfeat_lens, max_len=max_pos_len).to(device)

            if is_b0:
                sp, ep, score_after, s_rel, s_max = model(word_ids, char_ids, vfeats, v_mask, q_mask)
                d_val = torch.zeros_like(score_after)
            else:
                sp, ep, score_after, ot_out = model(
                    word_ids, char_ids, vfeats, v_mask, q_mask, return_gdd_stats=True
                )
                s_rel = ot_out["s_rel"]
                s_max = ot_out["s_max"]
                d_val = ot_out["m_dust_bar"]

            zero_ref = torch.zeros((bsz,), device=device, dtype=torch.float32)
            bs_i, be_i = RaTSG.extract_start_end_index_with_case_score(sp, ep, zero_ref, threshold=1.0)
            base_s_list.extend(bs_i.cpu().numpy().tolist())
            base_e_list.extend(be_i.cpu().numpy().tolist())
            sc_np = np.clip(score_after.cpu().numpy().astype(np.float64), 1e-6, 1.0 - 1e-6)
            raw_ref_list.extend(sc_np.tolist())
            srel_list.extend(s_rel.cpu().numpy().astype(np.float64).tolist())
            smax_list.extend(s_max.cpu().numpy().astype(np.float64).tolist())
            zrel_list.extend(np.log(sc_np / (1.0 - sc_np)).tolist())
            d_list.extend(d_val.cpu().numpy().astype(np.float64).tolist())
            records_all.extend(records)

    n = len(records_all)
    z = np.zeros((n,), dtype=np.float64)
    return {
        "mode": mode,
        "joint_span_decode": False,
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
        "z_rel": np.asarray(zrel_list, dtype=np.float64),
        "ell_0": z.copy(),
        "s_rel": np.asarray(srel_list, dtype=np.float64),
        "s_max": np.asarray(smax_list, dtype=np.float64),
        "E_video": z.copy(),
        "C_V": z.copy(),
        "D": np.asarray(d_list, dtype=np.float64),
        "overload_rate": z.copy(),
        "overload_mass": z.copy(),
        "transport_l1_shift": z.copy(),
        "posthoc_clamp_rate": z.copy(),
        "base_s_ind": np.asarray(base_s_list, dtype=np.int64),
        "base_e_ind": np.asarray(base_e_list, dtype=np.int64),
        "loc_s_ind": np.asarray(base_s_list, dtype=np.int64),
        "loc_e_ind": np.asarray(base_e_list, dtype=np.int64),
        "raw_refusal_score": np.asarray(raw_ref_list, dtype=np.float64),
        "stress_tests": {},
        "proxy_span_scores": {},
    }


def _cfg_from_json(path):
    d = json.load(open(path, "r"))
    ns = argparse.Namespace(**d)
    if getattr(ns, "model_version", "v1") == "v2":
        ns = main_mod.resolve_v2_configs(ns, explicit_args=set(d.keys()))
    return ns


def _compact_eval(ev):
    return {
        "r1_03": ev["r1_03"],
        "r1_05": ev["r1_05"],
        "r1_07": ev["r1_07"],
        "miou": ev["miou"],
        "acc": ev["acc"],
        "acc_has": ev["health"]["acc_has"],
        "acc_no": ev["health"]["acc_no"],
        "selection_score": ev["diagnostics"]["joint"]["selection_score"],
        "pos_only_miou": ev["health"]["pos_only_miou"],
        "ece": ev["health"]["ece"],
        "auroc": ev["diagnostics"]["refusal"]["auroc"],
        "diagnostics": ev["diagnostics"],
    }


def _per_sample_arrays(cache, p_no, thr):
    from util.runner_utils_light_t7 import calculate_iou, index_to_time
    p_no = np.asarray(p_no, dtype=np.float64)
    recs = cache["records"]
    loc_s = cache["loc_s_ind"]
    loc_e = cache["loc_e_ind"]
    n = len(recs)
    ious = np.zeros((n,), dtype=np.float64)
    accs = np.zeros((n,), dtype=np.float64)
    pos_ious = np.full((n,), np.nan, dtype=np.float64)
    for i, rec in enumerate(recs):
        refuse = bool(p_no[i] >= thr)
        pre_no = bool(refuse or loc_s[i] <= 0 or loc_e[i] <= 0)
        if pre_no:
            st, et = None, None
        else:
            st, et = index_to_time(int(loc_s[i]), int(loc_e[i]), rec["v_len"], rec["duration"])
        ious[i] = calculate_iou(i0=[st, et], i1=[rec["s_time"], rec["e_time"]])
        gt_no = bool(rec.get("noanswer", False))
        accs[i] = 1.0 if (pre_no == gt_no) else 0.0
        if not gt_no and loc_s[i] > 0 and loc_e[i] > 0:
            pst, pet = index_to_time(int(loc_s[i]), int(loc_e[i]), rec["v_len"], rec["duration"])
            pos_ious[i] = calculate_iou(i0=[pst, pet], i1=[rec["s_time"], rec["e_time"]])
        elif not gt_no:
            pos_ious[i] = 0.0
    return {"ious": ious, "accs": accs, "pos_ious": pos_ious, "noans": cache["noanswer"]}


def _paired_bootstrap_3seed(arrs_a, arrs_b, n_boot=2000, seed=12345):
    rng = np.random.RandomState(seed)
    n = len(arrs_a[0]["ious"])
    for a, b in zip(arrs_a, arrs_b):
        assert len(a["ious"]) == n and len(b["ious"]) == n

    def _stats(a_list):
        miou = np.mean([np.mean(x["ious"]) * 100.0 for x in a_list])
        acc = np.mean([np.mean(x["accs"]) * 100.0 for x in a_list])
        pm = np.mean([np.nanmean(x["pos_ious"]) * 100.0 for x in a_list])
        return miou, acc, 0.5 * (miou + acc), pm

    m_a = [(_stats([x])) for x in arrs_a]
    m_b = [(_stats([x])) for x in arrs_b]

    deltas = {"miou": [], "acc": [], "sel": [], "pos_miou": []}
    for _ in range(n_boot):
        idx = rng.randint(0, n, size=n)
        d_m, d_a, d_s, d_p = [], [], [], []
        for x, y in zip(arrs_a, arrs_b):
            mx = np.mean(x["ious"][idx]) * 100.0
            my = np.mean(y["ious"][idx]) * 100.0
            ax = np.mean(x["accs"][idx]) * 100.0
            ay = np.mean(y["accs"][idx]) * 100.0
            px = np.nanmean(x["pos_ious"][idx]) * 100.0
            py = np.nanmean(y["pos_ious"][idx]) * 100.0
            d_m.append(my - mx)
            d_a.append(ay - ax)
            d_s.append(0.5 * ((my + ay) - (mx + ax)))
            d_p.append(py - px)
        deltas["miou"].append(np.mean(d_m))
        deltas["acc"].append(np.mean(d_a))
        deltas["sel"].append(np.mean(d_s))
        deltas["pos_miou"].append(np.mean(d_p))

    out = {
        "a_seed_means": m_a,
        "b_seed_means": m_b,
        "delta": {},
    }
    for k, vals in deltas.items():
        v = np.asarray(vals, dtype=np.float64)
        out["delta"][k] = {
            "mean": float(np.mean(v)),
            "ci95_lo": float(np.percentile(v, 2.5)),
            "ci95_hi": float(np.percentile(v, 97.5)),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["charades_RF", "activitynet_RF"])
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--eval_batch_size", type=int, default=128)
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--out_json", default=None)
    args = ap.parse_args()

    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    set_th_config(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    if args.task == "charades_RF":
        task_sub = "charades_rf"
        val_name = "charades_sta_val2.0.json"
        test_name = "charades_sta_test2.0.json"
        vdim = 1024
        ref_thr = 0.5
    else:
        task_sub = "activitynet_rf"
        val_name = "activitynet_val2.0.json"
        test_name = "activitynet_test2.0.json"
        vdim = 500
        ref_thr = 0.4

    base_argv = [
        "--model_version", "v2", "--task", args.task, "--save_dir", "datasets",
        "--val_name", val_name, "--test_name", test_name,
        "--video_feature_dim", str(vdim), "--batch_size", "16",
        "--seed", str(args.seed), "--mode", "test", "--gpu_idx", "0",
    ]
    parser = main_mod.build_parser()
    base_cfg = main_mod.resolve_v2_configs(parser.parse_args(base_argv), explicit_args=set())
    dataset = gen_or_load_dataset(base_cfg)
    dataset_name = args.task.split("_")[0]
    vfeats = load_video_features(os.path.join("data", "features", dataset_name, base_cfg.fv), base_cfg.max_pos_len)
    val_loader = get_test_loader(dataset["val_set"], vfeats, base_cfg, batch_size_override=args.eval_batch_size)
    test_loader = get_test_loader(dataset["test_set"], vfeats, base_cfg, batch_size_override=args.eval_batch_size)

    _, known_pos_spans, train_word_df, total_train_queries = main_mod.build_train_only_tables(dataset["train_set"])
    split_manifest = build_val_group_split(dataset["val_set"], cal_ratio=0.5, seed=12345, n_folds=2)
    proxy_pairs = compute_partial_word_overlap_proxy_pairs(
        dataset["test_set"], train_word_df=train_word_df, total_train_queries=total_train_queries
    )
    proxy_span_map = build_proxy_span_eval_map(proxy_pairs)

    results = {
        "task": args.task,
        "ref_thr": ref_thr,
        "legacy_unified": {},
        "backfill_3way": {},
        "v2_core_evals": {},
        "cross_2x2": {},
        "bootstrap_3seed": {},
    }

    # 1. Legacy B0, M1, GDD_E2 under unified val split & t_B
    legacy_specs = [
        ("B0", f"/data/chenyuan/videogrounding/work2/RaTSG-main/checkpoints/{task_sub}/RaTSG_{args.task}_i3d_128/model", True),
        ("M1", f"/data/chenyuan/videogrounding/work2/RaTSG-main/checkpoints/{task_sub}/RaTSG_M1_{args.task}_i3d_128/model", False),
        ("GDD_E2", f"checkpoints/{task_sub}/GDD_E2_{args.task}_i3d_128/model", False),
    ]
    for lname, mdir, is_b0 in legacy_specs:
        cfg_p = os.path.join(mdir, "configs.json")
        if not os.path.exists(cfg_p):
            print(f"[SKIP legacy] missing {cfg_p}")
            continue
        ckpt_p = get_last_checkpoint(mdir, suffix="t7")
        lcfg = _cfg_from_json(cfg_p)
        lcfg.word_size = (dataset.get("n_words") or len(dataset["word_dict"]))
        lcfg.char_size = (dataset.get("n_chars") or len(dataset["char_dict"]))
        if is_b0:
            mdl = LegacyB0Model(lcfg, word_vectors=dataset["word_vector"]).to(device)
        else:
            lcfg.model_version = "v1"
            lcfg.v2_variant = "custom"
            mdl = RaTSG(lcfg, word_vectors=dataset["word_vector"]).to(device)
        sd = torch.load(ckpt_p, map_location=device)
        mdl.load_state_dict(sd, strict=is_b0 or True)
        vc = collect_legacy_v1_cache(mdl, val_loader, device, lcfg.max_pos_len, "val", is_b0=is_b0)
        tc = collect_legacy_v1_cache(mdl, test_loader, device, lcfg.max_pos_len, "test", is_b0=is_b0)
        _, best_row, _ = evaluate_v2_epoch_with_split(vc, split_manifest, calibrator_mode="none")
        t_b = float(best_row["threshold"])
        ev_tb = evaluate_v2_from_cache(tc, threshold=t_b)
        ev_fx = evaluate_v2_from_cache(tc, threshold=ref_thr)
        results["legacy_unified"][lname] = {
            "ckpt": ckpt_p,
            "t_B": t_b,
            "at_tB": _compact_eval(ev_tb),
            "at_ref": _compact_eval(ev_fx),
        }
        del mdl
        torch.cuda.empty_cache()
        print(f"[legacy] {lname}: t_B={t_b:.2f} mIoU={ev_tb['miou']:.2f} Acc={ev_tb['acc']:.2f} PosM={ev_tb['health']['pos_only_miou']:.2f}")

    # Helper to load & cache a checkpoints_v2 run
    def eval_v2_dir(mdir, use_3way_ckpt=False, need_stress=False):
        cfg_p = os.path.join(mdir, "configs.json")
        if not os.path.exists(cfg_p):
            return None
        cfg_d = json.load(open(cfg_p, "r"))
        if "delegated_to" in cfg_d:
            return None
        bname = "calibrator_bundle_3way.json" if use_3way_ckpt else "calibrator_bundle.json"
        bp = os.path.join(mdir, bname)
        bdl = load_calibrator_bundle(bp) if os.path.exists(bp) else None
        ckpt_p = bdl["ckpt_path"] if (bdl and bdl.get("ckpt_path") and os.path.exists(bdl["ckpt_path"])) else get_last_checkpoint(mdir, suffix="ckpt3" if use_3way_ckpt else "t7")
        if not ckpt_p or not os.path.exists(ckpt_p):
            ckpt_p = get_last_checkpoint(mdir, suffix="t7")
        vcfg = _cfg_from_json(cfg_p)
        vcfg.word_size = (dataset.get("n_words") or len(dataset["word_dict"]))
        vcfg.char_size = (dataset.get("n_chars") or len(dataset["char_dict"]))
        mdl = RaTSG(vcfg, word_vectors=dataset["word_vector"]).to(device)
        mdl.load_state_dict(torch.load(ckpt_p, map_location=device), strict=True)
        tc = collect_v2_eval_outputs(
            mdl, test_loader, device, vcfg.max_pos_len, mode="test",
            compute_stress_tests=need_stress, known_pos_spans=known_pos_spans,
            query_eval_spans_map=proxy_span_map if need_stress else None,
        )
        vc = None
        if bdl is None:
            vc = collect_v2_eval_outputs(mdl, val_loader, device, vcfg.max_pos_len, mode="val")
        del mdl
        torch.cuda.empty_cache()
        return {"ckpt": ckpt_p, "bundle": bdl, "test_cache": tc, "val_cache": vc}

    # 2. Backfill 3-way eval on A1, A2, A3, O1 single-seed models
    for var in ("A1", "A2", "A3", "O1"):
        mdir = f"checkpoints_v2/{task_sub}/GDDv2_{var}_s12345_{args.task}_i3d_128/model"
        bp3 = os.path.join(mdir, "calibrator_bundle_3way.json")
        if not os.path.exists(os.path.join(mdir, "configs.json")):
            continue
        info = eval_v2_dir(mdir, use_3way_ckpt=os.path.exists(bp3), need_stress=False)
        if not info:
            continue
        tc = info["test_cache"]
        bdl = info["bundle"]
        if bdl and "three_way" in bdl.get("calibrators", {}):
            cal3 = bdl["calibrators"]["three_way"]
            t3 = float(bdl["t_B"])
            ep = bdl.get("ckpt_epoch", 0)
        else:
            vc = info["val_cache"]
            if vc is None:
                # Need val cache to fit three_way cleanly
                vcfg = _cfg_from_json(os.path.join(mdir, "configs.json"))
                vcfg.word_size = (dataset.get("n_words") or len(dataset["word_dict"]))
                vcfg.char_size = (dataset.get("n_chars") or len(dataset["char_dict"]))
                mdl = RaTSG(vcfg, word_vectors=dataset["word_vector"]).to(device)
                mdl.load_state_dict(torch.load(info["ckpt"], map_location=device), strict=True)
                vc = collect_v2_eval_outputs(mdl, val_loader, device, vcfg.max_pos_len, mode="val")
                del mdl
                torch.cuda.empty_cache()
            _, row3, cals3 = evaluate_v2_epoch_with_split(vc, split_manifest, calibrator_mode="three_way")
            cal3 = cals3["three_way"]
            t3 = float(row3["threshold"])
            ep = bdl.get("ckpt_epoch", 0) if bdl else 0
        ev3_tb = evaluate_v2_from_cache(tc, threshold=t3, calibrator=cal3)
        ev3_fx = evaluate_v2_from_cache(tc, threshold=ref_thr, calibrator=cal3)
        results["backfill_3way"][var] = {
            "ckpt": info["ckpt"],
            "ckpt_epoch": ep,
            "t3_B": t3,
            "at_tB": _compact_eval(ev3_tb),
            "at_ref": _compact_eval(ev3_fx),
        }
        print(f"[3way backfill] {var}: t3_B={t3:.2f} mIoU={ev3_tb['miou']:.2f} Acc={ev3_tb['acc']:.2f} PosM={ev3_tb['health']['pos_only_miou']:.2f}")

    # 3. Full Section 6.3 diagnostics + 2x2 cross-eval + 3-seed paired bootstrap CIs
    caches_3seed = {"B2": [], "A1": [], "O2_2way": [], "O2_3way": []}
    seed_list = [12345, 23456, 34567]

    s12345_objs = {}
    for var in ("B2", "A1", "O2"):
        for sd_val in seed_list:
            mdir = f"checkpoints_v2/{task_sub}/GDDv2_{var}_s{sd_val}_{args.task}_i3d_128/model"
            if not os.path.exists(os.path.join(mdir, "configs.json")):
                continue
            need_st = (sd_val == 12345)
            info = eval_v2_dir(mdir, use_3way_ckpt=False, need_stress=need_st)
            if not info:
                continue
            bdl = info["bundle"]
            cal_mode = bdl.get("calibrator_mode", "two_way") if (bdl and bdl.get("calibrator_mode")) else "two_way"
            cal = bdl["calibrators"][cal_mode] if (bdl and cal_mode in bdl.get("calibrators", {})) else None
            tb = float(bdl["t_B"]) if bdl else ref_thr
            pno = predict_calibrator(cal, info["test_cache"]) if cal is not None else info["test_cache"]["raw_refusal_score"]
            ev = evaluate_v2_from_cache(
                info["test_cache"], threshold=tb, p_no_override=pno,
                proxy_pairs=proxy_pairs if need_st else None,
            )
            key = f"{var}_2way" if var == "O2" else var
            caches_3seed[key].append(_per_sample_arrays(info["test_cache"], pno, tb))
            if need_st:
                results["v2_core_evals"][key] = _compact_eval(ev)
                s12345_objs[key] = {"cache": info["test_cache"], "pno": pno, "tb": tb}

            if var == "O2":
                has_bp3 = os.path.exists(os.path.join(mdir, "calibrator_bundle_3way.json"))
                info3 = eval_v2_dir(mdir, use_3way_ckpt=has_bp3, need_stress=need_st) if has_bp3 else info
                if has_bp3:
                    bdl3 = info3["bundle"]
                    cal3 = bdl3["calibrators"]["three_way"]
                    tb3 = float(bdl3["t_B"])
                else:
                    vcfg = _cfg_from_json(os.path.join(mdir, "configs.json"))
                    vcfg.word_size = (dataset.get("n_words") or len(dataset["word_dict"]))
                    vcfg.char_size = (dataset.get("n_chars") or len(dataset["char_dict"]))
                    mdl3 = RaTSG(vcfg, word_vectors=dataset["word_vector"]).to(device)
                    mdl3.load_state_dict(torch.load(info3["ckpt"], map_location=device), strict=True)
                    vc3 = collect_v2_eval_outputs(mdl3, val_loader, device, vcfg.max_pos_len, mode="val")
                    del mdl3
                    torch.cuda.empty_cache()
                    _, row3, cals3 = evaluate_v2_epoch_with_split(vc3, split_manifest, calibrator_mode="three_way")
                    cal3 = cals3["three_way"]
                    tb3 = float(row3["threshold"])
                pno3 = predict_calibrator(cal3, info3["test_cache"])
                ev3 = evaluate_v2_from_cache(
                    info3["test_cache"], threshold=tb3, p_no_override=pno3,
                    proxy_pairs=proxy_pairs if need_st else None,
                )
                caches_3seed["O2_3way"].append(_per_sample_arrays(info3["test_cache"], pno3, tb3))
                if need_st:
                    results["v2_core_evals"]["O2_3way"] = _compact_eval(ev3)
                    s12345_objs["O2_3way"] = {"cache": info3["test_cache"], "pno": pno3, "tb": tb3}

    # Section 6.3 2x2 cross-evaluation
    if "B2" in s12345_objs and "O2_2way" in s12345_objs:
        results["cross_2x2"]["B2_vs_O2_2way"] = cross_evaluate_localization_refusal(
            s12345_objs["B2"]["cache"], s12345_objs["B2"]["pno"], s12345_objs["B2"]["tb"],
            s12345_objs["O2_2way"]["cache"], s12345_objs["O2_2way"]["pno"], s12345_objs["O2_2way"]["tb"],
            label_a="B2", label_b="O2(2way)",
        )
    if "B2" in s12345_objs and "O2_3way" in s12345_objs:
        results["cross_2x2"]["B2_vs_O3_3way"] = cross_evaluate_localization_refusal(
            s12345_objs["B2"]["cache"], s12345_objs["B2"]["pno"], s12345_objs["B2"]["tb"],
            s12345_objs["O2_3way"]["cache"], s12345_objs["O2_3way"]["pno"], s12345_objs["O2_3way"]["tb"],
            label_a="B2", label_b="O3(O2-3way)",
        )

    # 3-seed paired bootstrap CIs
    for name, k_a, k_b in [
        ("O2_3way_vs_B2", "B2", "O2_3way"),
        ("O2_2way_vs_B2", "B2", "O2_2way"),
        ("A1_vs_B2", "B2", "A1"),
        ("O2_3way_vs_A1", "A1", "O2_3way"),
    ]:
        if len(caches_3seed[k_a]) == 3 and len(caches_3seed[k_b]) == 3:
            results["bootstrap_3seed"][name] = _paired_bootstrap_3seed(
                caches_3seed[k_a], caches_3seed[k_b], n_boot=args.n_boot, seed=args.seed
            )
            d = results["bootstrap_3seed"][name]["delta"]
            print(f"[boot 3seed] {name}: mIoU={d['miou']['mean']:+.2f} [{d['miou']['ci95_lo']:+.2f},{d['miou']['ci95_hi']:+.2f}] | Acc={d['acc']['mean']:+.2f} [{d['acc']['ci95_lo']:+.2f},{d['acc']['ci95_hi']:+.2f}]")

    out_path = args.out_json or f"logs_v2/offline_diag_{args.task}.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved offline diagnostics -> {out_path}")


if __name__ == "__main__":
    main()
