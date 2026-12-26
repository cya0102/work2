"""Comprehensive 9-gate automated verification suite for NCPS-VTG.

Gates:
  01  Regression valid-mask intersection (synthetic + real Y6R7T/qid 1 + zero-positive)
  02  Multi-length batch, padding, and order invariance ((scale, pos_in_scale) aligned)
  03  Unified decode & eval alignment (NewGrounding.evaluate vs tools/eval_ncps.py)
  04  Threshold, ties & edge cases in datasets/eval/openset_eval.py
  05  no_answer decoupling from [[0.0, 0.001]] + degenerate batch stability
  06  Data split disjointness, Item 06 SHA256 prefixes, cross-split query count
  07  tools/launch.py no-overwrite guard & run_manifest.json schema check
  15  L_peak exact semantics (lambda=0 parity, gradient isolation, edge cases, all_valid_mean)
  16  Negative trace reconstruction (last_neg_meta + last_peak_diag + optional JSONL)

Usage:
  python tools/test_ncps_suite.py
  python tools/test_ncps_suite.py --gates 01 02 15 --checkpoint work_dirs/foo/epoch_35.pth
"""

import argparse
import copy
import hashlib
import json
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


EXPECTED_SHA256 = {
    "data/charades/charades_sta_train_sub.jsonl": "8d86f9cc30eb03bf",
    "data/charades/clusters_train_sub/cluster_videoclip_256.npz": "5d2e17d1efa681d7",
    "data/charades/clusters_train_sub/cluster_llama_text_256.npz": "6118c1e0c37a4753",
}

REQUIRED_TRACE_FIELDS = (
    "pos_vids",
    "shift_vids",
    "hard_vids",
    "shift_valid",
    "hard_valid",
    "shift_same_vid_blocks",
    "shift_same_text_blocks",
    "hard_same_vid_blocks",
    "hard_same_text_blocks",
    "shift_hard_dup_rate",
    "win_scale_counts",
    "p_neg_p50",
    "p_neg_p90",
    "p_neg_max",
    "n_active",
    "n_total",
)


def set_deterministic(seed):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def file_sha256_prefix(path, n=16):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:n]


def resolve_cfg_path(cfg_arg=None):
    if cfg_arg:
        p = Path(cfg_arg)
        if not p.is_absolute():
            p = REPO_ROOT / p
        if p.exists():
            return p
        raise FileNotFoundError(f"Config not found: {p}")
    for rel in (
        "configs/charades/ncps_baseline_ep35.py",
        "configs/charades/ncps_lpeak_ep35.py",
        "configs/charades/ncps_allvalid_ep35.py",
    ):
        p = REPO_ROOT / rel
        if p.exists():
            return p
    raise FileNotFoundError("No NCPS charades config found under configs/charades/")


def load_cfg(cfg_path):
    import nncore

    return nncore.Config.from_file(str(cfg_path))


def build_ncps_model(cfg, device, seed=42, checkpoint=None, model_overrides=None, loss_overrides=None):
    from nncore.nn import build_model

    mcfg = copy.deepcopy(cfg.model)
    if model_overrides:
        mcfg.update(model_overrides)
    if loss_overrides and mcfg.get("loss_cfg") is not None:
        lcfg = copy.deepcopy(mcfg["loss_cfg"])
        lcfg.update(loss_overrides)
        mcfg["loss_cfg"] = lcfg
    set_deterministic(seed)
    model = build_model(mcfg).to(device)
    if checkpoint:
        ckpt = torch.load(str(checkpoint), map_location=device)
        sd = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
        missing, unexpected = model.load_state_dict(sd, strict=False)
        if unexpected:
            raise AssertionError(f"Unexpected keys loading {checkpoint}: {unexpected[:10]}")
        if missing:
            raise AssertionError(f"Missing keys loading {checkpoint}: {missing[:10]}")
    return model


def unpack_sample_to_batch(items, device):
    from nncore.parallel import DataContainer, collate

    raw = collate(items)
    out = {}
    for k, v in raw.items():
        x = v.data[0] if isinstance(v, DataContainer) else v
        out[k] = x.to(device) if torch.is_tensor(x) else x
    return out


def pad_batch_video(batch, target_T):
    b = copy.deepcopy(batch)
    v = b["video"]
    B, T, D = v.shape
    assert target_T >= T, f"target_T={target_T} < T={T}"
    if target_T > T:
        vp = torch.full((B, target_T, D), float("nan"), dtype=v.dtype, device=v.device)
        vp[:, :T] = v
        b["video"] = vp
    if "saliency" in b and torch.is_tensor(b["saliency"]):
        sal = b["saliency"]
        if sal.size(1) < target_T:
            sp = torch.full((B, target_T), -1.0, dtype=sal.dtype, device=sal.device)
            sp[:, : sal.size(1)] = sal
            b["saliency"] = sp
    return b


def make_synthetic_batch(lengths, device, seed=123, dim_v=768, dim_q=4096, q_len=9, pad_to=None, no_answer_flags=None, gt_windows=None):
    g = torch.Generator(device="cpu").manual_seed(seed)
    B = len(lengths)
    T = int(pad_to) if pad_to is not None else max(lengths)
    video = torch.full((B, T, dim_v), float("nan"), dtype=torch.float32)
    query = torch.randn(B, q_len, dim_q, generator=g, dtype=torch.float32)
    boundary = torch.full((B, 1, 2), float("inf"), dtype=torch.float32)
    saliency = torch.full((B, T), -1.0, dtype=torch.float32)
    pos_clip = torch.zeros(B, 1, dtype=torch.long)
    labels = []
    for i, L in enumerate(lengths):
        video[i, :L] = torch.randn(L, dim_v, generator=g, dtype=torch.float32)
        is_neg = bool(no_answer_flags[i]) if no_answer_flags is not None else False
        if gt_windows is not None and gt_windows[i] is not None:
            wins = gt_windows[i]
        elif is_neg:
            wins = [[0.0, 0.001]]
        else:
            s = round(max(0.0, 0.2 * L), 2)
            e = round(min(float(L), max(s + 2.0, 0.75 * L)), 2)
            wins = [[s, e]]
        if is_neg or len(wins) == 0:
            saliency[i, :L] = 0.0
            pos_clip[i, 0] = 0
        else:
            s, e = wins[0]
            boundary[i, 0, 0] = s
            boundary[i, 0, 1] = e
            saliency[i, :L] = 0.0
            si, ei = max(0, int(s)), min(L - 1, max(0, int(e) - 1))
            saliency[i, si : ei + 1] = 1.0
            pos_clip[i, 0] = (si + ei) // 2
        labels.append(
            dict(
                vid=f"SYN_{i:03d}",
                qid=1000 + i,
                query=f"synthetic unique query number {i} action.",
                duration=float(L),
                relevant_windows=wins,
                no_answer=is_neg,
            )
        )
    return dict(
        video=video.to(device),
        query=query.to(device),
        boundary=boundary.to(device),
        saliency=saliency.to(device),
        pos_clip=pos_clip.to(device),
        fps=[1.0] * B,
        label=labels,
    )


def _total_loss(out):
    if "loss" in out and torch.is_tensor(out["loss"]):
        return out["loss"]
    terms = [v for k, v in out.items() if k.startswith("loss") and torch.is_tensor(v)]
    assert terms, f"No loss tensors found in model output keys: {list(out.keys())}"
    return sum(terms)


def _run_forward_invariance(model, video_f, query_f, video_msk, query_msk):
    from models.ncps import masked_mean_pool

    video_emb, query_emb = model.adapter(video_f, query_f, video_msk, query_msk, mode=None)
    pymid, pymid_msk, point, out_class, out_coord = model._run_pyramid_heads(video_emb, video_msk)
    v_pool = masked_mean_pool(video_emb.float(), video_msk)
    q_pool = masked_mean_pool(query_emb.float(), query_msk)
    g_logit = model.contrastive_head(torch.cat([v_pool, q_pool], dim=-1)).squeeze(-1)
    win_valid = torch.cat(pymid_msk, dim=1) > 0
    cls_masked = out_class[:, :, 0].float().masked_fill(~win_valid, float("-inf"))
    p_logit = cls_masked.max(dim=1).values
    return dict(
        video_emb=video_emb.float(),
        query_emb=query_emb.float(),
        point=point.float(),
        win_valid=win_valid,
        out_class=out_class.float(),
        out_coord=out_coord.float(),
        g_logit=g_logit.float(),
        p_logit=p_logit.float(),
    )


def candidate_key_map(point, win_valid_row, out_class_row, out_coord_row):
    """Align candidates strictly by (scale, pos_in_scale), NOT flattened index."""
    m = {}
    valid_idx = win_valid_row.nonzero(as_tuple=False).squeeze(-1).tolist()
    pts = point.detach().cpu()
    oc = out_class_row.detach().cpu()
    ocd = out_coord_row.detach().cpu()
    for k in valid_idx:
        key = (int(round(float(pts[k, 3]))), int(round(float(pts[k, 0]))))
        assert key not in m, f"Duplicate candidate key {key}"
        m[key] = (float(oc[k, 0]), float(ocd[k, 0]), float(ocd[k, 1]))
    return m


def _loss_and_grads(model, batch):
    model.zero_grad(set_to_none=True)
    out = model(copy.deepcopy(batch), mode="train")
    loss = _total_loss(out)
    loss.backward()
    grads = {}
    if hasattr(model, "coord_head") and hasattr(model.coord_head, "conv2"):
        g = model.coord_head.conv2.weight.grad
        grads["coord_head.conv2.weight"] = None if g is None else g.detach().clone()
    if hasattr(model, "coef"):
        g = model.coef.grad
        grads["coef"] = None if g is None else g.detach().clone()
    return float(loss.detach().item()), grads


# =============================================================================
# GATE 01: Regression Valid-Mask Intersection
# =============================================================================
def gate_01(args):
    cfg = load_cfg(resolve_cfg_path(args.config))
    device = torch.device(args.device)
    model = build_ncps_model(cfg, device, seed=args.seed, checkpoint=args.checkpoint)
    model.eval()

    # 1. Synthetic multi-length batch covering odd/even lengths causing invalid stride=4/8 boundary points
    syn = make_synthetic_batch([13, 17, 29, 32], device, seed=101, pad_to=32)
    vid = syn["video"]
    vm = vid[:, :, 0].isfinite().long()
    vf = vid.masked_fill(~vid.isfinite(), 0.0).float()
    qm = syn["query"][:, :, 0].isfinite().long()
    qf = syn["query"].masked_fill(~syn["query"].isfinite(), 0.0).float()
    with torch.no_grad():
        ve, _ = model.adapter(vf, qf, vm, qm, mode=None)
        pymid, pymid_msk, point, out_class, out_coord = model._run_pyramid_heads(ve, vm)
        valid_mask = torch.cat(pymid_msk, dim=1).bool()

        # Replicate BundleLoss.loss_reg intersection explicitly and count raw leaks prevented
        data_tmp = dict(
            point=point,
            pymid_msk=pymid_msk,
            out_coord=out_coord.float(),
            boundary=syn["boundary"],
            fps=syn["fps"],
            label=syn["label"],
        )
        cls_tgt, reg_tgt = model.loss.get_target(data_tmp)
        raw_invalid_hits = int((cls_tgt.bool() & (~valid_mask)).sum().item())
        effective_pos = cls_tgt.bool() & valid_mask
        assert int((effective_pos & (~valid_mask)).sum().item()) == 0

        # Verify BundleLoss.loss_reg is strictly invariant to +1e6 at invalid out_coord positions
        out_c = model.loss.loss_reg(copy.deepcopy(data_tmp), {}, cls_tgt, reg_tgt)
        coord_pert = out_coord.float().clone()
        coord_pert[~valid_mask] = 1e6
        data_pert = dict(data_tmp)
        data_pert["out_coord"] = coord_pert
        out_p = model.loss.loss_reg(copy.deepcopy(data_pert), {}, cls_tgt, reg_tgt)
        reg_leak_diff = float((out_c["loss_reg"] - out_p["loss_reg"]).abs().item())
        assert reg_leak_diff == 0.0, f"Invalid candidates leaked into loss_reg! diff={reg_leak_diff}"

    # 2. Synthetic T=29 vs T=32 padded loss & grad agreement
    b29 = make_synthetic_batch([29], device, seed=202, pad_to=29)
    b32 = pad_batch_video(b29, 32)
    tot29, g29 = _loss_and_grads(model, b29)
    tot32, g32 = _loss_and_grads(model, b32)
    loss_diff_syn = abs(tot29 - tot32)
    assert loss_diff_syn < 1e-5, f"Synthetic T=29 vs T=32 loss diff {loss_diff_syn:.3e} >= 1e-5"
    for gk in g29:
        assert g29[gk] is not None and g32[gk] is not None, f"Missing grad for {gk}"
        gd = float((g29[gk] - g32[gk]).abs().max().item())
        assert gd < 1e-5, f"Synthetic T=29 vs T=32 grad[{gk}] diff {gd:.3e} >= 1e-5"

    # 3. Real sample Y6R7T / qid 1 (T=29 vs T=32 padded)
    real_note = "skipped (not found)"
    train_jsonl = REPO_ROOT / "data/charades/charades_sta_train_sub.jsonl"
    if train_jsonl.exists():
        from nncore.dataset import build_dataset

        ds_cfg = copy.deepcopy(cfg.data.train)
        ds_cfg.pop("loader", None)
        ds_cfg["preload"] = False
        ds = build_dataset(ds_cfg)
        target_idx = next(
            (i for i, rec in enumerate(ds.label) if rec["vid"] == "Y6R7T" and int(rec["qid"]) == 1),
            None,
        )
        if target_idx is not None:
            rb29 = unpack_sample_to_batch([ds[target_idx]], device)
            t_real = int(rb29["video"].size(1))
            pad_t = max(32, t_real + 3)
            rb32 = pad_batch_video(rb29, pad_t)
            rtot29, rg29 = _loss_and_grads(model, rb29)
            rtot32, rg32 = _loss_and_grads(model, rb32)
            rd = abs(rtot29 - rtot32)
            assert rd < 1e-5, f"Real Y6R7T/qid1 T={t_real} vs T={pad_t} loss diff {rd:.3e} >= 1e-5"
            max_rgd = 0.0
            for gk in rg29:
                assert rg29[gk] is not None and rg32[gk] is not None, f"Missing real grad for {gk}"
                gd = float((rg29[gk] - rg32[gk]).abs().max().item())
                max_rgd = max(max_rgd, gd)
                assert gd < 1e-5, f"Real Y6R7T/qid1 grad[{gk}] diff {gd:.3e} >= 1e-5"
            real_note = f"T={t_real} vs {pad_t} loss_diff={rd:.2e} grad_diff={max_rgd:.2e}"

    # 4. Zero-positive batch -> loss_reg == 0.0, finite, gradient-connected
    b_zero = make_synthetic_batch([15, 29], device, seed=303, pad_to=32, no_answer_flags=[True, True])
    model.zero_grad(set_to_none=True)
    out_z = model(copy.deepcopy(b_zero), mode="train")
    lreg = out_z["loss_reg"]
    assert torch.isfinite(lreg).all(), f"Zero-positive loss_reg not finite: {lreg}"
    assert float(lreg.detach().item()) == 0.0, f"Zero-positive loss_reg expected 0.0, got {lreg.item()}"
    assert lreg.requires_grad, "Zero-positive loss_reg must remain gradient-connected"
    lreg.backward()
    if hasattr(model, "coord_head") and hasattr(model.coord_head, "conv2"):
        gw = model.coord_head.conv2.weight.grad
        if gw is not None:
            assert torch.isfinite(gw).all(), "Non-finite grad on coord_head for zero-positive batch"

    return (
        f"raw_invalid_hits={raw_invalid_hits} leak_diff={reg_leak_diff:.1e} "
        f"syn_loss_diff={loss_diff_syn:.2e} real=({real_note}) zero_pos_reg=0.0(grad_ok)"
    )


# =============================================================================
# GATE 02: Multi-Length Batch, Padding & Order Invariance
# =============================================================================
def gate_02(args):
    cfg = load_cfg(resolve_cfg_path(args.config))
    device = torch.device(args.device)
    model = build_ncps_model(cfg, device, seed=args.seed, checkpoint=args.checkpoint)
    model.eval()

    test_lens = [5, 7, 8, 9, 15, 16, 17, 27, 29, 32]
    max_fw_diff = 0.0
    g = torch.Generator(device="cpu").manual_seed(777)

    with torch.no_grad():
        for L in test_lens:
            Lq = 9
            pad_T = 32 if L <= 32 else 64
            pad_T_big = 64
            L_other = 31 if L != 31 else 32
            Lq_other = 17

            v0 = torch.randn(1, L, 768, generator=g)
            q0 = torch.randn(1, Lq, 4096, generator=g)
            vm0 = torch.ones(1, L, dtype=torch.long)
            qm0 = torch.ones(1, Lq, dtype=torch.long)

            def _run(v, q, vm, qm):
                return _run_forward_invariance(
                    model, v.to(device).float(), q.to(device).float(), vm.to(device), qm.to(device)
                )

            ref = _run(v0, q0, vm0, qm0)
            ref_map = candidate_key_map(ref["point"], ref["win_valid"][0], ref["out_class"][0], ref["out_coord"][0])
            ref_top1 = max(ref_map.items(), key=lambda kv: kv[1][0])[0]

            v_pad = torch.zeros(1, pad_T, 768)
            vm_pad = torch.zeros(1, pad_T, dtype=torch.long)
            v_pad[0, :L], vm_pad[0, :L] = v0[0], 1

            v_pair = torch.zeros(2, pad_T_big, 768)
            vm_pair = torch.zeros(2, pad_T_big, dtype=torch.long)
            q_pair = torch.zeros(2, Lq_other, 4096)
            qm_pair = torch.zeros(2, Lq_other, dtype=torch.long)
            v_pair[0, :L], vm_pair[0, :L] = v0[0], 1
            v_pair[1, :L_other], vm_pair[1, :L_other] = torch.randn(L_other, 768, generator=g), 1
            q_pair[0, :Lq], qm_pair[0, :Lq] = q0[0], 1
            q_pair[1, :Lq_other], qm_pair[1, :Lq_other] = torch.randn(Lq_other, 4096, generator=g), 1

            for tag, out_c, ci in (
                ("pad", _run(v_pad, q0, vm_pad, qm0), 0),
                ("pair", _run(v_pair, q_pair, vm_pair, qm_pair), 0),
                ("rev", _run(v_pair.flip(0), q_pair.flip(0), vm_pair.flip(0), qm_pair.flip(0)), 1),
            ):
                ve_d = float((ref["video_emb"][0, :L] - out_c["video_emb"][ci, :L]).abs().max().item())
                gl_d = float((ref["g_logit"][0] - out_c["g_logit"][ci]).abs().item())
                pl_d = float((ref["p_logit"][0] - out_c["p_logit"][ci]).abs().item())
                cmp_map = candidate_key_map(out_c["point"], out_c["win_valid"][ci], out_c["out_class"][ci], out_c["out_coord"][ci])
                assert len(ref_map) == len(cmp_map), f"L={L} [{tag}] valid cand count {len(ref_map)} vs {len(cmp_map)}"
                assert set(ref_map.keys()) == set(cmp_map.keys()), f"L={L} [{tag}] (scale,pos) key mismatch"
                cmp_top1 = max(cmp_map.items(), key=lambda kv: kv[1][0])[0]
                assert ref_top1 == cmp_top1, f"L={L} [{tag}] top1 (scale,pos) mismatch {ref_top1} vs {cmp_top1}"
                cls_d = max(abs(ref_map[k][0] - cmp_map[k][0]) for k in ref_map)
                crd_d = max(max(abs(ref_map[k][1] - cmp_map[k][1]), abs(ref_map[k][2] - cmp_map[k][2])) for k in ref_map)
                d = max(ve_d, gl_d, pl_d, cls_d, crd_d)
                max_fw_diff = max(max_fw_diff, d)
                assert d < 1e-5, (
                    f"L={L} [{tag}] diff >= 1e-5: ve={ve_d:.2e} cls={cls_d:.2e} crd={crd_d:.2e} "
                    f"g_logit={gl_d:.2e} p_logit={pl_d:.2e}"
                )

    # Fixed model state (eval mode) loss & grad invariance (T=29 vs T=32)
    b29 = make_synthetic_batch([29], device, seed=808, pad_to=29)
    b32 = pad_batch_video(b29, 32)
    tot29, g29 = _loss_and_grads(model, b29)
    tot32, g32 = _loss_and_grads(model, b32)
    lg_diff = abs(tot29 - tot32)
    for k in g29:
        lg_diff = max(lg_diff, float((g29[k] - g32[k]).abs().max().item()))
    assert lg_diff < 1e-5, f"eval-mode loss/grad invariance failed: {lg_diff:.3e}"

    # Train-mode 1-step forward+backward finite check
    model.train()
    model.zero_grad(set_to_none=True)
    b_tr = make_synthetic_batch([15, 29, 17, 24], device, seed=909, pad_to=32)
    out_tr = model(copy.deepcopy(b_tr), mode="train")
    for k, v in out_tr.items():
        if k.startswith("loss") and torch.is_tensor(v):
            assert torch.isfinite(v).all(), f"Non-finite train loss {k}: {v}"
    _total_loss(out_tr).backward()
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite train grad in {name}"
    model.eval()

    return f"lens={len(test_lens)} max_fw_diff={max_fw_diff:.2e} loss_grad_diff={lg_diff:.2e} train_finite=OK"


# =============================================================================
# GATE 03: Unified Decode & Eval Alignment
# =============================================================================
def gate_03(args):
    from nncore.dataset import build_dataset

    cfg = load_cfg(resolve_cfg_path(args.config))
    device = torch.device(args.device)
    model = build_ncps_model(cfg, device, seed=args.seed, checkpoint=args.checkpoint)
    model.eval()

    val_jsonl = REPO_ROOT / cfg.data.val.label_path
    all_rows = [json.loads(l) for l in val_jsonl.read_text().splitlines() if l.strip()]
    pos_rows = [r for r in all_rows if not r.get("no_answer", False)][:32]
    neg_rows = [r for r in all_rows if r.get("no_answer", False)][:32]
    sub_rows = pos_rows + neg_rows
    assert len(pos_rows) == 32 and len(neg_rows) == 32, "Need 32 pos + 32 neg rows in dev_rf"

    def _iou(sp, wins):
        a, b = float(sp[0]), float(sp[1])
        best = 0.0
        for c, d in wins:
            c, d = float(c), float(d)
            inter = max(0.0, min(b, d) - max(a, c))
            union = max(1e-9, max(b, d) - min(a, c))
            best = max(best, inter / union)
        return best

    with tempfile.TemporaryDirectory(prefix="ncps_gate03_") as td:
        td = Path(td)
        sub_path = td / "dev_sub64.jsonl"
        sub_path.write_text("\n".join(json.dumps(r) for r in sub_rows) + "\n")

        ckpt_path = args.checkpoint
        if not ckpt_path:
            ckpt_path = td / "fresh.pth"
            torch.save({"state_dict": model.state_dict()}, ckpt_path)

        # Path A: direct model(mode='val') -> unified NewGrounding output
        ds_cfg = copy.deepcopy(cfg.data.val)
        ds_cfg.pop("loader", None)
        ds_cfg["label_path"] = str(sub_path)
        ds_cfg["preload"] = False
        ds = build_dataset(ds_cfg)

        direct = {}
        with torch.no_grad():
            for start in range(0, len(ds), 16):
                items = [ds[i] for i in range(start, min(len(ds), start + 16))]
                batch = unpack_sample_to_batch(items, device)
                out = model(copy.deepcopy(batch), mode="val")
                blobs = out["_out"]
                if not isinstance(blobs, list):
                    blobs = [blobs]
                for blob in blobs:
                    lbl = blob["label"]
                    key = (lbl["vid"], int(lbl["qid"]))
                    top1_span = [float(x) for x in blob["top1_span"]]
                    is_neg = bool(lbl.get("no_answer", False))
                    top1_iou = 0.0 if is_neg else _iou(top1_span, lbl["relevant_windows"])
                    direct[key] = dict(
                        span=top1_span,
                        iou=top1_iou,
                        g_logit=float(blob["g_logit"]),
                        p_logit=float(blob["p_logit"]),
                        y=int(not is_neg),
                    )

        # Path B: tools/eval_ncps.py subprocess
        out_dir = td / "eval_out"
        cmd = [
            sys.executable,
            str(REPO_ROOT / "tools/eval_ncps.py"),
            "--config", str(resolve_cfg_path(args.config)),
            "--checkpoint", str(ckpt_path),
            "--split_path", str(sub_path),
            "--out", str(out_dir),
            "--batch_size", "16",
        ]
        proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True)
        assert proc.returncode == 0, f"eval_ncps.py failed (rc={proc.returncode}):\n{proc.stderr}\n{proc.stdout[-1000:]}"
        payload = json.loads((out_dir / "predictions.json").read_text())
        rows = payload if isinstance(payload, list) else payload.get("predictions", payload.get("rows"))
        assert isinstance(rows, list) and len(rows) == len(sub_rows), f"Unexpected eval_ncps output: {type(rows)}"

        max_span_d = max_iou_d = max_gl_d = max_pl_d = 0.0
        for r in rows:
            key = (r["vid"], int(r["qid"]))
            assert key in direct, f"Missing key {key} in direct eval"
            a = direct[key]
            sp_b = r.get("top1_span", r.get("span"))
            iou_b = float(r.get("top1_iou", r.get("iou")))
            gl_b = float(r["g_logit"])
            pl_b = float(r["p_logit"])
            sd = max(abs(a["span"][0] - float(sp_b[0])), abs(a["span"][1] - float(sp_b[1])))
            id_ = abs(a["iou"] - iou_b)
            gd = abs(a["g_logit"] - gl_b)
            pd = abs(a["p_logit"] - pl_b)
            max_span_d = max(max_span_d, sd)
            max_iou_d = max(max_iou_d, id_)
            max_gl_d = max(max_gl_d, gd)
            max_pl_d = max(max_pl_d, pd)
            assert sd < 1e-6, f"{key} top1_span mismatch: {a['span']} vs {sp_b}"
            assert id_ < 1e-6, f"{key} top1_iou mismatch: {a['iou']} vs {iou_b}"
            assert gd < 1e-5, f"{key} g_logit mismatch: {a['g_logit']} vs {gl_b}"
            assert pd < 1e-5, f"{key} p_logit mismatch: {a['p_logit']} vs {pl_b}"
            assert (a["iou"] >= 0.5) == (iou_b >= 0.5), f"{key} hit@0.5 mismatch"
            assert (a["iou"] >= 0.7) == (iou_b >= 0.7), f"{key} hit@0.7 mismatch"

    return (
        f"n=64 max_span_d={max_span_d:.1e} max_iou_d={max_iou_d:.1e} "
        f"max_g_d={max_gl_d:.1e} max_p_d={max_pl_d:.1e}"
    )


# =============================================================================
# GATE 04: Threshold, Ties & Edge Cases in openset_eval.py
# =============================================================================
def gate_04(args):
    from datasets.eval import openset_eval as oe

    # 1. Strict score >= threshold rule
    scores = np.array([0.1, 0.2, 0.5, 0.5, 0.9], dtype=float)
    y = np.array([0, 0, 0, 1, 1], dtype=int)
    ious = np.array([0.0, 0.0, 0.0, 0.8, 0.9], dtype=float)
    res_frz = oe.eval_frozen_threshold(scores, y, ious, 0.5)
    assert abs(res_frz["actual_tpr"] - 1.0) < 1e-6, f"score == threshold pos must be accepted! {res_frz}"
    assert abs(res_frz["actual_fpr"] - (1.0 / 3.0)) < 1e-6, f"score == threshold neg must be counted! {res_frz}"

    # 2. Video-grouped fold isolation
    vids = np.array(["V0", "V0", "V1", "V1", "V2", "V3", "V4", "V5", "V6", "V7", "V8", "V9"])
    folds = oe.assign_video_folds(vids, n_folds=5, seed=42)
    assert len(folds) == len(vids)
    assert folds[0] == folds[1] and folds[2] == folds[3], "Same vid must share fold!"
    assert set(np.unique(folds).tolist()).issubset({0, 1, 2, 3, 4})

    # 3. All-equal scores & strict_budget=True tie behavior
    eq_s = np.full(10, 0.5, dtype=float)
    eq_y = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0], dtype=int)
    eq_iou = np.array([0.8, 0.4, 0.9, 0.6, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0])
    eq_folds = oe.assign_video_folds([f"E{i}" for i in range(10)], n_folds=5, seed=42)
    r_dev = oe.eval_dev_tpr(eq_s, eq_y, eq_iou, target_tpr=0.8)
    assert r_dev["status"] == "all_equal", f"Expected status='all_equal', got {r_dev['status']}"
    r_oof_tpr = oe.eval_oof_tpr(eq_s, eq_y, eq_iou, eq_folds, target_tpr=0.8)
    assert r_oof_tpr["status"] == "all_equal"
    r_eq_fpr = oe.eval_oof_fpr(eq_s, eq_y, eq_iou, eq_folds, alpha=0.10, strict_budget=True)
    # Must explicitly signal all_equal (never silently disguise an all-tied degenerate case as clean 0%)
    assert r_eq_fpr["status"] == "all_equal", f"Expected explicit all_equal status, got {r_eq_fpr}"
    # Every calibration fold threshold must satisfy empirical cal FPR <= alpha
    for f_str, thr_f in r_eq_fpr["fold_thresholds"].items():
        cal_neg = eq_s[(eq_folds != int(f_str)) & (eq_y == 0)]
        assert float(np.mean(cal_neg >= thr_f)) <= 0.10 + 1e-12

    # Feasible strict_budget test with ties at quantile boundary
    s_feas = np.array([
        0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.3, 0.2, 0.1,
        0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.3, 0.35, 0.4,
        0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9,
    ])
    y_feas = np.array([1] * 10 + [0] * 20, dtype=int)
    i_feas = np.array([0.8] * 10 + [0.0] * 20, dtype=float)
    f_feas = oe.assign_video_folds([f"F{i}" for i in range(30)], n_folds=5, seed=42)
    r_feas = oe.eval_oof_fpr(s_feas, y_feas, i_feas, f_feas, alpha=0.15, strict_budget=True)
    for f_str, thr_f in r_feas["fold_thresholds"].items():
        cal_neg = s_feas[(f_feas != int(f_str)) & (y_feas == 0)]
        assert float(np.mean(cal_neg >= thr_f)) <= 0.15 + 1e-12, f"Fold {f_str} violated strict_budget!"

    # 4. Empty positives / empty negatives
    for tag, y_e in (("empty_pos", np.zeros(5, dtype=int)), ("empty_neg", np.ones(5, dtype=int))):
        res_e = oe.eval_dev_tpr(np.linspace(0, 1, 5), y_e, np.zeros(5), target_tpr=0.8)
        assert res_e["status"] != "ok" and res_e["Pre@0.5"] is None, f"{tag} should return explicit non-ok status: {res_e}"

    # 5. eval_oof_best_pair, build_shared_word_proxy_mask, eval_openset_unified
    r_bp = oe.eval_oof_best_pair(s_feas, y_feas, i_feas, f_feas)
    assert r_bp["status"] == "ok" and r_bp["Pair-R1@0.5"] is not None

    proxy_rows = [
        dict(vid="P0", qid=1, query="person opening a fridge.", y=1),
        dict(vid="P0", qid=2, query="person closing a fridge.", y=0),
        dict(vid="P0", qid=3, query="dog sleeping on sofa.", y=0),
    ]
    pm_mask, pm_meta = oe.build_shared_word_proxy_mask(proxy_rows)
    assert pm_mask.tolist() == [False, True, False], f"Unexpected proxy mask: {pm_mask}"
    assert isinstance(pm_meta, dict)

    uni_rows = [
        dict(vid=f"F{i}", qid=i, query="person opening door.", y=int(y_feas[i]),
             top1_iou=float(i_feas[i]), g_logit=float(s_feas[i]), p_logit=float(s_feas[i]),
             gp_logit=float(2.0 * s_feas[i]))
        for i in range(len(y_feas))
    ]
    r_uni = oe.eval_openset_unified(uni_rows)
    assert {"g", "p", "gp"}.issubset(set(r_uni["readouts"].keys()))

    return "ge_thresh=OK fold_iso=OK strict_budget_ties=OK empty_pos_neg=OK proxy=OK unified=OK"


# =============================================================================
# GATE 05: no_answer Decoupling from [0, 0.001]
# =============================================================================
def gate_05(args):
    from datasets.eval import openset_eval as oe
    from nncore.dataset import build_dataset

    cfg = load_cfg(resolve_cfg_path(args.config))
    device = torch.device(args.device)
    model = build_ncps_model(cfg, device, seed=args.seed, checkpoint=args.checkpoint)
    model.eval()

    val_jsonl = REPO_ROOT / cfg.data.val.label_path
    rows = [json.loads(l) for l in val_jsonl.read_text().splitlines() if l.strip()]
    base_rows = [r for r in rows if not r.get("no_answer", False)][:8] + [r for r in rows if r.get("no_answer", False)][:8]

    def _mutate_neg(src, new_wins):
        out = copy.deepcopy(src)
        for r in out:
            if r.get("no_answer", False):
                r["relevant_windows"] = copy.deepcopy(new_wins)
        return out

    variants = {
        "orig_0.001": base_rows,
        "mut_12.3_19.7": _mutate_neg(base_rows, [[12.3, 19.7]]),
        "mut_empty": _mutate_neg(base_rows, []),
    }

    with tempfile.TemporaryDirectory(prefix="ncps_gate05_") as td:
        td = Path(td)
        target_snap, loss_snap, eval_snap = {}, {}, {}
        for name, vrows in variants.items():
            jp = td / f"{name}.jsonl"
            jp.write_text("\n".join(json.dumps(r) for r in vrows) + "\n")
            ds_cfg = copy.deepcopy(cfg.data.val)
            ds_cfg.pop("loader", None)
            ds_cfg["label_path"] = str(jp)
            ds_cfg["preload"] = False
            ds = build_dataset(ds_cfg)
            import random
            random.seed(args.seed)
            items = [ds[i] for i in range(len(ds))]
            t_list = []
            for it in items:
                from nncore.parallel import DataContainer
                d = {k: (v.data if isinstance(v, DataContainer) else v) for k, v in it.items()}
                t_list.append((
                    d["boundary"].clone(),
                    d["saliency"].clone(),
                    d["pos_clip"].clone(),
                    bool(d["label"]["no_answer"]),
                ))
            target_snap[name] = t_list

            batch = unpack_sample_to_batch(items, device)
            with torch.no_grad():
                out = model(copy.deepcopy(batch), mode="train")
                loss_snap[name] = {k: float(v.detach().item()) for k, v in out.items() if k.startswith("loss") and torch.is_tensor(v)}

            eval_rows = [
                dict(vid=r["vid"], qid=r["qid"], query=r["query"], y=int(not r.get("no_answer", False)),
                     top1_iou=(0.8 if not r.get("no_answer", False) else 0.0),
                     g_logit=(1.0 if not r.get("no_answer", False) else -1.0),
                     p_logit=(1.0 if not r.get("no_answer", False) else -1.0),
                     gp_logit=(2.0 if not r.get("no_answer", False) else -2.0))
                for r in vrows
            ]
            eval_snap[name] = oe.eval_openset_unified(eval_rows)

        ref_t, ref_l, ref_e = target_snap["orig_0.001"], loss_snap["orig_0.001"], eval_snap["orig_0.001"]
        for name in ("mut_12.3_19.7", "mut_empty"):
            for i, (rb, rs, rp, rn) in enumerate(ref_t):
                cb, cs, cp, cn = target_snap[name][i]
                assert rn == cn, f"{name}[{i}] no_answer mismatch"
                assert torch.equal(rb, cb), f"{name}[{i}] boundary differs!"
                assert torch.equal(rs, cs), f"{name}[{i}] saliency differs!"
                assert torch.equal(rp, cp), f"{name}[{i}] pos_clip differs!"
            assert loss_snap[name] == ref_l, f"{name} BundleLoss differs: {loss_snap[name]} vs {ref_l}"
            assert eval_snap[name] == ref_e, f"{name} openset_eval differs!"

    # Degenerate batches: all-negative, empty-GT, all-conflict
    model.train()
    for tag, lens, kw in (
        ("all_neg", [15, 29, 17, 22], dict(no_answer_flags=[True, True, True, True])),
        ("empty_gt", [15, 29], dict(no_answer_flags=[False, False], gt_windows=[[], []])),
        ("all_conflict", [15, 29], dict(no_answer_flags=[False, False])),
    ):
        b = make_synthetic_batch(lens, device, seed=505, pad_to=32, **kw)
        if tag == "all_conflict":
            for lbl in b["label"]:
                lbl["vid"] = "SAME_VID"
                lbl["query"] = "same identical query."
        model.zero_grad(set_to_none=True)
        out = model(copy.deepcopy(b), mode="train")
        for k, v in out.items():
            if k.startswith("loss") and torch.is_tensor(v):
                assert torch.isfinite(v).all(), f"{tag} non-finite {k}: {v}"
        _total_loss(out).backward()
        for pn, p in model.named_parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all(), f"{tag} non-finite grad in {pn}"

    return "targets/loss/eval=BIT_EXACT(0.001 vs 12.3-19.7 vs []) degen_batches=FINITE"


# =============================================================================
# GATE 06: Data Disjointness & Cluster SHA256 Provenance
# =============================================================================
def gate_06(args):
    from models.ncps import normalize_query_text

    splits = {
        "train_sub": REPO_ROOT / "data/charades/charades_sta_train_sub.jsonl",
        "dev_rf": REPO_ROOT / "data/charades/charades_sta_dev_rf.jsonl",
        "test_rf": REPO_ROOT / "data/charades/charades_sta_test_rf.jsonl",
    }
    vids, qtexts, counts = {}, {}, {}
    for name, path in splits.items():
        assert path.exists(), f"Missing split file: {path}"
        rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
        vids[name] = {r["vid"] for r in rows}
        qtexts[name] = {normalize_query_text(r["query"]) for r in rows}
        counts[name] = (len(vids[name]), len(rows))

    for a, b in (("train_sub", "dev_rf"), ("train_sub", "test_rf"), ("dev_rf", "test_rf")):
        ov = vids[a] & vids[b]
        assert len(ov) == 0, f"Video leakage between {a} and {b}: {len(ov)} shared ({sorted(ov)[:5]})"

    n_tr_v, n_tr_q = counts["train_sub"]
    assert n_tr_v == 4802, f"Expected n_train_videos=4802, got {n_tr_v}"
    assert n_tr_q == 11160, f"Expected n_train_qids=11160, got {n_tr_q}"

    for rel, expected in EXPECTED_SHA256.items():
        p = REPO_ROOT / rel
        assert p.exists(), f"Missing provenance file: {p}"
        got = file_sha256_prefix(p, 16)
        assert got == expected, f"SHA256 mismatch for {rel}: got {got}, expected {expected}"

    ov_td = len(qtexts["train_sub"] & qtexts["dev_rf"])
    ov_tt = len(qtexts["train_sub"] & qtexts["test_rf"])
    ov_dt = len(qtexts["dev_rf"] & qtexts["test_rf"])

    return (
        f"train={n_tr_v}v/{n_tr_q}q dev={counts['dev_rf'][0]}v/{counts['dev_rf'][1]}q "
        f"test={counts['test_rf'][0]}v/{counts['test_rf'][1]}q vid_ov=0 sha256=OK "
        f"shared_norm_queries(tr-dev={ov_td}, tr-test={ov_tt}, dev-test={ov_dt})"
    )


# =============================================================================
# GATE 07: No-Overwrite Guard & Manifest Check
# =============================================================================
def gate_07(args):
    launch_py = REPO_ROOT / "tools/launch.py"
    assert launch_py.exists(), f"Missing {launch_py}"
    cfg_path = resolve_cfg_path(args.config)

    with tempfile.TemporaryDirectory(prefix="ncps_gate07_") as td:
        proc = subprocess.run(
            [sys.executable, str(launch_py), "--config", str(cfg_path), "--work_dir", td],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        assert proc.returncode != 0, "launch.py MUST exit nonzero when --work_dir already exists without --resume!"
        combined = (proc.stdout + "\n" + proc.stderr).lower()
        assert any(tok in combined for tok in ("exist", "overwrite", "resume", "refus")), (
            f"launch.py error message unclear:\n{proc.stdout}\n{proc.stderr}"
        )

    manifest_note = "src_schema_ok"
    if args.manifest:
        mp = Path(args.manifest)
        assert mp.exists(), f"Missing manifest: {mp}"
        m = json.loads(mp.read_text())
        assert isinstance(m, dict) and len(m) > 0, "Empty run_manifest.json"
        assert ("config" in m) or ("config_path" in m and "config_sha256" in m), (
            f"Missing config/config_path+config_sha256 in run_manifest.json: {list(m.keys())}"
        )
        for k in ("seed", "source_sha256s", "data_sha256s", "checkpoints", "status"):
            assert k in m, f"Missing key '{k}' in run_manifest.json: {list(m.keys())}"
        assert len(m["source_sha256s"]) > 0 and len(m["data_sha256s"]) > 0
        manifest_note = f"manifest_keys={len(m)} src={len(m['source_sha256s'])} data={len(m['data_sha256s'])} ckpts={len(m['checkpoints'])}"
    else:
        src = launch_py.read_text()
        assert "run_manifest.json" in src, "tools/launch.py does not reference run_manifest.json"
        assert "neg_trace.jsonl" in src, "tools/launch.py does not reference neg_trace.jsonl"

    return f"no_overwrite_rc={proc.returncode} {manifest_note}"


# =============================================================================
# GATE 15: L_peak Exact Semantics & Isolation
# =============================================================================
def gate_15(args):
    from models.ncps import compute_negative_peak_loss

    cfg = load_cfg(resolve_cfg_path(args.config))
    device = torch.device(args.device)

    # 1. lambda=0 exact parity in train mode (identical RNG state before each call)
    model_off = build_ncps_model(
        cfg, device, seed=args.seed,
        model_overrides={"enable_neg_peak": False},
        loss_overrides={"loss_peak_weight": 0.0},
    )
    model_on0 = build_ncps_model(
        cfg, device, seed=args.seed,
        model_overrides={"enable_neg_peak": True},
        loss_overrides={"loss_peak_weight": 0.0},
    )
    model_on0.load_state_dict(model_off.state_dict(), strict=True)
    model_off.train()
    model_on0.train()

    batch = make_synthetic_batch([15, 29, 17, 22], device, seed=1515, pad_to=32)
    rng_cpu = torch.get_rng_state()
    rng_cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None

    def _reset_rng():
        torch.set_rng_state(rng_cpu)
        if rng_cuda is not None:
            torch.cuda.set_rng_state_all(rng_cuda)

    _reset_rng()
    model_off.zero_grad(set_to_none=True)
    out_off = model_off(copy.deepcopy(batch), mode="train")
    _total_loss(out_off).backward()

    _reset_rng()
    model_on0.zero_grad(set_to_none=True)
    out_on0 = model_on0(copy.deepcopy(batch), mode="train")
    _total_loss(out_on0).backward()

    max_loss_diff = 0.0
    for k in out_off:
        if k.startswith("loss") and torch.is_tensor(out_off[k]) and k in out_on0:
            d = float((out_off[k].detach() - out_on0[k].detach()).abs().item())
            max_loss_diff = max(max_loss_diff, d)
            assert d <= 1e-7, f"lambda=0 parity loss[{k}] diff={d:.3e} > 1e-7"

    max_grad_diff = 0.0
    for (n1, p1), (n2, p2) in zip(model_off.named_parameters(), model_on0.named_parameters()):
        assert n1 == n2
        if p1.grad is None and p2.grad is None:
            continue
        assert p1.grad is not None and p2.grad is not None, f"lambda=0 grad presence mismatch on {n1}"
        d = float((p1.grad - p2.grad).abs().max().item())
        max_grad_diff = max(max_grad_diff, d)
        assert d <= 1e-7, f"lambda=0 parity grad[{n1}] diff={d:.3e} > 1e-7"

    # 2. lambda > 0 gradient isolation on loss_peak.backward() alone
    model_iso = build_ncps_model(
        cfg, device, seed=args.seed,
        model_overrides={"enable_neg_peak": True},
        loss_overrides={"loss_peak_weight": 0.2, "neg_peak_mode": "peak"},
    )
    model_iso.train()
    model_iso.zero_grad(set_to_none=True)
    out_iso = model_iso(copy.deepcopy(batch), mode="train")
    assert "loss_peak" in out_iso, "Model did not return loss_peak when enable_neg_peak=True"
    out_iso["loss_peak"].backward()

    def _module_max_grad(mod):
        if mod is None:
            return 0.0
        tot = 0.0
        for p in mod.parameters():
            if p.grad is not None:
                tot = max(tot, float(p.grad.abs().max().item()))
        return tot

    assert _module_max_grad(model_iso.class_head) > 0.0, "class_head must get nonzero grad from loss_peak"
    assert _module_max_grad(model_iso.pyramid) > 0.0, "pyramid must get nonzero grad from loss_peak"
    assert _module_max_grad(model_iso.adapter) > 0.0, "adapter must get nonzero grad from loss_peak"
    assert _module_max_grad(model_iso.coord_head) == 0.0, "coord_head MUST have strictly ZERO grad from loss_peak"
    coef_g = 0.0 if model_iso.coef.grad is None else float(model_iso.coef.grad.abs().max().item())
    assert coef_g == 0.0, f"coef MUST have strictly ZERO grad from loss_peak, got {coef_g}"
    assert _module_max_grad(model_iso.contrastive_head) == 0.0, "contrastive_head MUST have strictly ZERO grad from loss_peak"

    # 3. Direct edge-case tests on compute_negative_peak_loss
    base_logits = torch.tensor([[0.2, -0.5, 1.3, 0.7, -1.0], [0.8, 0.1, -0.3, 0.4, 2.0]], device=device)
    vm = torch.tensor([[True, True, True, False, False], [True, True, False, False, False]], device=device)
    vp = torch.tensor([True, True], device=device)
    pw = torch.tensor([0.5, 0.5], device=device)

    # 3a. +1e6 injected at invalid positions -> value & grad unchanged
    x1 = base_logits.clone().requires_grad_(True)
    l1, _ = compute_negative_peak_loss(x1, vm, vp, pw, mode="peak")
    l1.backward()
    x2 = base_logits.clone()
    x2[~vm] = 1e6
    x2.requires_grad_(True)
    l2, _ = compute_negative_peak_loss(x2, vm, vp, pw, mode="peak")
    l2.backward()
    assert float((l1 - l2).abs().item()) == 0.0, "Invalid +1e6 altered loss_peak!"
    assert torch.equal(x1.grad[vm], x2.grad[vm]), "Invalid +1e6 altered valid gradients!"
    assert float(x2.grad[~vm].abs().max().item()) == 0.0, "Invalid positions received nonzero grad!"

    # 3b. Row with zero valid candidates -> finite loss & grad
    vm_zero = torch.tensor([[True, True, False], [False, False, False]], device=device)
    xz = torch.randn(2, 3, device=device, requires_grad=True)
    lz, _ = compute_negative_peak_loss(xz, vm_zero, vp, pw, mode="peak")
    assert torch.isfinite(lz), f"Zero-valid row non-finite loss: {lz}"
    lz.backward()
    assert torch.isfinite(xz.grad).all(), "Zero-valid row non-finite grad!"

    # 3c. All-conflict batch -> returns 0.0, finite grad
    xc = torch.randn(2, 3, device=device, requires_grad=True)
    vc = torch.tensor([[True, True, True], [True, True, False]], device=device)
    pc = torch.tensor([False, False], device=device)
    lc, _ = compute_negative_peak_loss(xc, vc, pc, pw, mode="peak")
    assert float(lc.detach().item()) == 0.0, f"All-conflict expected 0.0, got {lc.item()}"
    lc.backward()
    assert torch.isfinite(xc.grad).all()

    # 3d. Tied peak candidates -> finite loss & equal subgradient split
    xt = torch.tensor([[2.0, 2.0, -1.0, -2.0]], device=device, requires_grad=True)
    vt = torch.tensor([[True, True, True, True]], device=device)
    pt = torch.tensor([True], device=device)
    wt = torch.tensor([1.0], device=device)
    lt, _ = compute_negative_peak_loss(xt, vt, pt, wt, mode="peak")
    assert torch.isfinite(lt)
    lt.backward()
    assert torch.isfinite(xt.grad).all()
    assert abs(float(xt.grad[0, 0] - xt.grad[0, 1])) < 1e-6, f"Tied peak subgrad unequal: {xt.grad}"
    assert float(xt.grad[0, 2:].abs().max().item()) == 0.0, "Non-peak got grad under mode='peak'"

    # 3e. mode="all_valid_mean" -> matches manual masked average softplus + zero coord_head grad
    xm = base_logits.clone().requires_grad_(True)
    lm, _ = compute_negative_peak_loss(xm, vm, vp, pw, mode="all_valid_mean")
    manual = torch.stack([F.softplus(base_logits[i, vm[i]]).mean() for i in range(2)]).mean()
    assert float((lm - manual).abs().item()) < 1e-6, f"all_valid_mean mismatch: {lm.item()} vs {manual.item()}"
    lm.backward()
    assert torch.isfinite(xm.grad).all()

    model_av = build_ncps_model(
        cfg, device, seed=args.seed,
        model_overrides={"enable_neg_peak": True},
        loss_overrides={"loss_peak_weight": 0.2, "neg_peak_mode": "all_valid_mean"},
    )
    model_av.train()
    model_av.zero_grad(set_to_none=True)
    out_av = model_av(copy.deepcopy(batch), mode="train")
    out_av["loss_peak"].backward()
    assert _module_max_grad(model_av.coord_head) == 0.0, "all_valid_mean must give 0 grad to coord_head"

    return (
        f"lam0_loss_d={max_loss_diff:.1e} lam0_grad_d={max_grad_diff:.1e} "
        f"iso=OK invalid_1e6=OK zero_valid=OK all_conflict=0.0 tie_split=OK all_valid_mean=OK"
    )


# =============================================================================
# GATE 16: Negative Trace Reconstruction
# =============================================================================
def gate_16(args):
    cfg = load_cfg(resolve_cfg_path(args.config))
    device = torch.device(args.device)
    model = build_ncps_model(
        cfg, device, seed=args.seed,
        model_overrides={"enable_neg_peak": True},
        loss_overrides={"loss_peak_weight": 0.2, "neg_peak_mode": "peak"},
    )
    model.train()
    batch = make_synthetic_batch([15, 29, 17, 24], device, seed=1616, pad_to=32)
    with torch.no_grad():
        _ = model(copy.deepcopy(batch), mode="train")

    neg_meta = getattr(model, "last_neg_meta", None)
    peak_diag = getattr(model.loss, "last_peak_diag", None)
    assert isinstance(neg_meta, dict), f"model.last_neg_meta missing or not dict: {type(neg_meta)}"
    assert isinstance(peak_diag, dict), f"model.loss.last_peak_diag missing or not dict: {type(peak_diag)}"
    merged = {}
    merged.update(neg_meta)
    merged.update(peak_diag)
    missing = [k for k in REQUIRED_TRACE_FIELDS if k not in merged]
    assert not missing, f"Missing required trace fields: {missing} (present: {sorted(merged.keys())})"

    trace_note = "in_mem=OK"
    if args.neg_trace:
        tp = Path(args.neg_trace)
        assert tp.exists(), f"Missing neg_trace file: {tp}"
        lines = [l for l in tp.read_text().splitlines() if l.strip()]
        assert len(lines) > 0, "neg_trace.jsonl is empty"
        for idx, line in enumerate(lines):
            rec = json.loads(line)
            flat = {}
            flat.update(rec)
            if isinstance(rec.get("neg_meta"), dict):
                flat.update(rec["neg_meta"])
            if isinstance(rec.get("peak_diag"), dict):
                flat.update(rec["peak_diag"])
            miss_r = [k for k in REQUIRED_TRACE_FIELDS if k not in flat]
            assert not miss_r, f"neg_trace line {idx} missing fields: {miss_r}"
        trace_note = f"in_mem=OK jsonl_lines={len(lines)}"

    return f"fields={len(REQUIRED_TRACE_FIELDS)}/{len(REQUIRED_TRACE_FIELDS)} {trace_note}"


GATE_FUNCS = {
    "01": gate_01,
    "02": gate_02,
    "03": gate_03,
    "04": gate_04,
    "05": gate_05,
    "06": gate_06,
    "07": gate_07,
    "15": gate_15,
    "16": gate_16,
}


def main():
    parser = argparse.ArgumentParser(description="NCPS-VTG 9-Gate Automated Verification Suite")
    parser.add_argument("--gates", nargs="+", default=list(GATE_FUNCS.keys()), help="Subset of gates to run")
    parser.add_argument("--config", type=str, default=None, help="Path to NCPS config")
    parser.add_argument("--checkpoint", type=str, default=None, help="Optional checkpoint for Gate 01/02/03/05")
    parser.add_argument("--neg_trace", type=str, default=None, help="Optional neg_trace.jsonl for Gate 16")
    parser.add_argument("--manifest", type=str, default=None, help="Optional run_manifest.json for Gate 07")
    parser.add_argument("--device", type=str, default=("cuda" if torch.cuda.is_available() else "cpu"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_deterministic(args.seed)
    gates = [g.zfill(2) for g in args.gates]
    for g in gates:
        if g not in GATE_FUNCS:
            raise ValueError(f"Unknown gate '{g}'. Valid: {list(GATE_FUNCS.keys())}")

    results = []
    any_fail = False
    print(f"=== NCPS-VTG Verification Suite (device={args.device}, seed={args.seed}, ckpt={args.checkpoint or 'fresh'}) ===")
    for g in gates:
        try:
            detail = GATE_FUNCS[g](args)
            results.append((g, "PASS", detail))
            print(f"[PASS] Gate {g} | {detail}")
        except Exception as exc:
            any_fail = True
            msg = f"{type(exc).__name__}: {exc}"
            results.append((g, "FAIL", msg))
            print(f"[FAIL] Gate {g} | {msg}")
            traceback.print_exc(file=sys.stdout)

    n_pass = sum(1 for _, s, _ in results if s == "PASS")
    n_fail = len(results) - n_pass
    print("\n=== Summary ===")
    print(f"{'Gate':6s} {'Status':6s} Detail")
    print("-" * 72)
    for g, s, d in results:
        print(f"{g:6s} {s:6s} {d}")
    print("-" * 72)
    print(f"Total: {n_pass}/{len(results)} PASS, {n_fail} FAIL")
    sys.exit(1 if any_fail else 0)


if __name__ == "__main__":
    main()
