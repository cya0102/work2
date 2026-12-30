"""Self-contained unit tests for NCPS-VTG-R01 (no pre-trained checkpoints required)."""
import json
import os
import sys
import tempfile
from pathlib import Path

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import nncore
import numpy as np
import torch
import torch.nn.functional as F
from nncore.dataset import build_dataset
from nncore.nn import build_model
from nncore.parallel import collate

import datasets  # noqa: F401
import models  # noqa: F401
from datasets.new_grounding import _validate_and_extract_raw_text_stat, _validate_and_pack_raw_video
from models.ncps_semantic_head import NCPSSemanticHead


def _ref_evidence_and_logit(mod, frames, tokens, gp):
    v = F.normalize(frames.float(), dim=-1)
    vz = ((v - mod.visual_mean) / mod.visual_std).clamp(-6.0, 6.0)
    vp = F.linear(vz, mod.vision.weight, mod.vision.bias)
    t = tokens.float()
    tstat = torch.cat([t[-1], t[1:].mean(0)], dim=0)
    tz = ((tstat - mod.text_mean) / mod.text_std).clamp(-6.0, 6.0)
    qp = F.normalize(F.linear(tz, mod.text.weight, mod.text.bias), dim=0)
    scale = float(mod.logit_scale.item())
    curve = scale * (F.normalize(vp, dim=-1) @ qp)
    smooth = F.avg_pool1d(curve.view(1, 1, -1), kernel_size=5, stride=1, padding=2)
    ev = [
        float(curve.mean().item()),
        float(smooth.max().item()),
        float((scale * (F.normalize(vp.sum(0), dim=0) @ qp)).item()),
        float(curve.max().item()),
    ]
    x6 = np.array([gp, np.clip(gp, -1.0, 1.0), *ev], dtype=np.float64)
    logit = float(((x6 - mod.cal_mean.numpy()) / mod.cal_scale.numpy()) @ mod.cal_weight.numpy() + float(mod.cal_bias.item()))
    return ev, logit, bool(logit >= float(mod.cal_threshold.item()))


def test_mixed_lengths_and_short_videos():
    g = torch.Generator().manual_seed(123)
    mod = NCPSSemanticHead().eval()
    with torch.no_grad():
        mod.text_mean.copy_(torch.randn(8192, generator=g) * 0.2)
        mod.text_std.copy_(torch.rand(8192, generator=g) + 0.5)
        mod.visual_mean.copy_(torch.randn(768, generator=g) * 0.2)
        mod.visual_std.copy_(torch.rand(768, generator=g) + 0.5)
        mod.cal_mean.copy_(torch.randn(6, generator=g) * 0.5)
        mod.cal_scale.copy_(torch.rand(6, generator=g) + 0.5)
        mod.cal_weight.copy_(torch.randn(6, generator=g) * 0.8)
        mod.cal_bias.fill_(-0.23)
        mod.cal_threshold.fill_(0.6)

    specs = [(1, 2), (2, 3), (3, 17), (4, 5), (5, 32), (10, 64), (27, 12)]
    v_list, t_list, gp_list, ref_ev, ref_lg, ref_ac = [], [], [], [], [], []
    for lv, lq in specs:
        v = torch.randn(lv, 768, generator=g)
        t = torch.randn(lq, 4096, generator=g)
        gp = float(torch.randn(1, generator=g).item() * 2.0)
        ev, lg, ac = _ref_evidence_and_logit(mod, v, t, gp)
        v_list.append(v)
        t_list.append(torch.cat([t[-1], t[1:].mean(dim=0)], dim=0))
        gp_list.append(gp)
        ref_ev.append(ev)
        ref_lg.append(lg)
        ref_ac.append(ac)

    tmax = max(v.size(0) for v in v_list)
    b = len(v_list)
    v_pad = torch.full((b, tmax, 768), float("inf"), dtype=torch.float32)
    msk = torch.zeros((b, tmax), dtype=torch.long)
    for i, v in enumerate(v_list):
        v_pad[i, : v.size(0)] = v
        msk[i, : v.size(0)] = 1
    v_clean = v_pad.masked_fill(~v_pad.isfinite(), 0.0)
    t_stat = torch.stack(t_list, dim=0)
    gp_t = torch.tensor(gp_list, dtype=torch.float32)

    with torch.no_grad():
        out = mod(v_clean, msk, t_stat, gp_t)

    ev_diff = (out["semantic_evidence"] - torch.tensor(ref_ev)).abs().max().item()
    lg_diff = (out["semantic_logit"] - torch.tensor(ref_lg)).abs().max().item()
    ac_diff = sum(int(bool(a) != r) for a, r in zip(out["semantic_accept"].tolist(), ref_ac))
    assert ev_diff <= 1e-5, f"Evidence diff too large: {ev_diff}"
    assert lg_diff <= 1e-5, f"Logit diff too large: {lg_diff}"
    assert ac_diff == 0, f"Accept diffs: {ac_diff}"

    # Verify masked padding garbage has zero effect
    v_garbage = v_clean.clone()
    v_garbage[msk == 0] = 1e6
    with torch.no_grad():
        out_g = mod(v_garbage, msk, t_stat, gp_t)
    assert torch.equal(out["semantic_evidence"], out_g["semantic_evidence"])
    print(f"[PASS] mixed_lengths_and_short_videos: max_ev={ev_diff:.2e} max_lg={lg_diff:.2e} ac_diff={ac_diff}")


def test_invalid_inputs_report_ids():
    for label, fn in [
        ("Lq<2", lambda: _validate_and_extract_raw_text_stat(np.zeros((1, 4096), dtype=np.float32), qid=9991, vid="ABCDE")),
        ("NaN_video", lambda: _validate_and_pack_raw_video(np.array([[np.nan, 0.0], [0.0, 0.0]], dtype=np.float32), vid="BADVID")),
        ("Inf_text", lambda: _validate_and_extract_raw_text_stat(np.array([[np.inf, 0.0], [0.0, 0.0]], dtype=np.float32), qid=777, vid="V777")),
    ]:
        try:
            fn()
            raise AssertionError(f"Expected ValueError for {label}")
        except ValueError as e:
            assert any(tok in str(e) for tok in ("9991", "BADVID", "777")), str(e)
    print("[PASS] invalid_inputs_report_ids")


def test_dataset_preload_and_normal_modes():
    cfg = nncore.Config.from_file(os.path.join(REPO_ROOT, "configs/charades/ncps_r01_e2_train_sub_ep50_s30_k256.py"))
    src = Path(REPO_ROOT) / "data/charades/charades_sta_dev_rf.jsonl"
    lines = src.read_text(encoding="utf-8").splitlines()[:6]
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as tf:
        tf.write("\n".join(lines) + "\n")
        tmp_jsonl = tf.name

    try:
        base_cfg = cfg.data.val.copy()
        base_cfg.pop("loader", None)
        base_cfg["label_path"] = tmp_jsonl

        d_off = build_dataset({**base_cfg, "preload": False, "provide_semantic_raw": False})
        d_on_norm = build_dataset({**base_cfg, "preload": False, "provide_semantic_raw": True})
        d_on_pre = build_dataset({**base_cfg, "preload": True, "provide_semantic_raw": True})

        for i in range(len(lines)):
            s0, s1, s2 = d_off[i], d_on_norm[i], d_on_pre[i]
            assert "semantic_video_raw" not in s0 and "semantic_text_stat" not in s0
            assert torch.equal(s0["video"].data, s1["video"].data)
            assert torch.equal(s0["query"].data, s1["query"].data)
            assert torch.equal(s1["video"].data, s2["video"].data)
            assert torch.equal(s1["query"].data, s2["query"].data)
            assert torch.equal(s1["semantic_video_raw"].data, s2["semantic_video_raw"].data)
            assert torch.equal(s1["semantic_text_stat"], s2["semantic_text_stat"])

            anno = json.loads(lines[i])
            raw_v = torch.load(
                Path(REPO_ROOT) / "features/Charades/internvideo2_videoclip_6b_w1s" / f"{anno['vid']}.pt",
                weights_only=True,
                map_location="cpu",
            ).float()
            raw_t = torch.load(
                Path(REPO_ROOT) / "features/Charades/internvideo2_llama_text_feature" / f"qid{anno['qid']}.pt",
                weights_only=True,
                map_location="cpu",
            ).float()
            expected_tstat = torch.cat([raw_t[-1], raw_t[1:].mean(dim=0)], dim=0)
            assert torch.equal(s1["semantic_video_raw"].data, raw_v)
            assert torch.equal(s1["semantic_text_stat"], expected_tstat)

        batch = collate([d_on_pre[i] for i in range(len(lines))], samples_per_gpu=len(lines))
        assert batch["semantic_text_stat"].shape == (len(lines), 8192)
        assert batch["semantic_video_raw"].data[0].ndim == 3
        print("[PASS] dataset_preload_and_normal_modes")
    finally:
        os.unlink(tmp_jsonl)


def test_single_checkpoint_strict_load_and_switch_off():
    cfg_path = os.path.join(REPO_ROOT, "configs/charades/ncps_r01_e4_full_ep50_s30_k256.py")
    cfg = nncore.Config.from_file(cfg_path)

    m_off = build_model(cfg.model, dist=False)
    m_off = m_off.module if hasattr(m_off, "module") else m_off
    assert m_off.semantic_head is None

    cfg_on = cfg.copy()
    cfg_on.model["semantic_head_cfg"] = dict(type="NCPSSemanticHead")
    m_on = build_model(cfg_on.model, dist=False)
    m_on = m_on.module if hasattr(m_on, "module") else m_on
    assert m_on.semantic_head is not None

    with tempfile.NamedTemporaryFile(suffix=".pth", delete=False) as tf:
        tmp_pth = tf.name
    try:
        torch.save({"state_dict": m_on.state_dict()}, tmp_pth)
        m_reload = build_model(cfg_on.model, dist=False)
        m_reload = m_reload.module if hasattr(m_reload, "module") else m_reload
        m_reload.load_state_dict(torch.load(tmp_pth, map_location="cpu")["state_dict"], strict=True)
        for k, v in m_on.semantic_head.state_dict().items():
            assert torch.equal(v, m_reload.semantic_head.state_dict()[k])
        print("[PASS] single_checkpoint_strict_load_and_switch_off")
    finally:
        os.unlink(tmp_pth)


if __name__ == "__main__":
    test_mixed_lengths_and_short_videos()
    test_invalid_inputs_report_ids()
    test_dataset_preload_and_normal_modes()
    test_single_checkpoint_strict_load_and_switch_off()
    print("ALL NCPS-VTG-R01 UNIT TESTS PASSED")
