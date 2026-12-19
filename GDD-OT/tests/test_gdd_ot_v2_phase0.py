import argparse
import os
import sys
import time
import unittest
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from model.gdd_ot import SoftCapacityOTv2, sample_negative_indices_v2
from model.model_components import (
    BalancedForegroundBCELoss,
    DynamicRNN,
    ExpectedIntervalIoULoss,
    IntervalEvidenceScorer,
)
from model.model import RaTSG, build_optimizer_and_scheduler
from util.data_gen_light import gen_or_load_dataset
from util.data_loader_light_t7 import get_train_loader, get_test_loader
from util.data_util import load_json, visual_feature_sampling
from util.runner_utils_light_t7 import (
    build_val_group_split,
    compute_partial_word_overlap_proxy_pairs,
    convert_length_to_mask,
    cross_evaluate_localization_refusal,
    evaluate_v2_from_cache,
    fit_calibrator_pair,
    fit_nonneg_logistic_calibrator,
    model_eval,
    normalize_model_version,
    scan_thresholds_on_select,
)


def _make_v2_configs(task="charades_RF", video_feature_dim=1024, word_size=200, char_size=50, variant="O3"):
    return SimpleNamespace(
        task=task,
        fv="i3d",
        max_pos_len=128,
        max_desc_len=50,
        word_size=word_size,
        char_size=char_size,
        word_dim=300,
        video_feature_dim=video_feature_dim,
        char_dim=50,
        dim=128,
        intermediate_size=256,
        n_heads=8,
        input_drop_rate=0.1,
        drop_rate=0.2,
        num_hidden_layers=4,
        hidden_act="gelu",
        initializer_range=0.02,
        gama=3.0,
        beta=4.0,
        model_version="v2",
        v2_variant=variant,
        use_ot_v2=(variant not in ("B1", "B2")),
        ot_mode="dynamic_ot" if variant in ("O1", "O2", "O3") else (
            "independent" if variant == "A1" else (
                "static_bias" if variant == "A2" else (
                    "posthoc_penalty" if variant == "A3" else "none"
                )
            )
        ),
        capacity_mode="uniform" if variant == "O1" else "adaptive",
        calibrator_mode="three_way" if variant == "O3" else ("none" if variant == "B1" else "two_way"),
        joint_span_decode=(variant != "B1"),
        balanced_bf_loss=(variant != "B1"),
        bilstm_decoder=(variant != "B1"),
        use_signal_ln=True,
        query_weight_mode="mixed_sg",
        query_uniform_ratio=0.5,
        tau_ot=0.5,
        ot_eps=0.10,
        uot_lambda=0.4 if variant in ("O1", "O2", "O3") else 0.0,
        ot_rho=0.3,
        sinkhorn_iters=12,
        aca_sigmas="1",
        capacity_floor=0.2,
        capacity_scale=1.5,
        static_bias_eta=1.0,
        posthoc_penalty_eta=1.0,
        ot_loc_beta=0.5 if variant not in ("B1", "B2") else 0.0,
        lambda_ce=1.0,
        lambda_bf=4.0,
        lambda_rel=3.0,
        lambda_iou=0.5 if variant != "B1" else 0.0,
        lambda_rank=1.0 if variant not in ("B1", "B2") else 0.0,
        lambda_support=0.25 if variant not in ("B1", "B2") else 0.0,
        lambda_pair=0.5 if variant not in ("B1", "B2") else 0.0,
        rank_margin=0.2,
        support_margin=0.4,
        pair_margin=0.15,
        ablate_semantic_cov=False,
        ablate_temporal_cov=False,
        ablate_loc_residual=False,
        ablate_rank_loss=False,
        ablate_pair_loss=False,
        ablate_smooth_sqrt=False,
        freeze_backbone=False,
        neg_sample_mode="derangement",
        neg_sim_thresh=0.5,
        mu_ot=0.3,
        tau_nce=0.07,
        lambda_ot=0.0,
        lambda_fg=0.0,
        ot_marginal_mode="modal_symmetric",
        ot_dustbin_mass=1.0,
        ot_pool_mode="residual_mod",
        inject_ot_stats=False,
        dustbin_gate=False,
        nce_proj_head=False,
        init_lr=2e-3,
        low_lr=0.01,
        clip_norm=1.0,
        warmup_proportion=0.05,
        num_train_steps=1000,
        seed=12345,
        threshold=0.5,
    )


def _explicit_independent_softmax(S, z, c, r, v_mask, q_mask, ot_eps):
    """Exact reference for rho=0 word-wise Softmax + dustbin."""
    B, Lv, Lq = S.shape
    Z = S / ot_eps
    log_r = torch.log(r.clamp(min=1e-12)).unsqueeze(-1)  # (B, Lv, 1)
    logits_v = Z + log_r
    logits_v = logits_v.masked_fill(v_mask.unsqueeze(-1) <= 0.5, -1e9)
    logits_d = (z / ot_eps).reshape(B, 1, 1).expand(B, 1, Lq)  # (B, 1, Lq)
    full_logits = torch.cat([logits_v, logits_d], dim=1)  # (B, Lv+1, Lq)
    probs = torch.softmax(full_logits, dim=1)
    T = probs[:, :Lv, :] * c.unsqueeze(1)
    d = probs[:, Lv, :] * c
    T = T * v_mask.unsqueeze(-1) * q_mask.unsqueeze(1)
    d = d * q_mask
    return T, d


def _direct_fp64_interval_scores(T, c, m, v_len):
    """Naive O(n^2 q) FP64 direct summation for verifying prefix-sum accuracy."""
    T64 = T.detach().cpu().to(torch.float64)
    c64 = c.detach().cpu().to(torch.float64)
    m64 = m.detach().cpu().to(torch.float64)
    sqrt_m = torch.sqrt(m64.clamp(min=0.0))

    C_mat = torch.zeros((v_len, v_len), dtype=torch.float64)
    B_mat = torch.zeros((v_len, v_len), dtype=torch.float64)
    E_mat = torch.zeros((v_len, v_len), dtype=torch.float64)

    V_sum = T64[:v_len].sum(dim=0)
    C_V = (torch.sqrt((c64 * V_sum).clamp(min=0.0)).sum()) ** 2

    for s in range(v_len):
        for e in range(s, v_len):
            l = float(e - s + 1)
            x_j = T64[s : e + 1].sum(dim=0)
            M_I = x_j.sum()
            if M_I.item() <= 1e-12:
                C_val = torch.tensor(0.0, dtype=torch.float64)
                B_val = torch.tensor(0.0, dtype=torch.float64)
            else:
                C_val = (torch.sqrt((c64 * x_j).clamp(min=0.0)).sum()) ** 2
                B_val = (sqrt_m[s : e + 1].sum() ** 2) / (l * M_I)
            C_mat[s, e] = C_val
            B_mat[s, e] = B_val
            E_mat[s, e] = C_val * B_val
    R_mat = torch.zeros((v_len, v_len), dtype=torch.float64)
    for s in range(v_len):
        for e in range(s, v_len):
            l = float(e - s + 1)
            R_mat[s, e] = E_mat[s, e] - (l / float(v_len)) * C_V
    return C_mat, B_mat, E_mat, C_V, R_mat


class TestGDDOTv2Phase0(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(12345)
        np.random.seed(12345)

    # ------------------------------------------------------------------
    # Checklist 1: FP32 Conservation, Row Fixed-Point Residual, Iter Gap
    # ------------------------------------------------------------------
    def test_01_ot_fp32_conservation_and_convergence(self):
        torch.manual_seed(42)
        ot = SoftCapacityOTv2(
            dim=128, tau_ot=0.5, ot_eps=0.10, ot_rho=0.3, uot_lambda=0.4,
            sinkhorn_iters=12, sigmas="1", capacity_floor=0.2, capacity_scale=1.5,
            query_uniform_ratio=0.5, query_weight_mode="mixed_sg",
            ot_mode="dynamic_ot", capacity_mode="adaptive",
        )
        B, Lv, Lq = 4, 32, 12
        v0 = torch.randn(B, Lv, 128)
        q0 = torch.randn(B, Lq, 128)
        v_lens = torch.tensor([1, 7, 19, 32])
        q_lens = torch.tensor([1, 4, 9, 12])
        v_mask = convert_length_to_mask(v_lens, max_len=Lv)
        q_mask = convert_length_to_mask(q_lens, max_len=Lq)
        fg_prob = torch.sigmoid(torch.randn(B, Lv)) * v_mask
        word_alpha = torch.softmax(torch.randn(B, Lq).masked_fill(q_mask == 0, -1e9), dim=-1) * q_mask

        res12 = ot(v0, q0, v_mask, q_mask, fg_prob, word_alpha, sample_ids=[f"s{i}" for i in range(B)])
        T, d, m, D, c = res12["T"], res12["d"], res12["m"], res12["D"], res12["c"]
        self.assertEqual(T.dtype, torch.float32)

        # Column conservation on valid query tokens
        col_sum = T.sum(dim=1) + d
        col_err = ((col_sum - c) * q_mask).abs().max().item()
        self.assertLess(col_err, 1e-5, f"Column conservation error too large: {col_err}")

        # Total mass conservation sum_t m_t + D = 1
        total_mass_err = (m.sum(dim=1) + D - 1.0).abs().max().item()
        self.assertLess(total_mass_err, 1e-5, f"Total mass error too large: {total_mass_err}")

        # Row fixed-point residual and reported col_residual
        self.assertLess(res12["col_residual"].max().item(), 1e-5)
        self.assertLess(res12["row_fixed_point_residual"].max().item(), 0.05)

        # Compare 12 iterations vs 120-iteration high-precision reference
        ot_ref = SoftCapacityOTv2(
            dim=128, tau_ot=0.5, ot_eps=0.10, ot_rho=0.3, uot_lambda=0.4,
            sinkhorn_iters=120, sigmas="1", capacity_floor=0.2, capacity_scale=1.5,
            query_uniform_ratio=0.5, query_weight_mode="mixed_sg",
            ot_mode="dynamic_ot", capacity_mode="adaptive",
        )
        ot_ref.load_state_dict(ot.state_dict())
        res120 = ot_ref(v0, q0, v_mask, q_mask, fg_prob, word_alpha)
        t_diff = (res12["T"] - res120["T"]).abs().sum(dim=(1, 2)).max().item()
        self.assertLess(res120["row_fixed_point_residual"].max().item(), 1e-4)
        self.assertLess(t_diff, 0.15, f"12-iter vs 120-iter L1 diff unexpectedly large: {t_diff}")

        # Autocast guard: even inside autocast(True), OT outputs stay FP32 and finite
        if torch.cuda.is_available():
            device = torch.device("cuda:0")
            ot_gpu = ot.to(device)
            with torch.cuda.amp.autocast(enabled=True):
                res_amp = ot_gpu(
                    v0.to(device), q0.to(device), v_mask.to(device), q_mask.to(device),
                    fg_prob.to(device), word_alpha.to(device),
                )
            self.assertEqual(res_amp["T"].dtype, torch.float32)
            self.assertLess(res_amp["col_residual"].max().item(), 1e-5)

    # ------------------------------------------------------------------
    # Checklist 2: rho=0 Equivalence, Overload Redistribution & No-Penalty
    # ------------------------------------------------------------------
    def test_02_rho_zero_equivalence_and_overload_cases(self):
        torch.manual_seed(7)
        B, Lv, Lq = 2, 10, 4
        ot_ind = SoftCapacityOTv2(
            dim=16, tau_ot=0.5, ot_eps=0.10, ot_rho=0.3, uot_lambda=0.0,
            sinkhorn_iters=12, sigmas="none", capacity_floor=0.2, capacity_scale=1.5,
            query_uniform_ratio=0.5, query_weight_mode="uniform",
            ot_mode="independent", capacity_mode="adaptive",
        )
        v0 = torch.randn(B, Lv, 16)
        q0 = torch.randn(B, Lq, 16)
        v_mask = convert_length_to_mask(torch.tensor([6, 10]), max_len=Lv)
        q_mask = convert_length_to_mask(torch.tensor([3, 4]), max_len=Lq)
        fg_prob = torch.sigmoid(torch.randn(B, Lv)) * v_mask
        word_alpha = torch.full((B, Lq), 0.25)

        res_ind = ot_ind(v0, q0, v_mask, q_mask, fg_prob, word_alpha)
        T_ref, d_ref = _explicit_independent_softmax(
            res_ind["S"], res_ind["z"], res_ind["c"], res_ind["r"], v_mask, q_mask, 0.10
        )
        self.assertLess((res_ind["T"] - T_ref).abs().max().item(), 1e-5)
        self.assertLess((res_ind["d"] - d_ref).abs().max().item(), 1e-5)

        # Direct solver check for (a) overloaded case and (b) non-overloaded case
        ot_dyn = SoftCapacityOTv2(
            dim=16, tau_ot=0.5, ot_eps=0.10, ot_rho=0.3, uot_lambda=0.4,
            sinkhorn_iters=20, sigmas="none", capacity_floor=0.2, capacity_scale=1.0,
            query_uniform_ratio=0.5, query_weight_mode="uniform",
            ot_mode="dynamic_ot", capacity_mode="adaptive",
        )
        ot_ind2 = SoftCapacityOTv2(
            dim=16, tau_ot=0.5, ot_eps=0.10, ot_rho=0.3, uot_lambda=0.0,
            sinkhorn_iters=20, sigmas="none", capacity_floor=0.2, capacity_scale=1.0,
            query_uniform_ratio=0.5, query_weight_mode="uniform",
            ot_mode="independent", capacity_mode="adaptive",
        )
        # Construct orthogonal video/query embeddings so all 4 words match frame t=0 strongly
        # and frame t=1..4 moderately, while dustbin z is low (-1.0)
        ot_dyn.dustbin_bias.data.fill_(-1.5)
        ot_ind2.dustbin_bias.data.fill_(-1.5)
        v_over = torch.zeros(1, 5, 16)
        v_over[0, 0, 0] = 1.0
        v_over[0, 1:5, 1] = 1.0
        q_over = torch.zeros(1, 4, 16)
        q_over[0, :, 0] = 0.9
        q_over[0, :, 1] = 0.435  # high similarity on t=0 (~2.0 after tau=0.5), moderate on t=1..4
        vm = torch.ones(1, 5)
        qm = torch.ones(1, 4)
        wa = torch.full((1, 4), 0.25)
        # Small capacity at t=0 (kappa_0 = 0.2/5 = 0.04, rest higher)
        fg_low0 = torch.tensor([[0.0, 1.0, 1.0, 1.0, 1.0]])
        out_ind_over = ot_ind2(v_over, q_over, vm, qm, fg_low0, wa)
        out_dyn_over = ot_dyn(v_over, q_over, vm, qm, fg_low0, wa)
        self.assertGreater(out_ind_over["m"][0, 0].item(), out_ind_over["kappa"][0, 0].item())
        self.assertLess(out_dyn_over["m"][0, 0].item(), out_ind_over["m"][0, 0].item())
        self.assertGreater(out_dyn_over["m"][0, 1:].sum().item(), out_ind_over["m"][0, 1:].sum().item())
        self.assertGreater(out_dyn_over["transport_l1_shift"].item(), 1e-3)

        # Non-overloaded case: uniform similarity and ample capacity kappa_t = 0.5 everywhere
        ot_dyn_ample = SoftCapacityOTv2(
            dim=16, tau_ot=0.5, ot_eps=0.10, ot_rho=0.3, uot_lambda=0.4,
            sinkhorn_iters=20, sigmas="none", capacity_floor=1.0, capacity_scale=2.5,
            query_uniform_ratio=0.5, query_weight_mode="uniform",
            ot_mode="dynamic_ot", capacity_mode="uniform",
        )
        ot_ind_ample = SoftCapacityOTv2(
            dim=16, tau_ot=0.5, ot_eps=0.10, ot_rho=0.3, uot_lambda=0.0,
            sinkhorn_iters=20, sigmas="none", capacity_floor=1.0, capacity_scale=2.5,
            query_uniform_ratio=0.5, query_weight_mode="uniform",
            ot_mode="independent", capacity_mode="uniform",
        )
        v_even = torch.randn(1, 5, 16)
        q_even = torch.randn(1, 4, 16)
        fg_even = torch.ones(1, 5) * 0.5
        out_ind_noov = ot_ind_ample(v_even, q_even, vm, qm, fg_even, wa)
        out_dyn_noov = ot_dyn_ample(v_even, q_even, vm, qm, fg_even, wa)
        self.assertEqual(out_ind_noov["overload_mass"].item(), 0.0)
        self.assertEqual(out_dyn_noov["overload_mass"].item(), 0.0)
        self.assertLess(out_dyn_noov["transport_l1_shift"].item(), 1e-5)

    # ------------------------------------------------------------------
    # Checklist 3: IntervalEvidenceScorer Exact Math & Corner Patterns
    # ------------------------------------------------------------------
    def test_03_interval_scorer_uniform_four_word_ideal_and_patterns(self):
        scorer = IntervalEvidenceScorer(ablate_smooth_sqrt=True)
        n, q = 8, 4
        v_mask = torch.ones(1, n)
        c = torch.full((1, q), 0.25)

        # 3a. Uniform transport -> R(I) == 0 everywhere
        T_unif = (c / float(n)).unsqueeze(1).expand(1, n, q).clone() * 0.8
        m_unif = T_unif.sum(dim=-1)
        ev_unif = scorer(T_unif, c, m_unif, v_mask)
        self.assertLess(ev_unif["R"].abs().max().item(), 1e-6)

        # 3b. Four-word example from Section 4.1 (C = 0.25 vs C = 0.50 at same M_I = 0.5)
        T_a = torch.zeros(1, n, q)
        T_a[0, 2, 0] = 0.25
        T_a[0, 3, 1] = 0.25
        T_b = torch.zeros(1, n, q)
        T_b[0, 2, :] = 0.0625
        T_b[0, 3, :] = 0.0625
        ev_a = scorer(T_a, c, T_a.sum(dim=-1), v_mask)
        ev_b = scorer(T_b, c, T_b.sum(dim=-1), v_mask)
        self.assertAlmostEqual(ev_a["C"][0, 2, 3].item(), 0.25, places=5)
        self.assertAlmostEqual(ev_b["C"][0, 2, 3].item(), 0.50, places=5)

        # 3c. Ideal GT support: D=0, uniform in GT=[2, 5] (0-based -> h=4), 0 in BG
        T_ideal = torch.zeros(1, n, q)
        T_ideal[0, 2:6, :] = c / 4.0
        ev_ideal = scorer(T_ideal, c, T_ideal.sum(dim=-1), v_mask)
        E_mat = ev_ideal["E"][0]
        # Peak uniquely at (2, 5) with E = 1.0
        self.assertAlmostEqual(E_mat[2, 5].item(), 1.0, places=5)
        # Check E(I) = min(l/h, h/l) for overlapping sub/sup intervals of GT
        self.assertAlmostEqual(E_mat[2, 3].item(), 2.0 / 4.0, places=5)
        self.assertAlmostEqual(E_mat[1, 6].item(), 4.0 / 6.0, places=5)
        mask_excl_gt = ev_ideal["span_mask"][0].clone()
        mask_excl_gt[2, 5] = False
        self.assertLess(E_mat[mask_excl_gt].max().item(), 0.99)

        # 3d. Single-point impulse (all mass at frame 4), multi-word same frame, dispersed multi-peak
        T_imp = torch.zeros(1, n, q)
        T_imp[0, 4, :] = c
        ev_imp = scorer(T_imp, c, T_imp.sum(dim=-1), v_mask)
        self.assertAlmostEqual(ev_imp["E"][0, 4, 4].item(), 1.0, places=5)
        self.assertAlmostEqual(ev_imp["E"][0, 3, 4].item(), 0.5, places=5)

        T_multi = torch.zeros(1, n, q)
        T_multi[0, 1, :] = c * 0.5
        T_multi[0, 6, :] = c * 0.5
        ev_multi = scorer(T_multi, c, T_multi.sum(dim=-1), v_mask)
        self.assertTrue(torch.isfinite(ev_multi["R"]).all().item())
        self.assertAlmostEqual(ev_multi["E"][0, 1, 1].item(), 0.5, places=5)
        self.assertAlmostEqual(ev_multi["E"][0, 1, 6].item(), (2.0 / 6.0), places=4)

    # ------------------------------------------------------------------
    # Checklist 4: Edge Cases, Degenerates, Padding Isolation & Empty Error
    # ------------------------------------------------------------------
    def test_04_edge_cases_gradients_and_padding_isolation(self):
        # Empty video / empty query must raise ValueError with sample_id
        ot = SoftCapacityOTv2(dim=16, ot_mode="dynamic_ot")
        with self.assertRaises(ValueError) as ctx_v:
            ot(
                torch.randn(1, 4, 16), torch.randn(1, 3, 16),
                torch.zeros(1, 4), torch.ones(1, 3),
                torch.zeros(1, 4), torch.ones(1, 3) / 3.0,
                sample_ids=["EMPTY_VID_99"],
            )
        self.assertIn("EMPTY_VID_99", str(ctx_v.exception))

        with self.assertRaises(ValueError) as ctx_q:
            ot(
                torch.randn(1, 4, 16), torch.randn(1, 3, 16),
                torch.ones(1, 4), torch.zeros(1, 3),
                torch.ones(1, 4) * 0.5, torch.zeros(1, 3),
                sample_ids=["EMPTY_Q_77"],
            )
        self.assertIn("EMPTY_Q_77", str(ctx_q.exception))

        # Single-frame, two-frame, full-video, tail-touching, tiny mass + random padding
        scorer = IntervalEvidenceScorer(ablate_smooth_sqrt=False)
        iou_loss_fn = ExpectedIntervalIoULoss()
        B, Lv, Lq = 4, 10, 5
        v_lens = torch.tensor([1, 2, 6, 10])
        q_lens = torch.tensor([1, 2, 4, 5])
        v_mask = convert_length_to_mask(v_lens, max_len=Lv)
        q_mask = convert_length_to_mask(q_lens, max_len=Lq)

        v_a = torch.randn(B, Lv, 16, requires_grad=True)
        q_a = torch.randn(B, Lq, 16, requires_grad=True)
        fg_a = torch.sigmoid(torch.randn(B, Lv)) * v_mask
        wa_a = torch.softmax(torch.randn(B, Lq).masked_fill(q_mask == 0, -1e9), dim=-1) * q_mask

        # Corrupt padded positions with huge random values in copy b
        v_b = v_a.detach().clone()
        q_b = q_a.detach().clone()
        for i in range(B):
            if v_lens[i] < Lv:
                v_b[i, v_lens[i] :] = torch.randn(Lv - v_lens[i], 16) * 100.0
            if q_lens[i] < Lq:
                q_b[i, q_lens[i] :] = torch.randn(Lq - q_lens[i], 16) * 100.0
        v_b.requires_grad_(True)
        q_b.requires_grad_(True)

        out_a = ot(v_a, q_a, v_mask, q_mask, fg_a, wa_a)
        out_b = ot(v_b, q_b, v_mask, q_mask, fg_a, wa_a)
        self.assertLess((out_a["T"] - out_b["T"]).abs().max().item(), 1e-6)
        self.assertLess((out_a["d"] - out_b["d"]).abs().max().item(), 1e-6)

        ev_a = scorer(out_a["T"], out_a["c"], out_a["m"], v_mask)
        loss = ev_a["R"].sum() + ev_a["E"].sum()
        loss.backward()
        self.assertTrue(torch.isfinite(v_a.grad).all().item())
        self.assertTrue(torch.isfinite(q_a.grad).all().item())

        # Tiny match mass (near zero) gradient finiteness
        T_tiny = torch.full((1, 4, 2), 1e-12, requires_grad=True)
        c_tiny = torch.tensor([[0.5, 0.5]])
        ev_tiny = scorer(T_tiny, c_tiny, T_tiny.sum(dim=-1), torch.ones(1, 4))
        (ev_tiny["E"].sum() + ev_tiny["R"].sum()).backward()
        self.assertTrue(torch.isfinite(T_tiny.grad).all().item())

        # Packed BiLSTM padding isolation
        rnn = DynamicRNN(dim=16, bidirectional=True)
        rnn.eval()
        x1 = torch.randn(2, 8, 16)
        x2 = x1.clone()
        m = convert_length_to_mask(torch.tensor([3, 6]), max_len=8)
        x2[0, 3:] = 999.0
        x2[1, 6:] = -999.0
        y1 = rnn(x1, m)
        y2 = rnn(x2, m)
        self.assertLess((y1[0, :3] - y2[0, :3]).abs().max().item(), 1e-6)
        self.assertLess((y1[1, :6] - y2[1, :6]).abs().max().item(), 1e-6)

        # Illegal spans must never be chosen by extract_joint_span_v2
        L_loc = torch.full((2, Lv, Lv), 100.0)
        L_loc[:, 0, 0] = 1.0  # valid single frame [1, 1]
        s_idx, e_idx = RaTSG.extract_joint_span_v2(L_loc, ev_a["span_mask"][:2], refuse_mask=None)
        for i in range(2):
            self.assertGreaterEqual(s_idx[i].item(), 1)
            self.assertLessEqual(s_idx[i].item(), e_idx[i].item())
            self.assertLessEqual(e_idx[i].item(), v_lens[i].item())

        # ExpectedIntervalIoULoss on single-frame, full-video, tail-touching
        loc_logits = torch.randn(3, Lv, Lv, requires_grad=True)
        vm3 = convert_length_to_mask(torch.tensor([1, 5, 8]), max_len=Lv)
        sm3 = scorer(out_a["T"][:3], out_a["c"][:3], out_a["m"][:3], vm3)["span_mask"]
        ls3 = torch.tensor([1, 1, 4])
        le3 = torch.tensor([1, 5, 8])
        l_iou = iou_loss_fn(loc_logits, sm3, ls3, le3)
        l_iou.backward()
        self.assertTrue(torch.isfinite(l_iou).item())
        self.assertTrue(torch.isfinite(loc_logits.grad).all().item())

        # No valid perturbations on single-frame/full-video GT -> RaTSG v2 train forward/backward stays finite
        cfg = _make_v2_configs(variant="O3")
        model = RaTSG(cfg, word_vectors=None)
        model.train()
        w4 = torch.randint(1, 50, (4, 5))
        c4 = torch.randint(1, 20, (4, 5, 6))
        vf4 = torch.randn(4, 6, 1024)
        vl4 = torch.tensor([1, 2, 5, 6])
        vm4 = convert_length_to_mask(vl4, max_len=6)
        qm4 = torch.ones(4, 5)
        s_pos = torch.tensor([1, 1, 1, 3], dtype=torch.long)
        e_pos = torch.tensor([1, 2, 5, 6], dtype=torch.long)
        s_lab = torch.cat([s_pos, torch.zeros(4, dtype=torch.long)], dim=0)
        e_lab = torch.cat([e_pos, torch.zeros(4, dtype=torch.long)], dim=0)
        f_lab = torch.cat([torch.zeros(4), torch.ones(4)], dim=0)
        h_lab = torch.zeros(4, 6)
        for idx in range(4):
            h_lab[idx, s_pos[idx] - 1 : e_pos[idx]] = 1.0
        loss_d = model(
            w4, c4, vf4, vm4, qm4,
            loc_starts=s_lab, loc_ends=e_lab, f_labels=f_lab, h_labels=h_lab,
            is_train=True, ot_scale=1.0,
        )
        tot = sum(loss_d[k] for k in ("ce_loss", "bf_loss", "rel_loss", "iou_loss", "rank_loss", "support_loss", "pair_loss"))
        self.assertTrue(torch.isfinite(tot).item())
        tot.backward()
        for p in model.parameters():
            if p.grad is not None:
                self.assertTrue(torch.isfinite(p.grad).all().item())

        # BalancedForegroundBCELoss on no-BG (all-FG) positive + negative frames
        bf_fn = BalancedForegroundBCELoss()
        pos_l = torch.tensor([[2.0, 2.0, 0.0, 0.0]], requires_grad=True)
        pos_h = torch.tensor([[1.0, 1.0, 0.0, 0.0]])
        pos_vm = torch.tensor([[1.0, 1.0, 0.0, 0.0]])  # no BG frames!
        neg_l = torch.tensor([[-2.0, -2.0, 0.0, 0.0]], requires_grad=True)
        neg_vm = torch.tensor([[1.0, 1.0, 0.0, 0.0]])
        bf_val = bf_fn(pos_l, pos_h, pos_vm, neg_l, neg_vm)
        self.assertTrue(torch.isfinite(bf_val).item())
        bf_val.backward()
        self.assertTrue(torch.isfinite(pos_l.grad).all().item())
        self.assertTrue(torch.isfinite(neg_l.grad).all().item())

    # ------------------------------------------------------------------
    # Checklist 5: Prefix-Sum vs FP64, Index Round-Trip, Token-0,
    # Stop-Grad, Zero Proj, Calibrator & GDD_E2 v1 Compatibility
    # ------------------------------------------------------------------
    def test_05_prefix_sum_token0_stopgrad_zeroproj_and_v1_compat(self):
        # 5a. Prefix sum vs direct FP64 summation
        torch.manual_seed(11)
        Lv, Lq = 16, 6
        v_len = 11
        v_mask = convert_length_to_mask(torch.tensor([v_len]), max_len=Lv)
        raw_T = torch.rand(1, Lv, Lq) * v_mask.unsqueeze(-1)
        c = torch.softmax(torch.randn(1, Lq), dim=-1)
        T = raw_T / (raw_T.sum(dim=1, keepdim=True) + 0.5) * c.unsqueeze(1)
        m = T.sum(dim=-1)
        scorer = IntervalEvidenceScorer(ablate_smooth_sqrt=True)
        ev = scorer(T, c, m, v_mask)
        C_ref, B_ref, E_ref, CV_ref, R_ref = _direct_fp64_interval_scores(T[0], c[0], m[0], v_len)
        self.assertLess((ev["C"][0, :v_len, :v_len].cpu().double() - C_ref).abs().max().item(), 1e-5)
        self.assertLess((ev["E"][0, :v_len, :v_len].cpu().double() - E_ref).abs().max().item(), 1e-5)
        self.assertLess((ev["R"][0, :v_len, :v_len].cpu().double() - R_ref).abs().max().item(), 1e-5)
        self.assertLess(abs(ev["C_V"][0].item() - CV_ref.item()), 1e-5)

        # 5b. Zero residual projections after init + stop-gradient paths + token-0 isolation
        cfg = _make_v2_configs(variant="O3")
        model = RaTSG(cfg, word_vectors=None)
        self.assertEqual(model.gdd_ot_v2.ot_v_proj.weight.abs().max().item(), 0.0)
        self.assertEqual(model.gdd_ot_v2.ot_q_proj.weight.abs().max().item(), 0.0)

        # Verify stop-grad through kappa (to fg_prob), c (to word_alpha in mixed_sg), and P_base (in E_video)
        ot = model.gdd_ot_v2
        fg_p = torch.rand(2, 8, requires_grad=True)
        wa = torch.softmax(torch.randn(2, 4), dim=-1).detach().requires_grad_(True)
        v_in = torch.randn(2, 8, 128, requires_grad=True)
        q_in = torch.randn(2, 4, 128, requires_grad=True)
        vm = torch.ones(2, 8)
        qm = torch.ones(2, 4)
        ot_res = ot(v_in, q_in, vm, qm, fg_p, wa)
        (ot_res["T"].sum() + ot_res["kappa"].sum()).backward()
        self.assertIsNone(fg_p.grad)
        self.assertIsNone(wa.grad)
        self.assertIsNotNone(v_in.grad)
        self.assertIsNotNone(q_in.grad)

        # Verify E_video blocks gradient to L_base while keeping gradient to E
        model.train()
        word_ids = torch.randint(1, 50, (2, 6))
        char_ids = torch.randint(1, 20, (2, 6, 8))
        vfeats = torch.randn(2, 10, 1024)
        vm2 = convert_length_to_mask(torch.tensor([6, 10]), max_len=10)
        qm2 = torch.ones(2, 6)
        out = model(word_ids, char_ids, vfeats, vm2, qm2, return_v2_stats=True)
        out["L_base"].retain_grad()
        out["E_mat"].retain_grad()
        out["E_video"].sum().backward(retain_graph=True)
        self.assertIsNone(out["L_base"].grad)
        self.assertIsNotNone(out["E_mat"].grad)
        self.assertGreater(out["E_mat"].grad.abs().sum().item(), 0.0)
        # Check exact ell_0 definition against start_logits / end_logits
        sl, el = out["start_logits"], out["end_logits"]
        for i, vl_i in enumerate([6, 10]):
            expected_ell0 = 0.5 * (
                (sl[i, 0] - torch.logsumexp(sl[i, 1 : 1 + vl_i], dim=0))
                + (el[i, 0] - torch.logsumexp(el[i, 1 : 1 + vl_i], dim=0))
            )
            self.assertLess(abs(out["ell_0"][i].item() - expected_ell0.item()), 1e-5)

        # 5b2. sample_negative_indices_v2 false-negative exclusion & overlap down-weighting
        recs_neg = [
            {"vid": "V0", "words": ["dog", "jumps", "fence"]},
            {"vid": "V1", "words": ["cat", "sleeps", "sofa"]},
            {"vid": "V2", "words": ["dog", "runs", "park"]},
        ]
        known_pos = {"dog jumps fence": {"V0", "V2"}}
        neg_idx_v2, pw_v2, neg_stats = sample_negative_indices_v2(
            recs_neg,
            raw_vfeats=torch.randn(3, 4, 16),
            v_mask=torch.ones(3, 4),
            known_pos_vids_by_query=known_pos,
            train_word_df={"dog": 1, "jumps": 1, "fence": 1, "cat": 1, "sleeps": 1, "sofa": 1, "runs": 1, "park": 1},
            total_train_queries=100,
        )
        # Sample 0 cannot match V0 (self) or V2 (known positive) -> must select idx 1 (V1)
        self.assertEqual(neg_idx_v2[0].item(), 1)
        self.assertTrue(torch.all((pw_v2 >= 0.0) & (pw_v2 <= 1.0)).item())

        # 5c. Offline group split + non-negative logistic calibrator + tie-breaking + 2x2 cross-eval
        syn_recs = []
        for g in range(10):
            vid = f"V{g}"
            syn_recs.append({
                "sample_id": f"val-{2*g}", "vid": vid, "sentence_id": f"{vid}-0000",
                "words": ["person", "sits", "down"], "noanswer": False,
                "s_time": 1.0, "e_time": 4.0, "duration": 10.0, "v_len": 10, "s_ind": 2, "e_ind": 4,
            })
            syn_recs.append({
                "sample_id": f"val-{2*g+1}", "vid": f"V{(g+1)%10}", "sentence_id": f"{vid}-1000",
                "words": ["person", "sits", "down"], "noanswer": True,
                "s_time": None, "e_time": None, "duration": 10.0, "v_len": 10, "s_ind": 0, "e_ind": 0,
            })
        split_m = build_val_group_split(syn_recs, cal_ratio=0.5, seed=12345)
        self.assertEqual(split_m["stats"]["split_pair_violations"], 0)
        # Non-negative logistic regression allows w_3 == 0 when feature is anti-correlated/uninformative
        rng = np.random.RandomState(0)
        X_cal = np.column_stack([
            np.where(np.arange(20) % 2 == 1, 2.0, -2.0),
            np.where(np.arange(20) % 2 == 1, 1.5, -1.5),
            rng.randn(20) * 0.01 + np.where(np.arange(20) % 2 == 1, -1.0, 1.0),
        ])
        y_cal = np.array([i % 2 for i in range(20)], dtype=np.float64)
        cal = fit_nonneg_logistic_calibrator(X_cal, y_cal, ["z_rel", "ell_0", "ell_support"])
        self.assertTrue(all(w >= 0.0 for w in cal["weights"]))
        self.assertEqual(cal["weights"][2], 0.0)
        self.assertTrue(cal["converged"])

        # Threshold tie-breaking closest to 0.5 + 2x2 cross-eval decomposition identity
        syn_cache_a = {
            "records": syn_recs[:4],
            "sample_ids": [r["sample_id"] for r in syn_recs[:4]],
            "vids": [r["vid"] for r in syn_recs[:4]],
            "sentence_ids": [r["sentence_id"] for r in syn_recs[:4]],
            "noanswer": np.array([0, 1, 0, 1], dtype=np.int64),
            "s_time": [1.0, None, 1.0, None],
            "e_time": [4.0, None, 4.0, None],
            "duration": np.array([10.0, 10.0, 10.0, 10.0]),
            "v_len": np.array([10, 10, 10, 10], dtype=np.int64),
            "gt_s_ind": np.array([2, 0, 2, 0], dtype=np.int64),
            "gt_e_ind": np.array([4, 0, 4, 0], dtype=np.int64),
            "z_rel": np.array([-2.0, 2.0, -2.0, 2.0]),
            "ell_0": np.array([-2.0, 2.0, -2.0, 2.0]),
            "s_rel": np.array([0.1, 0.9, 0.1, 0.9]),
            "s_max": np.array([0.1, 0.9, 0.1, 0.9]),
            "E_video": np.array([0.8, 0.2, 0.8, 0.2]),
            "C_V": np.array([0.8, 0.2, 0.8, 0.2]),
            "D": np.array([0.2, 0.8, 0.2, 0.8]),
            "overload_rate": np.zeros(4),
            "overload_mass": np.zeros(4),
            "transport_l1_shift": np.zeros(4),
            "posthoc_clamp_rate": np.zeros(4),
            "base_s_ind": np.array([2, 1, 3, 1], dtype=np.int64),
            "base_e_ind": np.array([5, 2, 5, 2], dtype=np.int64),
            "loc_s_ind": np.array([2, 1, 3, 1], dtype=np.int64),
            "loc_e_ind": np.array([5, 2, 5, 2], dtype=np.int64),
            "raw_refusal_score": np.array([0.05, 0.95, 0.05, 0.95]),
        }
        best_thr, _ = scan_thresholds_on_select(syn_cache_a, [0, 1, 2, 3])
        self.assertAlmostEqual(best_thr["threshold"], 0.5, places=4)
        syn_cache_b = dict(syn_cache_a)
        syn_cache_b["loc_s_ind"] = np.array([2, 1, 2, 1], dtype=np.int64)
        syn_cache_b["loc_e_ind"] = np.array([4, 2, 4, 2], dtype=np.int64)
        p_a = np.array([0.1, 0.4, 0.1, 0.9])
        p_b = np.array([0.1, 0.9, 0.1, 0.9])
        x22 = cross_evaluate_localization_refusal(syn_cache_a, p_a, 0.5, syn_cache_b, p_b, 0.5)
        dec = x22["decomposition"]["miou"]
        self.assertAlmostEqual(
            dec["total_delta"],
            dec["loc_delta"] + dec["ref_delta"] + dec["interaction_delta"],
            places=6,
        )
        self.assertGreater(dec["loc_delta"], 0.0)
        self.assertGreater(dec["ref_delta"], 0.0)

        # 5d. Real GDD_E2 v1 checkpoint fallback & compatibility
        e2_dir = os.path.join(REPO_ROOT, "checkpoints", "charades_rf", "GDD_E2_charades_RF_i3d_128", "model")
        if os.path.exists(os.path.join(e2_dir, "configs.json")):
            pre_cfg = load_json(os.path.join(e2_dir, "configs.json"))
            self.assertEqual(normalize_model_version(pre_cfg.get("model_version")), "v1")

    # ------------------------------------------------------------------
    # Checklist 6: Real bs=16 GPU Forward+Backward Smoke on Both Datasets
    # ------------------------------------------------------------------
    def test_06_real_bs16_gpu_smoke_both_datasets(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available for GPU smoke test")

        gpu_id = os.environ.get("GDD_TEST_GPU", "0")
        device = torch.device(f"cuda:{gpu_id}")

        specs = [
            ("charades_RF", 1024, "charades_sta_val2.0.json", "charades_sta_test2.0.json"),
            ("activitynet_RF", 500, "activitynet_val2.0.json", "activitynet_test2.0.json"),
        ]
        for task, vdim, val_name, test_name in specs:
            ds_args = SimpleNamespace(
                save_dir=os.path.join(REPO_ROOT, "datasets"),
                task=task,
                fv="i3d",
                max_pos_len=128,
                max_desc_len=50,
                val_name=val_name,
                test_name=test_name,
                suffix=None,
            )
            dataset = gen_or_load_dataset(ds_args)
            ds_name = task.split("_")[0]
            feat_root = os.path.join(REPO_ROOT, "data", "features", ds_name, "i3d")
            sample_recs = dataset["train_set"][:16]
            vfeats_dict = {}
            for rec in sample_recs:
                vid = rec["vid"]
                if vid not in vfeats_dict:
                    arr = np.load(os.path.join(feat_root, f"{vid}.npy"))
                    vfeats_dict[vid] = visual_feature_sampling(arr, max_num_clips=128)

            cfg = _make_v2_configs(
                task=task,
                video_feature_dim=vdim,
                word_size=dataset["n_words"],
                char_size=dataset["n_chars"],
                variant="O3",
            )
            cfg.batch_size = 16
            loader = get_train_loader(dataset=sample_recs, video_features=vfeats_dict, configs=cfg)
            batch = next(iter(loader))
            records, vfeats, vfeat_lens, word_ids, char_ids, s_labels, e_labels, f_labels, h_labels = batch

            model = RaTSG(configs=cfg, word_vectors=dataset["word_vector"]).to(device)
            model.train()

            # Parameter counts
            total_params = sum(p.numel() for p in model.parameters())
            trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            frozen_params = total_params - trainable_params

            vfeats = vfeats.to(device)
            vfeat_lens = vfeat_lens.to(device)
            word_ids = word_ids.to(device)
            char_ids = char_ids.to(device)
            s_labels = s_labels.to(device)
            e_labels = e_labels.to(device)
            f_labels = f_labels.to(device)
            h_labels = h_labels.to(device)
            q_mask = (word_ids != 0).float().to(device)
            v_mask = convert_length_to_mask(vfeat_lens, max_len=128).to(device)

            neg_idx, pair_weights, _ = sample_negative_indices_v2(
                records, raw_vfeats=vfeats, v_mask=v_mask
            )

            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()

            loss_dict = model(
                word_ids, char_ids, vfeats, v_mask, q_mask,
                loc_starts=s_labels, loc_ends=e_labels, f_labels=f_labels, h_labels=h_labels,
                is_train=True, ot_scale=1.0, neg_idx=neg_idx, pair_weights=pair_weights,
            )

            grad_norms = {}
            loss_weights = {
                "ce_loss": cfg.lambda_ce,
                "bf_loss": cfg.beta,
                "rel_loss": cfg.gama,
                "iou_loss": cfg.lambda_iou,
                "rank_loss": cfg.lambda_rank,
                "support_loss": cfg.lambda_support,
                "pair_loss": cfg.lambda_pair,
            }
            shared_params = [p for p in model.parameters() if p.requires_grad]
            for lname, w in loss_weights.items():
                lval = loss_dict[lname]
                self.assertTrue(torch.isfinite(lval).item(), f"{task} {lname} is not finite")
                if w > 0.0 and lval.requires_grad:
                    grads = torch.autograd.grad(w * lval, shared_params, retain_graph=True, allow_unused=True)
                    sq = sum(g.detach().pow(2).sum().item() for g in grads if g is not None)
                    grad_norms[lname] = float(np.sqrt(sq))
                else:
                    grad_norms[lname] = 0.0

            total_loss = sum(loss_weights[k] * loss_dict[k] for k in loss_weights)
            model.zero_grad()
            total_loss.backward()
            torch.cuda.synchronize(device)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            peak_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)

            for p in model.parameters():
                if p.grad is not None:
                    self.assertTrue(torch.isfinite(p.grad).all().item(), f"{task} non-finite gradient")

            print(
                f"\n[GPU Smoke {task}] bs=16 | peak_mem={peak_mb:.1f} MB | step_time={dt_ms:.1f} ms | "
                f"params(total/train/frozen)={total_params}/{trainable_params}/{frozen_params} | "
                f"grad_norms={ {k: round(v, 4) for k, v in grad_norms.items()} }",
                flush=True,
            )


if __name__ == "__main__":
    unittest.main()
