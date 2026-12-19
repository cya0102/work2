import os
import sys
import argparse
import random
import torch
import torch.nn as nn
from tqdm import tqdm

from model.model import RaTSG, build_optimizer_and_scheduler, normalize_model_version
from model.gdd_ot import sample_negative_indices_v2
from util.data_util import load_video_features, save_json, load_json
from util.data_gen_light import gen_or_load_dataset
from util.data_loader_light_t7 import get_train_loader, get_test_loader
from util.runner_utils_light_t7 import (
    set_th_config, convert_length_to_mask, filter_checkpoints, get_last_checkpoint,
    model_eval, build_val_group_split, collect_v2_eval_outputs,
    evaluate_v2_epoch_with_split, format_v2_report,
    save_calibrator_bundle, load_calibrator_bundle
)
from torch.utils.tensorboard import SummaryWriter


def _str_to_bool(v):
    if isinstance(v, bool):
        return v
    s = str(v).strip().lower()
    if s in ("yes", "true", "t", "y", "1"):
        return True
    if s in ("no", "false", "f", "n", "0"):
        return False
    raise argparse.ArgumentTypeError(f"Boolean value expected, got {v!r}")


V2_COMMON_DEFAULTS = {
    "init_lr": 2e-3,
    "warmup_proportion": 0.05,
    "clip_norm": 1.0,
    "neg_sample_mode": "derangement",
    "gama": 3.0,
    "beta": 4.0,
    "aca_sigmas": "1",
    "ot_eps": 0.10,
    "sinkhorn_iters": 12,
    "ot_rho": 0.3,
    "use_signal_ln": True,
}

V2_VARIANT_PRESETS = {
    "B1": {
        "use_ot_v2": False,
        "ot_mode": "none",
        "capacity_mode": "adaptive",
        "joint_span_decode": False,
        "balanced_bf_loss": False,
        "bilstm_decoder": False,
        "calibrator_mode": "none",
        "uot_lambda": 0.0,
        "ot_loc_beta": 0.0,
        "lambda_iou": 0.0,
        "lambda_rank": 0.0,
        "lambda_support": 0.0,
        "lambda_pair": 0.0,
    },
    "B2": {
        "use_ot_v2": False,
        "ot_mode": "none",
        "capacity_mode": "adaptive",
        "joint_span_decode": True,
        "balanced_bf_loss": True,
        "bilstm_decoder": True,
        "calibrator_mode": "two_way",
        "uot_lambda": 0.0,
        "ot_loc_beta": 0.0,
        "lambda_iou": 0.5,
        "lambda_rank": 0.0,
        "lambda_support": 0.0,
        "lambda_pair": 0.0,
    },
    "A1": {
        "use_ot_v2": True,
        "ot_mode": "independent",
        "capacity_mode": "adaptive",
        "joint_span_decode": True,
        "balanced_bf_loss": True,
        "bilstm_decoder": True,
        "calibrator_mode": "two_way",
        "uot_lambda": 0.0,
        "ot_loc_beta": 0.5,
        "lambda_iou": 0.5,
        "lambda_rank": 1.0,
        "lambda_support": 0.25,
        "lambda_pair": 0.5,
    },
    "A2": {
        "use_ot_v2": True,
        "ot_mode": "static_bias",
        "capacity_mode": "adaptive",
        "joint_span_decode": True,
        "balanced_bf_loss": True,
        "bilstm_decoder": True,
        "calibrator_mode": "two_way",
        "uot_lambda": 0.0,
        "ot_loc_beta": 0.5,
        "lambda_iou": 0.5,
        "lambda_rank": 1.0,
        "lambda_support": 0.25,
        "lambda_pair": 0.5,
    },
    "A3": {
        "use_ot_v2": True,
        "ot_mode": "posthoc_penalty",
        "capacity_mode": "adaptive",
        "joint_span_decode": True,
        "balanced_bf_loss": True,
        "bilstm_decoder": True,
        "calibrator_mode": "two_way",
        "uot_lambda": 0.0,
        "ot_loc_beta": 0.5,
        "lambda_iou": 0.5,
        "lambda_rank": 1.0,
        "lambda_support": 0.25,
        "lambda_pair": 0.5,
    },
    "O1": {
        "use_ot_v2": True,
        "ot_mode": "dynamic_ot",
        "capacity_mode": "uniform",
        "joint_span_decode": True,
        "balanced_bf_loss": True,
        "bilstm_decoder": True,
        "calibrator_mode": "two_way",
        "uot_lambda": 0.4,
        "ot_loc_beta": 0.5,
        "lambda_iou": 0.5,
        "lambda_rank": 1.0,
        "lambda_support": 0.25,
        "lambda_pair": 0.5,
    },
    "O2": {
        "use_ot_v2": True,
        "ot_mode": "dynamic_ot",
        "capacity_mode": "adaptive",
        "joint_span_decode": True,
        "balanced_bf_loss": True,
        "bilstm_decoder": True,
        "calibrator_mode": "two_way",
        "uot_lambda": 0.4,
        "ot_loc_beta": 0.5,
        "lambda_iou": 0.5,
        "lambda_rank": 1.0,
        "lambda_support": 0.25,
        "lambda_pair": 0.5,
    },
    "O3": {
        "use_ot_v2": True,
        "ot_mode": "dynamic_ot",
        "capacity_mode": "adaptive",
        "joint_span_decode": True,
        "balanced_bf_loss": True,
        "bilstm_decoder": True,
        "calibrator_mode": "three_way",
        "uot_lambda": 0.4,
        "ot_loc_beta": 0.5,
        "lambda_iou": 0.5,
        "lambda_rank": 1.0,
        "lambda_support": 0.25,
        "lambda_pair": 0.5,
    },
    "custom": {
        "use_ot_v2": True,
        "ot_mode": "dynamic_ot",
        "capacity_mode": "adaptive",
        "joint_span_decode": True,
        "balanced_bf_loss": True,
        "bilstm_decoder": True,
        "calibrator_mode": "three_way",
        "uot_lambda": 0.4,
        "ot_loc_beta": 0.5,
        "lambda_iou": 0.5,
        "lambda_rank": 1.0,
        "lambda_support": 0.25,
        "lambda_pair": 0.5,
    },
}


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument('--save_dir', type=str, default='datasets', help='path to save processed dataset')
    parser.add_argument('--task', type=str, default='charades_RF', help='[charades_RF,activitynet_RF] task')
    parser.add_argument('--fv', type=str, default='i3d', help='[i3d] for visual features')
    parser.add_argument('--max_pos_len', type=int, default=128, help='maximal position sequence length allowed')
    parser.add_argument('--max_desc_len', type=int, default=50, help='maximal sentence length allowed')

    parser.add_argument("--word_size", type=int, default=None, help="number of words")
    parser.add_argument("--char_size", type=int, default=None, help="number of characters")
    parser.add_argument("--word_dim", type=int, default=300, help="word embedding dimension")
    parser.add_argument("--video_feature_dim", type=int, default=1024, help="video feature input dimension")
    parser.add_argument("--char_dim", type=int, default=50, help="character dimension")
    parser.add_argument("--dim", type=int, default=128, help="hidden size")
    parser.add_argument("--intermediate_size", type=int, default=256, help="intermediate_size")
    parser.add_argument("--n_heads", type=int, default=8, help="num_attention_heads")
    parser.add_argument("--input_drop_rate", type=float, default=0.1, help="dropout rate")
    parser.add_argument("--drop_rate", type=float, default=0.2, help="dropout rate")
    parser.add_argument("--num_hidden_layers", type=int, default=4, help="num_hidden_layers")
    parser.add_argument('--hidden_act', type=str, default='gelu', help='')
    parser.add_argument("--initializer_range", type=float, default=0.02, help="initializer_range")

    parser.add_argument("--gama", type=float, default=10.0, help="gama for bce loss(relation loss)")
    parser.add_argument("--beta", type=float, default=10.0, help="beta for bf-loss(fore loss)")

    # Module 1 (GDD-OT v1) parameters & ablation switches
    parser.add_argument("--tau_ot", type=float, default=0.5, help="temperature scaling for native cosine similarity S")
    parser.add_argument("--ot_rho", type=float, default=0.3, help="quantile/mean ratio rho for adaptive dustbin threshold z")
    parser.add_argument("--ot_eps", type=float, default=0.2, help="entropy regularization epsilon in Log-Sinkhorn")
    parser.add_argument("--sinkhorn_iters", type=int, default=5, help="number of Log-domain Sinkhorn iterations")
    parser.add_argument("--aca_sigmas", type=str, default="1,2,4", help="comma-separated Gaussian smoothing sigmas or 'none'")
    parser.add_argument("--mu_ot", type=float, default=0.3, help="foreground-background transport margin mu_ot")
    parser.add_argument("--tau_nce", type=float, default=0.07, help="temperature tau_nce for foreground-text InfoNCE")
    parser.add_argument("--neg_sim_thresh", type=float, default=0.5, help="centered GloVe cosine threshold for clean_glove mode")
    parser.add_argument("--lambda_ot", type=float, default=1.0, help="loss weight lambda_ot for L_dustbin")
    parser.add_argument("--lambda_fg", type=float, default=0.5, help="loss weight lambda_fg for L_fg-NCE")

    parser.add_argument("--neg_sample_mode", type=str, default="derangement", choices=["derangement", "cyclic", "clean_glove"],
                        help="negative sampling strategy: derangement (E1-E4), cyclic (baseline), clean_glove (old M1)")
    parser.add_argument("--ot_marginal_mode", type=str, default="modal_symmetric", choices=["modal_symmetric", "length_coupled"],
                        help="OT marginal distribution: modal_symmetric (E2-E4) or length_coupled (old M1)")
    parser.add_argument("--ot_dustbin_mass", type=float, default=1.0, help="dustbin mass ratio gamma for modal_symmetric marginals")
    parser.add_argument("--ot_pool_mode", type=str, default="residual_mod", choices=["residual_mod", "replace"],
                        help="pooling fusion: residual_mod (E3-E4, keeps FusionModule) or replace (old M1)")
    parser.add_argument("--inject_ot_stats", action="store_true", help="inject [s_fg_cos, m_dust_bar, m_unmatched_q_bar] into signal_gennerator (259d)")
    parser.add_argument("--dustbin_gate", action="store_true", help="gate fg_video_feat by (1 - m_dust_bar)")
    parser.add_argument("--nce_proj_head", action="store_true", help="use decoupled linear projection head for L_fg-NCE & s_fg_cos (E4)")

    # GDD-OT v2 switches & hyperparameters
    parser.add_argument("--model_version", type=str, default="v1", choices=["v1", "v2", "v3"],
                        help="model version switch: v1 (legacy E1-E4) or v2 (v3 normalized to v2)")
    parser.add_argument("--v2_variant", type=str, default="custom",
                        choices=["custom", "B1", "B2", "A1", "A2", "A3", "O1", "O2", "O3"],
                        help="v2 preset variant mapping Section 6.1 control matrix")
    parser.add_argument("--bilstm_decoder", nargs="?", const=True, default=None, type=_str_to_bool,
                        help="enable packed bidirectional LSTM(64) boundary decoder")
    parser.add_argument("--use_signal_ln", nargs="?", const=True, default=None, type=_str_to_bool,
                        help="apply LayerNorm before score_metrics only")
    parser.add_argument("--use_ot_v2", nargs="?", const=True, default=None, type=_str_to_bool,
                        help="enable SoftCapacityOTv2 & IntervalEvidenceScorer branch")
    parser.add_argument("--ot_mode", type=str, default=None,
                        choices=["none", "independent", "static_bias", "posthoc_penalty", "dynamic_ot"],
                        help="v2 OT solver control mode")
    parser.add_argument("--capacity_mode", type=str, default=None, choices=["adaptive", "uniform"],
                        help="v2 visual soft capacity mode")
    parser.add_argument("--joint_span_decode", nargs="?", const=True, default=None, type=_str_to_bool,
                        help="enable joint upper-triangular span logits decoding")
    parser.add_argument("--balanced_bf_loss", nargs="?", const=True, default=None, type=_str_to_bool,
                        help="enable BalancedForegroundBCELoss")
    parser.add_argument("--calibrator_mode", type=str, default=None, choices=["none", "two_way", "three_way"],
                        help="v2 offline refusal calibrator mode")
    parser.add_argument("--query_weight_mode", type=str, default="mixed_sg",
                        choices=["mixed_sg", "uniform", "mixed_grad"],
                        help="query token weight mode c_j")
    parser.add_argument("--query_uniform_ratio", type=float, default=0.5, help="uniform mixing ratio alpha for query weights")
    parser.add_argument("--ot_loc_beta", type=float, default=0.5, help="initial residual weight beta_ot in [0, ot_loc_beta_max]")
    parser.add_argument("--ot_loc_beta_max", type=float, default=4.0, help="upper clamp for ot_loc_beta")
    parser.add_argument("--uot_lambda", type=float, default=0.4, help="row update coefficient rho for SoftCapacityOTv2")
    parser.add_argument("--capacity_floor", type=float, default=0.2, help="minimum uniform capacity floor delta")
    parser.add_argument("--capacity_scale", type=float, default=1.5, help="soft capacity scale gamma_c")
    parser.add_argument("--static_bias_eta", type=float, default=1.0, help="A2 static foreground bias strength eta")
    parser.add_argument("--posthoc_penalty_eta", type=float, default=1.0, help="A3 posthoc overload penalty strength eta")
    parser.add_argument("--lambda_ce", type=float, default=1.0, help="loss weight for boundary CE")
    parser.add_argument("--lambda_iou", type=float, default=0.5, help="loss weight for ExpectedIntervalIoULoss")
    parser.add_argument("--lambda_rank", type=float, default=1.0, help="loss weight for candidate perturbation ranking loss")
    parser.add_argument("--lambda_support", type=float, default=0.25, help="loss weight for GT semantic support hinge loss")
    parser.add_argument("--lambda_pair", type=float, default=0.5, help="loss weight for same-query pos/neg pair hinge loss")
    parser.add_argument("--rank_margin", type=float, default=0.2, help="margin mu for L_rank")
    parser.add_argument("--support_margin", type=float, default=0.4, help="margin mu_c for L_support")
    parser.add_argument("--pair_margin", type=float, default=0.15, help="margin mu_p for L_pair")
    parser.add_argument("--smooth_eps", type=float, default=1e-12, help="smooth sqrt epsilon_s")
    parser.add_argument("--freeze_backbone", nargs="?", const=True, default=False, type=_str_to_bool,
                        help="freeze backbone and train only ot_v_proj/ot_q_proj, dustbin_bias, ot_loc_beta")
    parser.add_argument("--init_from_ckpt", type=str, default=None, help="initialize v2 model from checkpoint path or dir (e.g. B2)")
    parser.add_argument("--ablate_semantic_cov", nargs="?", const=True, default=False, type=_str_to_bool,
                        help="ablate semantic coverage C(I) -> M_I")
    parser.add_argument("--ablate_temporal_cov", nargs="?", const=True, default=False, type=_str_to_bool,
                        help="ablate temporal coverage B(I) -> 1")
    parser.add_argument("--ablate_loc_residual", nargs="?", const=True, default=False, type=_str_to_bool,
                        help="ablate localization residual R(I) in L_loc")
    parser.add_argument("--ablate_rank_loss", nargs="?", const=True, default=False, type=_str_to_bool,
                        help="ablate L_rank")
    parser.add_argument("--ablate_pair_loss", nargs="?", const=True, default=False, type=_str_to_bool,
                        help="ablate L_pair")
    parser.add_argument("--ablate_smooth_sqrt", nargs="?", const=True, default=False, type=_str_to_bool,
                        help="ablate smooth sqrt epsilon_s")

    parser.add_argument("--threshold", type=float, default=0.6, help="threshold for case discrimination")
    parser.add_argument("--gpu_idx", type=str, default="0", help="GPU index")
    parser.add_argument("--seed", type=int, default=12345, help="random seed")
    parser.add_argument("--mode", type=str, default="train", help="[train | test]")
    parser.add_argument("--epochs", type=int, default=100, help="number of epochs")
    parser.add_argument("--batch_size", type=int, default=16, help="batch size")
    parser.add_argument("--num_train_steps", type=int, default=None, help="number of training steps")
    parser.add_argument("--init_lr", type=float, default=0.0001, help="initial learning rate")
    parser.add_argument("--low_lr", type=float, default=0.01, help="initial learning rate")
    parser.add_argument("--clip_norm", type=float, default=1.0, help="gradient clip norm")
    parser.add_argument("--warmup_proportion", type=float, default=0.0, help="warmup proportion")
    parser.add_argument("--period", type=int, default=100, help="training loss print period")
    parser.add_argument('--model_dir', type=str, default='checkpoints', help='path to save trained model weights')
    parser.add_argument('--model_name', type=str, default='RaTSG_GDD', help='model name')
    parser.add_argument('--suffix', type=str, default=None, help='set to the last `_xxx` in ckpt repo to eval results')
    parser.add_argument('--test_name', type=str, default='newcharades_sta_test.json', help='test_file name')
    parser.add_argument('--val_name', type=str, default='newcharades_sta_test.json', help='val_file name')
    parser.add_argument('--pretrain', type=str, default=None, help='pretrain checkpoint dir')
    parser.add_argument('--train_nums_rate', type=float, default=1., help='train datasets rate')
    return parser


def get_explicit_cli_args(parser, argv=None):
    if argv is None:
        argv = sys.argv[1:]
    opt_to_dest = {}
    for action in parser._actions:
        for opt in action.option_strings:
            opt_to_dest[opt] = action.dest
    explicit = set()
    for tok in argv:
        if not tok.startswith("-"):
            continue
        opt = tok.split("=", 1)[0]
        if opt in opt_to_dest:
            explicit.add(opt_to_dest[opt])
    return explicit


def resolve_v2_configs(configs, explicit_args=None):
    configs.model_version = normalize_model_version(getattr(configs, "model_version", "v1"))
    if configs.model_version == "v1":
        return configs

    explicit = set(explicit_args or ())
    for k, v in V2_COMMON_DEFAULTS.items():
        if k not in explicit or getattr(configs, k, None) is None:
            setattr(configs, k, v)

    variant = str(getattr(configs, "v2_variant", "custom"))
    if variant not in V2_VARIANT_PRESETS:
        raise ValueError(f"Unsupported v2_variant: {variant}")
    preset = V2_VARIANT_PRESETS[variant]
    for k, v in preset.items():
        if k not in explicit or getattr(configs, k, None) is None:
            setattr(configs, k, v)

    if not bool(getattr(configs, "use_ot_v2", True)):
        if "ot_mode" not in explicit:
            configs.ot_mode = "none"
    if bool(getattr(configs, "ablate_rank_loss", False)) and "lambda_rank" not in explicit:
        configs.lambda_rank = 0.0
    if bool(getattr(configs, "ablate_pair_loss", False)) and "lambda_pair" not in explicit:
        configs.lambda_pair = 0.0
    return configs


def resolve_v2_base_dir(base_dir, model_version):
    if normalize_model_version(model_version) != "v2":
        return base_dir
    norm = os.path.normpath(base_dir)
    if norm == "checkpoints":
        return "checkpoints_v2"
    prefix = "checkpoints" + os.sep
    if norm.startswith(prefix):
        return os.path.join("checkpoints_v2", norm[len(prefix):])
    return base_dir


def build_train_only_tables(train_dataset):
    """严格仅从 train_set 构建已知正例映射与训练词频表（零 val/test 泄漏）。"""
    known_pos_vids_by_query = {}
    known_pos_spans = {}
    train_word_df = {}
    total_train_queries = 0

    for rec in train_dataset:
        if rec.get("noanswer", False):
            continue
        vid = str(rec.get("vid", ""))
        words_raw = rec.get("words") or []
        norm_tokens = [str(w).strip().lower() for w in words_raw if str(w).strip()]
        q_key = " ".join(norm_tokens)

        if vid and q_key:
            known_pos_vids_by_query.setdefault(q_key, set()).add(vid)

        s_ind = int(rec.get("s_ind", 0))
        e_ind = int(rec.get("e_ind", 0))
        if vid and s_ind >= 1 and e_ind >= s_ind:
            span_key = (vid, tuple(words_raw))
            known_pos_spans.setdefault(span_key, []).append((s_ind, e_ind))

        total_train_queries += 1
        seen_toks = set()
        for tok in norm_tokens:
            if any(ch.isalnum() for ch in tok):
                seen_toks.add(tok)
        for tok in seen_toks:
            train_word_df[tok] = train_word_df.get(tok, 0) + 1

    return known_pos_vids_by_query, known_pos_spans, train_word_df, total_train_queries


def compute_ot_curriculum_scale(global_step, num_train_steps, freeze_backbone, use_ot_v2):
    if not use_ot_v2:
        return 0.0
    if freeze_backbone:
        return 1.0
    progress = float(global_step) / float(max(1, num_train_steps))
    if progress <= 0.10:
        return 0.0
    if progress < 0.30:
        return (progress - 0.10) / 0.20
    return 1.0


def _flat_grad_vector(loss_term, params):
    if not params or not torch.is_tensor(loss_term) or not loss_term.requires_grad:
        return None
    grads = torch.autograd.grad(loss_term, params, retain_graph=True, allow_unused=True)
    vecs = [
        g.detach().reshape(-1).float() if g is not None else torch.zeros_like(p, dtype=torch.float32).reshape(-1)
        for g, p in zip(grads, params)
    ]
    if not vecs:
        return None
    return torch.cat(vecs, dim=0)


def _cosine_angle(va, vb):
    if va is None or vb is None:
        return None
    na = va.norm().item()
    nb = vb.norm().item()
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(torch.dot(va, vb).item() / (na * nb))


def log_gradient_diagnostics(tbwriter, global_step, model, weighted_terms):
    enc_params = [p for p in model.feature_encoder.parameters() if p.requires_grad]
    proj_params = []
    if model.gdd_ot_v2 is not None:
        proj_params = [
            p for p in (
                list(model.gdd_ot_v2.ot_v_proj.parameters()) + list(model.gdd_ot_v2.ot_q_proj.parameters())
            ) if p.requires_grad
        ]

    enc_vecs = {}
    proj_vecs = {}
    for name, term in weighted_terms:
        v_enc = _flat_grad_vector(term, enc_params)
        if v_enc is not None:
            enc_vecs[name] = v_enc
            tbwriter.add_scalar(f'Train_grad_enc_norm/{name}', float(v_enc.norm().item()), global_step)
        v_proj = _flat_grad_vector(term, proj_params)
        if v_proj is not None:
            proj_vecs[name] = v_proj
            tbwriter.add_scalar(f'Train_grad_proj_norm/{name}', float(v_proj.norm().item()), global_step)

    if "ce" in enc_vecs:
        for other in ("bf", "rel", "iou", "rank", "support", "pair"):
            if other in enc_vecs:
                ang = _cosine_angle(enc_vecs["ce"], enc_vecs[other])
                if ang is not None:
                    tbwriter.add_scalar(f'Train_grad_enc_cos/ce_vs_{other}', ang, global_step)
        ot_parts = [enc_vecs[k] for k in ("rank", "support", "pair") if k in enc_vecs]
        if ot_parts:
            ot_sum = sum(ot_parts)
            ang = _cosine_angle(enc_vecs["ce"], ot_sum)
            if ang is not None:
                tbwriter.add_scalar('Train_grad_enc_cos/ce_vs_ot_total', ang, global_step)

    if "iou" in proj_vecs:
        for other in ("rank", "support", "pair"):
            if other in proj_vecs:
                ang = _cosine_angle(proj_vecs["iou"], proj_vecs[other])
                if ang is not None:
                    tbwriter.add_scalar(f'Train_grad_proj_cos/iou_vs_{other}', ang, global_step)
    if "rank" in proj_vecs and "pair" in proj_vecs:
        ang = _cosine_angle(proj_vecs["rank"], proj_vecs["pair"])
        if ang is not None:
            tbwriter.add_scalar('Train_grad_proj_cos/rank_vs_pair', ang, global_step)


def _load_init_ckpt(model, ckpt_spec, device):
    ckpt_path = ckpt_spec
    if os.path.isdir(ckpt_path):
        if os.path.isdir(os.path.join(ckpt_path, "model")):
            ckpt_path = os.path.join(ckpt_path, "model")
        ckpt_path = get_last_checkpoint(ckpt_path, suffix='t7')
    state = torch.load(ckpt_path, map_location=device)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"[init_from_ckpt] loaded {ckpt_path} | missing={len(missing)} | unexpected={len(unexpected)}", flush=True)
    return missing, unexpected


def main():
    parser = build_parser()
    explicit_cli = get_explicit_cli_args(parser)
    configs = parser.parse_args()
    configs = resolve_v2_configs(configs, explicit_args=explicit_cli)

    torch.set_num_threads(1)
    set_th_config(configs.seed)

    dataset = gen_or_load_dataset(configs)
    configs.char_size = dataset['n_chars']
    configs.word_size = dataset['n_words']

    dataset_name = configs.task.split("_")[0]
    visual_features = load_video_features(os.path.join('data', 'features', dataset_name, configs.fv), configs.max_pos_len)
    train_dataset = (
        dataset['train_set']
        if configs.train_nums_rate == 1.
        else random.sample(dataset['train_set'], int(len(dataset['train_set']) * configs.train_nums_rate))
    )

    train_loader = get_train_loader(dataset=train_dataset, video_features=visual_features, configs=configs)
    val_loader = get_test_loader(dataset=dataset['val_set'], video_features=visual_features, configs=configs)
    test_loader = get_test_loader(dataset=dataset['test_set'], video_features=visual_features, configs=configs)

    configs.num_train_steps = len(train_loader) * configs.epochs
    num_train_batches = len(train_loader)
    print(num_train_batches)

    cuda_str = 'cuda' if configs.gpu_idx is None else 'cuda:{}'.format(configs.gpu_idx)
    device = torch.device(cuda_str if torch.cuda.is_available() else 'cpu')

    run_tag = '_'.join([configs.model_name, configs.task, configs.fv, str(configs.max_pos_len)])
    if configs.suffix is not None:
        run_tag = run_tag + '_' + configs.suffix

    base_model_dir = resolve_v2_base_dir(configs.model_dir, configs.model_version)
    home_dir = os.path.join(base_model_dir, run_tag)
    model_dir = os.path.join(home_dir, "model")

    if configs.mode.lower() == 'train':
        tb_root = 'tensorboard_v2' if configs.model_version == 'v2' else 'tensorboard'
        tbwriter = SummaryWriter(os.path.join(tb_root, run_tag))
        if not os.path.exists(model_dir):
            os.makedirs(model_dir)
        eval_period = num_train_batches
        print(eval_period)

        configs_to_save = dict(vars(configs))
        configs_to_save["resolved_model_dir"] = base_model_dir
        save_json(configs_to_save, os.path.join(model_dir, 'configs.json'), sort_keys=True, save_pretty=True)

        model = RaTSG(configs=configs, word_vectors=dataset['word_vector']).to(device)
        if configs.model_version == "v2" and configs.init_from_ckpt is not None:
            _load_init_ckpt(model, configs.init_from_ckpt, device)
            if configs.freeze_backbone:
                model.apply_freeze_backbone()
        elif configs.pretrain is not None:
            filename = get_last_checkpoint(configs.pretrain, suffix='t7')
            model.load_state_dict(torch.load(filename, map_location=device), strict=False)

        optimizer, scheduler = build_optimizer_and_scheduler(model, configs=configs)
        score_writer = open(os.path.join(model_dir, "eval_results.txt"), mode="w", encoding="utf-8")

        if configs.model_version == "v1":
            best_score = 0.0
            print('start training...', flush=True)
            global_step = 0
            for epoch in range(configs.epochs):
                model.train()
                for data in tqdm(train_loader, total=num_train_batches, desc='Epoch %3d / %3d' % (epoch + 1, configs.epochs)):
                    global_step += 1
                    records, vfeats, vfeat_lens, word_ids, char_ids, s_labels, e_labels, f_labels, h_labels = data
                    vfeats, vfeat_lens = vfeats.to(device), vfeat_lens.to(device)
                    word_ids, char_ids = word_ids.to(device), char_ids.to(device)
                    s_labels, e_labels, f_labels, h_labels = (
                        s_labels.to(device), e_labels.to(device), f_labels.to(device), h_labels.to(device)
                    )

                    query_mask = (torch.zeros_like(word_ids) != word_ids).float().to(device)
                    video_mask = convert_length_to_mask(vfeat_lens, max_len=configs.max_pos_len).to(device)

                    ce_loss, bce_loss, bf_loss, dustbin_loss, fg_nce_loss = model(
                        word_ids, char_ids, vfeats, video_mask, query_mask,
                        s_labels, e_labels, f_labels, h_labels, is_train=True
                    )
                    tbwriter.add_scalar('Train_l/boundary_loss', ce_loss.item(), global_step)
                    tbwriter.add_scalar('Train_l/relation_loss', bce_loss.item(), global_step)
                    tbwriter.add_scalar('Train_l/fore_loss', bf_loss.item(), global_step)
                    tbwriter.add_scalar('Train_l/dustbin_ot_loss', dustbin_loss.item(), global_step)
                    tbwriter.add_scalar('Train_l/fg_nce_loss', fg_nce_loss.item(), global_step)
                    tbwriter.add_scalar('Train_l/dustbin_bias', model.gdd_ot.dustbin_bias.item(), global_step)
                    if model.ot_mod_alpha is not None:
                        tbwriter.add_scalar('Train_l/ot_mod_alpha', model.ot_mod_alpha.item(), global_step)

                    total_loss = (
                        ce_loss
                        + configs.gama * bce_loss
                        + configs.beta * bf_loss
                        + configs.lambda_ot * dustbin_loss
                        + configs.lambda_fg * fg_nce_loss
                    )
                    tbwriter.add_scalar('Train_l/loss Total', total_loss.item(), global_step)

                    optimizer.zero_grad()
                    total_loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), configs.clip_norm)
                    optimizer.step()
                    scheduler.step()

                    if global_step % eval_period == 0 or global_step % num_train_batches == 0:
                        model.eval()
                        r1i3_ans, r1i5_ans, r1i7_ans, mi_ans, mi_accs, score_str, health = model_eval(
                            model=model, data_loader=val_loader, device=device,
                            max_pos_len=configs.max_pos_len, threshold=configs.threshold,
                            mode='val', epoch=epoch + 1, global_step=global_step, return_health=True
                        )

                        print(
                            '\nEpoch: %2d | Step: %5d | r1i3: %.2f | r1i5: %.2f | r1i7: %.2f | mIoU: %.2f | acc: %.2f (Has: %.2f, No: %.2f)'
                            % (epoch + 1, global_step, r1i3_ans, r1i5_ans, r1i7_ans, mi_ans, mi_accs, health["acc_has"], health["acc_no"]),
                            flush=True
                        )
                        print(
                            '  [Health] PosOnly-mIoU: %.2f | AUROC(comb/srel/smax/dust/cos): %.4f/%.4f/%.4f/%.4f/%.4f | m_dust(Pos/Neg): %.3f/%.3f | b_z: %.3f'
                            % (
                                health["pos_only_miou"], health["auc_comb"], health["auc_srel"], health["auc_smax"],
                                health["auc_dust"], health["auc_cos"], health["pos_dust"], health["neg_dust"],
                                model.gdd_ot.dustbin_bias.item()
                            ),
                            flush=True
                        )

                        tbwriter.add_scalar('Test/miou', mi_ans, global_step)
                        tbwriter.add_scalar('Test/acc', mi_accs, global_step)
                        for hk, hv in health.items():
                            tbwriter.add_scalar(f'Val_health/{hk}', hv, global_step)

                        score_writer.write(score_str)
                        score_writer.flush()

                        if mi_ans >= best_score:
                            best_score = mi_ans
                            torch.save(model.state_dict(), os.path.join(model_dir, '{}_{}.t7'.format(configs.model_name, global_step)))
                            filter_checkpoints(model_dir, suffix='t7', max_to_keep=3)

                        model.train()
        else:
            known_pos_vids_by_query, known_pos_spans, train_word_df, total_train_queries = build_train_only_tables(train_dataset)
            split_manifest = build_val_group_split(dataset['val_set'], cal_ratio=0.5, seed=configs.seed)
            total_params = sum(p.numel() for p in model.parameters())
            trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(
                f"[v2 train] variant={configs.v2_variant} ot_mode={model.ot_mode} bilstm={model.bilstm_decoder} "
                f"freeze_backbone={configs.freeze_backbone} params(total={total_params:,}, trainable={trainable_params:,})",
                flush=True
            )

            best_key = None
            clip_count = 0
            print('start v2 training...', flush=True)
            global_step = 0
            for epoch in range(configs.epochs):
                model.train()
                for data in tqdm(train_loader, total=num_train_batches, desc='Epoch %3d / %3d' % (epoch + 1, configs.epochs)):
                    global_step += 1
                    records, vfeats, vfeat_lens, word_ids, char_ids, s_labels, e_labels, f_labels, h_labels = data
                    vfeats, vfeat_lens = vfeats.to(device), vfeat_lens.to(device)
                    word_ids, char_ids = word_ids.to(device), char_ids.to(device)
                    s_labels, e_labels, f_labels, h_labels = (
                        s_labels.to(device), e_labels.to(device), f_labels.to(device), h_labels.to(device)
                    )

                    query_mask = (torch.zeros_like(word_ids) != word_ids).float().to(device)
                    video_mask = convert_length_to_mask(vfeat_lens, max_len=configs.max_pos_len).to(device)

                    ot_scale = compute_ot_curriculum_scale(
                        global_step=global_step,
                        num_train_steps=configs.num_train_steps,
                        freeze_backbone=configs.freeze_backbone,
                        use_ot_v2=model.use_ot_v2,
                    )

                    neg_idx, pair_weights, neg_stats = sample_negative_indices_v2(
                        records=records,
                        raw_vfeats=vfeats,
                        v_mask=video_mask,
                        known_pos_vids_by_query=known_pos_vids_by_query,
                        train_word_df=train_word_df,
                        total_train_queries=total_train_queries,
                    )
                    batch_known_spans = [
                        known_pos_spans.get((str(r.get("vid", "")), tuple(r.get("words", []))))
                        for r in records
                    ]

                    losses = model(
                        word_ids, char_ids, vfeats, video_mask, query_mask,
                        s_labels, e_labels, f_labels, h_labels,
                        is_train=True,
                        ot_scale=ot_scale,
                        neg_idx=neg_idx,
                        pair_weights=pair_weights,
                        known_pos_spans=batch_known_spans,
                        records=records,
                    )

                    weighted_terms = [
                        ("ce", model.lambda_ce * losses["ce_loss"]),
                        ("bf", model.lambda_bf * losses["bf_loss"]),
                        ("rel", model.lambda_rel * losses["rel_loss"]),
                        ("iou", model.lambda_iou * losses["iou_loss"]),
                        ("rank", ot_scale * model.lambda_rank * losses["rank_loss"]),
                        ("support", ot_scale * model.lambda_support * losses["support_loss"]),
                        ("pair", ot_scale * model.lambda_pair * losses["pair_loss"]),
                    ]
                    total_loss = sum(val for _, val in weighted_terms)

                    tbwriter.add_scalar('Train_l/ce_loss', losses["ce_loss"].item(), global_step)
                    tbwriter.add_scalar('Train_l/bf_loss', losses["bf_loss"].item(), global_step)
                    tbwriter.add_scalar('Train_l/rel_loss', losses["rel_loss"].item(), global_step)
                    tbwriter.add_scalar('Train_l/iou_loss', losses["iou_loss"].item(), global_step)
                    tbwriter.add_scalar('Train_l/rank_loss', losses["rank_loss"].item(), global_step)
                    tbwriter.add_scalar('Train_l/support_loss', losses["support_loss"].item(), global_step)
                    tbwriter.add_scalar('Train_l/pair_loss', losses["pair_loss"].item(), global_step)
                    tbwriter.add_scalar('Train_l/loss_Total', total_loss.item(), global_step)
                    tbwriter.add_scalar('Train_v2/ot_scale', ot_scale, global_step)
                    if model.ot_loc_beta is not None:
                        tbwriter.add_scalar('Train_v2/ot_loc_beta', model.ot_loc_beta.clamp(0.0, getattr(model, "ot_loc_beta_max", 4.0)).item(), global_step)
                    if model.gdd_ot_v2 is not None:
                        tbwriter.add_scalar('Train_v2/dustbin_bias', model.gdd_ot_v2.dustbin_bias.item(), global_step)
                    if neg_stats is not None:
                        tbwriter.add_scalar('Train_v2/neg_overlap_hit_rate', neg_stats["overlap_hit_rate"], global_step)
                        tbwriter.add_scalar('Train_v2/neg_mean_pair_weight', neg_stats["mean_pair_weight"], global_step)

                    if global_step == 1 or global_step % configs.period == 0:
                        log_gradient_diagnostics(tbwriter, global_step, model, weighted_terms)

                    optimizer.zero_grad()
                    if total_loss.requires_grad:
                        total_loss.backward()
                        grad_norm = nn.utils.clip_grad_norm_(model.parameters(), configs.clip_norm)
                        if float(grad_norm) > configs.clip_norm:
                            clip_count += 1
                    optimizer.step()
                    if model.ot_loc_beta is not None:
                        with torch.no_grad():
                            model.ot_loc_beta.data.clamp_(0.0, getattr(model, "ot_loc_beta_max", 4.0))
                    scheduler.step()
                    tbwriter.add_scalar('Train_v2/grad_clip_rate', float(clip_count) / float(global_step), global_step)

                    if global_step % eval_period == 0 or global_step % num_train_batches == 0:
                        model.eval()
                        cache = collect_v2_eval_outputs(
                            model=model,
                            data_loader=val_loader,
                            device=device,
                            max_pos_len=configs.max_pos_len,
                            mode='val',
                            compute_stress_tests=False,
                            known_pos_spans=known_pos_spans,
                        )
                        select_eval, best_thr_row, cals = evaluate_v2_epoch_with_split(
                            cache, split_manifest, calibrator_mode=configs.calibrator_mode
                        )
                        sel_score = float(select_eval["diagnostics"]["joint"]["selection_score"])
                        best_t_b = float(best_thr_row["threshold"])
                        score_str = format_v2_report(
                            select_eval, epoch=epoch + 1, global_step=global_step, tag=f"v2-{configs.v2_variant}"
                        )
                        print("\n" + score_str, flush=True)

                        tbwriter.add_scalar('Val_v2/selection_score', sel_score, global_step)
                        tbwriter.add_scalar('Val_v2/miou', select_eval["miou"], global_step)
                        tbwriter.add_scalar('Val_v2/acc', select_eval["acc"], global_step)
                        tbwriter.add_scalar('Val_v2/t_B', best_t_b, global_step)
                        tbwriter.add_scalar('Val_v2/pos_only_miou', select_eval["health"]["pos_only_miou"], global_step)

                        score_writer.write(score_str)
                        score_writer.flush()

                        cand_key = (-round(sel_score, 9), epoch + 1, global_step, abs(best_t_b - 0.5), best_t_b)
                        if best_key is None or cand_key < best_key:
                            best_key = cand_key
                            ckpt_path = os.path.join(model_dir, '{}_{}.t7'.format(configs.model_name, global_step))
                            torch.save(model.state_dict(), ckpt_path)
                            filter_checkpoints(model_dir, suffix='t7', max_to_keep=3)
                            bundle = {
                                "model_version": "v2",
                                "model_tag": run_tag,
                                "ckpt_path": ckpt_path,
                                "ckpt_epoch": int(epoch + 1),
                                "ckpt_step": int(global_step),
                                "calibrator_mode": configs.calibrator_mode,
                                "t_B": best_t_b,
                                "selection_score": sel_score,
                                "select_metrics": best_thr_row,
                                "calibrators": {
                                    "two_way": cals["two_way"],
                                    "three_way": cals["three_way"],
                                } if cals is not None else {},
                                "split_manifest": {
                                    "seed": split_manifest["seed"],
                                    "cal_ratio": split_manifest["cal_ratio"],
                                    "n_folds": split_manifest["n_folds"],
                                    "cal_indices": split_manifest["cal_indices"],
                                    "select_indices": split_manifest["select_indices"],
                                    "stats": split_manifest["stats"],
                                },
                                "configs": dict(vars(configs)),
                            }
                            save_calibrator_bundle(os.path.join(model_dir, "calibrator_bundle.json"), bundle)

                        model.train()

        score_writer.close()
        tbwriter.close()

    elif configs.mode.lower() == 'test':
        if not os.path.exists(model_dir):
            fallback_dir = os.path.join(configs.model_dir, run_tag, "model")
            if os.path.exists(fallback_dir):
                model_dir = fallback_dir
            else:
                raise ValueError('No pre-trained weights exist')
        print(model_dir)
        pre_configs = load_json(os.path.join(model_dir, "configs.json"))
        has_version_key = ("model_version" in pre_configs) and (pre_configs["model_version"] is not None)
        if not has_version_key:
            pre_configs["model_version"] = "v1"
        else:
            pre_configs["model_version"] = normalize_model_version(pre_configs["model_version"])

        cli_mode, cli_thr, cli_gpu, cli_bs = configs.mode, configs.threshold, configs.gpu_idx, configs.batch_size
        cli_cal_mode = configs.calibrator_mode if "calibrator_mode" in explicit_cli else None
        cli_variant = configs.v2_variant if "v2_variant" in explicit_cli else None

        parser.set_defaults(**pre_configs)
        configs = parser.parse_args()
        configs.mode, configs.threshold, configs.gpu_idx, configs.batch_size = cli_mode, cli_thr, cli_gpu, cli_bs
        if not has_version_key:
            configs.model_version = "v1"
        else:
            configs.model_version = normalize_model_version(pre_configs["model_version"])

        if configs.model_version == "v1":
            model = RaTSG(configs=configs, word_vectors=dataset['word_vector']).to(device)
            filename = get_last_checkpoint(model_dir, suffix='t7')
            model.load_state_dict(torch.load(filename, map_location=device))

            model.eval()
            r1i3_ans, r1i5_ans, r1i7_ans, mi_ans, mi_accs, score_str, health = model_eval(
                model=model, data_loader=test_loader, device=device, max_pos_len=configs.max_pos_len,
                threshold=configs.threshold, mode='test', epoch=None, global_step=None, return_health=True
            )

            print("\n" + "\x1b[1;31m" + "Rank@1, IoU_ans=0.3:\t{:.2f}".format(r1i3_ans) + "\x1b[0m", flush=True)
            print("\x1b[1;31m" + "Rank@1, IoU_ans=0.5:\t{:.2f}".format(r1i5_ans) + "\x1b[0m", flush=True)
            print("\x1b[1;31m" + "Rank@1, IoU_ans=0.7:\t{:.2f}".format(r1i7_ans) + "\x1b[0m", flush=True)
            print("\x1b[1;31m" + "{}:\t{:.2f}".format("mean IoU_ans".ljust(15), mi_ans) + "\x1b[0m", flush=True)
            print("\x1b[1;31m" + "acc:\t{:.2f} (Has: {:.2f}, No: {:.2f})".format(mi_accs, health["acc_has"], health["acc_no"]) + "\x1b[0m", flush=True)
            print(score_str, flush=True)
        else:
            if cli_cal_mode is not None:
                configs.calibrator_mode = cli_cal_mode
            elif cli_variant == "O3":
                configs.calibrator_mode = "three_way"
            elif cli_variant in V2_VARIANT_PRESETS:
                configs.calibrator_mode = V2_VARIANT_PRESETS[cli_variant]["calibrator_mode"]

            model = RaTSG(configs=configs, word_vectors=dataset['word_vector']).to(device)
            filename = get_last_checkpoint(model_dir, suffix='t7')
            model.load_state_dict(torch.load(filename, map_location=device))
            model.eval()

            bundle_path = os.path.join(model_dir, "calibrator_bundle.json")
            bundle = load_calibrator_bundle(bundle_path) if os.path.exists(bundle_path) else None
            if "threshold" in explicit_cli:
                eval_thr = configs.threshold
            elif bundle is not None:
                eval_thr = float(bundle.get("t_B", configs.threshold))
            else:
                eval_thr = configs.threshold

            _, known_pos_spans, train_word_df, total_train_queries = build_train_only_tables(train_dataset)
            r1i3_ans, r1i5_ans, r1i7_ans, mi_ans, mi_accs, score_str, health, diagnostics = model_eval(
                model=model,
                data_loader=test_loader,
                device=device,
                max_pos_len=configs.max_pos_len,
                threshold=eval_thr,
                mode='test',
                epoch=bundle.get("ckpt_epoch") if bundle else None,
                global_step=bundle.get("ckpt_step") if bundle else None,
                return_health=True,
                model_version="v2",
                calibrator_bundle=bundle,
                calibrator_mode=configs.calibrator_mode,
                return_diagnostics=True,
                compute_stress_tests=True,
                train_word_df=train_word_df,
                total_train_queries=total_train_queries,
                known_pos_spans=known_pos_spans,
            )

            print("\n" + "\x1b[1;31m" + "Rank@1, IoU_ans=0.3:\t{:.2f}".format(r1i3_ans) + "\x1b[0m", flush=True)
            print("\x1b[1;31m" + "Rank@1, IoU_ans=0.5:\t{:.2f}".format(r1i5_ans) + "\x1b[0m", flush=True)
            print("\x1b[1;31m" + "Rank@1, IoU_ans=0.7:\t{:.2f}".format(r1i7_ans) + "\x1b[0m", flush=True)
            print("\x1b[1;31m" + "{}:\t{:.2f}".format("mean IoU_ans".ljust(15), mi_ans) + "\x1b[0m", flush=True)
            print("\x1b[1;31m" + "acc:\t{:.2f} (Has: {:.2f}, No: {:.2f})".format(mi_accs, health["acc_has"], health["acc_no"]) + "\x1b[0m", flush=True)
            print(score_str, flush=True)


if __name__ == "__main__":
    main()
