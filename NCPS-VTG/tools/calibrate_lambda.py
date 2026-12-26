import argparse
import contextlib
import json
import math
import os
import sys
from datetime import datetime, timezone

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import nncore
import numpy as np
import torch
from nncore.dataset import build_dataset
from nncore.engine import set_random_seed
from nncore.nn import build_model
from nncore.parallel import DataContainer, collate
from torch.utils.data import DataLoader

import datasets  # noqa: F401
import models  # noqa: F401

LAMBDA_GRID = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5]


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


def _grad_l2_norm(loss_tensor, params, retain_graph=True):
    params = [p for p in params if p.requires_grad]
    if len(params) == 0 or loss_tensor is None or not loss_tensor.requires_grad:
        return 0.0
    grads = torch.autograd.grad(
        loss_tensor, params, retain_graph=retain_graph, allow_unused=True
    )
    sq_sum = 0.0
    for g in grads:
        if g is not None:
            sq_sum += float(g.detach().float().pow(2).sum().item())
    return math.sqrt(sq_sum)


def _snap_to_grid(val, grid=LAMBDA_GRID):
    return float(min(grid, key=lambda g: abs(math.log(max(g, 1e-12)) - math.log(max(val, 1e-12)))))


def _resolve_raw_peak_loss(output, model):
    """Return (loss_peak_raw_at_lambda_1, detected_weight)."""
    if 'loss_peak_raw' in output and torch.is_tensor(output['loss_peak_raw']):
        return output['loss_peak_raw'], 1.0

    loss_peak = output.get('loss_peak', None)
    if loss_peak is None:
        return None, None

    diag = getattr(getattr(model, 'loss', None), 'last_peak_diag', None) or {}
    w = diag.get('loss_weight', None)
    if w is not None and float(w) > 0.0:
        w = float(w)
        raw_ref = diag.get('loss_raw', None)
        weighted_ref = diag.get('loss_weighted', None)
        cur_val = float(loss_peak.detach().float().item())
        # Check if output['loss_peak'] is already weighted
        if weighted_ref is not None and abs(cur_val - float(weighted_ref)) <= 1e-5 * max(1.0, abs(cur_val)):
            return loss_peak / w, w
        if raw_ref is not None and abs(cur_val - float(raw_ref)) <= 1e-5 * max(1.0, abs(cur_val)):
            return loss_peak, 1.0
        # Default assumption: output['loss_peak'] is weighted by w
        return loss_peak / w, w

    return loss_peak, 1.0


def _module_params(model, attr_name):
    mod = getattr(model, attr_name, None)
    if mod is None:
        return []
    return [p for p in mod.parameters() if p.requires_grad]


def _run_pass(model, batches, device, use_amp, pass_name):
    records = []
    coord_leak_max = 0.0

    for b_idx, batch_cpu in batches:
        data = _prepare_batch(batch_cpu, device)
        vids = [lbl.get('vid', '') for lbl in data['label']] if isinstance(data.get('label'), list) else []

        model.zero_grad(set_to_none=True)
        if use_amp and device.type == 'cuda':
            ctx = torch.autocast('cuda', dtype=torch.float16, enabled=True)
        elif device.type == 'cuda':
            ctx = torch.autocast('cuda', enabled=False)
        else:
            ctx = contextlib.nullcontext()

        with ctx:
            output = model(data, mode='train')

        loss_cls = output.get('loss_cls', None)
        loss_peak_raw, peak_w = _resolve_raw_peak_loss(output, model)
        if loss_cls is None:
            raise KeyError(f'[{pass_name}] output missing `loss_cls`. Keys: {list(output.keys())}')
        if loss_peak_raw is None:
            raise KeyError(f'[{pass_name}] output missing `loss_peak`. Keys: {list(output.keys())}')

        cls_head_p = _module_params(model, 'class_head')
        coord_head_p = _module_params(model, 'coord_head')
        pyramid_p = _module_params(model, 'pyramid')
        adapter_p = _module_params(model, 'adapter')

        g_cls_head = _grad_l2_norm(loss_cls, cls_head_p, retain_graph=True)
        g_cls_pyr = _grad_l2_norm(loss_cls, pyramid_p, retain_graph=True)
        g_cls_adp = _grad_l2_norm(loss_cls, adapter_p, retain_graph=True)

        g_peak_head = _grad_l2_norm(loss_peak_raw, cls_head_p, retain_graph=True)
        g_peak_coord = _grad_l2_norm(loss_peak_raw, coord_head_p, retain_graph=True)
        g_peak_pyr = _grad_l2_norm(loss_peak_raw, pyramid_p, retain_graph=True)
        g_peak_adp = _grad_l2_norm(loss_peak_raw, adapter_p, retain_graph=False)

        coord_leak_max = max(coord_leak_max, g_peak_coord)
        ratio = (g_peak_head / g_cls_head) if g_cls_head > 0.0 else None
        inv_ratio = (g_cls_head / g_peak_head) if g_peak_head > 0.0 else None

        records.append({
            'batch_idx': int(b_idx),
            'n_samples': len(vids),
            'vids': vids,
            'loss_cls': float(loss_cls.detach().float().item()),
            'loss_peak_raw': float(loss_peak_raw.detach().float().item()),
            'detected_loss_peak_weight': peak_w,
            'grad_class_head_cls': g_cls_head,
            'grad_class_head_peak_raw': g_peak_head,
            'grad_coord_head_peak_raw': g_peak_coord,
            'grad_pyramid_cls': g_cls_pyr,
            'grad_pyramid_peak_raw': g_peak_pyr,
            'grad_adapter_cls': g_cls_adp,
            'grad_adapter_peak_raw': g_peak_adp,
            'ratio_peak_over_cls': ratio,
            'ratio_cls_over_peak': inv_ratio,
        })

    inv_vals = [r['ratio_cls_over_peak'] for r in records if r['ratio_cls_over_peak'] is not None and math.isfinite(r['ratio_cls_over_peak'])]
    r_vals = [r['ratio_peak_over_cls'] for r in records if r['ratio_peak_over_cls'] is not None and math.isfinite(r['ratio_peak_over_cls'])]

    summary = {
        'pass': pass_name,
        'num_batches': len(records),
        'coord_head_peak_grad_max': coord_leak_max,
        'coord_head_zero_verified': bool(coord_leak_max == 0.0),
        'ratio_peak_over_cls': {
            'mean': float(np.mean(r_vals)) if r_vals else None,
            'median': float(np.median(r_vals)) if r_vals else None,
            'p90': float(np.percentile(r_vals, 90)) if r_vals else None,
        },
        'ratio_cls_over_peak': {
            'mean': float(np.mean(inv_vals)) if inv_vals else None,
            'median': float(np.median(inv_vals)) if inv_vals else None,
            'p90': float(np.percentile(inv_vals, 90)) if inv_vals else None,
        },
        'batches': records,
    }
    if inv_vals:
        med_inv = float(np.median(inv_vals))
        raw_15 = 0.15 * med_inv
        raw_175 = 0.175 * med_inv
        raw_20 = 0.20 * med_inv
        summary['recommendation'] = {
            'target_fraction_range': [0.15, 0.20],
            'raw_lambda_at_15pct': raw_15,
            'raw_lambda_at_17_5pct': raw_175,
            'raw_lambda_at_20pct': raw_20,
            'snapped_lambda': _snap_to_grid(raw_175),
            'grid': LAMBDA_GRID,
        }
    else:
        summary['recommendation'] = None
    return summary


def parse_args():
    parser = argparse.ArgumentParser(description='Calibrate L_peak lambda via gradient norm ratios')
    parser.add_argument('--config', default='configs/charades/ncps_lpeak_ep35.py')
    parser.add_argument('--num_batches', type=int, default=16)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--out', required=True, help='output JSON path')
    parser.add_argument('--overwrite', action='store_true')
    return parser.parse_args()


def main():
    args = parse_args()
    out_path = os.path.abspath(args.out)
    if os.path.exists(out_path) and not args.overwrite:
        print(f'[ERROR] Refusing to overwrite existing output: {out_path}', file=sys.stderr)
        sys.exit(1)
    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)

    set_random_seed(args.seed, deterministic=True)
    use_cuda = torch.cuda.is_available()
    device = torch.device('cuda:0' if use_cuda else 'cpu')

    cfg = nncore.Config.from_file(args.config)
    train_cfg = cfg.data.train.copy()
    loader_cfg = train_cfg.pop('loader', {})
    dataset = build_dataset(train_cfg)

    gen = torch.Generator()
    gen.manual_seed(args.seed)
    data_loader = DataLoader(
        dataset,
        batch_size=int(loader_cfg.get('batch_size', 64)),
        shuffle=True,
        generator=gen,
        num_workers=0,
        collate_fn=lambda b: collate(b, samples_per_gpu=len(b)),
    )

    batches = []
    for i, batch in enumerate(data_loader):
        if i >= args.num_batches:
            break
        batches.append((i, batch))

    wrapped = build_model(cfg.model, dist=False)
    model = wrapped.module if hasattr(wrapped, 'module') else wrapped
    model.to(device)
    model.train()

    fp32_res = _run_pass(model, batches, device, use_amp=False, pass_name='fp32')
    if use_cuda:
        amp_res = _run_pass(model, batches, device, use_amp=True, pass_name='amp_fp16')
    else:
        amp_res = {'pass': 'amp_fp16', 'status': 'skipped_no_cuda'}

    primary = amp_res if (use_cuda and amp_res.get('recommendation') is not None) else fp32_res
    payload = {
        'timestamp': datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%fZ'),
        'config': os.path.abspath(args.config),
        'seed': int(args.seed),
        'num_batches': len(batches),
        'device': str(device),
        'recommended_lambda': primary['recommendation']['snapped_lambda'] if primary.get('recommendation') else None,
        'fp32': fp32_res,
        'amp_fp16': amp_res,
    }

    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print(f'[calibrate_lambda] Wrote {out_path}')
    print(
        f'  FP32: coord_zero={fp32_res["coord_head_zero_verified"]} '
        f'rec={fp32_res["recommendation"]["snapped_lambda"] if fp32_res.get("recommendation") else None}'
    )
    if use_cuda and 'coord_head_zero_verified' in amp_res:
        print(
            f'  AMP : coord_zero={amp_res["coord_head_zero_verified"]} '
            f'rec={amp_res["recommendation"]["snapped_lambda"] if amp_res.get("recommendation") else None}'
        )


if __name__ == '__main__':
    main()
