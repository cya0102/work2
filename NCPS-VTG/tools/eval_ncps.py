import argparse
import contextlib
import hashlib
import json
import os
import platform
import socket
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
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
from datasets.eval.openset_eval import (
    assign_video_folds,
    build_shared_word_proxy_mask,
    calibrate_fpr_threshold,
    compute_max_iou,
    eval_dev_tpr,
    eval_frozen_threshold,
    eval_oof_best_pair,
    eval_oof_fpr,
    eval_oof_tpr,
    safe_auroc,
)
from datasets.eval.utils import compute_temporal_iou_batch_cross


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def _collect_source_sha256s(repo_root, subdirs=('models', 'datasets', 'tools', 'configs')):
    out = {}
    root = Path(repo_root)
    for sub in subdirs:
        p = root / sub
        if not p.exists():
            continue
        for f in sorted(p.rglob('*.py')):
            out[str(f.relative_to(root))] = _sha256_file(f)
    return out


def _to_float(val):
    if val is None:
        return None
    if torch.is_tensor(val):
        return float(val.detach().cpu().item())
    if isinstance(val, np.generic):
        return float(val.item())
    return float(val)


def _to_int(val):
    if torch.is_tensor(val):
        return int(val.detach().cpu().item())
    return int(val)


def _to_np_spans(val):
    if val is None:
        return np.zeros((0, 2), dtype=np.float64)
    if torch.is_tensor(val):
        arr = val.detach().cpu().numpy().astype(np.float64)
    else:
        arr = np.asarray(val, dtype=np.float64)
    if arr.size == 0:
        return np.zeros((0, 2), dtype=np.float64)
    return arr.reshape(-1, arr.shape[-1])[:, :2]


def _max_cov_iou(cand_spans, gt_windows):
    if cand_spans.shape[0] == 0 or len(gt_windows) == 0:
        return 0.0
    g = np.asarray([w[:2] for w in gt_windows], dtype=np.float64)
    if not (np.isfinite(cand_spans).all() and np.isfinite(g).all()):
        return 0.0
    with np.errstate(divide='ignore', invalid='ignore'):
        iou_mat = compute_temporal_iou_batch_cross(cand_spans, g)[0]
    iou_mat = np.nan_to_num(iou_mat, nan=0.0, posinf=0.0, neginf=0.0)
    return float(np.max(iou_mat)) if iou_mat.size > 0 else 0.0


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
    out = {}
    for k, v in batch.items():
        out[k] = _unwrap_dc(v, device)
    return out


def _load_checkpoint_strict(model, ckpt_path):
    raw = torch.load(ckpt_path, map_location='cpu')
    if isinstance(raw, dict):
        if 'state_dict' in raw and isinstance(raw['state_dict'], dict):
            sd = raw['state_dict']
        elif 'model' in raw and isinstance(raw['model'], dict):
            sd = raw['model']
        else:
            sd = raw
    else:
        raise ValueError(f'Unsupported checkpoint format in {ckpt_path}: {type(raw)}')

    cleaned = {}
    for k, v in sd.items():
        nk = k[7:] if k.startswith('module.') else k
        cleaned[nk] = v
    model.load_state_dict(cleaned, strict=True)


def _compute_proxy_fpr_breakdown(scores, y, ious, folds, proxy_mask, alpha, strict_budget):
    """Compute FPR on shared-word negative subset vs other negative subset using identical accept masks."""
    out = {}
    neg_mask = y == 0
    shared_neg = neg_mask & proxy_mask
    other_neg = neg_mask & (~proxy_mask)

    def _subset_fpr(accept):
        return {
            'shared_neg_n': int(np.sum(shared_neg)),
            'shared_neg_acc': int(np.sum(accept & shared_neg)),
            'shared_neg_fpr': float(np.mean(accept[shared_neg])) if np.any(shared_neg) else None,
            'other_neg_n': int(np.sum(other_neg)),
            'other_neg_acc': int(np.sum(accept & other_neg)),
            'other_neg_fpr': float(np.mean(accept[other_neg])) if np.any(other_neg) else None,
        }

    # Reconstruct exact OOF@FPR accept mask
    oof_res = eval_oof_fpr(scores, y, ious, folds, alpha=alpha, strict_budget=strict_budget)
    if oof_res['status'] in ('ok', 'all_equal') and oof_res['fold_thresholds']:
        accept_oof = np.zeros(len(y), dtype=bool)
        for f_str, thr in oof_res['fold_thresholds'].items():
            fm = folds == int(f_str)
            accept_oof[fm] = scores[fm] >= float(thr)
        out[f'OOF@FPR{int(round(alpha * 100))}'] = _subset_fpr(accept_oof)
    else:
        out[f'OOF@FPR{int(round(alpha * 100))}'] = {'status': oof_res['status']}

    dev_res = eval_dev_tpr(scores, y, ious, target_tpr=0.80)
    if dev_res['status'] in ('ok', 'all_equal') and dev_res['threshold'] is not None:
        accept_dev = scores >= float(dev_res['threshold'])
        out['dev@TPR80'] = _subset_fpr(accept_dev)
    else:
        out['dev@TPR80'] = {'status': dev_res['status']}

    return out


def parse_args():
    parser = argparse.ArgumentParser(description='Unified FP32 NCPS-VTG evaluator')
    parser.add_argument('--config', required=True, help='config file path')
    parser.add_argument('--checkpoint', required=True, help='checkpoint file path')
    parser.add_argument('--out', required=True, help='output directory (refuses overwrite)')
    parser.add_argument('--split_path', default=None, help='optional override for cfg.data.val.label_path')
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--save_thresholds', default=None, help='optional path to save FPR thresholds JSON')
    parser.add_argument('--apply_thresholds', default=None, help='optional path to frozen thresholds JSON (Item 23)')
    parser.add_argument('--strict_budget', action='store_true')
    parser.add_argument('--alpha', type=float, default=0.15)
    parser.add_argument('--n_folds', type=int, default=5)
    parser.add_argument('--fold_seed', type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    out_dir = os.path.abspath(args.out)
    if os.path.exists(out_dir):
        print(f'[ERROR] Refusing to overwrite existing --out directory: {out_dir}', file=sys.stderr)
        sys.exit(1)
    os.makedirs(out_dir, exist_ok=False)

    # Strict FP32 settings
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    use_cuda = torch.cuda.is_available()
    device = torch.device('cuda:0' if use_cuda else 'cpu')
    autocast_ctx = (lambda: torch.autocast('cuda', enabled=False)) if use_cuda else contextlib.nullcontext

    cfg = nncore.Config.from_file(args.config)
    val_cfg = cfg.data.val.copy()
    loader_cfg = val_cfg.pop('loader', {})
    split_path = args.split_path if args.split_path is not None else val_cfg['label_path']
    val_cfg['label_path'] = split_path

    dataset = build_dataset(val_cfg)
    data_loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=int(loader_cfg.get('num_workers', 4)),
        pin_memory=use_cuda,
        collate_fn=lambda b: collate(b, samples_per_gpu=len(b)),
    )

    wrapped = build_model(cfg.model, dist=False)
    model = wrapped.module if hasattr(wrapped, 'module') else wrapped
    _load_checkpoint_strict(model, args.checkpoint)
    model.to(device)
    model.eval()

    raw_rows = []
    used_all_valid_fallback = False
    with torch.no_grad():
        for batch in data_loader:
            data = _prepare_batch(batch, device)
            with autocast_ctx():
                output = model(data, mode='eval')
            outs = output['_out']
            if isinstance(outs, dict):
                outs = [outs]
            elif not isinstance(outs, (list, tuple)):
                raise TypeError(f'Unexpected _out type: {type(outs)}')

            for blob in outs:
                lbl = blob['label']
                is_no_answer = bool(lbl.get('no_answer', False))
                y = 0 if is_no_answer else 1
                gt_windows = [] if y == 0 else lbl.get('relevant_windows', [])

                top50_np = _to_np_spans(blob.get('boundary'))[:50]
                if 'all_valid_boundary' in blob and blob['all_valid_boundary'] is not None:
                    all_valid_np = _to_np_spans(blob['all_valid_boundary'])
                else:
                    all_valid_np = top50_np
                    used_all_valid_fallback = True

                if 'top1_span' in blob and blob['top1_span'] is not None:
                    top1_span_raw = blob['top1_span']
                    if torch.is_tensor(top1_span_raw):
                        top1_span = [float(x) for x in top1_span_raw.detach().cpu().tolist()[:2]]
                    else:
                        top1_span = [float(x) for x in top1_span_raw[:2]]
                elif top50_np.shape[0] > 0:
                    top1_span = [float(top50_np[0, 0]), float(top50_np[0, 1])]
                else:
                    top1_span = [0.0, 0.0]

                if y == 0:
                    top1_iou = 0.0
                    all_cand_cov_05 = None
                    all_cand_cov_07 = None
                    top50_cov_05 = None
                    top50_cov_07 = None
                else:
                    top1_iou = compute_max_iou(top1_span, gt_windows)
                    all_max_iou = _max_cov_iou(all_valid_np, gt_windows)
                    top50_max_iou = _max_cov_iou(top50_np, gt_windows)
                    all_cand_cov_05 = int(all_max_iou >= 0.5)
                    all_cand_cov_07 = int(all_max_iou >= 0.7)
                    top50_cov_05 = int(top50_max_iou >= 0.5)
                    top50_cov_07 = int(top50_max_iou >= 0.7)

                g_logit = _to_float(blob.get('g_logit'))
                p_logit = _to_float(blob.get('p_logit'))
                gp_logit = _to_float(blob.get('gp_logit'))
                if g_logit is None and blob.get('relavent_score') is not None:
                    prob = min(max(_to_float(blob['relavent_score']), 1e-6), 1.0 - 1e-6)
                    g_logit = float(np.log(prob / (1.0 - prob)))
                if gp_logit is None and g_logit is not None and p_logit is not None:
                    gp_logit = float(g_logit + p_logit)

                raw_rows.append({
                    'vid': str(lbl['vid']),
                    'qid': lbl['qid'],
                    'query': lbl.get('query', ''),
                    'y': y,
                    'duration': float(lbl.get('duration', 0.0)),
                    'gt': gt_windows,
                    'top1_cand_idx': _to_int(blob['top1_cand_idx']) if 'top1_cand_idx' in blob else -1,
                    'top1_span': top1_span,
                    'top1_iou': float(top1_iou),
                    'n_valid_cands': _to_int(blob['n_valid_cands']) if 'n_valid_cands' in blob else int(all_valid_np.shape[0]),
                    'g_logit': g_logit,
                    'p_logit': p_logit,
                    'gp_logit': gp_logit,
                    'all_cand_cov_05': all_cand_cov_05,
                    'all_cand_cov_07': all_cand_cov_07,
                    'top50_cov_05': top50_cov_05,
                    'top50_cov_07': top50_cov_07,
                })

    # Sort deterministically by (vid, qid, occurrence)
    occ_counter = defaultdict(int)
    keyed = []
    for r in raw_rows:
        base = (str(r['vid']), str(r['qid']))
        occ = occ_counter[base]
        occ_counter[base] += 1
        keyed.append((base[0], base[1], occ, r))
    keyed.sort(key=lambda x: (x[0], x[1], x[2]))
    rows = [x[3] for x in keyed]

    preds_path = os.path.join(out_dir, 'predictions.json')
    with open(preds_path, 'w', encoding='utf-8') as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)

    # Single canonical decoding consistency check across g, p, g+p
    vids = [r['vid'] for r in rows]
    y = np.asarray([int(r['y']) for r in rows], dtype=np.int64)
    ious = np.asarray([float(r['top1_iou']) for r in rows], dtype=np.float64)
    folds = assign_video_folds(vids, n_folds=args.n_folds, seed=args.fold_seed)
    pos_mask = y == 1

    pre50 = float(np.mean(ious[pos_mask] >= 0.5)) if np.any(pos_mask) else None
    pre70 = float(np.mean(ious[pos_mask] >= 0.7)) if np.any(pos_mask) else None
    all_cov_05 = float(np.mean([r['all_cand_cov_05'] for r in rows if r['y'] == 1])) if np.any(pos_mask) else None
    all_cov_07 = float(np.mean([r['all_cand_cov_07'] for r in rows if r['y'] == 1])) if np.any(pos_mask) else None
    top50_cov_05 = float(np.mean([r['top50_cov_05'] for r in rows if r['y'] == 1])) if np.any(pos_mask) else None
    top50_cov_07 = float(np.mean([r['top50_cov_07'] for r in rows if r['y'] == 1])) if np.any(pos_mask) else None

    proxy_mask, proxy_meta = build_shared_word_proxy_mask(rows)
    alpha_sweep = [0.05, 0.10, 0.15, 0.20, 0.25]

    frozen_cfg = None
    if args.apply_thresholds is not None:
        with open(args.apply_thresholds, 'r', encoding='utf-8') as f:
            frozen_cfg = json.load(f)

    readouts_out = {}
    thresholds_to_save = {
        'alpha': float(args.alpha),
        'strict_budget': bool(args.strict_budget),
        'n_folds': int(args.n_folds),
        'fold_seed': int(args.fold_seed),
        'source_split_path': os.path.abspath(split_path),
        'source_checkpoint': os.path.abspath(args.checkpoint),
        'readouts': {},
    }

    canonical_ref = {
        'top1_cand_idx': [r['top1_cand_idx'] for r in rows],
        'top1_span': [r['top1_span'] for r in rows],
        'top1_iou': [r['top1_iou'] for r in rows],
        'Pre@0.5': pre50,
        'Pre@0.7': pre70,
    }

    for name, key in [('g', 'g_logit'), ('p', 'p_logit'), ('gp', 'gp_logit')]:
        if not all(r[key] is not None for r in rows):
            continue
        scores = np.asarray([float(r[key]) for r in rows], dtype=np.float64)
        auroc, auroc_status = safe_auroc(scores, y)
        oof_tpr80 = eval_oof_tpr(scores, y, ious, folds, target_tpr=0.80)
        dev_tpr80 = eval_dev_tpr(scores, y, ious, target_tpr=0.80)
        oof_best_pair = eval_oof_best_pair(scores, y, ious, folds)

        sweep_res = {}
        for a in alpha_sweep:
            tag = f'OOF@FPR{int(round(a * 100))}'
            sweep_res[tag] = eval_oof_fpr(
                scores, y, ious, folds, alpha=a, strict_budget=args.strict_budget
            )

        main_tag = f'OOF@FPR{int(round(args.alpha * 100))}'
        main_oof_fpr = eval_oof_fpr(
            scores, y, ious, folds, alpha=args.alpha, strict_budget=args.strict_budget
        )

        # Assert strict single-decoding identity across readouts
        assert main_oof_fpr['Pre@0.5'] == canonical_ref['Pre@0.5']
        assert main_oof_fpr['Pre@0.7'] == canonical_ref['Pre@0.7']
        assert dev_tpr80['Pre@0.5'] == canonical_ref['Pre@0.5']
        assert dev_tpr80['Pre@0.7'] == canonical_ref['Pre@0.7']

        ro_entry = {
            'AUROC': auroc,
            'AUROC_status': auroc_status,
            'Pre@0.5': pre50,
            'Pre@0.7': pre70,
            main_tag: main_oof_fpr,
            'OOF@FPR_sweep': sweep_res,
            'OOF@TPR80': oof_tpr80,
            'dev@TPR80': dev_tpr80,
            'OOF@bestPair': oof_best_pair,
            'shared_word_proxy_fpr': _compute_proxy_fpr_breakdown(
                scores, y, ious, folds, proxy_mask, args.alpha, args.strict_budget
            ),
        }

        if frozen_cfg is not None and name in frozen_cfg.get('readouts', {}):
            f_info = frozen_cfg['readouts'][name]
            frozen_res = {}
            for tkey in ('fold_mean', 'fold_median', 'full_set'):
                if tkey in f_info and f_info[tkey] is not None:
                    frozen_res[tkey] = eval_frozen_threshold(scores, y, ious, f_info[tkey])
            ro_entry['frozen_threshold'] = frozen_res

        readouts_out[name] = ro_entry

        # Save threshold summary for held-out test set application
        fold_thrs = [float(v) for v in main_oof_fpr.get('fold_thresholds', {}).values()]
        neg_scores = scores[y == 0]
        full_thr = calibrate_fpr_threshold(
            neg_scores, alpha=args.alpha, strict_budget=args.strict_budget
        ) if len(neg_scores) > 0 else None
        thresholds_to_save['readouts'][name] = {
            'fold_thresholds': main_oof_fpr.get('fold_thresholds', {}),
            'fold_mean': float(np.mean(fold_thrs)) if fold_thrs else None,
            'fold_median': float(np.median(fold_thrs)) if fold_thrs else None,
            'full_set': float(full_thr) if full_thr is not None else None,
        }

    metrics = {
        'timestamp': datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%fZ'),
        'n_total': len(rows),
        'n_pos': int(np.sum(y == 1)),
        'n_neg': int(np.sum(y == 0)),
        'n_videos': len(set(vids)),
        'n_folds': int(args.n_folds),
        'fold_seed': int(args.fold_seed),
        'alpha': float(args.alpha),
        'strict_budget': bool(args.strict_budget),
        'Pre@0.5': pre50,
        'Pre@0.7': pre70,
        'all_cand_cov_05': all_cov_05,
        'all_cand_cov_07': all_cov_07,
        'top50_cov_05': top50_cov_05,
        'top50_cov_07': top50_cov_07,
        'canonical_decoding_verified': True,
        'used_all_valid_fallback': used_all_valid_fallback,
        'shared_word_proxy': proxy_meta,
        'readouts': readouts_out,
        'reproducibility': {
            'config_path': os.path.abspath(args.config),
            'config_sha256': _sha256_file(args.config),
            'checkpoint_path': os.path.abspath(args.checkpoint),
            'checkpoint_sha256': _sha256_file(args.checkpoint),
            'split_path': os.path.abspath(split_path),
            'split_sha256': _sha256_file(split_path),
            'source_sha256s': _collect_source_sha256s(REPO_ROOT),
            'host': socket.gethostname(),
            'gpu': torch.cuda.get_device_name(0) if use_cuda else 'cpu',
            'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES', None),
            'fp32_flags': {
                'allow_tf32_matmul': bool(torch.backends.cuda.matmul.allow_tf32),
                'allow_tf32_cudnn': bool(torch.backends.cudnn.allow_tf32),
                'autocast_enabled': False,
            },
            'versions': {
                'python': sys.version.split()[0],
                'platform': platform.platform(),
                'torch': torch.__version__,
                'cuda': torch.version.cuda,
                'numpy': np.__version__,
                'nncore': getattr(nncore, '__version__', 'unknown'),
            },
        },
    }

    metrics_path = os.path.join(out_dir, 'metrics.json')
    with open(metrics_path, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    if args.save_thresholds is not None:
        thr_path = os.path.abspath(args.save_thresholds)
        if os.path.exists(thr_path):
            print(f'[ERROR] Refusing to overwrite existing threshold file: {thr_path}', file=sys.stderr)
            sys.exit(1)
        os.makedirs(os.path.dirname(thr_path) or '.', exist_ok=True)
        with open(thr_path, 'w', encoding='utf-8') as f:
            json.dump(thresholds_to_save, f, indent=2, ensure_ascii=False)

    print(f'[eval_ncps] Wrote {preds_path} ({len(rows)} rows) and {metrics_path}')
    for rname, rdata in readouts_out.items():
        tag = f'OOF@FPR{int(round(args.alpha * 100))}'
        e2e50 = rdata[tag]['E2E@0.5']
        fpr = rdata[tag]['actual_fpr']
        auc = rdata['AUROC']
        print(
            f'  [{rname}] AUROC={auc:.4f} Pre@0.5={pre50:.4f} '
            f'{tag}: E2E@0.5={e2e50:.4f} FPR={fpr:.4f}'
            if (auc is not None and pre50 is not None and e2e50 is not None and fpr is not None)
            else f'  [{rname}] AUROC={auc} Pre@0.5={pre50} {tag}: E2E@0.5={e2e50} FPR={fpr}'
        )


if __name__ == '__main__':
    main()
