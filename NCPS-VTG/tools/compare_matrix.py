import argparse
import json
import os
import re
import sys
from collections import defaultdict
from datetime import datetime, timezone

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
from sklearn.metrics import roc_auc_score

from datasets.eval.openset_eval import assign_video_folds

CELLS = ['B0', 'B1', 'B2', 'M1', 'M2', 'M3']
CELL_ROLES = {
    'B0': 'Baseline (CausalVTG + unified eval)',
    'B1': 'Neg-alignment baseline B1',
    'B2': 'Control baseline B2 (all-valid / shift-only)',
    'M1': 'NCPS-VTG M1 (L_peak ablation)',
    'M2': 'NCPS-VTG M2 (hard/shift ablation)',
    'M3': 'NCPS-VTG M3 (Full)',
}
CONTRASTS = [
    ('M3', 'B2'),
    ('M3', 'B0'),
    ('M2', 'B1'),
    ('M1', 'B0'),
    ('B2', 'B0'),
    ('M3', 'M1'),
]
METRIC_KEYS = [
    'OOF_TPR', 'OOF_FPR', 'OOF_E2E50', 'OOF_E2E70',
    'AUROC', 'Pre50', 'Pre70',
    'DEV_FPR80', 'DEV_E2E80_50', 'DEV_E2E80_70',
]


def _resolve_pred_path(p):
    p = os.path.abspath(p)
    if os.path.isdir(p):
        cand = os.path.join(p, 'predictions.json')
        if not os.path.isfile(cand):
            raise FileNotFoundError(f'Directory does not contain predictions.json: {p}')
        return cand
    if not os.path.isfile(p):
        raise FileNotFoundError(f'Predictions file not found: {p}')
    return p


def _load_aligned_rows(path):
    with open(path, 'r', encoding='utf-8') as f:
        rows = json.load(f)
    occ = defaultdict(int)
    mapping = {}
    for r in rows:
        base = (str(r['vid']), str(r['qid']))
        k = (base[0], base[1], occ[base])
        occ[base] += 1
        mapping[k] = r
    return mapping


def _normalize_query(q):
    return ' '.join(re.findall(r'[a-z0-9]+', str(q).lower()))


def _weighted_quantile_presorted(vals_sorted, w_sorted, q, strict_budget=False, alpha=None):
    """Weighted quantile using presorted values (strict `>=` acceptance convention)."""
    total = float(np.sum(w_sorted))
    if total <= 0.0:
        return None
    nz = w_sorted > 0.0
    if not np.any(nz):
        return None
    vs = vals_sorted[nz]
    ws = w_sorted[nz]
    cdf = np.cumsum(ws) / total
    idx = int(np.searchsorted(cdf, q, side='left'))
    if idx >= len(vs):
        idx = len(vs) - 1
    thr = float(vs[idx])
    if strict_budget and alpha is not None:
        # Check empirical weighted FPR under strict `>=`
        fpr = float(np.sum(ws[vs >= thr]) / total)
        if fpr > alpha:
            greater = np.unique(vs[vs > thr])
            thr = float(greater[0]) if len(greater) > 0 else float(np.nextafter(thr, np.inf))
    return thr


def _weighted_auroc(y, scores, weights):
    nz = weights > 0
    yy = y[nz]
    if not (np.any(yy == 1) and np.any(yy == 0)):
        return None
    ss = scores[nz]
    if np.all(ss == ss[0]):
        return None
    return float(roc_auc_score(yy, ss, sample_weight=weights[nz]))


def _precompute_run_arrays(rows, folds, readout_key):
    y = np.asarray([int(r['y']) for r in rows], dtype=np.int64)
    ious = np.asarray([float(r['top1_iou']) for r in rows], dtype=np.float64)
    scores = np.asarray([float(r[readout_key]) for r in rows], dtype=np.float64)
    pos = y == 1
    neg = y == 0
    hit50 = pos & (ious >= 0.5)
    hit70 = pos & (ious >= 0.7)

    unique_folds = sorted(int(f) for f in np.unique(folds))
    cal_neg_idx_sorted = {}
    cal_neg_vals_sorted = {}
    val_masks = {}
    for f in unique_folds:
        cidx = np.where((folds != f) & neg)[0]
        order = np.argsort(scores[cidx], kind='mergesort')
        cal_neg_idx_sorted[f] = cidx[order]
        cal_neg_vals_sorted[f] = scores[cidx[order]]
        val_masks[f] = folds == f

    pos_idx = np.where(pos)[0]
    pos_order = np.argsort(scores[pos_idx], kind='mergesort')
    pos_idx_sorted = pos_idx[pos_order]
    pos_vals_sorted = scores[pos_idx[pos_order]]

    return {
        'y': y,
        'ious': ious,
        'scores': scores,
        'pos': pos,
        'neg': neg,
        'hit50': hit50,
        'hit70': hit70,
        'unique_folds': unique_folds,
        'cal_neg_idx_sorted': cal_neg_idx_sorted,
        'cal_neg_vals_sorted': cal_neg_vals_sorted,
        'val_masks': val_masks,
        'pos_idx_sorted': pos_idx_sorted,
        'pos_vals_sorted': pos_vals_sorted,
    }


def _eval_weighted_metrics(arr, sample_w, alpha=0.15, strict_budget=False, target_tpr=0.80):
    """Evaluate all metrics on weighted sample; return (metrics_dict, is_degenerate)."""
    scores = arr['scores']
    y = arr['y']
    pos = arr['pos']
    neg = arr['neg']
    hit50 = arr['hit50']
    hit70 = arr['hit70']

    w_pos = float(np.sum(sample_w[pos]))
    w_neg = float(np.sum(sample_w[neg]))
    if w_pos <= 0.0 or w_neg <= 0.0:
        return None, True

    # 1. Re-estimate OOF@FPR thresholds on resampled negatives inside each fold
    accept_oof = np.zeros(len(y), dtype=bool)
    for f in arr['unique_folds']:
        cidx = arr['cal_neg_idx_sorted'][f]
        cvals = arr['cal_neg_vals_sorted'][f]
        cw = sample_w[cidx]
        thr_f = _weighted_quantile_presorted(
            cvals, cw, 1.0 - alpha, strict_budget=strict_budget, alpha=alpha
        )
        if thr_f is None:
            return None, True
        vm = arr['val_masks'][f]
        accept_oof[vm] = scores[vm] >= thr_f

    oof_tpr = float(np.sum(sample_w[pos & accept_oof]) / w_pos)
    oof_fpr = float(np.sum(sample_w[neg & accept_oof]) / w_neg)
    oof_e2e50 = float(np.sum(sample_w[hit50 & accept_oof]) / w_pos)
    oof_e2e70 = float(np.sum(sample_w[hit70 & accept_oof]) / w_pos)

    pre50 = float(np.sum(sample_w[hit50]) / w_pos)
    pre70 = float(np.sum(sample_w[hit70]) / w_pos)

    auroc = _weighted_auroc(y, scores, sample_w)
    if auroc is None:
        return None, True

    # 2. dev@TPR80
    thr_dev = _weighted_quantile_presorted(
        arr['pos_vals_sorted'], sample_w[arr['pos_idx_sorted']], 1.0 - target_tpr
    )
    if thr_dev is None:
        return None, True
    accept_dev = scores >= thr_dev
    dev_fpr80 = float(np.sum(sample_w[neg & accept_dev]) / w_neg)
    dev_e2e80_50 = float(np.sum(sample_w[hit50 & accept_dev]) / w_pos)
    dev_e2e80_70 = float(np.sum(sample_w[hit70 & accept_dev]) / w_pos)

    return {
        'OOF_TPR': oof_tpr,
        'OOF_FPR': oof_fpr,
        'OOF_E2E50': oof_e2e50,
        'OOF_E2E70': oof_e2e70,
        'AUROC': auroc,
        'Pre50': pre50,
        'Pre70': pre70,
        'DEV_FPR80': dev_fpr80,
        'DEV_E2E80_50': dev_e2e80_50,
        'DEV_E2E80_70': dev_e2e80_70,
    }, False


def _run_paired_bootstrap(cell_arrays, group_ids, n_groups, n_boot, boot_seed, alpha, strict_budget, contrast_pairs):
    """Run paired cluster bootstrap with shared multinomial group weights across ALL cells & seeds."""
    rng = np.random.RandomState(boot_seed)
    n_samples = len(group_ids)
    probs = np.full(n_groups, 1.0 / n_groups, dtype=np.float64)

    # Point estimates (unweighted)
    unit_w = np.ones(n_samples, dtype=np.float64)
    point = {}
    for cname, arr_list in cell_arrays.items():
        ms = []
        for arr in arr_list:
            m, deg = _eval_weighted_metrics(arr, unit_w, alpha=alpha, strict_budget=strict_budget)
            if deg:
                raise ValueError(f'Point estimate degenerate for cell {cname}')
            ms.append(m)
        point[cname] = {k: float(np.mean([m[k] for m in ms])) for k in METRIC_KEYS}

    draws = {pair: {k: [] for k in METRIC_KEYS} for pair in contrast_pairs}
    degenerate_per_pair = {pair: 0 for pair in contrast_pairs}
    n_global_degenerate = 0

    for _ in range(n_boot):
        gw = rng.multinomial(n_groups, probs).astype(np.float64)
        sw = gw[group_ids]

        boot_cell = {}
        cell_deg = {}
        for cname, arr_list in cell_arrays.items():
            ms = []
            bad = False
            for arr in arr_list:
                m, deg = _eval_weighted_metrics(arr, sw, alpha=alpha, strict_budget=strict_budget)
                if deg:
                    bad = True
                    break
                ms.append(m)
            if bad:
                cell_deg[cname] = True
            else:
                cell_deg[cname] = False
                boot_cell[cname] = {k: float(np.mean([m[k] for m in ms])) for k in METRIC_KEYS}

        if any(cell_deg.values()):
            n_global_degenerate += 1

        for a, b in contrast_pairs:
            if cell_deg.get(a, True) or cell_deg.get(b, True):
                degenerate_per_pair[(a, b)] += 1
                continue
            for k in METRIC_KEYS:
                draws[(a, b)][k].append(boot_cell[a][k] - boot_cell[b][k])

    contrasts_out = {}
    for a, b in contrast_pairs:
        cname = f'{a}-{b}'
        entry = {
            'status': 'ok',
            'n_boot': int(n_boot),
            'n_valid_draws': int(len(draws[(a, b)][METRIC_KEYS[0]])),
            'n_degenerate_draws': int(degenerate_per_pair[(a, b)]),
            'metrics': {},
        }
        for k in METRIC_KEYS:
            diff_pt = float(point[a][k] - point[b][k])
            arr_d = np.asarray(draws[(a, b)][k], dtype=np.float64)
            if len(arr_d) == 0:
                entry['metrics'][k] = {
                    'point_diff': diff_pt,
                    'boot_mean': None,
                    'ci95_low': None,
                    'ci95_high': None,
                    'p_two_sided': None,
                }
            else:
                lo, hi = np.percentile(arr_d, [2.5, 97.5])
                p_le = float(np.mean(arr_d <= 0.0))
                p_ge = float(np.mean(arr_d >= 0.0))
                p_two = float(min(1.0, 2.0 * min(p_le, p_ge)))
                entry['metrics'][k] = {
                    'point_diff': diff_pt,
                    'boot_mean': float(np.mean(arr_d)),
                    'ci95_low': float(lo),
                    'ci95_high': float(hi),
                    'p_two_sided': p_two,
                }
        contrasts_out[cname] = entry

    return {
        'n_groups': int(n_groups),
        'n_boot': int(n_boot),
        'boot_seed': int(boot_seed),
        'n_global_degenerate_draws': int(n_global_degenerate),
        'point': point,
        'contrasts': contrasts_out,
    }


def _fmt_pct(v):
    return '未验证' if v is None else f'{v * 100.0:.2f}'


def _build_deliverable_md(summary, alpha, readout):
    tag = f'OOF@FPR{int(round(alpha * 100))}'
    lines = [
        f'# NCPS-VTG Evaluation Matrix ({tag}, readout=`{readout}`)',
        '',
        '| Cell | Method / Role | Seeds | Readout | OOF@FPR{a} (E2E@0.5 / FPR) | dev@TPR80 (FPR80 / E2E80@0.5) | AUROC / Pre@0.5 / Pre@0.7 |'.format(a=int(round(alpha * 100))),
        '| --- | --- | --- | --- | --- | --- | --- |',
    ]
    cell_info = summary['cells']
    point = summary['video_bootstrap']['point']
    for c in CELLS:
        if c not in cell_info:
            lines.append(f'| {c} | {CELL_ROLES[c]} | 未验证 | `{readout}` | 未验证 | 未验证 | 未验证 |')
            continue
        seeds_str = ','.join(str(s) for s in cell_info[c]['seeds'])
        pt = point[c]
        lines.append(
            f'| {c} | {CELL_ROLES[c]} | {seeds_str} | `{readout}` | '
            f'{_fmt_pct(pt["OOF_E2E50"])} / {_fmt_pct(pt["OOF_FPR"])} | '
            f'{_fmt_pct(pt["DEV_FPR80"])} / {_fmt_pct(pt["DEV_E2E80_50"])} | '
            f'{_fmt_pct(pt["AUROC"])} / {_fmt_pct(pt["Pre50"])} / {_fmt_pct(pt["Pre70"])} |'
        )

    lines.extend([
        '',
        f'## Paired Contrasts (Video-Clustered vs Query-Grouped {summary["n_boot"]}x Bootstrap, pct points)',
        '',
        '| Contrast | Metric | Point Diff | Video-Cluster 95% CI (p) | Degenerate | Query-Group 95% CI (p) | Degenerate |',
        '| --- | --- | --- | --- | --- | --- | --- |',
    ])

    v_con = summary['video_bootstrap']['contrasts']
    q_con = summary['query_bootstrap']['contrasts']
    key_metrics = ['OOF_E2E50', 'OOF_E2E70', 'OOF_FPR', 'AUROC', 'Pre50', 'DEV_FPR80']
    for a, b in CONTRASTS:
        cname = f'{a}-{b}'
        if cname not in v_con:
            lines.append(f'| {cname} | - | 未验证 | 未验证 | - | 未验证 | - |')
            continue
        for mk in key_metrics:
            vm = v_con[cname]['metrics'][mk]
            qm = q_con[cname]['metrics'][mk]
            v_ci = f'[{vm["ci95_low"]*100:+.2f}, {vm["ci95_high"]*100:+.2f}] (p={vm["p_two_sided"]:.4f})' if vm['ci95_low'] is not None else 'N/A'
            q_ci = f'[{qm["ci95_low"]*100:+.2f}, {qm["ci95_high"]*100:+.2f}] (p={qm["p_two_sided"]:.4f})' if qm['ci95_low'] is not None else 'N/A'
            lines.append(
                f'| {cname} | `{mk}` | {vm["point_diff"]*100:+.2f} | {v_ci} | '
                f'{v_con[cname]["n_degenerate_draws"]} | {q_ci} | {q_con[cname]["n_degenerate_draws"]} |'
            )

    lines.append('')
    return '\n'.join(lines)


def parse_args():
    parser = argparse.ArgumentParser(description='NCPS-VTG paired cluster bootstrap matrix comparison')
    parser.add_argument('--baseline', nargs='*', default=None, help='baseline predictions.json/eval_dir list (maps to B0)')
    parser.add_argument('--method', nargs='*', default=None, help='method predictions.json/eval_dir list (maps to M3)')
    for c in CELLS:
        parser.add_argument(f'--{c}', nargs='*', default=None, help=f'cell {c} predictions.json/eval_dir list')
    parser.add_argument('--seeds', nargs='+', type=int, required=True, help='seed list aligned with file lists')
    parser.add_argument('--out', required=True, help='output directory')
    parser.add_argument('--overwrite', action='store_true', help='explicitly allow overwriting --out')
    parser.add_argument('--readout', choices=['gp', 'g', 'p'], default='gp', help='primary readout logit')
    parser.add_argument('--alpha', type=float, default=0.15)
    parser.add_argument('--n_boot', type=int, default=2000)
    parser.add_argument('--boot_seed', type=int, default=20261223)
    parser.add_argument('--n_folds', type=int, default=5)
    parser.add_argument('--fold_seed', type=int, default=42)
    parser.add_argument('--strict_budget', action='store_true')
    return parser.parse_args()


def main():
    args = parse_args()
    out_dir = os.path.abspath(args.out)
    if os.path.exists(out_dir) and not args.overwrite:
        print(f'[ERROR] Refusing to overwrite existing --out directory: {out_dir}', file=sys.stderr)
        sys.exit(1)
    os.makedirs(out_dir, exist_ok=True)

    raw_cells = {}
    for c in CELLS:
        vals = getattr(args, c)
        if vals:
            raw_cells[c] = vals
    if args.baseline:
        raw_cells.setdefault('B0', args.baseline)
    if args.method:
        raw_cells.setdefault('M3', args.method)

    if len(raw_cells) < 2:
        print('[ERROR] Need at least two cells to compare.', file=sys.stderr)
        sys.exit(1)

    for c, plist in raw_cells.items():
        if len(plist) != len(args.seeds):
            print(
                f'[ERROR] Cell {c} has {len(plist)} files, expected {len(args.seeds)} matching --seeds.',
                file=sys.stderr,
            )
            sys.exit(1)

    # Load and strictly align all files by (vid, qid, occurrence)
    loaded = {}
    ref_keys = None
    ref_meta = None
    for c, plist in raw_cells.items():
        loaded[c] = []
        for p in plist:
            resolved = _resolve_pred_path(p)
            mp = _load_aligned_rows(resolved)
            keys = sorted(mp.keys())
            if ref_keys is None:
                ref_keys = keys
                ref_meta = [(mp[k]['query'], int(mp[k]['y'])) for k in ref_keys]
            else:
                if keys != ref_keys:
                    raise ValueError(f'Key mismatch in {resolved} compared to reference!')
                for i, k in enumerate(ref_keys):
                    q_ref, y_ref = ref_meta[i]
                    if mp[k]['query'] != q_ref or int(mp[k]['y']) != y_ref:
                        raise ValueError(
                            f'Row mismatch at key={k} in {resolved}: '
                            f'(query,y)=({mp[k]["query"]!r},{mp[k]["y"]}) != ({q_ref!r},{y_ref})'
                        )
            loaded[c].append((resolved, [mp[k] for k in ref_keys]))

    ref_rows = next(iter(loaded.values()))[0][1]
    vids = [str(r['vid']) for r in ref_rows]
    queries = [_normalize_query(r['query']) for r in ref_rows]
    folds = assign_video_folds(vids, n_folds=args.n_folds, seed=args.fold_seed)

    uniq_vids = sorted(set(vids))
    vid_to_id = {v: i for i, v in enumerate(uniq_vids)}
    vid_ids = np.asarray([vid_to_id[v] for v in vids], dtype=np.int64)

    uniq_qs = sorted(set(queries))
    q_to_id = {q: i for i, q in enumerate(uniq_qs)}
    q_ids = np.asarray([q_to_id[q] for q in queries], dtype=np.int64)

    readout_key = f'{args.readout}_logit'
    cell_arrays = {}
    cells_meta = {}
    for c, items in loaded.items():
        arr_list = []
        for path, rows in items:
            if not all(readout_key in r and r[readout_key] is not None for r in rows):
                raise ValueError(f'Missing readout `{readout_key}` in {path}')
            arr_list.append(_precompute_run_arrays(rows, folds, readout_key))
        cell_arrays[c] = arr_list
        cells_meta[c] = {
            'seeds': [int(s) for s in args.seeds],
            'files': [p for p, _ in items],
        }

    available_pairs = [(a, b) for a, b in CONTRASTS if a in cell_arrays and b in cell_arrays]
    if not available_pairs:
        cnames = sorted(cell_arrays.keys())
        available_pairs = [(cnames[-1], cnames[0])]

    video_boot = _run_paired_bootstrap(
        cell_arrays, vid_ids, len(uniq_vids),
        n_boot=args.n_boot, boot_seed=args.boot_seed,
        alpha=args.alpha, strict_budget=args.strict_budget,
        contrast_pairs=available_pairs,
    )
    query_boot = _run_paired_bootstrap(
        cell_arrays, q_ids, len(uniq_qs),
        n_boot=args.n_boot, boot_seed=args.boot_seed,
        alpha=args.alpha, strict_budget=args.strict_budget,
        contrast_pairs=available_pairs,
    )

    summary = {
        'timestamp': datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%fZ'),
        'readout': args.readout,
        'alpha': float(args.alpha),
        'strict_budget': bool(args.strict_budget),
        'n_samples': len(ref_rows),
        'n_videos': len(uniq_vids),
        'n_query_groups': len(uniq_qs),
        'n_folds': int(args.n_folds),
        'fold_seed': int(args.fold_seed),
        'n_boot': int(args.n_boot),
        'boot_seed': int(args.boot_seed),
        'cells': cells_meta,
        'video_bootstrap': video_boot,
        'query_bootstrap': query_boot,
    }

    comp_path = os.path.join(out_dir, 'comparison.json')
    with open(comp_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    md_text = _build_deliverable_md(summary, args.alpha, args.readout)
    md_path = os.path.join(out_dir, 'deliverable_table.md')
    with open(md_path, 'w', encoding='utf-8') as f:
        f.write(md_text)

    print(f'[compare_matrix] Wrote {comp_path} and {md_path}')
    for a, b in available_pairs:
        cname = f'{a}-{b}'
        vm = video_boot['contrasts'][cname]['metrics']['OOF_E2E50']
        print(
            f'  [{cname}] OOF_E2E50 diff={vm["point_diff"]*100:+.2f} pp '
            f'video_CI=[{vm["ci95_low"]*100:+.2f}, {vm["ci95_high"]*100:+.2f}] '
            f'p={vm["p_two_sided"]:.4f}'
            if vm['ci95_low'] is not None else f'  [{cname}] OOF_E2E50 diff={vm["point_diff"]*100:+.2f} pp (degenerate)'
        )


if __name__ == '__main__':
    main()
