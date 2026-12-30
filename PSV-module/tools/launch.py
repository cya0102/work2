# Copyright (c) Ye Liu. Licensed under the BSD 3-Clause License.
# Modified for NCPS-VTG (Item 07 run manifest / no-overwrite guard & Item 16 neg trace hook).

import argparse
import hashlib
import json
import os
import platform
import socket
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import nncore
import numpy as np
import torch
from nncore.engine import Engine, Hook, comm, set_random_seed
from nncore.nn import build_model


def _utc_timestamp():
    return datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%fZ')


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def _to_json_safe(obj):
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if torch.is_tensor(obj):
        t = obj.detach().cpu()
        return t.item() if t.ndim == 0 else t.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    return str(obj)


def _collect_source_sha256s(repo_root, subdirs=('models', 'datasets', 'tools', 'configs')):
    out = {}
    root = Path(repo_root)
    for sub in subdirs:
        p = root / sub
        if not p.exists():
            continue
        for f in sorted(p.rglob('*.py')):
            rel = str(f.relative_to(root))
            out[rel] = _sha256_file(f)
    return out


def _collect_data_paths(obj, out_set):
    if isinstance(obj, dict):
        for v in obj.values():
            _collect_data_paths(v, out_set)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _collect_data_paths(v, out_set)
    elif isinstance(obj, str):
        if obj.endswith(('.jsonl', '.json', '.npz')) and os.path.isfile(obj):
            out_set.add(obj)


def _collect_data_sha256s(cfg):
    paths = set()
    if hasattr(cfg, 'data'):
        _collect_data_paths(cfg.data, paths)
    if hasattr(cfg, 'model'):
        _collect_data_paths(cfg.model, paths)
    out = {}
    for p in sorted(paths):
        out[p] = _sha256_file(p)
    return out


def _collect_hardware_info():
    gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    gpu_names = [torch.cuda.get_device_name(i) for i in range(gpu_count)]
    return {
        'host': socket.gethostname(),
        'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES', None),
        'gpu_count': gpu_count,
        'gpu_names': gpu_names,
    }


def _collect_versions():
    return {
        'python': sys.version.split()[0],
        'platform': platform.platform(),
        'torch': torch.__version__,
        'cuda': torch.version.cuda,
        'numpy': np.__version__,
        'nncore': getattr(nncore, '__version__', 'unknown'),
    }


def _collect_checkpoint_sha256s(work_dir):
    out = {}
    if work_dir is None or not os.path.isdir(work_dir):
        return out
    for name in sorted(os.listdir(work_dir)):
        if name.endswith(('.pth', '.pt')):
            full = os.path.join(work_dir, name)
            if os.path.isfile(full):
                out[name] = _sha256_file(full)
    return out


def _write_json(path, payload):
    tmp = f'{path}.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


class NegTraceHook(Hook):
    """Lightweight JSONL trace hook for neg_meta and peak_diag (Item 16)."""

    def __init__(self, trace_path, name='NegTraceHook'):
        super().__init__(name=name)
        self.trace_path = trace_path
        self._fp = None

    def before_launch(self, engine):
        if comm.is_main_process() and self.trace_path is not None:
            os.makedirs(os.path.dirname(self.trace_path), exist_ok=True)
            self._fp = open(self.trace_path, 'a', encoding='utf-8')

    def after_train_iter(self, engine):
        if not comm.is_main_process() or self._fp is None:
            return
        model = engine.model.module if hasattr(engine.model, 'module') else engine.model
        neg_meta = getattr(model, 'last_neg_meta', None)
        loss_mod = getattr(model, 'loss', None)
        peak_diag = getattr(loss_mod, 'last_peak_diag', None) if loss_mod is not None else None
        if neg_meta is None and peak_diag is None:
            return
        row = {
            'epoch': int(engine.epoch),
            'iter': int(engine.iter),
            'iter_in_epoch': int(engine.iter_in_epoch),
        }
        if neg_meta is not None:
            row['neg_meta'] = _to_json_safe(neg_meta)
        if peak_diag is not None:
            row['peak_diag'] = _to_json_safe(peak_diag)
        self._fp.write(json.dumps(row, ensure_ascii=False) + '\n')
        # Flush periodically so interrupted runs retain traces.
        if (engine.iter_in_epoch + 1) % 20 == 0 or self.last_iter_in_epoch(engine):
            self._fp.flush()

    def after_launch(self, engine):
        if self._fp is not None:
            self._fp.flush()
            self._fp.close()
            self._fp = None


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True, help='config file')
    parser.add_argument('--checkpoint', help='load a checkpoint')
    parser.add_argument('--resume', help='resume from a checkpoint')
    parser.add_argument('--work_dir', help='working directory (must not exist unless --resume)')
    parser.add_argument('--eval', help='evaluation mode', action='store_true')
    parser.add_argument('--dump', help='dump inference outputs', action='store_true')
    parser.add_argument('--seed', help='random seed', type=int)
    parser.add_argument('--amp', help='amp data type (fp16|bf16|none|fp32)', type=str, default='fp16')
    parser.add_argument('--max_epochs', help='override cfg.stages.epochs (e.g. 1 for smoke test)', type=int)
    parser.add_argument('--debug', help='debug mode', action='store_true')
    parser.add_argument('--launcher', help='job launcher')
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = nncore.Config.from_file(args.config)

    if args.max_epochs is not None:
        if isinstance(cfg.stages, list):
            for st in cfg.stages:
                st['epochs'] = int(args.max_epochs)
        else:
            cfg.stages['epochs'] = int(args.max_epochs)

    amp_arg = args.amp
    if isinstance(amp_arg, str) and amp_arg.lower() in ('fp32', 'off', 'none'):
        amp_arg = 'none'

    seed = args.seed if args.seed is not None else cfg.get('seed')
    launcher = comm.init_dist(launcher=args.launcher, timeout=timedelta(hours=1))

    is_train = (not args.eval) and (not args.dump)
    run_id = None
    manifest_path = None
    manifest = None

    if comm.is_main_process() and is_train:
        cfg_stem = Path(args.config).stem
        seed_tag = seed if seed is not None else 'auto'
        run_id = f"{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{cfg_stem}_s{seed_tag}"

        if args.work_dir is not None:
            work_dir = os.path.abspath(args.work_dir)
            if os.path.exists(work_dir) and not args.resume:
                print(
                    f"[ERROR] Refusing to overwrite existing work_dir: {work_dir}. "
                    "Pass a fresh --work_dir or use --resume.",
                    file=sys.stderr,
                )
                sys.exit(1)
            os.makedirs(work_dir, exist_ok=True)
        else:
            base = os.path.abspath(os.path.join('work_dirs', run_id))
            if os.path.exists(base):
                base = f'{base}_{os.getpid()}'
            os.makedirs(base, exist_ok=False)
            work_dir = base

        time_stp = nncore.get_timestamp()
        log_file = nncore.join(work_dir, f'{time_stp}.log')
    else:
        log_file = None
        work_dir = os.path.abspath(args.work_dir) if args.work_dir is not None else None

    logger = nncore.get_logger(log_file=log_file)
    logger.info(f'Environment info:\n{nncore.collect_env_info()}')
    logger.info(f'Launcher: {launcher}')
    logger.info(f'Config: {cfg.text}')

    seed = set_random_seed(seed, deterministic=True)
    logger.info(f'Using random seed: {seed}')

    if comm.is_main_process() and is_train:
        repo_root = os.path.abspath(os.getcwd())
        manifest_path = os.path.join(work_dir, 'run_manifest.json')
        manifest = {
            'run_id': run_id,
            'timestamp': _utc_timestamp(),
            'end_timestamp': None,
            'status': 'running',
            'cli_args': vars(args),
            'config_path': os.path.abspath(args.config),
            'config_sha256': _sha256_file(args.config),
            'config_text': cfg.text,
            'source_sha256s': _collect_source_sha256s(repo_root),
            'data_sha256s': _collect_data_sha256s(cfg),
            'hardware': _collect_hardware_info(),
            'versions': _collect_versions(),
            'amp_dtype': amp_arg,
            'seed': seed,
            'deterministic': True,
            'max_epochs_override': args.max_epochs,
            'checkpoints': {},
        }
        _write_json(manifest_path, manifest)
        logger.info(f'Wrote run manifest to {manifest_path}')

    model = build_model(cfg.model, dist=bool(launcher))
    logger.info(f'Model architecture:\n{model.module}')

    params = []
    logger.info('Learnable Parameters:')
    for name, param in model.named_parameters():
        if param.requires_grad:
            logger.info(f'{name} - {param.shape}')
            params.append(param)

    train_params = sum(p.numel() for p in params)
    total_params = sum(p.numel() for p in model.parameters())
    ratio = round(train_params / total_params * 100, 3)
    param = round(train_params / 1024 / 1024, 3)
    logger.info(f'Learnable Parameters: {param}M ({ratio}%)')

    if is_train:
        world_size = comm.get_world_size()
        per_gpu_bs = int(cfg.data.train.loader.batch_size / world_size)
        cfg.data.train.loader.batch_size = per_gpu_bs
        logger.info(f'Auto Scale Batch Size: {world_size} GPU(s) * {per_gpu_bs} Samples')

    if args.dump:
        cfg.stages.validation.dump_template = 'hl_{}_submission.jsonl'
        args.eval = 'both'

    engine = Engine(
        model,
        cfg.data,
        stages=cfg.stages,
        hooks=cfg.hooks,
        work_dir=work_dir,
        seed=seed,
        amp=amp_arg,
        debug=args.debug)

    if comm.is_main_process() and is_train and work_dir is not None:
        trace_path = os.path.join(work_dir, 'neg_trace.jsonl')
        engine.register_hook(NegTraceHook(trace_path))

    if checkpoint := args.checkpoint:
        engine.load_checkpoint(checkpoint)
    elif checkpoint := args.resume:
        engine.resume(checkpoint)

    engine.launch(eval=args.eval)

    if comm.is_main_process() and is_train and manifest is not None and manifest_path is not None:
        manifest['checkpoints'] = _collect_checkpoint_sha256s(work_dir)
        manifest['end_timestamp'] = _utc_timestamp()
        manifest['status'] = 'completed'
        _write_json(manifest_path, manifest)
        logger.info(f'Updated run manifest with {len(manifest["checkpoints"])} checkpoint SHA256s.')


if __name__ == '__main__':
    main()
