import math
import random

import nncore
import numpy as np
import torch
from nncore.dataset import DATASETS, Dataset
from nncore.ops import temporal_iou
from nncore.parallel import DataContainer

from .eval import vtg_eval


def l2_normalize_np_array(np_array, eps=1e-5):
    """np_array: np.ndarray, (*, D), where the last dim will be normalized"""
    return np_array / (np.linalg.norm(np_array, axis=-1, keepdims=True) + eps)


def _validate_and_pack_raw_video(video_np, vid):
    if video_np.ndim < 2 or video_np.shape[0] < 1:
        raise ValueError(f"[NewGrounding] Invalid raw video for vid={vid}: shape={video_np.shape}")
    if not np.isfinite(video_np).all():
        raise ValueError(f"[NewGrounding] Non-finite raw video values for vid={vid}: shape={video_np.shape}")
    return torch.from_numpy(video_np.astype(np.float32, copy=True)).view(video_np.shape[0], -1).contiguous()


def _validate_and_extract_raw_text_stat(query_np, qid, vid=None):
    if query_np.ndim < 2 or query_np.shape[0] < 2:
        raise ValueError(
            f"[NewGrounding] Invalid raw query (<2 tokens) for vid={vid} qid={qid}: shape={query_np.shape}"
        )
    if not np.isfinite(query_np).all():
        raise ValueError(
            f"[NewGrounding] Non-finite raw query values for vid={vid} qid={qid}: shape={query_np.shape}"
        )
    t = torch.from_numpy(query_np.astype(np.float32, copy=False)).view(query_np.shape[0], -1)
    return torch.cat([t[-1], t[1:].mean(dim=0)], dim=0).contiguous()


def _to_py_scalar(val):
    if torch.is_tensor(val):
        return val.detach().cpu().item()
    if isinstance(val, np.generic):
        return val.item()
    return val


def _to_py_list(val):
    if torch.is_tensor(val):
        return val.detach().cpu().tolist()
    if isinstance(val, np.ndarray):
        return val.tolist()
    return list(val)


@DATASETS.register()
class NewGrounding(Dataset):

    def __init__(self,
                 label_path,
                 video_path=None,
                 cache_path=None,
                 query_path=None,
                 min_video_len=-1,
                 max_video_len=-1,
                 max_saliency=12,
                 fps=None,
                 unit=None,
                 normalize_q=True,
                 normalize_v=True,
                 preload=False,
                 preload_device='cpu',
                 preload_dtype=None,
                 provide_semantic_raw=False):
        """Dataset for VTG with optional in-memory preloading and decoupled no_answer handling."""
        assert fps is not None

        label = nncore.load(label_path)
        self.label = []
        for anno in label:
            if min_video_len > 0 and float(anno['duration']) < min_video_len:
                continue
            if max_video_len > 0 and float(anno['duration']) > max_video_len:
                continue
            if 'tacos' in label_path:
                anno['vid'] = f"{anno['vid']}-cam-002"
            self.label.append(anno)

        self.label_path = label_path
        self.video_path = video_path
        self.cache_path = cache_path
        self.query_path = query_path
        self.min_video_len = min_video_len
        self.max_video_len = max_video_len
        self.max_saliency = max_saliency
        self.fps = fps
        self.unit = unit
        self.normalize_q = normalize_q
        self.normalize_v = normalize_v
        self.preload = preload

        try:
            _req_device = torch.device(preload_device)
        except Exception:
            _req_device = torch.device('cpu')
        if _req_device.type == 'cuda' and not torch.cuda.is_available():
            _req_device = torch.device('cpu')
        self._preload_device = _req_device
        self._preload_dtype = preload_dtype
        self.provide_semantic_raw = bool(provide_semantic_raw)

        self._video_cache = {}
        self._query_cache = {}
        self._raw_video_cache = {}
        self._raw_text_stat_cache = {}

        if self.preload:
            self._preload_data()

    def __len__(self):
        return len(self.label)

    def __getitem__(self, idx):
        label = self.label[idx]

        data = dict()
        if self.preload:
            vid = label['vid']
            qid = label['qid']
            video_tensor = self._video_cache[vid]
            query_tensor = self._query_cache[qid]
            data['video'] = DataContainer(video_tensor, pad_value=float('inf'))
            data['query'] = DataContainer(query_tensor, pad_value=float('inf'))
            if self.provide_semantic_raw:
                data['semantic_video_raw'] = DataContainer(self._raw_video_cache[vid], pad_value=float('inf'))
                data['semantic_text_stat'] = self._raw_text_stat_cache[qid]
        else:
            data = self.bind_video(label, data)
            data = self.bind_query(label, data)

        # Item 05: completely decouple no_answer / empty-window samples from [0, 0.001] dummy windows.
        is_no_answer = bool(label.get('no_answer', False))
        has_windows = len(label.get('relevant_windows', [])) > 0
        if is_no_answer or not has_windows:
            num_clips = data['video'].data.size(0)
            data['boundary'] = DataContainer(
                torch.full((1, 2), float('inf')), pad_value=float('inf'))
            data['saliency'] = DataContainer(torch.zeros(num_clips))
            data['pos_clip'] = DataContainer(torch.LongTensor([0]))
        else:
            if 'relevant_windows' in label:
                data = self.bind_boundary(label, data)
            if 'relevant_windows' in label or 'saliency_scores' in label:
                data = self.bind_saliency(label, data)

        # Item 05: always bind no_answer with raw scalar tensor format so nncore default collate stacks to [B].
        data = self.bind_no_answer(label, data)

        data['label'] = DataContainer(label, cpu_only=True)
        data['fps'] = DataContainer(self.fps, cpu_only=True)

        return data

    def bind_no_answer(self, label, data):
        val = bool(label.get('no_answer', False))
        no_answer = torch.tensor(val, dtype=torch.bool)
        no_answer = torch.where(no_answer, 1, 0)
        data['no_answer'] = no_answer
        return data

    def bind_video(self, label, data):
        vid = label['vid']
        video = None
        video_list = []
        raw_video_list = []
        for path in self.cache_path:
            if '/clip' in path:
                video = (np.load(nncore.join(path, f'{vid}.npz'))['features']
                         .astype(np.float32))
            elif 'slowfast' in path:
                video = (np.load(nncore.join(path, f'{vid}.npz'))['features']
                         .astype(np.float32))
            elif 'internvideo2' in path:
                video = torch.load(nncore.join(path, f'{vid}.pt')).float().numpy()
            else:
                raise ValueError(f"Unknown cache path: {path}")

            assert video is not None
            if self.provide_semantic_raw:
                raw_video_list.append(_validate_and_pack_raw_video(video, vid))
            if self.normalize_v:
                video = l2_normalize_np_array(video)
            video_list.append(video)

        min_len = min([len(e) for e in video_list])
        v_feat_list = [e[:min_len] for e in video_list]
        video = np.concatenate(v_feat_list, axis=-1)
        video = torch.from_numpy(video).view(video.shape[0], -1)
        data['video'] = DataContainer(video, pad_value=float('inf'))  # [Lv, Dv]
        if self.provide_semantic_raw:
            raw_v = torch.cat([e[:min_len] for e in raw_video_list], dim=-1).contiguous()
            data['semantic_video_raw'] = DataContainer(raw_v, pad_value=float('inf'))
        return data

    def bind_query(self, label, data):
        qid = label['qid']
        vid = label.get('vid', None)
        query = None

        if 'internvideo2' in self.query_path:
            query = torch.load(nncore.join(self.query_path, f'qid{qid}.pt')).float().numpy()
        elif 'clip_text' in self.query_path:
            query = (np.load(nncore.join(self.query_path, f'qid{qid}.npz'))['last_hidden_state']
                     .astype(np.float32))
        else:
            raise ValueError(f"Unknown query path: {self.query_path}")
        assert query is not None

        if self.provide_semantic_raw:
            data['semantic_text_stat'] = _validate_and_extract_raw_text_stat(query, qid, vid=vid)

        if self.normalize_q:
            query = l2_normalize_np_array(query)
        query = torch.from_numpy(query).view(query.shape[0], -1)
        data['query'] = DataContainer(query, pad_value=float('inf'))  # [Lq, Dq]
        return data

    def _preload_data(self):
        """Preload all video and query features into memory."""
        for anno in self.label:
            vid = anno['vid']
            if vid in self._video_cache:
                continue
            video = None
            video_list = []
            raw_video_list = []
            for path in self.cache_path:
                if '/clip' in path:
                    video = (np.load(nncore.join(path, f'{vid}.npz'))['features']
                             .astype(np.float32))
                elif 'slowfast' in path:
                    video = (np.load(nncore.join(path, f'{vid}.npz'))['features']
                             .astype(np.float32))
                elif 'internvideo2' in path:
                    video = torch.load(nncore.join(path, f'{vid}.pt')).float().numpy()
                else:
                    raise ValueError(f"Unknown cache path: {path}")
                assert video is not None
                if self.provide_semantic_raw:
                    raw_video_list.append(_validate_and_pack_raw_video(video, vid))
                if self.normalize_v:
                    video = l2_normalize_np_array(video)
                video_list.append(video)
            min_len = min([len(e) for e in video_list])
            v_feat_list = [e[:min_len] for e in video_list]
            video = np.concatenate(v_feat_list, axis=-1)
            video_tensor = torch.from_numpy(video).view(video.shape[0], -1).contiguous()
            if self._preload_dtype is not None:
                video_tensor = video_tensor.to(dtype=self._preload_dtype)
            video_tensor = video_tensor.to(self._preload_device, non_blocking=True)
            self._video_cache[vid] = video_tensor
            if self.provide_semantic_raw:
                raw_v = torch.cat([e[:min_len] for e in raw_video_list], dim=-1).contiguous()
                self._raw_video_cache[vid] = raw_v.to(self._preload_device, non_blocking=True)

        for anno in self.label:
            qid = anno['qid']
            vid = anno.get('vid', None)
            if qid in self._query_cache:
                continue
            if 'internvideo2' in self.query_path:
                query = torch.load(nncore.join(self.query_path, f'qid{qid}.pt')).float().numpy()
            elif 'clip_text' in self.query_path:
                query = (np.load(nncore.join(self.query_path, f'qid{qid}.npz'))['last_hidden_state']
                         .astype(np.float32))
            else:
                raise ValueError(f"Unknown query path: {self.query_path}")
            if self.provide_semantic_raw:
                raw_t = _validate_and_extract_raw_text_stat(query, qid, vid=vid)
                self._raw_text_stat_cache[qid] = raw_t.to(self._preload_device, non_blocking=True)
            if self.normalize_q:
                query = l2_normalize_np_array(query)
            query_tensor = torch.from_numpy(query).view(query.shape[0], -1).contiguous()
            if self._preload_dtype is not None:
                query_tensor = query_tensor.to(dtype=self._preload_dtype)
            query_tensor = query_tensor.to(self._preload_device, non_blocking=True)
            self._query_cache[qid] = query_tensor

        dtype_bytes = 2 if self._preload_dtype in (torch.float16, torch.bfloat16) else 4
        total_video_mb = sum(v.numel() * dtype_bytes for v in self._video_cache.values()) / (1024 ** 2)
        total_query_mb = sum(q.numel() * dtype_bytes for q in self._query_cache.values()) / (1024 ** 2)
        print(
            f"[NewGrounding] Preloaded {len(self._video_cache)} videos (~{total_video_mb:.2f} MB) "
            f"and {len(self._query_cache)} queries (~{total_query_mb:.2f} MB) on {self._preload_device}"
            f" with dtype={self._preload_dtype or 'float32'}."
        )

    def bind_boundary(self, label, data):
        max_time = data['video'].data.size(0) / self.fps

        boundary = torch.Tensor(label['relevant_windows'])
        boundary = boundary.clamp(min=0, max=max_time)

        inds = boundary[:, 1] - boundary[:, 0] < 0
        for idx in inds.nonzero()[:, 0]:
            boundary[idx] = boundary[idx].roll(1)

        inds = boundary[:, 1] - boundary[:, 0] < 1 / self.fps
        for idx in inds.nonzero()[:, 0]:
            center = boundary[idx].sum() / 2
            center = center.clamp(min=0.5 / self.fps, max=max_time - 0.5 / self.fps)
            boundary[idx, 0] = center - 0.5 / self.fps
            boundary[idx, 1] = center + 0.5 / self.fps

        data['boundary'] = DataContainer(boundary, pad_value=float('inf'))
        return data

    def bind_saliency(self, label, data):
        num_clips = data['video'].data.size(0)

        if 'saliency_scores' in label and 'relevant_clip_ids' in label:
            saliency = torch.zeros(int(label['duration'] * self.fps))
            for idx, score in zip(label['relevant_clip_ids'], label['saliency_scores']):
                saliency[idx] = sum(score) / self.max_saliency
            assert saliency.size(0) >= num_clips and saliency.size(0) - num_clips < 5
            saliency = saliency[:num_clips]
        else:
            boundary_ind = data['boundary'].data * self.fps
            pos_clips = []
            for bnd in boundary_ind.tolist():
                pos_clips += list(range(math.ceil(bnd[0]), math.ceil(bnd[1])))
            assert len(pos_clips) > 0
            saliency = torch.zeros(num_clips)
            saliency[pos_clips] = 1

        nonzero_inds = saliency.nonzero()[:, 0].tolist()
        if len(nonzero_inds) == 0:
            pos_clip = torch.LongTensor([0])
        else:
            pos_clip = torch.LongTensor(random.sample(nonzero_inds, 1))

        data['saliency'] = DataContainer(saliency)
        data['pos_clip'] = DataContainer(pos_clip)
        return data

    def evaluate(self,
                 blobs,
                 nms_cfg=dict(type='normal', thres=0.7),
                 dump_template=None,
                 logger=None):

        def _flatten_blobs(items):
            flat = []
            for it in items:
                if isinstance(it, (list, tuple)):
                    for e in it:
                        if isinstance(e, dict) and '_out' in e:
                            inner = e['_out']
                            if isinstance(inner, (list, tuple)):
                                flat.extend(inner)
                            else:
                                flat.append(inner)
                        else:
                            flat.append(e)
                elif isinstance(it, dict) and '_out' in it:
                    inner = it['_out']
                    if isinstance(inner, (list, tuple)):
                        flat.extend(inner)
                    else:
                        flat.append(inner)
                else:
                    flat.append(it)
            return flat

        blobs = _flatten_blobs(blobs)

        out = []
        for blob in blobs:
            pred = dict(vid=blob['label']['vid'], qid=blob['label']['qid'])

            if 'top1_span' in blob:
                # Item 03: unified NewVTG decoding — pass straight through without
                # any second clamp, unit rounding, or NMS pass.
                if 'boundary' in blob:
                    pred['pred_relevant_windows'] = _to_py_list(blob['boundary'])
                if 'all_valid_boundary' in blob:
                    pred['all_valid_boundary'] = _to_py_list(blob['all_valid_boundary'])
                pred['top1_span'] = [float(x) for x in _to_py_list(blob['top1_span'])]
                if 'top1_cand_idx' in blob:
                    pred['top1_cand_idx'] = int(_to_py_scalar(blob['top1_cand_idx']))
                if 'n_valid_cands' in blob:
                    pred['n_valid_cands'] = int(_to_py_scalar(blob['n_valid_cands']))
                for key in ('g_logit', 'p_logit', 'gp_logit'):
                    if key in blob:
                        pred[key] = float(_to_py_scalar(blob[key]))
                if 'relavent_score' in blob:
                    pred['relavent_score'] = float(_to_py_scalar(blob['relavent_score']))
            elif 'boundary' in blob:
                # Legacy fallback for raw CausalVTG blobs without unified decoding.
                bnd = blob['boundary'].clone() if torch.is_tensor(blob['boundary']) else torch.tensor(blob['boundary'])

                inds = bnd[:, 1] < blob['label']['duration']
                bnd[:, :2] = bnd[:, :2].clamp(min=0, max=blob['label']['duration'])

                if self.unit is not None and self.unit > 0:
                    bnd[inds, :2] = torch.round(bnd[inds, :2] / self.unit) * self.unit

                if nms_cfg is not None:
                    assert nms_cfg['type'] in ('normal', 'linear', 'gaussian')

                    scores = bnd[:, -1]
                    pre_topk = nms_cfg.get('pre_topk', None)
                    if isinstance(pre_topk, int) and pre_topk > 0 and bnd.size(0) > pre_topk:
                        top_scores, top_idx = scores.topk(pre_topk, largest=True, sorted=True)
                        bnd = bnd[top_idx]
                        scores = top_scores

                    ntype = nms_cfg['type']
                    if ntype == 'normal':
                        order = scores.argsort(descending=True)
                        bnd_sorted = bnd[order]
                        if bnd_sorted.size(0) > 0:
                            cur = 0
                            while cur < bnd_sorted.size(0):
                                if cur + 1 >= bnd_sorted.size(0):
                                    break
                                iou = temporal_iou(bnd_sorted[cur:cur + 1, :-1], bnd_sorted[cur + 1:, :-1])[0]
                                th = nms_cfg.get('thres', 0.7)
                                mask = iou < th
                                if mask.any():
                                    kept_rest = bnd_sorted[cur + 1:][mask]
                                    bnd_sorted = torch.cat([bnd_sorted[:cur + 1], kept_rest], dim=0)
                                else:
                                    bnd_sorted = bnd_sorted[:cur + 1]
                                cur += 1
                        bnd = bnd_sorted
                        if bnd.size(0) > 0:
                            _, order2 = bnd[:, -1].sort(descending=True)
                            bnd = bnd[order2]
                    else:
                        K = bnd.size(0)
                        if K > 0:
                            bnd_scores = bnd[:, -1].clone()
                            processed = torch.zeros(K, dtype=torch.bool, device=bnd.device)
                            th = nms_cfg.get('thres', 0.7)
                            sigma = nms_cfg.get('sigma', 0.5)
                            for _ in range(K):
                                cur_mask = ~processed
                                if not cur_mask.any():
                                    break
                                cur_rel = torch.where(
                                    cur_mask, bnd_scores,
                                    torch.tensor(float('-inf'), device=bnd.device, dtype=bnd_scores.dtype))
                                cur_idx = int(cur_rel.argmax().item())
                                processed[cur_idx] = True

                                rest_mask = ~processed
                                if rest_mask.any():
                                    rest_idx = rest_mask.nonzero(as_tuple=False).squeeze(1)
                                    iou = temporal_iou(bnd[cur_idx:cur_idx + 1, :-1], bnd[rest_idx, :-1])[0]
                                    if ntype == 'linear':
                                        bnd_scores[rest_idx] = bnd_scores[rest_idx] * (1 - iou)
                                    else:
                                        bnd_scores[rest_idx] = bnd_scores[rest_idx] * torch.exp(-(iou ** 2) / sigma)

                            new_scores, final_order = bnd_scores.sort(descending=True)
                            bnd[:, -1] = new_scores
                            bnd = bnd[final_order]

                pred['pred_relevant_windows'] = bnd.tolist()

                if 'relavent_score' in blob:
                    pred['relavent_score'] = float(_to_py_scalar(blob['relavent_score']))

            if 'saliency' in blob:
                pred['pred_saliency_scores'] = _to_py_list(blob['saliency'])

            out.append(pred)

        if dump_template is not None:
            json_out = []
            for pred in out:
                json_pred = {
                    'vid': pred['vid'],
                    'qid': pred['qid'],
                    'pred_relevant_windows': pred.get('pred_relevant_windows', []),
                    'pred_saliency_scores': pred.get('pred_saliency_scores', []),
                }
                for key in ('relavent_score', 'g_logit', 'p_logit', 'gp_logit'):
                    if key in pred:
                        json_pred[key] = float(_to_py_scalar(pred[key]))
                for key in ('top1_cand_idx', 'n_valid_cands'):
                    if key in pred:
                        json_pred[key] = int(_to_py_scalar(pred[key]))
                if 'top1_span' in pred:
                    json_pred['top1_span'] = [float(x) for x in _to_py_list(pred['top1_span'])]
                if 'all_valid_boundary' in pred:
                    json_pred['all_valid_boundary'] = _to_py_list(pred['all_valid_boundary'])
                json_out.append(json_pred)

            split_name = 'val' if ('val' in self.label_path or 'dev' in self.label_path) else 'test'
            out_path = dump_template.format(split_name)
            if logger is not None:
                logger.info(f'Dumping inference outputs to {out_path}...')
            nncore.dump(json_out, out_path)
            return

        label = nncore.load(self.label_path)
        results = vtg_eval(out, label)['brief']
        return results
