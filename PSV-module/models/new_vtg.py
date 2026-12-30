import torch
import torch.nn as nn
import torch.nn.functional as F
from nncore.nn import MODELS, build_loss, build_model

from .generator import PointGenerator
from .ncps import (
    _fp32_autocast_guard,
    build_batch_conflict_matrix,
    build_query_conflict_table,
    compute_conflict_breakdown,
    decode_candidates_unified,
    masked_mean_pool,
)


def _extract_fps_list(fps_field, batch_size):
    if torch.is_tensor(fps_field):
        return [float(x.item()) for x in fps_field.view(-1)]
    if isinstance(fps_field, (int, float)):
        return [float(fps_field)] * batch_size
    return [float(x.item()) if torch.is_tensor(x) else float(x) for x in fps_field]


@MODELS.register()
class NewVTG(nn.Module):
    def __init__(
        self,
        dim_q,
        dim_v,
        hidden_dims,
        strides=(1, 2, 4, 8),
        buffer_size=1024,
        max_num_moment=50,
        merge_cls_sal=True,
        adapter_cfg=None,
        pyramid_cfg=None,
        pooling_cfg=None,
        class_head_cfg=None,
        coord_head_cfg=None,
        loss_cfg=None,
        train_label_path=None,
        conflict_min_video_len=5.0,
        use_neg=True,
        use_clean_neg=True,
        enable_neg_peak=False,
        decode_round_unit=None,
        decode_nms_cfg=None,
        semantic_head_cfg=None,
    ):
        super(NewVTG, self).__init__()

        self.adapter = build_model(adapter_cfg, dim_q, dim_v, hidden_dims)
        self.pyramid = build_model(pyramid_cfg, hidden_dims, strides)
        self.pooling = build_model(pooling_cfg, hidden_dims)

        self.class_head = build_model(class_head_cfg, hidden_dims, 1)
        self.coord_head = build_model(coord_head_cfg, hidden_dims, 2)

        self.strides = tuple(strides)
        self.generator = PointGenerator(self.strides, buffer_size)
        self.coef = nn.Parameter(torch.ones(len(self.strides)))
        self.loss = build_loss(loss_cfg)

        self.max_num_moment = max_num_moment
        self.merge_cls_sal = merge_cls_sal
        self.use_neg = bool(use_neg)
        self.use_clean_neg = bool(use_clean_neg)
        self.enable_neg_peak = bool(enable_neg_peak)
        self.decode_round_unit = decode_round_unit
        self.decode_nms_cfg = decode_nms_cfg
        self.last_neg_meta = None

        self.conflict_table = (
            build_query_conflict_table(train_label_path, conflict_min_video_len, strict=True)
            if (self.use_clean_neg and train_label_path is not None)
            else {}
        )

        self.contrastive_head = nn.Sequential(
            nn.LayerNorm(hidden_dims * 2),
            nn.Linear(hidden_dims * 2, 1),
        )

        self.semantic_head = build_model(semantic_head_cfg) if semantic_head_cfg is not None else None

    def _run_pyramid_heads(self, video_emb, video_msk):
        pymid, pymid_msk = self.pyramid(video_emb, video_msk, return_mask=True)
        point = self.generator(pymid)
        with _fp32_autocast_guard(video_emb):
            out_class = torch.cat([self.class_head(e.float(), m) for e, m in zip(pymid, pymid_msk)], dim=1)
            if self.coord_head is not None:
                out_coord = torch.cat(
                    [
                        self.coord_head(e.float(), m).exp() * self.coef[i]
                        for i, (e, m) in enumerate(zip(pymid, pymid_msk))
                    ],
                    dim=1,
                )
            else:
                out_coord = None
        return pymid, pymid_msk, point, out_class, out_coord

    def _run_pyramid_class_only(self, video_emb, video_msk):
        """Class-only pyramid pass for negative videos (no coord_head, no coef, no RNG)."""
        pymid, pymid_msk = self.pyramid(video_emb, video_msk, return_mask=True)
        with _fp32_autocast_guard(video_emb):
            out_class = torch.cat([self.class_head(e.float(), m) for e, m in zip(pymid, pymid_msk)], dim=1)
        return pymid, pymid_msk, out_class

    def forward(self, data, mode="test"):
        self.last_neg_meta = None
        b, t = data["video"].size()[:2]
        video, query = data["video"], data["query"]

        video_msk = torch.where(video[:, :, 0].isfinite(), 1, 0)
        video = video.masked_fill(~video.isfinite(), 0.0)
        video_ = video.float()

        query_msk = torch.where(query[:, :, 0].isfinite(), 1, 0)
        query = query.masked_fill(~query.isfinite(), 0.0)
        query_ = query.float()

        # Positive branch
        video_emb, query_emb = self.adapter(video_, query_, video_msk, query_msk, mode=mode)
        pymid, pymid_msk, point, out_class, out_coord = self._run_pyramid_heads(video_emb, video_msk)

        with _fp32_autocast_guard(video_emb):
            v_bar = masked_mean_pool(video_emb.float(), video_msk)
            q_bar = masked_mean_pool(query_emb.float(), query_msk)
            relavent_score = self.contrastive_head(torch.cat([v_bar, q_bar], dim=-1))

        data["relavent_score"] = relavent_score

        # Negative branches (train & val loss logging; exact RNG parity regardless of enable_neg_peak)
        if mode != "test" and self.use_neg:
            label = data["label"]
            device = video_.device
            ar = torch.arange(b, device=device)

            if self.use_clean_neg:
                conflict_mat = build_batch_conflict_matrix(label, self.conflict_table, device)
                active_table = self.conflict_table
            else:
                vids = [str(item.get("vid", idx)) for idx, item in enumerate(label)]
                conflict_mat = torch.tensor(
                    [[vids[i] == vids[j] for j in range(b)] for i in range(b)],
                    dtype=torch.bool,
                    device=device,
                )
                active_table = None

            # 1. Circular-shift negative
            shift_idx = (ar + 1) % b
            shift_video_ = video_[shift_idx]
            shift_video_msk = video_msk[shift_idx]
            shift_neg_valid = ~conflict_mat[ar, shift_idx]

            shift_v, shift_q = self.adapter(shift_video_, query_, shift_video_msk, query_msk, mode=None)
            with _fp32_autocast_guard(shift_v):
                shift_score = self.contrastive_head(
                    torch.cat(
                        [
                            masked_mean_pool(shift_v.float(), shift_video_msk),
                            masked_mean_pool(shift_q.float(), query_msk),
                        ],
                        dim=-1,
                    )
                )

            # 2. Hard negative (most similar query video excluding conflicts)
            with _fp32_autocast_guard(query_emb):
                q_feat = masked_mean_pool(query_emb.float(), query_msk)
                sim_mat = F.cosine_similarity(q_feat.unsqueeze(1), q_feat.unsqueeze(0), dim=-1)
                sim_clean = sim_mat.masked_fill(conflict_mat, -1e4)
                hard_neg_valid = (~conflict_mat).any(dim=1)
                topk_inds = sim_clean.argmax(dim=1)

            hard_video_ = video_[topk_inds]
            hard_video_msk = video_msk[topk_inds]
            hard_v, hard_q = self.adapter(hard_video_, query_, hard_video_msk, query_msk, mode=None)
            with _fp32_autocast_guard(hard_v):
                hard_score = self.contrastive_head(
                    torch.cat(
                        [
                            masked_mean_pool(hard_v.float(), hard_video_msk),
                            masked_mean_pool(hard_q.float(), query_msk),
                        ],
                        dim=-1,
                    )
                )

            data["neg_relavent_score"] = torch.cat([shift_score, hard_score], dim=0)
            data["neg_mask"] = torch.cat([shift_neg_valid, hard_neg_valid], dim=0)

            # Detached negative-pair metadata for logging/auditing (never placed in output)
            pos_vids = [str(item.get("vid", idx)) for idx, item in enumerate(label)]
            shift_idx_list = shift_idx.detach().cpu().tolist()
            hard_idx_list = topk_inds.detach().cpu().tolist()
            s_vid_blk, s_txt_blk = compute_conflict_breakdown(label, active_table, shift_idx_list)
            h_vid_blk, h_txt_blk = compute_conflict_breakdown(label, active_table, hard_idx_list)
            used_strides = [s for s in self.strides if t >= s]
            pyd_shapes = [int(e.size(1)) for e in pymid]

            self.last_neg_meta = dict(
                pos_vids=pos_vids,
                shift_vids=[pos_vids[j] for j in shift_idx_list],
                hard_vids=[pos_vids[j] for j in hard_idx_list],
                shift_valid=shift_neg_valid.detach().cpu().tolist(),
                hard_valid=hard_neg_valid.detach().cpu().tolist(),
                shift_same_vid_blocks=s_vid_blk,
                shift_same_text_blocks=s_txt_blk,
                hard_same_vid_blocks=h_vid_blk,
                hard_same_text_blocks=h_txt_blk,
                shift_hard_dup_rate=float(
                    sum(1 for a, c in zip(shift_idx_list, hard_idx_list) if a == c) / max(b, 1)
                ),
                pyd_shapes=pyd_shapes,
                strides=list(used_strides),
            )

            # Class-only negative candidate logits for NCPS peak supervision
            if self.enable_neg_peak or getattr(self.loss, "loss_peak_weight", 0.0) > 0:
                s_pymid, s_pmsk, s_cls = self._run_pyramid_class_only(shift_v, shift_video_msk)
                h_pymid, h_pmsk, h_cls = self._run_pyramid_class_only(hard_v, hard_video_msk)
                data["neg_cls_logits"] = torch.cat([s_cls.squeeze(-1), h_cls.squeeze(-1)], dim=0)
                data["neg_pymid_msk"] = torch.cat(
                    [torch.cat(s_pmsk, dim=1), torch.cat(h_pmsk, dim=1)], dim=0
                )
                data["neg_pair_valid"] = torch.cat([shift_neg_valid, hard_neg_valid], dim=0)
                data["neg_pair_weight"] = torch.full((2 * b,), 0.5, device=device, dtype=torch.float32)
                data["neg_strides"] = list(used_strides)
                data["neg_pyd_shapes"] = [int(e.size(1)) for e in s_pymid]

        with _fp32_autocast_guard(video_emb):
            video_emb_f = video_emb.float()
            query_pool = self.pooling(query_emb.float(), query_msk)
            output = dict(_avg_factor=b)

            if mode != "test":
                data["point"] = point
                data["video_emb"] = video_emb_f
                data["query_emb"] = query_pool
                data["video_msk"] = video_msk
                data["pymid_msk"] = pymid_msk
                data["out_class"] = out_class
                data["out_coord"] = out_coord
                output = self.loss(data, output)

            if mode != "train":
                out_class_sig = out_class.sigmoid()
                out_score = F.cosine_similarity(video_emb_f, query_pool, dim=-1)
                pyd_shape = [e.size(1) for e in pymid]
                valid_lens = video_msk.sum(dim=1).to(torch.long).tolist()
                labels_list = data.get("label", [None] * b)
                fps_list = _extract_fps_list(data["fps"], b)
                durations = [
                    lbl.get("duration", None) if isinstance(lbl, dict) else None for lbl in labels_list
                ]

                decoded = decode_candidates_unified(
                    point=point,
                    out_coord=out_coord,
                    out_class=out_class,
                    pymid_msk=pymid_msk,
                    valid_lens=valid_lens,
                    fps_list=fps_list,
                    durations=durations,
                    max_num_moment=self.max_num_moment,
                    min_width_frames=0.5,
                    round_unit=self.decode_round_unit,
                    nms_cfg=self.decode_nms_cfg,
                )

                out_list = []
                for i in range(b):
                    ti = valid_lens[i]
                    pyd_class_i = out_class_sig[i, :, 0].split(pyd_shape)
                    saliency_i = []
                    for shape, score in zip(pyd_shape, pyd_class_i):
                        if ti >= shape:
                            rep = max(1, int(ti / shape))
                            score = score.repeat_interleave(rep)
                            if score.size(0) < ti:
                                score = torch.cat((score, score[-1:].repeat(ti - score.size(0))))
                            else:
                                score = score[:ti]
                        else:
                            scale = max(1, int(shape / max(1, ti)))
                            score = F.max_pool1d(score.unsqueeze(0), scale, stride=scale)[0][:ti]
                        saliency_i.append(score)
                    saliency_i = torch.stack(saliency_i).amax(dim=0)
                    if self.merge_cls_sal:
                        saliency_i = saliency_i * out_score[i, :ti]

                    dec_i = decoded[i]
                    g_val = float(relavent_score[i, 0].float().item())
                    p_val = dec_i["p_logit"]
                    out_list.append(
                        dict(
                            label=labels_list[i],
                            boundary=dec_i["boundary"],
                            all_valid_boundary=dec_i["all_valid_boundary"],
                            top1_cand_idx=dec_i["top1_cand_idx"],
                            top1_span=dec_i["top1_span"],
                            n_valid_cands=dec_i["n_valid_cands"],
                            g_logit=g_val,
                            p_logit=p_val,
                            gp_logit=g_val + p_val,
                            relavent_score=relavent_score[i : i + 1, 0].float().sigmoid(),
                            saliency=saliency_i,
                        )
                    )

                if self.semantic_head is not None:
                    if "semantic_video_raw" not in data or "semantic_text_stat" not in data:
                        raise ValueError(
                            "NCPSSemanticHead requires 'semantic_video_raw' and 'semantic_text_stat' in data batch. "
                            "Enable provide_semantic_raw=True in the dataset config."
                        )
                    sem_v_raw = data["semantic_video_raw"]
                    sem_v_msk = torch.where(sem_v_raw[:, :, 0].isfinite(), 1, 0)
                    if not torch.equal(sem_v_msk, video_msk):
                        raise ValueError(
                            "Mismatch between 'semantic_video_raw' valid-frame mask and 'video' valid-frame mask."
                        )
                    sem_v_raw = sem_v_raw.masked_fill(~sem_v_raw.isfinite(), 0.0)
                    gp_tensor = torch.tensor(
                        [o["gp_logit"] for o in out_list],
                        device=sem_v_raw.device,
                        dtype=torch.float32,
                    )
                    sem_out = self.semantic_head(
                        sem_v_raw,
                        sem_v_msk,
                        data["semantic_text_stat"],
                        gp_tensor,
                    )
                    sem_ev = sem_out["semantic_evidence"].detach().cpu().tolist()
                    sem_lg = sem_out["semantic_logit"].detach().cpu().tolist()
                    sem_ac = sem_out["semantic_accept"].detach().cpu().tolist()
                    sem_thr = float(sem_out["semantic_threshold"])
                    for i in range(b):
                        out_list[i]["semantic_evidence"] = [float(x) for x in sem_ev[i]]
                        out_list[i]["semantic_logit"] = float(sem_lg[i])
                        out_list[i]["semantic_accept"] = bool(sem_ac[i])
                        out_list[i]["semantic_threshold"] = sem_thr

                output["_out"] = out_list[0] if b == 1 else out_list

        return output
