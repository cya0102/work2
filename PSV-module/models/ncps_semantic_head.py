"""Single-model frozen clip-level semantic rejection head for NCPS-VTG (R01)."""
import json

import torch
import torch.nn as nn
import torch.nn.functional as F
from nncore.nn import MODELS

from .ncps import _fp32_autocast_guard


@MODELS.register()
class NCPSSemanticHead(nn.Module):
    """Clip-level linear visual/text projection + 6-dim logistic calibration head.

    All buffers (training normalization statistics, calibration parameters, logit
    scale, and decision threshold) are stored inside the model state_dict so a
    single checkpoint is sufficient for standalone inference.
    """

    def __init__(
        self,
        dim_v=768,
        dim_t=8192,
        proj_dim=384,
        logit_scale=18.0,
        smooth_kernel=5,
        clamp_z=6.0,
        default_threshold=0.6,
    ):
        super().__init__()
        self.dim_v = int(dim_v)
        self.dim_t = int(dim_t)
        self.proj_dim = int(proj_dim)
        self.smooth_kernel = int(smooth_kernel)
        if self.smooth_kernel < 1 or self.smooth_kernel % 2 == 0:
            raise ValueError(f"smooth_kernel must be a positive odd integer, got {smooth_kernel}")
        self.clamp_z = float(clamp_z)

        self.vision = nn.Linear(self.dim_v, self.proj_dim)
        self.text = nn.Linear(self.dim_t, self.proj_dim)

        self.register_buffer("text_mean", torch.zeros(self.dim_t, dtype=torch.float32))
        self.register_buffer("text_std", torch.ones(self.dim_t, dtype=torch.float32))
        self.register_buffer("visual_mean", torch.zeros(self.dim_v, dtype=torch.float32))
        self.register_buffer("visual_std", torch.ones(self.dim_v, dtype=torch.float32))

        self.register_buffer("cal_mean", torch.zeros(6, dtype=torch.float32))
        self.register_buffer("cal_scale", torch.ones(6, dtype=torch.float32))
        self.register_buffer("cal_weight", torch.zeros(6, dtype=torch.float32))
        self.register_buffer("cal_bias", torch.zeros(1, dtype=torch.float32))
        self.register_buffer("cal_threshold", torch.tensor([float(default_threshold)], dtype=torch.float32))
        self.register_buffer("logit_scale", torch.tensor([float(logit_scale)], dtype=torch.float32))

    @torch.no_grad()
    def load_from_offline(self, head_pt_path, cal_json_path):
        """Populate projection weights and calibration buffers from offline artifacts."""
        head_sd = torch.load(head_pt_path, weights_only=True, map_location="cpu")
        with open(cal_json_path, "r", encoding="utf-8") as f:
            cal = json.load(f)

        required_head_keys = ("text_mean", "text_std", "visual_mean", "visual_std", "text", "vision")
        for k in required_head_keys:
            if k not in head_sd:
                raise KeyError(f"Missing key '{k}' in {head_pt_path}")

        def _copy_buf(name, tensor):
            t = tensor.detach().to(dtype=torch.float32, device=getattr(self, name).device).reshape_as(getattr(self, name))
            if not torch.isfinite(t).all():
                raise ValueError(f"Non-finite values detected in buffer '{name}'")
            getattr(self, name).copy_(t)

        _copy_buf("text_mean", head_sd["text_mean"])
        _copy_buf("text_std", head_sd["text_std"])
        _copy_buf("visual_mean", head_sd["visual_mean"])
        _copy_buf("visual_std", head_sd["visual_std"])

        if (self.text_std <= 0).any() or (self.visual_std <= 0).any():
            raise ValueError("Non-positive std detected in head normalization statistics")

        self.text.weight.copy_(head_sd["text"]["weight"].to(dtype=torch.float32, device=self.text.weight.device))
        self.text.bias.copy_(head_sd["text"]["bias"].to(dtype=torch.float32, device=self.text.bias.device))
        self.vision.weight.copy_(head_sd["vision"]["weight"].to(dtype=torch.float32, device=self.vision.weight.device))
        self.vision.bias.copy_(head_sd["vision"]["bias"].to(dtype=torch.float32, device=self.vision.bias.device))

        if not (
            torch.isfinite(self.text.weight).all()
            and torch.isfinite(self.text.bias).all()
            and torch.isfinite(self.vision.weight).all()
            and torch.isfinite(self.vision.bias).all()
        ):
            raise ValueError("Non-finite projection weights detected in head.pt")

        _copy_buf("cal_mean", torch.tensor(cal["mean"], dtype=torch.float32))
        _copy_buf("cal_scale", torch.tensor(cal["scale"], dtype=torch.float32))
        _copy_buf("cal_weight", torch.tensor(cal["weight"], dtype=torch.float32))
        _copy_buf("cal_bias", torch.tensor([float(cal["bias"])], dtype=torch.float32))
        _copy_buf("cal_threshold", torch.tensor([float(cal["threshold"])], dtype=torch.float32))
        if (self.cal_scale <= 0).any():
            raise ValueError("Non-positive scale detected in calibration JSON")

        return self

    def forward(self, video_raw, video_msk, text_stat, gp_logit):
        """Compute semantic evidence, calibrated logit, and binary accept decision in FP32.

        Args:
            video_raw: [B, T, dim_v] raw (unnormalized) video clip features; padded slots masked.
            video_msk: [B, T] integer/bool mask (1 = valid clip, 0 = padded).
            text_stat: [B, dim_t] raw text stat cat([tokens[-1], tokens[1:].mean(0)]).
            gp_logit: [B] backbone g_logit + p_logit scores.
        """
        if video_raw.ndim != 3 or video_raw.size(-1) != self.dim_v:
            raise ValueError(f"Expected video_raw [B, T, {self.dim_v}], got {tuple(video_raw.shape)}")
        b, t, _ = video_raw.shape
        if video_msk.shape != (b, t):
            raise ValueError(f"Expected video_msk [{b}, {t}], got {tuple(video_msk.shape)}")
        if text_stat.shape != (b, self.dim_t):
            raise ValueError(f"Expected text_stat [{b}, {self.dim_t}], got {tuple(text_stat.shape)}")
        if gp_logit.ndim != 1 or gp_logit.size(0) != b:
            raise ValueError(f"Expected gp_logit [{b}], got {tuple(gp_logit.shape)}")

        pad = self.smooth_kernel // 2
        with _fp32_autocast_guard(video_raw):
            scale = self.logit_scale.squeeze().float()
            thr = self.cal_threshold.squeeze().float()
            bias = self.cal_bias.squeeze().float()

            v_mean = self.visual_mean.float()
            v_std = self.visual_std.float()
            t_mean = self.text_mean.float()
            t_std = self.text_std.float()
            c_mean = self.cal_mean.float()
            c_scale = self.cal_scale.float()
            c_weight = self.cal_weight.float()

            ev_list = []
            logit_list = []
            accept_list = []
            for i in range(b):
                lv = int(video_msk[i].sum().item())
                if lv < 1:
                    raise ValueError(f"Sample {i} in batch has zero valid video frames")
                frames = video_raw[i, :lv].float()
                if not torch.isfinite(frames).all():
                    raise ValueError(f"Sample {i} has non-finite raw video features")
                t_raw = text_stat[i].float()
                if not torch.isfinite(t_raw).all():
                    raise ValueError(f"Sample {i} has non-finite raw text stat features")

                v_norm = F.normalize(frames, dim=-1)
                v_z = ((v_norm - v_mean) / v_std).clamp(-self.clamp_z, self.clamp_z)
                v_proj = F.linear(v_z, self.vision.weight.float(), self.vision.bias.float())

                t_z = ((t_raw - t_mean) / t_std).clamp(-self.clamp_z, self.clamp_z)
                q_proj = F.normalize(
                    F.linear(t_z, self.text.weight.float(), self.text.bias.float()),
                    dim=0,
                )

                curve = scale * (F.normalize(v_proj, dim=-1) @ q_proj)
                smooth = F.avg_pool1d(
                    curve.view(1, 1, -1),
                    kernel_size=self.smooth_kernel,
                    stride=1,
                    padding=pad,
                )
                e0 = curve.mean()
                e1 = smooth.max()
                e2 = scale * (F.normalize(v_proj.sum(dim=0), dim=0) @ q_proj)
                e3 = curve.max()

                ev = torch.stack([e0, e1, e2, e3], dim=0)
                gp_i = gp_logit[i].float()
                x6 = torch.stack([gp_i, gp_i.clamp(-1.0, 1.0), e0, e1, e2, e3], dim=0)
                sem_logit = ((x6 - c_mean) / c_scale) @ c_weight + bias
                ev_list.append(ev)
                logit_list.append(sem_logit)
                accept_list.append(sem_logit >= thr)

            return dict(
                semantic_evidence=torch.stack(ev_list, dim=0),
                semantic_logit=torch.stack(logit_list, dim=0),
                semantic_accept=torch.stack(accept_list, dim=0),
                semantic_threshold=float(thr.item()),
            )
