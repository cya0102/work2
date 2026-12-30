# Copyright (c) Ye Liu. Licensed under the BSD 3-Clause License.
# Modified for batch-padding invariance in NCPS-VTG.

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from nncore.nn import MODELS


class Permute(nn.Module):
    def __init__(self):
        super(Permute, self).__init__()

    def forward(self, x):
        return x.transpose(-1, -2)


class MaskedDownsampleStage(nn.Module):
    """Single stride-2 downsampling stage with strict valid-bin masking (min_pool)."""

    def __init__(self, dims):
        super().__init__()
        self.conv = nn.Conv1d(dims, dims, kernel_size=2, stride=2)
        self.norm = nn.LayerNorm(dims)
        self.act = nn.ReLU(inplace=False)

    def forward(self, x, mask):
        x = x * mask.to(dtype=x.dtype).unsqueeze(-1)
        h = self.conv(x.transpose(-1, -2)).transpose(-1, -2)
        h = self.act(self.norm(h))
        # A stride-2 bin is valid iff BOTH input bins are valid -> exact match to unpadded floor(L / 2).
        next_mask = (F.avg_pool1d(mask.float(), kernel_size=2, stride=2) >= 1.0 - 1e-6).long()
        h = h * next_mask.to(dtype=h.dtype).unsqueeze(-1)
        return h, next_mask


@MODELS.register()
class ConvPyramid(nn.Module):
    def __init__(self, dims, strides):
        super(ConvPyramid, self).__init__()
        self.strides = strides
        self.blocks = nn.ModuleList()
        for s in strides:
            p = int(math.log2(s))
            if p == 0:
                self.blocks.append(nn.ReLU(inplace=False))
            elif p > 0:
                self.blocks.append(nn.ModuleList([MaskedDownsampleStage(dims) for _ in range(p)]))
            else:
                raise ValueError(f"Unsupported fractional stride {s} in NCPS-VTG ConvPyramid")

    def forward(self, x, mask, return_mask=False):
        pymid, pymid_msk = [], []
        x_clean = x * mask.to(dtype=x.dtype).unsqueeze(-1)

        for s, blk in zip(self.strides, self.blocks):
            if x_clean.size(1) < s:
                continue
            if s == 1:
                h = blk(x_clean) * mask.to(dtype=x_clean.dtype).unsqueeze(-1)
                cur_m = mask
            else:
                h, cur_m = x_clean, mask
                for stage in blk:
                    h, cur_m = stage(h, cur_m)
            pymid.append(h)
            if return_mask:
                pymid_msk.append(cur_m)

        if return_mask:
            return pymid, pymid_msk
        return pymid


@MODELS.register()
class AdaPooling(nn.Module):
    def __init__(self, dims):
        super(AdaPooling, self).__init__()
        self.att = nn.Linear(dims, 1, bias=False)

    def forward(self, x, mask):
        a = self.att(x) + torch.where(mask.unsqueeze(2) == 1, 0.0, float("-inf"))
        a = a.softmax(dim=1)
        x = torch.matmul(x.transpose(1, 2), a)
        return x.squeeze(2).unsqueeze(1)


@MODELS.register()
class ConvHead(nn.Module):
    """Mask-aware 1D conv head: zeros invalid/padded frames before every kernel=3 conv."""

    def __init__(self, dims, out_dims, kernal_size=3):
        super(ConvHead, self).__init__()
        pad = kernal_size // 2
        self.conv1 = nn.Conv1d(dims, dims, kernal_size, padding=pad)
        self.act = nn.ReLU(inplace=False)
        self.conv2 = nn.Conv1d(dims, out_dims, kernal_size, padding=pad)

    def forward(self, x, mask=None):
        if mask is not None:
            m = mask.to(dtype=x.dtype).unsqueeze(-1)
            x = x * m
        h = self.act(self.conv1(x.transpose(-1, -2)).transpose(-1, -2))
        if mask is not None:
            h = h * m
        out = self.conv2(h.transpose(-1, -2)).transpose(-1, -2)
        if mask is not None:
            out = out * m
        return out
