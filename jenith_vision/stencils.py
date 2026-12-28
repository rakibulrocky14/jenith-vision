"""Spatial stencil primitives, patch embeddings, downsampling merges, and stage positions.

Standalone, reusable components for Jenith Vision networks:
  - ``stencil9`` / ``b3_taps``: learned per-channel 9-tap stencils (depthwise backend)
  - ``PatchEmbed`` / ``PatchMerge``: lossless PixelUnshuffle + Linear stem and 2x merges
  - ``StagePosition`` / ``DropPath``: bilinear-resizable stage position bias and stochastic depth
  - Experimental variants: ``MomentPatchEmbed``, ``FineSidecar``, ``FinePatchEmbed``,
    ``LiftMerge``, ``MomentMerge``
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# 9-tap stencil offsets (dy, dx): center, up, down, left, right, UL, UR, DL, DR
_OFFSETS = [
    (0, 0), (-1, 0), (1, 0), (0, -1), (0, 1),
    (-1, -1), (-1, 1), (1, -1), (1, 1),
]
T_C, T_U, T_D, T_L, T_R = 0, 1, 2, 3, 4


def stencil9(h: torch.Tensor, w: torch.Tensor, d: int) -> torch.Tensor:
    """Per-channel 9-tap stencil of ``h`` (B, H, W, C) with weights ``w`` (9, C) at dilation ``d``
    and reflect/replicate padding (depthwise execution backend, CUDA-graph safe)."""
    B, H, W, C = h.shape
    x = h.permute(0, 3, 1, 2)
    xp = F.pad(x, (d, d, d, d), mode="reflect" if d < min(H, W) else "replicate")
    w = w.to(dtype=xp.dtype)
    kernel = torch.stack(
        [w[5], w[1], w[6], w[3], w[0], w[4], w[7], w[2], w[8]], dim=1
    ).reshape(C, 1, 3, 3)
    if xp.is_cuda:
        xp = xp.contiguous(memory_format=torch.channels_last)
        kernel = kernel.contiguous(memory_format=torch.channels_last)
    return F.conv2d(xp, kernel, groups=C, dilation=d).permute(0, 2, 3, 1)


def b3_taps(levels: int, dim: int) -> torch.Tensor:
    """B3-spline blur initialization for cascade stencils: (levels, 9, dim)."""
    w = torch.zeros(levels, 9, dim)
    w[:, 0, :] = 0.25
    w[:, 1:5, :] = 0.125
    w[:, 5:9, :] = 0.0625
    return w


def _stencil_init(steps: int, dim: int) -> torch.Tensor:
    """Filter-bank init for the free 9-tap stencil (identity, diffusion, sharpening, gradient)."""
    w = torch.zeros(steps, 9, dim)
    for s in range(steps):
        for c in range(dim):
            kind = (c + s) % 4
            if kind == 0:
                w[s, 0, c] = 1.0
            elif kind == 1:
                w[s, 0, c] = 0.2
                w[s, 1:5, c] = 0.2
            elif kind == 2:
                w[s, 0, c] = 1.5
                w[s, 1:5, c] = -0.125
            else:
                if (c // 4) % 2 == 0:
                    w[s, 3, c] = -0.5
                    w[s, 4, c] = 0.5
                else:
                    w[s, 1, c] = -0.5
                    w[s, 2, c] = 0.5
    return w


def _per_stage(value, num_stages: int, name: str) -> List:
    if isinstance(value, (list, tuple)):
        if len(value) != num_stages:
            raise ValueError(f"{name} must have {num_stages} entries, got {len(value)}")
        return list(value)
    return [value] * num_stages


def _per_stage_dilations(value, num_stages: int) -> List[Tuple[int, ...]]:
    if isinstance(value, (list, tuple)) and value and all(
        isinstance(v, (list, tuple)) for v in value
    ):
        if len(value) != num_stages:
            raise ValueError(f"dilations must have {num_stages} entries, got {len(value)}")
        return [tuple(v) for v in value]
    return [tuple(value)] * num_stages


class DropPath(nn.Module):
    """Stochastic depth — drops entire residual branches during training."""

    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.drop_prob == 0.0:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor = torch.floor(random_tensor + keep_prob)
        return x / keep_prob * random_tensor


class PatchEmbed(nn.Module):
    """Lossless PixelUnshuffle + Linear patch embedding."""

    def __init__(self, in_chans: int = 3, embed_dim: int = 64, patch_size: int = 4, patch_mlp: bool = False):
        super().__init__()
        self.patch_size = patch_size
        self.in_chans = in_chans
        self.unshuffle = nn.PixelUnshuffle(patch_size)
        self.unshuffled_dim = in_chans * patch_size ** 2
        self.patch_pos = nn.Parameter(torch.zeros(1, 1, patch_size ** 2, in_chans))
        nn.init.trunc_normal_(self.patch_pos, std=0.02)
        if patch_mlp:
            self.proj = nn.Sequential(
                nn.Linear(self.unshuffled_dim, embed_dim),
                nn.SiLU(),
                nn.Linear(embed_dim, embed_dim),
            )
        else:
            self.proj = nn.Linear(self.unshuffled_dim, embed_dim)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        p = self.patch_size
        x = self.unshuffle(x)
        x = x.permute(0, 2, 3, 1)
        x = x.reshape(B, H // p, W // p, p * p, C)
        x = x + self.patch_pos
        x = x.reshape(B, H // p, W // p, -1)
        x = self.proj(x)
        x = self.norm(x)
        return x


class MomentPatchEmbed(PatchEmbed):
    """PatchEmbed + in-patch second moment of the four sub-cell responses."""

    def __init__(self, in_chans: int = 3, embed_dim: int = 64, patch_size: int = 8,
                 m2_dim: int = 24, m2_eps: float = 1e-3):
        super().__init__(in_chans, embed_dim, patch_size, patch_mlp=False)
        if patch_size % 2:
            raise ValueError("the second-moment embed needs an even patch size")
        self.m2_dim = d = int(m2_dim)
        self.m2_eps = float(m2_eps)
        self.cell = patch_size // 2
        self.m2_V = nn.Linear(in_chans * self.cell ** 2, d, bias=False)
        self.m2_Q = nn.Linear(d * (d + 1) // 2, embed_dim, bias=False)
        self.m2_Q._special_init = True
        nn.init.zeros_(self.m2_Q.weight)
        iu = torch.triu_indices(d, d)
        self.register_buffer("m2_i", iu[0].clone(), persistent=False)
        self.register_buffer("m2_j", iu[1].clone(), persistent=False)

    def cell_tokens(self, x: torch.Tensor) -> torch.Tensor:
        return F.pixel_unshuffle(x, self.cell).permute(0, 2, 3, 1)

    def moment_from_cells(self, a: torch.Tensor) -> torch.Tensor:
        B, H2, W2, d = a.shape
        h, w = H2 // 2, W2 // 2
        a = a.reshape(B, h, 2, w, 2, d).permute(0, 1, 3, 2, 4, 5).reshape(B, h, w, 4, d)
        S = (a[..., self.m2_i] * a[..., self.m2_j]).mean(dim=3)
        e = self.m2_eps
        return torch.sign(S) * (torch.sqrt(S.abs() + e) - math.sqrt(e))

    def moment_term(self, x: torch.Tensor) -> torch.Tensor:
        return self.m2_Q(self.moment_from_cells(self.m2_V(self.cell_tokens(x))))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        p = self.patch_size
        t = self.unshuffle(x).permute(0, 2, 3, 1).reshape(B, H // p, W // p, p * p, C)
        t = (t + self.patch_pos).reshape(B, H // p, W // p, -1)
        t = self.proj(t) + self.moment_term(x)
        return self.norm(t)


class FineSidecar(nn.Module):
    """Narrow stencil-gated GLU path at half the patch size feeding the stem."""

    def __init__(self, embed_dim: int, in_chans: int = 3, cell: int = 4,
                 width: int = 48, dilations: Tuple[int, ...] = (1, 2)):
        super().__init__()
        self.cell, self.width, self.dilations = int(cell), int(width), tuple(int(d) for d in dilations)
        K = len(self.dilations)
        self.inp = nn.Linear(in_chans * self.cell ** 2, self.width)
        self.norm = nn.LayerNorm(self.width)
        sa = torch.zeros(K, 9, self.width)
        sa[:, 0, :] = 1.0
        self.stencil_a = nn.Parameter(sa + 0.02 * torch.randn_like(sa))
        self.stencil_b = nn.Parameter(b3_taps(K, self.width) + 0.02 * torch.randn_like(sa))
        self.mix = nn.ModuleList(nn.Linear(self.width, self.width) for _ in range(K))
        self.ls = nn.ParameterList(nn.Parameter(torch.full((self.width,), 0.1)) for _ in range(K))
        self.out_norm = nn.LayerNorm(self.width)
        self.out = nn.Linear(4 * self.width, embed_dim, bias=False)
        for lin in [self.inp, *self.mix]:
            nn.init.trunc_normal_(lin.weight, std=0.02)
            nn.init.zeros_(lin.bias)
        nn.init.zeros_(self.out.weight)
        self.out._special_init = True

    def macs(self, img_size: int) -> int:
        cells = (img_size // self.cell) ** 2
        return (
            cells * self.inp.weight.numel()
            + cells * sum(m.weight.numel() for m in self.mix)
            + 18 * cells * self.width * len(self.dilations)
            + (cells // 4) * self.out.weight.numel()
        )

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        z = F.pixel_unshuffle(img, self.cell).permute(0, 2, 3, 1)
        z = self.norm(self.inp(z))
        for k, d in enumerate(self.dilations):
            u = F.silu(stencil9(z, self.stencil_b[k], d)) * stencil9(z, self.stencil_a[k], d)
            z = z + self.ls[k].to(u.dtype) * self.mix[k](u)
        z = self.out_norm(z)
        B, H, W, C = z.shape
        z = z.reshape(B, H // 2, 2, W // 2, 2, C).permute(0, 1, 3, 2, 4, 5).reshape(B, H // 2, W // 2, 4 * C)
        return self.out(z)


class FinePatchEmbed(MomentPatchEmbed):
    """MomentPatchEmbed + fine sidecar term added before LayerNorm."""

    @classmethod
    def convert(cls, pe: MomentPatchEmbed, width: int = 48, dilations: Tuple[int, ...] = (1, 2)):
        if not isinstance(pe, MomentPatchEmbed):
            raise ValueError("the fine sidecar is implemented on the second-moment embed (m2_dim > 0)")
        pe.fine = FineSidecar(pe.proj.out_features, pe.in_chans, pe.patch_size // 2, width, dilations)
        pe.__class__ = cls
        return pe

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        p = self.patch_size
        t = self.unshuffle(x).permute(0, 2, 3, 1).reshape(B, H // p, W // p, p * p, C)
        t = (t + self.patch_pos).reshape(B, H // p, W // p, -1)
        t = self.proj(t) + self.moment_term(x) + self.fine(x)
        return self.norm(t)


class PatchMerge(nn.Module):
    """2x spatial downsample via PixelUnshuffle + Linear."""

    def __init__(self, dim: int, dim_out: Optional[int] = None):
        super().__init__()
        self.dim = dim
        self.dim_out = dim_out or 2 * dim
        self.unshuffle = nn.PixelUnshuffle(2)
        self.merge_pos = nn.Parameter(torch.zeros(1, 1, 4, 1))
        nn.init.trunc_normal_(self.merge_pos, std=0.02)
        self.proj = nn.Linear(4 * dim, self.dim_out)
        self.norm = nn.LayerNorm(self.dim_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, H, W, C = x.shape
        x = x.permute(0, 3, 1, 2)
        x = self.unshuffle(x)
        x = x.permute(0, 2, 3, 1)
        x = x.reshape(B, H // 2, W // 2, 4, C)
        x = x + self.merge_pos
        x = x.reshape(B, H // 2, W // 2, -1)
        x = self.proj(x)
        x = self.norm(x)
        return x


def _lift_init(dim: int) -> torch.Tensor:
    """CDF 5/3 wavelet lifting taps initialization: (8, 9, dim)."""
    w = torch.zeros(8, 9, dim)
    for k in (0, 1):
        w[k, T_C], w[k, T_R] = 0.5, 0.5
    for k in (2, 3):
        w[k, T_L], w[k, T_C] = 0.25, 0.25
    for k in (4, 5):
        w[k, T_C], w[k, T_D] = 0.5, 0.5
    for k in (6, 7):
        w[k, T_U], w[k, T_C] = 0.25, 0.25
    return w


class LiftMerge(PatchMerge):
    """PatchMerge preceded by a learned invertible 8-step wavelet lifting transform."""

    @classmethod
    def convert(cls, mg: PatchMerge, detail_gain: float = 2.0):
        mg.__class__ = cls
        mg.lstencil = nn.Parameter(_lift_init(mg.dim))
        mg.detail_gain = float(detail_gain)
        return mg

    def bands(self, x: torch.Tensor):
        w = self.lstencil.to(x.dtype)
        a, b, c, e = x[:, 0::2, 0::2], x[:, 0::2, 1::2], x[:, 1::2, 0::2], x[:, 1::2, 1::2]
        d_b = b - stencil9(a, w[0], 1)
        d_e = e - stencil9(c, w[1], 1)
        a = a + stencil9(d_b, w[2], 1)
        c = c + stencil9(d_e, w[3], 1)
        d_c = c - stencil9(a, w[4], 1)
        d_e = d_e - stencil9(d_b, w[5], 1)
        s = a + stencil9(d_c, w[6], 1)
        h_b = d_b + stencil9(d_e, w[7], 1)
        return s, h_b, d_c, d_e

    def lift(self, x: torch.Tensor) -> torch.Tensor:
        s, h_b, d_c, d_e = self.bands(x)
        g = self.detail_gain
        B, H2, W2, C = s.shape
        top = torch.stack([s, g * h_b], dim=3)
        bot = torch.stack([g * d_c, g * d_e], dim=3)
        return torch.stack([top, bot], dim=2).reshape(B, H2, 2, W2 * 2, C).reshape(B, H2 * 2, W2 * 2, C)

    def unlift(self, y: torch.Tensor) -> torch.Tensor:
        w = self.lstencil.to(y.dtype)
        g = self.detail_gain
        s, h_b, d_c, d_e = y[:, 0::2, 0::2], y[:, 0::2, 1::2] / g, y[:, 1::2, 0::2] / g, y[:, 1::2, 1::2] / g
        d_b = h_b - stencil9(d_e, w[7], 1)
        a = s - stencil9(d_c, w[6], 1)
        d_e = d_e + stencil9(d_b, w[5], 1)
        c = d_c + stencil9(a, w[4], 1)
        c = c - stencil9(d_e, w[3], 1)
        a = a - stencil9(d_b, w[2], 1)
        e = d_e + stencil9(c, w[1], 1)
        b = d_b + stencil9(a, w[0], 1)
        B, H2, W2, C = a.shape
        top = torch.stack([a, b], dim=3)
        bot = torch.stack([c, e], dim=3)
        return torch.stack([top, bot], dim=2).reshape(B, H2, 2, W2 * 2, C).reshape(B, H2 * 2, W2 * 2, C)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(self.lift(x))


class MomentMerge(PatchMerge):
    """PatchMerge + second-moment energy pooling of the four merged tokens."""

    @classmethod
    def convert(cls, mod: PatchMerge, m2_dim: int = 24, m2_eps: float = 1e-3):
        mod.__class__ = cls
        d = int(m2_dim)
        mod.mm_dim, mod.mm_eps = d, float(m2_eps)
        mod.m2_V = nn.Linear(mod.dim, d, bias=False)
        nn.init.trunc_normal_(mod.m2_V.weight, std=0.02)
        mod.m2_Q = nn.Linear(d * (d + 1) // 2, mod.dim_out, bias=False)
        mod.m2_Q._special_init = True
        nn.init.zeros_(mod.m2_Q.weight)
        iu = torch.triu_indices(d, d)
        mod.register_buffer("m2_i", iu[0].clone(), persistent=False)
        mod.register_buffer("m2_j", iu[1].clone(), persistent=False)
        return mod

    def moment_from_tokens(self, a: torch.Tensor) -> torch.Tensor:
        B, H, W, d = a.shape
        h, w = H // 2, W // 2
        a = a.reshape(B, h, 2, w, 2, d).permute(0, 1, 3, 2, 4, 5).reshape(B, h, w, 4, d)
        S = (a[..., self.m2_i] * a[..., self.m2_j]).mean(dim=3)
        e = self.mm_eps
        return torch.sign(S) * (torch.sqrt(S.abs() + e) - math.sqrt(e))

    def moment_term(self, x: torch.Tensor) -> torch.Tensor:
        return self.m2_Q(self.moment_from_tokens(self.m2_V(x)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, H, W, C = x.shape
        t = x.permute(0, 3, 1, 2)
        t = self.unshuffle(t).permute(0, 2, 3, 1).reshape(B, H // 2, W // 2, 4, C)
        t = (t + self.merge_pos).reshape(B, H // 2, W // 2, -1)
        return self.norm(self.proj(t) + self.moment_term(x))


class StagePosition(nn.Module):
    """Zero-initialized learnable per-stage position embedding with bilinear resize."""

    def __init__(self, grid_h: int, grid_w: int, dim: int):
        super().__init__()
        self.pos = nn.Parameter(torch.zeros(1, grid_h, grid_w, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, H, W, _ = x.shape
        p = self.pos
        if p.shape[1] != H or p.shape[2] != W:
            p = F.interpolate(
                p.permute(0, 3, 1, 2), size=(H, W), mode="bilinear", align_corners=False
            ).permute(0, 2, 3, 1)
        return x + p


__all__ = [
    "stencil9",
    "b3_taps",
    "DropPath",
    "PatchEmbed",
    "MomentPatchEmbed",
    "FineSidecar",
    "FinePatchEmbed",
    "PatchMerge",
    "LiftMerge",
    "MomentMerge",
    "StagePosition",
]
