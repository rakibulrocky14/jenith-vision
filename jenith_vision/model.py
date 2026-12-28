"""
Jenith Vision — Attention-Free, SSM-Free Stencil-Cascade Vision Backbone
========================================================================

Self-contained reference implementation of the Jenith Vision architecture family
(V3.3 and flagship V3.4 `jenith_tiny` / `qH_cas`).

Architecture rules (verified by `check_architecture_rules` / `check_rules`):
  - No `nn.Conv*` modules, no conv stem, no attention of any kind, no Mamba / SSM / RNN layers.
  - Spatial mixing is strictly per-channel 9-tap stencils (depthwise execution backend) plus a
    dilated stencil cascade (`CascadeBlock`) in the deeper stages, applied to tokens only.
  - PixelUnshuffle + Linear stem and merges, FiLM global modulation, SwiGLU channel mixers,
    LayerScale, optional in-patch second-moment embedding, and optional second-order (covariance)
    pooling head.

Checkpoint compatibility:
  Every module attribute, parameter name, buffer name, and mathematical operation matches saved
  V3.3 and V3.4 ImageNet-1K / CIFAR-100 checkpoints bit-for-bit, so pretrained weights load
  directly with `load_state_dict(..., strict=True)`.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _activation_checkpoint

# 9-tap stencil offsets (dy, dx): center, up, down, left, right, UL, UR, DL, DR
_OFFSETS = [
    (0, 0), (-1, 0), (1, 0), (0, -1), (0, 1),
    (-1, -1), (-1, 1), (1, -1), (1, 1),
]
T_C, T_U, T_D, T_L, T_R = 0, 1, 2, 3, 4


def stencil9(h: torch.Tensor, w: torch.Tensor, d: int) -> torch.Tensor:
    """Per-channel 9-tap stencil of `h` (B, H, W, C) with weights `w` (9, C) at dilation `d`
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


# ==============================================================================
# Core Building Blocks
# ==============================================================================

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


# ==============================================================================
# Jenith Vision Blocks (Base -> V3.3 Block -> V3.4 CascadeBlock)
# ==============================================================================

class JenithBaseBlock(nn.Module):
    """Free-stencil spatial mixing + FiLM global modulation + GLU channel mixer."""

    def __init__(
        self,
        dim: int,
        expansion: float = 2,
        steps: int = 2,
        dilations: Tuple[int, ...] = (1, 2),
        gate_groups: int = 8,
        film_reduction: int = 4,
        ls_init: float = 0.1,
        drop_path: float = 0.0,
        global_pool_factor: int = 0,
        stencil_backend: str = "shift",
        fast_branch_dtype: bool = False,
        checkpoint_spatial: bool = False,
        checkpoint_ffn: bool = False,
        residual_norm: bool = False,
        group_stencil_groups: int = 0,
        group_stencil_each_step: bool = False,
        step_mix: bool = True,
    ):
        super().__init__()
        assert len(dilations) == steps, "one dilation per stencil step"
        assert gate_groups == 0 or dim % gate_groups == 0, "dim % gate_groups"
        assert stencil_backend in ("shift", "depthwise"), stencil_backend
        if stencil_backend == "depthwise" and gate_groups:
            raise ValueError(
                "depthwise stencil_backend requires gate_groups=0; "
                "dynamic per-position gates need the shift backend"
            )
        if group_stencil_groups:
            if stencil_backend != "depthwise":
                raise ValueError("group_stencil_groups requires depthwise backend")
            if dim % int(group_stencil_groups) != 0:
                raise ValueError("dim must be divisible by group_stencil_groups")
        self.steps = steps
        self.dilations = tuple(dilations)
        self.gate_groups = gate_groups
        self.global_pool_factor = global_pool_factor
        self.stencil_backend = stencil_backend
        self.fast_branch_dtype = fast_branch_dtype
        self.checkpoint_spatial = checkpoint_spatial
        self.checkpoint_ffn = checkpoint_ffn
        self.use_residual_norm = bool(residual_norm)
        self.group_stencil_groups = int(group_stencil_groups)
        self.group_stencil_each_step = bool(group_stencil_each_step)

        self.norm1 = nn.LayerNorm(dim)
        self.stencil = nn.Parameter(_stencil_init(steps, dim))

        if gate_groups > 0:
            self.gate_proj = nn.Linear(dim, gate_groups * 8)
            self.gate_proj._special_init = True
            nn.init.zeros_(self.gate_proj.weight)
            nn.init.zeros_(self.gate_proj.bias)
        else:
            self.gate_proj = None

        hidden = max(8, dim // film_reduction)
        self.global_mod = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, dim * 2),
        )
        self.global_mod[-1]._special_init = True
        nn.init.zeros_(self.global_mod[-1].weight)
        nn.init.zeros_(self.global_mod[-1].bias)

        self.use_step_mix = bool(step_mix)
        self.step_mix = nn.ModuleList(
            [nn.Linear(dim, dim, bias=False) for _ in range(steps - 1 if self.use_step_mix else 0)]
        )
        for lin in self.step_mix:
            lin._special_init = True
            nn.init.eye_(lin.weight)

        if self.group_stencil_groups:
            width = dim // self.group_stencil_groups
            group_weight = torch.zeros(dim, width, 3, 3)
            for c in range(dim):
                group_weight[c, c % width, 1, 1] = 1.0
            self.group_stencil = nn.Parameter(group_weight)
        else:
            self.group_stencil = None

        self.ls1 = nn.Parameter(torch.ones(dim) * ls_init)

        if global_pool_factor and global_pool_factor > 1:
            self.global_stencil = nn.Parameter(_stencil_init(1, dim))
            self.global_proj = nn.Linear(dim, dim)
            self.global_proj._special_init = True
            nn.init.zeros_(self.global_proj.weight)
            nn.init.zeros_(self.global_proj.bias)
        else:
            self.global_stencil = None
            self.global_proj = None

        self.norm2 = nn.LayerNorm(dim)
        ffn_hidden = int(dim * expansion)
        self.fc1 = nn.Linear(dim, ffn_hidden * 2)
        self.fc2 = nn.Linear(ffn_hidden, dim)
        self.ls2 = nn.Parameter(torch.ones(dim) * ls_init)

        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.res_norm = nn.LayerNorm(dim) if self.use_residual_norm else None

    def _neighbors(self, h: torch.Tensor, d: int):
        B, H, W, C = h.shape
        mode = "reflect" if d < min(H, W) else "replicate"
        hp = F.pad(h.permute(0, 3, 1, 2), (d, d, d, d), mode=mode)
        hp = hp.permute(0, 2, 3, 1)
        return [
            hp[:, d + dy * d: d + dy * d + H, d + dx * d: d + dx * d + W, :]
            for dy, dx in _OFFSETS
        ]

    def _branch_compute_dtype(self, x: torch.Tensor):
        if self.fast_branch_dtype and x.is_cuda and torch.is_autocast_enabled():
            return torch.bfloat16
        return x.dtype

    def _maybe_checkpoint(self, fn, x: torch.Tensor, enabled: bool):
        if enabled and self.training and torch.is_grad_enabled():
            return _activation_checkpoint(fn, x, use_reentrant=False)
        return fn(x)

    def _apply_stencil(self, h, s, gates, flux_scale):
        return self._stencil_op(h, self.stencil[s], self.dilations[s], gates, flux_scale)

    def _stencil_op_depthwise(self, h: torch.Tensor, w: torch.Tensor, d: int, flux_scale: torch.Tensor):
        total = stencil9(h, w, d)
        return total * flux_scale.to(dtype=total.dtype)

    def _stencil_op(self, h, w, d, gates, flux_scale):
        B, H, W, C = h.shape
        if self.stencil_backend == "depthwise":
            if gates is not None:
                raise RuntimeError("depthwise stencil backend does not support gates")
            return self._stencil_op_depthwise(h, w, d, flux_scale)
        neigh = self._neighbors(h, d)
        w = w.to(dtype=h.dtype)
        flux_scale = flux_scale.to(dtype=h.dtype)
        if gates is not None:
            gates = gates.to(dtype=h.dtype)
        if gates is None:
            w_eff = w.unsqueeze(0) * flux_scale.view(B, 1, C)
            out = w_eff[:, 0].view(B, 1, 1, C) * neigh[0]
            for i in range(1, 9):
                out = torch.addcmul(out, w_eff[:, i].view(B, 1, 1, C), neigh[i])
            return out
        G = self.gate_groups
        Cg = C // G
        w_eff = w.view(1, 9, G, Cg) * flux_scale.view(B, 1, G, Cg)
        out = w_eff[:, 0].view(B, 1, 1, G, Cg) * neigh[0].view(B, H, W, G, Cg)
        for i in range(1, 9):
            coeff = w_eff[:, i].view(B, 1, 1, G, Cg) * gates[..., i - 1].unsqueeze(-1)
            out = torch.addcmul(out, coeff, neigh[i].view(B, H, W, G, Cg))
        return out.view(B, H, W, C)

    def _group_stencil_op(self, h: torch.Tensor):
        if self.group_stencil is None:
            return h
        B, H, W, C = h.shape
        x = h.permute(0, 3, 1, 2)
        mode = "reflect" if 1 < min(H, W) else "replicate"
        xp = F.pad(x, (1, 1, 1, 1), mode=mode)
        y = F.conv2d(xp, self.group_stencil.to(dtype=h.dtype), groups=self.group_stencil_groups)
        return y.permute(0, 2, 3, 1)

    def _spatial_compute(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x).to(dtype=self._branch_compute_dtype(x))
        B, H, W, C = h.shape

        g = h.mean(dim=(1, 2), keepdim=True)
        mod = self.global_mod(g)
        scale, shift = mod.chunk(2, dim=-1)
        flux_scale = 1.0 + scale

        gates = None
        if self.gate_proj is not None:
            gates = 2.0 * torch.sigmoid(self.gate_proj(h).view(B, H, W, self.gate_groups, 8))

        for s in range(self.steps):
            h = self._apply_stencil(h, s, gates, flux_scale)
            if self.group_stencil_each_step:
                h = self._group_stencil_op(h)
            if s < self.steps - 1:
                h = self.step_mix[s](F.silu(h)) if self.use_step_mix else F.silu(h)

        if not self.group_stencil_each_step:
            h = self._group_stencil_op(h)

        if self.global_stencil is not None:
            f = self.global_pool_factor
            Hc, Wc = max(H // f, 1), max(W // f, 1)
            ctx = F.adaptive_avg_pool2d(h.permute(0, 3, 1, 2), (Hc, Wc)).permute(0, 2, 3, 1)
            ones = torch.ones(B, 1, 1, C, dtype=h.dtype, device=h.device)
            ctx = self._stencil_op(ctx, self.global_stencil[0], 1, None, ones)
            ctx = self.global_proj(ctx)
            ctx = F.interpolate(
                ctx.permute(0, 3, 1, 2), size=(H, W), mode="nearest"
            ).permute(0, 2, 3, 1)
            h = h + ctx

        return h + shift.to(dtype=h.dtype)

    def _ffn_compute(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm2(x).to(dtype=self._branch_compute_dtype(x))
        gate, value = self.fc1(h).chunk(2, dim=-1)
        return self.fc2(F.silu(gate) * value)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self._maybe_checkpoint(self._spatial_compute, x, self.checkpoint_spatial)
        x = x + self.drop_path(self.ls1.to(dtype=h.dtype) * h).to(dtype=x.dtype)

        h = self._maybe_checkpoint(self._ffn_compute, x, self.checkpoint_ffn)
        x = x + self.drop_path(self.ls2.to(dtype=h.dtype) * h).to(dtype=x.dtype)
        if self.res_norm is not None:
            x = self.res_norm(x)
        return x


class JenithVisionBlock(JenithBaseBlock):
    """Jenith Vision block with optional neighbourhood-gated GLU and channel-mixer variants."""

    def __init__(self, dim: int, expansion: float = 2, gate_dilation: int = 0,
                 gate_frac: float = 1.0, ffn: str = "glu", **kw):
        super().__init__(dim, expansion=expansion, **kw)
        if ffn not in ("glu", "reglu", "relu2", "grn"):
            raise ValueError(f"unknown ffn {ffn!r}")
        self.ffn_kind = ffn
        M = self.fc2.in_features
        self.gate_dilation = int(gate_dilation)
        self.gate_units = 0
        if self.gate_dilation:
            if ffn == "relu2":
                raise ValueError("the gate stencil needs a gated mixer")
            Mg = M if gate_frac >= 1.0 else max(8, int(round(M * gate_frac / 8.0)) * 8)
            self.gate_units = Mg
            w = torch.zeros(1, 9, Mg)
            w[0, 0, :] = 1.0
            self.gstencil = nn.Parameter(w)
        else:
            self.gstencil = None
        if ffn == "relu2":
            Hd = int(round(1.5 * M / 8.0)) * 8
            self.fc1 = nn.Linear(dim, Hd)
            self.fc2 = nn.Linear(Hd, dim)
        if ffn == "grn":
            self.grn_g = nn.Parameter(torch.zeros(M))
            self.grn_b = nn.Parameter(torch.zeros(M))

    def _gate_stencil(self, gate: torch.Tensor) -> torch.Tensor:
        Mg = self.gate_units
        if Mg == gate.shape[-1]:
            return stencil9(gate, self.gstencil[0], self.gate_dilation)
        return torch.cat(
            [stencil9(gate[..., :Mg], self.gstencil[0], self.gate_dilation), gate[..., Mg:]], dim=-1
        )

    def _ffn_core(self, h: torch.Tensor) -> torch.Tensor:
        kind = self.ffn_kind
        if kind == "relu2":
            return self.fc2(F.relu(self.fc1(h)).square())
        gate, value = self.fc1(h).chunk(2, dim=-1)
        if self.gate_dilation:
            gate = self._gate_stencil(gate)
        u = (F.relu(gate) if kind == "reglu" else F.silu(gate)) * value
        if kind == "grn":
            uf = u.float() if u.dtype in (torch.bfloat16, torch.float16) else u
            n = uf.pow(2).sum(dim=(1, 2), keepdim=True).sqrt()
            nx = (n / (n.mean(dim=-1, keepdim=True) + 1e-6)).to(u.dtype)
            u = u + self.grn_g.to(u.dtype) * (u * nx) + self.grn_b.to(u.dtype)
        return self.fc2(u)

    def _ffn_compute(self, x: torch.Tensor) -> torch.Tensor:
        return self._ffn_core(self.norm2(x).to(dtype=self._branch_compute_dtype(x)))


class CascadeBlock(JenithVisionBlock):
    """JenithVisionBlock whose mixer reads LN2(x) through a cascade of dilated per-channel stencils."""

    v34_auto = True

    MODES = {
        "full": (1.0, 1.0, 1.0, 1.0),
        "gate": (0.0, 0.0, 1.0, 1.0),
        "gate1": (0.0, 0.0, 1.0, 0.0),
        "both1": (1.0, 0.0, 1.0, 0.0),
        "value": (1.0, 1.0, 0.0, 0.0),
    }

    @classmethod
    def convert(cls, blk: JenithVisionBlock, dilations, mode: str = "full"):
        blk.__class__ = cls
        blk.cas_dils = tuple(int(d) for d in dilations)
        C = blk.norm2.normalized_shape[0]
        J = len(blk.cas_dils)
        blk.cstencil = nn.Parameter(b3_taps(J, C))
        blk.cas_a = nn.ParameterList([nn.Parameter(torch.zeros(C)) for _ in range(J)])
        blk.cas_b = nn.ParameterList([nn.Parameter(torch.zeros(C)) for _ in range(J)])
        blk.cas_mask = cls.MODES[mode][:2 * J] if J == 2 else (cls.MODES[mode][0], cls.MODES[mode][2])
        return blk

    def _mask(self):
        m = getattr(self, "cas_mask", None)
        J = len(self.cas_dils)
        if m is None:
            return (1.0,) * J, (1.0,) * J
        return m[:J], m[J:]

    def v34_extra_params(self):
        out = [self.cstencil] + list(self.cas_a) + list(self.cas_b)
        if self.gstencil is not None:
            out.append(self.gstencil)
        return out

    def cascade_read(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        a = b = c = h
        ma, mb = self._mask()
        for j, d in enumerate(self.cas_dils):
            c = stencil9(c, self.cstencil[j], d)
            if ma[j]:
                a = a + self.cas_a[j].to(c.dtype) * c
            if mb[j]:
                b = b + self.cas_b[j].to(c.dtype) * c
        return a, b

    def _ffn_core(self, h: torch.Tensor) -> torch.Tensor:
        a, b = self.cascade_read(h)
        M = self.fc2.in_features
        W, bias = self.fc1.weight, self.fc1.bias
        g = F.linear(b, W[:M], bias[:M])
        v = F.linear(a, W[M:], bias[M:])
        if self.gate_dilation:
            g = self._gate_stencil(g)
        return self.fc2(F.silu(g) * v)


# ==============================================================================
# Jenith Vision Networks
# ==============================================================================

class JenithBaseNet(nn.Module):
    """Multi-stage Jenith Vision base network (GAP+GMP + optional second-order covariance head)."""

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 10,
        img_size: int = 32,
        num_stages: int = 2,
        dims: List[int] = [128, 256],
        depths: List[int] = [4, 4],
        expansion: Union[float, Sequence[float]] = 2,
        dropout: float = 0.1,
        drop_path: float = 0.1,
        patch_size: int = 4,
        stencil_steps: Union[int, Sequence[int]] = 2,
        dilations=(1, 2),
        gate_groups: Union[int, Sequence[int]] = 8,
        film_reduction: int = 4,
        ls_init: float = 0.1,
        global_pool_factor: int = 0,
        patch_mlp: bool = False,
        stencil_backend: str = "shift",
        fast_branch_dtype: bool = False,
        checkpoint_spatial: bool = False,
        checkpoint_ffn: bool = False,
        head_pool: str = "gap_gmp",
        head_hidden: int = 0,
        dilation_cycle=None,
        aux_head_stage: int = -1,
        residual_norm: Union[bool, Sequence[bool]] = False,
        group_stencil_groups: Union[int, Sequence[int]] = 0,
        group_stencil_each_step: Union[bool, Sequence[bool]] = False,
        step_mix: Union[bool, Sequence[bool]] = True,
        head_expand: int = 0,
        cov_dim: int = 0,
        cov_stage: int = -1,
        cov_iters: int = 3,
        ms_head: bool = False,
        cov2_dim: int = 0,
        cov2_stage: int = -2,
        head_spp: int = 0,
        cov_drop: Optional[float] = None,
        cov_token_drop: float = 0.0,
        cov_shrink: float = 0.0,
    ):
        super().__init__()
        self.num_stages = num_stages
        self.dims = list(dims[:num_stages])
        self.depths = list(depths[:num_stages])
        self.patch_size = patch_size
        if head_pool not in ("gap", "gap_gmp", "gap_gmp_std", "gap_std"):
            raise ValueError(f"unknown head_pool {head_pool!r}")
        self.head_pool = head_pool
        self.head_hidden = int(head_hidden)
        if not -1 <= int(aux_head_stage) < num_stages:
            raise ValueError(f"aux_head_stage must be -1 or a stage index, got {aux_head_stage}")
        self.aux_head_stage = int(aux_head_stage)

        self.patch_embed = PatchEmbed(in_channels, dims[0], patch_size, patch_mlp=patch_mlp)
        stage_steps = _per_stage(stencil_steps, num_stages, "stencil_steps")
        stage_dilations = _per_stage_dilations(dilations, num_stages)
        stage_gates = _per_stage(gate_groups, num_stages, "gate_groups")
        stage_expansions = _per_stage(expansion, num_stages, "expansion")
        stage_residual_norm = _per_stage(residual_norm, num_stages, "residual_norm")
        stage_group_stencil = _per_stage(group_stencil_groups, num_stages, "group_stencil_groups")
        stage_group_each = _per_stage(group_stencil_each_step, num_stages, "group_stencil_each_step")
        stage_step_mix = _per_stage(step_mix, num_stages, "step_mix")
        if dilation_cycle is None:
            stage_cycles = [None] * num_stages
        else:
            if len(dilation_cycle) != num_stages:
                raise ValueError(
                    f"dilation_cycle must have {num_stages} entries, got {len(dilation_cycle)}"
                )
            stage_cycles = [
                None if cycle is None else [tuple(d) for d in cycle]
                for cycle in dilation_cycle
            ]

        total_blocks = sum(self.depths)
        dpr = [x.item() for x in torch.linspace(0, drop_path, total_blocks)]

        self.stages = nn.ModuleList()
        self.stage_pos = nn.ModuleList()
        block_idx = 0
        grid = img_size // patch_size

        for stage_idx in range(num_stages):
            dim = dims[stage_idx]
            depth = depths[stage_idx]
            self.stage_pos.append(StagePosition(grid, grid, dim))
            blocks = nn.ModuleList(
                [
                    JenithBaseBlock(
                        dim=dim,
                        expansion=stage_expansions[stage_idx],
                        steps=stage_steps[stage_idx],
                        dilations=(
                            stage_cycles[stage_idx][i % len(stage_cycles[stage_idx])]
                            if stage_cycles[stage_idx]
                            else stage_dilations[stage_idx]
                        ),
                        gate_groups=stage_gates[stage_idx],
                        film_reduction=film_reduction,
                        ls_init=ls_init,
                        global_pool_factor=global_pool_factor,
                        stencil_backend=stencil_backend,
                        fast_branch_dtype=fast_branch_dtype,
                        checkpoint_spatial=checkpoint_spatial,
                        checkpoint_ffn=checkpoint_ffn,
                        residual_norm=stage_residual_norm[stage_idx],
                        group_stencil_groups=stage_group_stencil[stage_idx],
                        group_stencil_each_step=stage_group_each[stage_idx],
                        step_mix=stage_step_mix[stage_idx],
                        drop_path=dpr[block_idx + i],
                    )
                    for i in range(depth)
                ]
            )
            self.stages.append(blocks)
            block_idx += depth
            if stage_idx < num_stages - 1:
                self.stages.append(PatchMerge(dim, dim_out=dims[stage_idx + 1]))
                grid //= 2

        if self.aux_head_stage >= 0:
            aux_dim = dims[self.aux_head_stage]
            self.aux_norm = nn.LayerNorm(aux_dim * 2)
            self.aux_drop = nn.Dropout(dropout)
            self.aux_fc = nn.Linear(aux_dim * 2, num_classes)
        else:
            self.aux_norm = None
            self.aux_drop = None
            self.aux_fc = None

        final_dim = dims[num_stages - 1]
        self.head_expand_dim = int(head_expand)
        if self.head_expand_dim:
            self.head_expand = nn.Linear(final_dim, self.head_expand_dim)
            final_dim = self.head_expand_dim
        else:
            self.head_expand = None
        pool_parts = {"gap": 1, "gap_gmp": 2, "gap_gmp_std": 3, "gap_std": 2}[head_pool]
        pooled_dim = final_dim * pool_parts
        self.head_norm = nn.LayerNorm(pooled_dim)
        self.head_drop = nn.Dropout(dropout)
        self.head_proj = (
            nn.Sequential(nn.Linear(pooled_dim, self.head_hidden), nn.SiLU())
            if self.head_hidden
            else nn.Identity()
        )
        self.head_fc = nn.Linear(self.head_hidden or pooled_dim, num_classes)

        cov_drop = dropout if cov_drop is None else float(cov_drop)
        self.cov_token_drop = float(cov_token_drop)
        self.cov_shrink = float(cov_shrink)
        self.cov_dim = int(cov_dim)
        self.cov_stage = int(cov_stage) % num_stages
        self.cov_iters = int(cov_iters)
        if self.cov_dim:
            d = self.cov_dim
            self.head_proj_cov = nn.Linear(dims[self.cov_stage], d, bias=False)
            self.head_norm_cov = nn.LayerNorm(d * (d + 1) // 2)
            self.head_drop_cov = nn.Dropout(cov_drop)
            self.head_fc_cov = nn.Linear(d * (d + 1) // 2, num_classes)
            iu = torch.triu_indices(d, d)
            self.register_buffer("cov_iu", iu[0] * d + iu[1], persistent=False)
        else:
            self.head_proj_cov = None

        self.cov2_dim = int(cov2_dim)
        self.cov2_stage = int(cov2_stage) % num_stages
        if self.cov2_dim:
            d = self.cov2_dim
            self.head_proj_cov2 = nn.Linear(dims[self.cov2_stage], d, bias=False)
            self.head_norm_cov2 = nn.LayerNorm(d * (d + 1) // 2)
            self.head_drop_cov2 = nn.Dropout(cov_drop)
            self.head_fc_cov2 = nn.Linear(d * (d + 1) // 2, num_classes)
            iu = torch.triu_indices(d, d)
            self.register_buffer("cov2_iu", iu[0] * d + iu[1], persistent=False)
        else:
            self.head_proj_cov2 = None

        self.head_spp = int(head_spp)
        if self.head_spp:
            c_spp = dims[num_stages - 1] * self.head_spp ** 2
            self.head_norm_spp = nn.LayerNorm(c_spp)
            self.head_drop_spp = nn.Dropout(dropout)
            self.head_fc_spp = nn.Linear(c_spp, num_classes)
        self.ms_head = bool(ms_head) and num_stages >= 2
        if self.ms_head:
            c2 = dims[num_stages - 2] * 2
            self.head_norm_ms = nn.LayerNorm(c2)
            self.head_drop_ms = nn.Dropout(dropout)
            self.head_fc_ms = nn.Linear(c2, num_classes)

        self.apply(self._init_weights)
        for name in ("head_fc_cov", "head_fc_cov2", "head_fc_ms", "head_fc_spp"):
            if getattr(self, name, None) is not None:
                nn.init.zeros_(getattr(self, name).weight)
                nn.init.zeros_(getattr(self, name).bias)
        nn.init.trunc_normal_(self.head_fc.weight, std=0.02)
        nn.init.zeros_(self.head_fc.bias)
        if self.aux_fc is not None:
            nn.init.trunc_normal_(self.aux_fc.weight, std=0.02)
            nn.init.zeros_(self.aux_fc.bias)

    def _init_weights(self, m: nn.Module):
        if isinstance(m, nn.Linear):
            if getattr(m, "_special_init", False):
                return
            std = math.sqrt(2.0 / (m.in_features + m.out_features))
            nn.init.trunc_normal_(m.weight, std=std)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            if m.elementwise_affine:
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def tap_stages(self):
        out = set()
        if self.head_proj_cov is not None:
            out.add(self.cov_stage)
        if self.head_proj_cov2 is not None:
            out.add(self.cov2_stage)
        if self.head_spp:
            out.add(self.num_stages - 1)
        if self.ms_head:
            out.add(self.num_stages - 2)
        return out

    def extra_logits(self, taps: Dict[int, torch.Tensor]):
        out = None
        dev = next(iter(taps.values())).device.type if taps else "cpu"
        with torch.autocast(dev, enabled=False):
            for stage, proj, norm, drop, fc, iu in (
                (self.cov_stage, self.head_proj_cov, getattr(self, "head_norm_cov", None),
                 getattr(self, "head_drop_cov", None), getattr(self, "head_fc_cov", None),
                 getattr(self, "cov_iu", None)),
                (self.cov2_stage, self.head_proj_cov2, getattr(self, "head_norm_cov2", None),
                 getattr(self, "head_drop_cov2", None), getattr(self, "head_fc_cov2", None),
                 getattr(self, "cov2_iu", None)),
            ):
                if proj is None:
                    continue
                t = taps[stage]
                z = proj(t.flatten(1, 2).to(proj.weight.dtype))
                if self.training and self.cov_token_drop > 0:
                    keep = (torch.rand(z.shape[0], z.shape[1], 1, device=z.device) >= self.cov_token_drop).to(z.dtype)
                    n_keep = keep.sum(dim=1, keepdim=True).clamp_min(2.0)
                    z = (z - (z * keep).sum(dim=1, keepdim=True) / n_keep) * keep
                    cov = z.mT @ z / n_keep
                else:
                    z = z - z.mean(dim=1, keepdim=True)
                    cov = z.mT @ z / z.shape[1]
                d = cov.shape[-1]
                tr = cov.diagonal(dim1=-2, dim2=-1).sum(-1).clamp_min(1e-8)[:, None, None]
                eye = torch.eye(d, device=cov.device, dtype=cov.dtype)
                if self.cov_shrink > 0:
                    cov = (1.0 - self.cov_shrink) * cov + self.cov_shrink * (tr / d) * eye
                Y = cov / tr
                if self.cov_iters > 0:
                    T = 0.5 * (3.0 * eye - Y)
                    Y, Z = Y @ T, T
                    for k in range(1, self.cov_iters):
                        T = 0.5 * (3.0 * eye - Z @ Y)
                        Y = Y @ T
                        if k + 1 < self.cov_iters:
                            Z = T @ Z
                feat = (Y * tr.sqrt()).flatten(1)[:, iu]
                l1 = fc(drop(norm(feat)))
                out = l1 if out is None else out + l1
            if self.head_spp:
                t = taps[self.num_stages - 1].to(self.head_fc_spp.weight.dtype)
                cells = F.adaptive_avg_pool2d(t.permute(0, 3, 1, 2), self.head_spp).flatten(1)
                l3 = self.head_fc_spp(self.head_drop_spp(self.head_norm_spp(cells)))
                out = l3 if out is None else out + l3
            if self.ms_head:
                t = taps[self.num_stages - 2].to(self.head_fc_ms.weight.dtype)
                pooled = torch.cat([t.mean(dim=(1, 2)), t.amax(dim=(1, 2))], dim=-1)
                l2 = self.head_fc_ms(self.head_drop_ms(self.head_norm_ms(pooled)))
                out = l2 if out is None else out + l2
        return out

    @property
    def feature_info(self) -> List[Dict[str, int]]:
        """Per-stage channel counts and spatial downsampling strides (timm-style metadata)."""
        patch = int(self.patch_embed.patch_size)
        info: List[Dict[str, int]] = []
        si = 0
        for module in self.stages:
            if isinstance(module, nn.ModuleList):
                dim = int(module[0].norm1.normalized_shape[0])
                info.append({"stage": si, "num_chs": dim, "reduction": patch * (2 ** si)})
                si += 1
        return info

    @property
    def num_features(self) -> int:
        """Channel width of the final spatial feature map."""
        return self.feature_info[-1]["num_chs"]

    def forward_intermediates(
        self,
        x: torch.Tensor,
        indices: Optional[Sequence[int]] = None,
        output_fmt: str = "NCHW",
        intermediates_only: bool = False,
    ):
        """Extract multi-scale spatial feature maps from each backbone stage.

        Args:
            x: Input image tensor of shape ``(B, C, H, W)``.
            indices: Stage indices to return (default: all stages ``0..num_stages-1``).
                Supports negative indices (e.g. ``[-2, -1]``).
            output_fmt: ``"NCHW"`` (default, standard for FPN/detection/segmentation) or ``"NHWC"``.
            intermediates_only: If ``True``, return only the list of stage feature tensors;
                otherwise return ``(final_nhwc_features, intermediates)``.
        """
        fmt = output_fmt.upper()
        if fmt not in ("NCHW", "NHWC"):
            raise ValueError(f"output_fmt must be 'NCHW' or 'NHWC', got {output_fmt!r}")
        if indices is None:
            keep = set(range(self.num_stages))
        else:
            keep = {int(i) % self.num_stages for i in indices}

        x = self.patch_embed(x)
        pos_idx = 0
        intermediates: List[torch.Tensor] = []
        for module in self.stages:
            if isinstance(module, nn.ModuleList):
                x = self.stage_pos[pos_idx](x)
                for block in module:
                    x = block(x)
                if pos_idx in keep:
                    feat = x.permute(0, 3, 1, 2).contiguous() if fmt == "NCHW" else x
                    intermediates.append(feat)
                pos_idx += 1
            else:
                x = module(x)
        if intermediates_only:
            return intermediates
        return x, intermediates

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Run stem and all backbone stages, returning the final ``(B, H, W, C)`` feature map."""
        x = self.patch_embed(x)
        pos_idx = 0
        for module in self.stages:
            if isinstance(module, nn.ModuleList):
                x = self.stage_pos[pos_idx](x)
                for block in module:
                    x = block(x)
                pos_idx += 1
            else:
                x = module(x)
        return x

    def forward_head(
        self,
        x: torch.Tensor,
        *,
        taps: Optional[Dict[int, torch.Tensor]] = None,
        pre_logits: bool = False,
    ) -> torch.Tensor:
        """Pool final ``(B, H, W, C)`` features and apply classifier head(s).

        When ``pre_logits=True``, returns the pooled embedding immediately before ``head_fc``.
        """
        raw_last = x
        if self.head_expand is not None:
            x = F.silu(self.head_expand(x)).to(self.head_norm.weight.dtype)
        parts = [x.mean(dim=(1, 2))]
        if "gmp" in self.head_pool:
            parts.append(x.amax(dim=(1, 2)))
        if "std" in self.head_pool:
            parts.append(x.std(dim=(1, 2), unbiased=False))
        pooled = torch.cat(parts, dim=-1) if len(parts) > 1 else parts[0]
        pooled = self.head_norm(pooled)
        pooled = self.head_drop(pooled)
        pooled = self.head_proj(pooled)
        if pre_logits or isinstance(self.head_fc, nn.Identity):
            return pooled
        logits = self.head_fc(pooled)
        want = self.tap_stages()
        if want:
            if taps is None:
                if want == {self.num_stages - 1}:
                    taps = {self.num_stages - 1: raw_last}
                else:
                    raise ValueError(
                        f"forward_head requires stage taps {sorted(want)}; call model(x) or pass taps explicitly."
                    )
            logits = logits + self.extra_logits(taps).to(logits.dtype)
        return logits

    def reset_classifier(self, num_classes: int, dropout: Optional[float] = None) -> None:
        """Replace classification head linear layers for transfer learning / fine-tuning.

        Passing ``num_classes=0`` turns ``head_fc`` into ``nn.Identity()`` so ``model(x)``
        returns the pooled global embedding directly.
        """
        num_classes = int(num_classes)
        if num_classes < 0:
            raise ValueError(f"num_classes must be >= 0, got {num_classes}")
        if dropout is not None:
            p = float(dropout)
            self.head_drop.p = p
            for dname in ("head_drop_cov", "head_drop_cov2", "head_drop_spp", "head_drop_ms", "aux_drop"):
                mod = getattr(self, dname, None)
                if mod is not None:
                    mod.p = p

        ref_param = next(self.parameters())
        device, dtype = ref_param.device, ref_param.dtype
        in_main = self.head_fc.in_features if isinstance(self.head_fc, nn.Linear) else (
            self.head_hidden or self.head_norm.normalized_shape[0]
        )
        self.num_classes = num_classes
        if num_classes == 0:
            self.head_fc = nn.Identity()
            for fname in ("head_fc_cov", "head_fc_cov2", "head_fc_ms", "head_fc_spp", "aux_fc"):
                if getattr(self, fname, None) is not None:
                    setattr(self, fname, None)
            return

        self.head_fc = nn.Linear(in_main, num_classes, device=device, dtype=dtype)
        nn.init.trunc_normal_(self.head_fc.weight, std=0.02)
        nn.init.zeros_(self.head_fc.bias)

        for fname, norm_name in (
            ("head_fc_cov", "head_norm_cov"),
            ("head_fc_cov2", "head_norm_cov2"),
            ("head_fc_ms", "head_norm_ms"),
            ("head_fc_spp", "head_norm_spp"),
        ):
            norm_mod = getattr(self, norm_name, None)
            if norm_mod is not None:
                in_f = int(norm_mod.normalized_shape[0])
                fc = nn.Linear(in_f, num_classes, device=device, dtype=dtype)
                nn.init.zeros_(fc.weight)
                nn.init.zeros_(fc.bias)
                setattr(self, fname, fc)

        if self.aux_norm is not None:
            in_aux = int(self.aux_norm.normalized_shape[0])
            self.aux_fc = nn.Linear(in_aux, num_classes, device=device, dtype=dtype)
            nn.init.trunc_normal_(self.aux_fc.weight, std=0.02)
            nn.init.zeros_(self.aux_fc.bias)

    def forward(self, x: torch.Tensor, return_aux: bool = False):
        x = self.patch_embed(x)
        pos_idx = 0
        aux_logits = None
        want = self.tap_stages() if not isinstance(self.head_fc, nn.Identity) else set()
        taps = {}
        for module in self.stages:
            if isinstance(module, nn.ModuleList):
                x = self.stage_pos[pos_idx](x)
                for block in module:
                    x = block(x)
                if return_aux and pos_idx == self.aux_head_stage and self.aux_fc is not None:
                    aux_pooled = torch.cat([x.mean(dim=(1, 2)), x.amax(dim=(1, 2))], dim=-1)
                    aux_logits = self.aux_fc(self.aux_drop(self.aux_norm(aux_pooled)))
                if pos_idx in want:
                    taps[pos_idx] = x
                pos_idx += 1
            else:
                x = module(x)
        logits = self.forward_head(x, taps=taps if taps else None)
        if return_aux:
            return logits, aux_logits
        return logits


class JenithVisionNet33(JenithBaseNet):
    """Jenith Vision V3.3 network (second-moment patch embed + neighbourhood-gated GLU)."""

    def __init__(self, m2_dim: int = 0, m2_eps: float = 1e-3, gate=None,
                 gate_frac: float = 1.0, ffn: str = "glu", film_reduction=4, **kw):
        num_stages = kw.get("num_stages", 2)
        film = _per_stage(film_reduction, num_stages, "film_reduction")
        super().__init__(film_reduction=film[0], **kw)
        gates = [None] * num_stages if gate is None else list(gate)
        if len(gates) != num_stages:
            raise ValueError(f"gate must have {num_stages} entries")
        fracs = _per_stage(gate_frac, num_stages, "gate_frac")
        ffns = _per_stage(ffn, num_stages, "ffn")
        self.m2_dim = int(m2_dim)
        if self.m2_dim:
            pe = self.patch_embed
            self.patch_embed = MomentPatchEmbed(
                pe.in_chans, pe.proj.out_features, pe.patch_size,
                m2_dim=self.m2_dim, m2_eps=m2_eps,
            )
            self.patch_embed.apply(self._init_weights)
        si = 0
        for mod in self.stages:
            if not isinstance(mod, nn.ModuleList):
                continue
            cyc = gates[si]
            for i in range(len(mod)):
                b = mod[i]
                nb = JenithVisionBlock(
                    dim=b.norm1.normalized_shape[0],
                    expansion=b.fc2.in_features / b.norm1.normalized_shape[0],
                    steps=b.steps,
                    dilations=b.dilations,
                    gate_groups=0,
                    film_reduction=film[si],
                    ls_init=float(b.ls1.detach().flatten()[0]),
                    drop_path=float(getattr(b.drop_path, "drop_prob", 0.0)),
                    stencil_backend=b.stencil_backend,
                    fast_branch_dtype=b.fast_branch_dtype,
                    step_mix=b.use_step_mix,
                    gate_dilation=(int(cyc[i % len(cyc)]) if cyc else 0),
                    gate_frac=fracs[si],
                    ffn=ffns[si],
                )
                nb.apply(self._init_weights)
                mod[i] = nb
            si += 1


@dataclass
class JenithVisionConfig:
    """Configuration for `JenithVisionNet` (defaults to flagship V3.4 `jenith_tiny` / `qH_cas`, 28.5M / 3.37 GMACs)."""

    in_channels: int = 3
    num_classes: int = 1000
    img_size: int = 224
    num_stages: int = 4
    dims: List[int] = field(default_factory=lambda: [96, 192, 384, 768])
    depths: List[int] = field(default_factory=lambda: [3, 5, 12, 3])
    patch_size: int = 4
    expansion: List[float] = field(default_factory=lambda: [1.5, 1.5, 1.5, 2])
    stencil_steps: List[int] = field(default_factory=lambda: [1, 1, 1, 1])
    dilations: List[Tuple[int, ...]] = field(default_factory=lambda: [(1,), (1,), (1,), (1,)])
    dilation_cycle: Optional[List[Any]] = field(
        default_factory=lambda: [[(1,), (2,)], [(1,), (2,)], None, None]
    )
    gate_groups: int = 0
    stencil_backend: str = "depthwise"
    fast_branch_dtype: bool = True
    head_pool: str = "gap_gmp"
    cov_dim: int = 64
    dropout: float = 0.1
    drop_path: float = 0.1
    m2_dim: int = 0
    m2_eps: float = 1e-3
    gate: Optional[List[Any]] = None
    gate_frac: float = 1.0
    ffn: str = "glu"
    film_reduction: Any = 4
    cascade: Optional[List[Any]] = field(
        default_factory=lambda: [None, None, [(1, 2)], [(1, 2)]]
    )
    merge: str = "plain"
    detail_gain: float = 2.0
    use_pos: bool = True
    cascade_mode: str = "full"
    merge_m2: int = 0
    adi: bool = False
    fine: int = 0
    fine_dils: Tuple[int, ...] = (1, 2)
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_kwargs(self) -> Dict[str, Any]:
        d = asdict(self)
        extra = d.pop("extra", {}) or {}
        d.update(extra)
        return d

    @classmethod
    def from_preset(cls, name: str = "jenith_tiny", **overrides) -> "JenithVisionConfig":
        name = LEGACY_PRESET_ALIASES.get(name, name)
        if name in JENITH_VISION_CONFIGS:
            raw = dict(JENITH_VISION_CONFIGS[name])
        elif name in ABLATION_CONFIGS:
            raw = dict(ABLATION_CONFIGS[name])
        elif name in V33_CONFIGS:
            raw = dict(V33_CONFIGS[name])
        else:
            raise KeyError(f"Unknown Jenith Vision preset: {name!r}")
        raw.setdefault("dilation_cycle", None)
        raw.setdefault("cascade", None)
        raw.update(overrides)
        known = set(cls.__dataclass_fields__.keys()) - {"extra"}
        init_kw = {k: v for k, v in raw.items() if k in known}
        extra = {k: v for k, v in raw.items() if k not in known}
        return cls(**init_kw, extra=extra)


class JenithVisionNet(JenithVisionNet33):
    """Jenith Vision flagship network (V3.4: stencil-cascade read, optional lifting/moment merges).

    Can be constructed either from a `JenithVisionConfig` instance or from explicit keyword arguments:
        model = JenithVisionNet(JenithVisionConfig.from_preset("jenith_tiny"))
        model = build_jenith_vision("jenith_tiny", num_classes=1000)
    """

    def __init__(
        self,
        config: Optional[JenithVisionConfig] = None,
        *,
        cascade=None,
        merge: str = "plain",
        detail_gain: float = 2.0,
        use_pos: bool = True,
        cascade_mode: str = "full",
        merge_m2: int = 0,
        adi: bool = False,
        fine: int = 0,
        fine_dils: Tuple[int, ...] = (1, 2),
        **kw,
    ):
        if isinstance(config, JenithVisionConfig):
            cfg_kw = config.to_kwargs()
            cfg_kw.update(kw)
            cascade = cfg_kw.pop("cascade", cascade)
            merge = cfg_kw.pop("merge", merge)
            detail_gain = cfg_kw.pop("detail_gain", detail_gain)
            use_pos = cfg_kw.pop("use_pos", use_pos)
            cascade_mode = cfg_kw.pop("cascade_mode", cascade_mode)
            merge_m2 = cfg_kw.pop("merge_m2", merge_m2)
            adi = cfg_kw.pop("adi", adi)
            fine = cfg_kw.pop("fine", fine)
            fine_dils = cfg_kw.pop("fine_dils", fine_dils)
            kw = cfg_kw
        elif config is not None:
            raise TypeError(f"Expected JenithVisionConfig or None, got {type(config).__name__}")

        super().__init__(**kw)
        self.fine_width = int(fine)
        if self.fine_width:
            FinePatchEmbed.convert(self.patch_embed, self.fine_width, fine_dils)
        if merge not in ("plain", "lift"):
            raise ValueError(f"unknown merge {merge!r}")
        self.merge_kind = merge
        if cascade is not None:
            if len(cascade) != self.num_stages:
                raise ValueError(f"cascade must have {self.num_stages} entries")
            si = 0
            for mod in self.stages:
                if not isinstance(mod, nn.ModuleList):
                    continue
                cyc = cascade[si]
                if cyc:
                    for i, b in enumerate(mod):
                        d = cyc[i % len(cyc)]
                        if d:
                            CascadeBlock.convert(b, d, mode=cascade_mode)
                si += 1
        if merge == "lift":
            for mod in self.stages:
                if isinstance(mod, PatchMerge):
                    LiftMerge.convert(mod, detail_gain=detail_gain)
        self.merge_m2 = int(merge_m2)
        if self.merge_m2:
            for mod in self.stages:
                if isinstance(mod, PatchMerge):
                    MomentMerge.convert(mod, self.merge_m2)
        self.adi = bool(adi)
        if self.adi:
            for mod in self.stages:
                if isinstance(mod, nn.ModuleList):
                    for i, blk in enumerate(mod):
                        keep = (0, 3, 4) if i % 2 == 0 else (0, 1, 2)
                        m = torch.zeros(1, 9, 1)
                        m[0, list(keep), 0] = 1.0
                        blk.register_buffer("stencil_mask", m, persistent=False)
                        with torch.no_grad():
                            blk.stencil.mul_(m)
                        blk.stencil.register_hook(lambda g, b=blk: g * b.stencil_mask.to(g.dtype))
        self.use_pos = bool(use_pos)
        if not self.use_pos:
            for sp in self.stage_pos:
                sp.pos.requires_grad_(False)


# ==============================================================================
# MAC Counter & Architecture Rule Verification
# ==============================================================================

@torch.no_grad()
def count_macs(model: nn.Module, img_size: int = 224) -> int:
    """Multiply-accumulates of one forward pass at `img_size` (per image)."""
    macs = 0
    grid = img_size // model.patch_size
    tokens = grid * grid
    pe = model.patch_embed
    for lin in ([pe.proj] if isinstance(pe.proj, nn.Linear) else [m for m in pe.proj if isinstance(m, nn.Linear)]):
        macs += tokens * lin.in_features * lin.out_features
    if getattr(pe, "m2_dim", 0):
        d = pe.m2_dim
        T = d * (d + 1) // 2
        macs += 4 * tokens * pe.m2_V.in_features * d + 4 * tokens * T + tokens * T * pe.m2_Q.out_features
    if getattr(pe, "fine", None) is not None:
        macs += pe.fine.macs(img_size)
    for module in model.stages:
        if isinstance(module, nn.ModuleList):
            for blk in module:
                C = blk.stencil.shape[-1]
                macs += tokens * 9 * C * blk.steps
                for lin in blk.step_mix:
                    macs += tokens * C * C
                macs += tokens * (
                    blk.fc1.in_features * blk.fc1.out_features
                    + blk.fc2.in_features * blk.fc2.out_features
                )
                for lin in blk.global_mod:
                    if isinstance(lin, nn.Linear):
                        macs += lin.in_features * lin.out_features
                if blk.gate_proj is not None:
                    macs += tokens * blk.gate_proj.in_features * blk.gate_proj.out_features
                if blk.group_stencil is not None:
                    macs += tokens * blk.group_stencil[0].numel() * C * (
                        blk.steps if blk.group_stencil_each_step else 1
                    )
                if blk.global_proj is not None:
                    f = blk.global_pool_factor
                    macs += (tokens // (f * f)) * (9 * C + C * C)
                macs += tokens * 9 * getattr(blk, "gate_units", 0)
                if hasattr(blk, "cstencil"):
                    J, _, Cc = blk.cstencil.shape
                    macs += tokens * J * Cc * (9 + 2)
        else:
            if hasattr(module, "lstencil"):
                macs += (tokens // 4) * 8 * 9 * module.lstencil.shape[2]
            if hasattr(module, "m2_V"):
                macs += tokens * module.m2_V.weight.numel() + (tokens // 4) * module.m2_Q.weight.numel()
            tokens //= 4
            macs += tokens * module.proj.in_features * module.proj.out_features
    if getattr(model, "head_expand", None) is not None:
        macs += tokens * model.head_expand.in_features * model.head_expand.out_features
    for m in model.head_proj.modules():
        if isinstance(m, nn.Linear):
            macs += m.in_features * m.out_features
    macs += model.head_fc.in_features * model.head_fc.out_features
    for proj, fc, stage in (
        (getattr(model, "head_proj_cov", None), getattr(model, "head_fc_cov", None), getattr(model, "cov_stage", 0)),
        (getattr(model, "head_proj_cov2", None), getattr(model, "head_fc_cov2", None), getattr(model, "cov2_stage", 0)),
    ):
        if proj is None:
            continue
        d = proj.out_features
        n_tok = (grid * grid) // (4 ** stage)
        macs += n_tok * (proj.in_features * d + d * d)
        macs += 3 * model.cov_iters * d ** 3 + fc.in_features * fc.out_features
    if getattr(model, "ms_head", False):
        macs += model.head_fc_ms.in_features * model.head_fc_ms.out_features
    if getattr(model, "head_spp", 0):
        macs += model.head_fc_spp.in_features * model.head_fc_spp.out_features
    return macs


def check_rules(model: nn.Module) -> Tuple[List[str], List[str]]:
    """Verify hard architecture rules: no nn.Conv*, attention, or recurrent modules."""
    bad = (
        nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.ConvTranspose1d, nn.ConvTranspose2d, nn.ConvTranspose3d,
        nn.MultiheadAttention, nn.RNNBase, nn.RNNCellBase, nn.Transformer,
        nn.TransformerEncoderLayer, nn.TransformerDecoderLayer,
    )
    found = sorted({type(m).__name__ for m in model.modules() if isinstance(m, bad)})
    kinds = sorted({type(m).__name__ for m in model.modules()})
    return found, kinds


check_architecture_rules = check_rules


# ==============================================================================
# Presets & Builders
# ==============================================================================

_COMMON = dict(
    in_channels=3, img_size=224, dropout=0.1, drop_path=0.1,
    gate_groups=0, stencil_backend="depthwise", fast_branch_dtype=True,
    head_pool="gap_gmp",
)


def _cfg(dims, depths, patch_size, expansion, steps, **extra):
    dil = [(1,) if s == 1 else (1, 2) for s in steps]
    return dict(
        _COMMON, num_stages=len(dims), dims=list(dims), depths=list(depths),
        patch_size=patch_size, expansion=list(expansion), stencil_steps=list(steps),
        dilations=dil, **extra,
    )


def _c33(dims=(176, 384, 512), depths=(4, 9, 4), exp=(1.5, 1.5, 2), steps=(1, 2, 2), **extra):
    extra.setdefault("cov_dim", 64)
    return _cfg(list(dims), list(depths), 8, list(exp), list(steps), **extra)


def _c3(**extra):
    return _c33(steps=(1, 1, 1), m2_dim=24, **extra)


def _c3f(dims=(176, 384, 512), depths=(4, 9, 4), exp=(1.5, 1.5, 2), **extra):
    return _c33(dims=dims, depths=depths, exp=exp, steps=(1, 1, 1), m2_dim=24, **extra)


def _c4(dims=(96, 192, 384, 768), depths=(3, 3, 9, 3), exp=(1.5, 1.5, 1.5, 2), **extra):
    extra.setdefault("cov_dim", 64)
    extra.setdefault("dilation_cycle", [_C12, _C12, None, None])
    return _cfg(list(dims), list(depths), 4, list(exp), [1, 1, 1, 1], **extra)


def _gs(depth: int) -> List[int]:
    g = [0] * depth
    g[depth // 4] = 2
    g[(2 * depth) // 3] = 1
    return g


G12, G21 = [1, 2], [2, 1]
GALT = [2, 0, 1, 0]
GS2 = [0, 0, 2, 0, 0, 0, 1, 0, 0]
CAS14 = [(1, 2)]
CAS7 = [(1, 2)]
CAS28 = [(1, 2)]
CAS14P = [(1, 2), (2, 4)]
CAS7P = [(1, 2), (1, 3)]
_C12 = [(1,), (2,)]

V33_CONFIGS = {
    "ctl": _c33(),
    "m2": _c33(m2_dim=24),
    "m2_gBs": _c33(steps=(1, 1, 1), m2_dim=24, gate=[None, GS2, G21]),
    "m2_gB": _c33(steps=(1, 1, 1), m2_dim=24, gate=[G12, G21, G21]),
    "m2_gA": _c33(m2_dim=24, gate=[G12, G12, G12]),
}

# Canonical publication presets
JENITH_VISION_CONFIGS = {
    "jenith_nano": dict(_c4(dims=(32, 64, 128, 256), depths=(3, 5, 12, 3)), cascade=[None, None, CAS14, CAS7]),
    "jenith_micro": dict(_c4(dims=(64, 128, 256, 512), depths=(3, 5, 12, 3)), cascade=[None, None, CAS14, CAS7]),
    "jenith_tiny": dict(_c4(depths=(3, 5, 12, 3)), cascade=[None, None, CAS14, CAS7]),
    "jenith_small": dict(_c4(dims=(128, 256, 512, 1024), depths=(3, 5, 12, 3)), cascade=[None, None, CAS14, CAS7]),
    "jenith_base": dict(_c4(dims=(176, 352, 704, 1408), depths=(3, 5, 12, 3)), cascade=[None, None, CAS14, CAS7]),
    "jenith_large": dict(_c4(dims=(256, 512, 1024, 2048), depths=(3, 5, 12, 3)), cascade=[None, None, CAS14, CAS7]),
    "jenith_xlarge": dict(_c4(dims=(384, 768, 1536, 3072), depths=(3, 5, 12, 3)), cascade=[None, None, CAS14, CAS7]),
    "jenith_cifar": dict(
        _c4(dims=(56, 112, 224, 448), depths=(3, 5, 12, 3)),
        patch_size=1, img_size=32, cascade=[None, None, CAS14, CAS7],
    ),
    "jenith_v33": _c3(gate=[None, GS2, G21]),
}

# Backwards-compatible aliases for earlier checkpoint and benchmark names
LEGACY_PRESET_ALIASES = {
    "qH_cas": "jenith_tiny",
    "w32": "jenith_nano",
    "w64": "jenith_micro",
    "w96": "jenith_tiny",
    "w128": "jenith_small",
    "w176": "jenith_base",
    "w256": "jenith_large",
    "w384": "jenith_xlarge",
    "cifar_qH_cas": "jenith_cifar",
    "v33": "jenith_v33",
}

# Historical architecture ablations (kept separate from the main model family)
ABLATION_CONFIGS = {
    "t_cas": dict(_c3(), cascade=[None, CAS14, CAS7]),
    "t_cas_lm": dict(_c3(), cascade=[None, CAS14, CAS7], merge="lift"),
    "t_lm": dict(_c3(gate=[None, GS2, G21]), merge="lift"),
    "t_nopos": dict(_c3(gate=[None, GS2, G21]), use_pos=False),
    "q_base": _c4(gate=[None, None, GS2, G21]),
    "q_gall": _c4(gate=[None, None, G21, G21]),
    "q_cas": dict(_c4(), cascade=[None, None, CAS14, CAS7]),
    "q_cas_lm": dict(_c4(), cascade=[None, None, CAS14, CAS7], merge="lift"),
    "q_lm": dict(_c4(gate=[None, None, GS2, G21]), merge="lift"),
    "q_cas3_lm": dict(_c4(), cascade=[None, CAS28, CAS14, CAS7], merge="lift"),
    "qD_base": _c4(depths=(3, 3, 12, 3), gate=[None, None, _gs(12), G21]),
    "qD_cas": dict(_c4(depths=(3, 3, 12, 3)), cascade=[None, None, CAS14, CAS7]),
    "qD_cas_lm": dict(_c4(depths=(3, 3, 12, 3)), cascade=[None, None, CAS14, CAS7], merge="lift"),
    "qE_cas": dict(_c4(depths=(3, 6, 9, 3)), cascade=[None, None, CAS14, CAS7]),
    "qF_cas": dict(_c4(depths=(3, 6, 12, 3)), cascade=[None, None, CAS14, CAS7]),
    "qG_cas": dict(_c4(depths=(3, 3, 17, 2)), cascade=[None, None, CAS14, CAS7]),
    "qI_cas": dict(_c4(depths=(3, 5, 16, 2)), cascade=[None, None, CAS14, CAS7]),
    "qH2_cas": dict(_c4(depths=(2, 5, 12, 3)), cascade=[None, None, CAS14, CAS7]),
    "qH1_cas": dict(_c4(depths=(1, 5, 12, 3)), cascade=[None, None, CAS14, CAS7]),
    "v33_28m": _c3f(dims=(224, 480, 640), gate=[None, GS2, G21]),
    "t_cas_28m": dict(_c3f(dims=(224, 480, 640)), cascade=[None, CAS14, CAS7]),
    "f_fs": dict(_c3f(gate=[None, GS2, G21]), fine=48),
    "f_mm": dict(_c3f(gate=[None, GS2, G21]), merge_m2=24),
    "f_adi": dict(_c3f(gate=[None, GS2, G21]), adi=True),
}

# Full compatibility lookup table (canonical + aliases + ablations)
V34_CONFIGS = {
    **JENITH_VISION_CONFIGS,
    **{alias: JENITH_VISION_CONFIGS[target] for alias, target in LEGACY_PRESET_ALIASES.items()},
    **ABLATION_CONFIGS,
}


def build_jenith_vision(
    name: str = "jenith_tiny",
    num_classes: int = 1000,
    *,
    pretrained: bool = False,
    pretrained_variant: str = "ema",
    map_location: str | torch.device = "cpu",
    **overrides,
) -> JenithVisionNet:
    """Build a `JenithVisionNet` from a named preset (default: flagship `jenith_tiny` / `qH_cas`).

    Set ``pretrained=True`` to download and load verified ImageNet-1K ``.safetensors``
    weights from Hugging Face (``rocky1410/jenith-vision``). If ``num_classes != 1000``
    with ``pretrained=True``, the 1,000-class checkpoint is loaded cleanly with
    ``strict=True`` and the classifier head is then replaced via ``reset_classifier``.
    """
    if pretrained:
        from .hub import load_pretrained_weights

        build_classes = 1000
        cfg = JenithVisionConfig.from_preset(name, num_classes=build_classes, **overrides)
        model = JenithVisionNet(cfg)
        load_pretrained_weights(model, name=name, variant=pretrained_variant, map_location=map_location, strict=True)
        if int(num_classes) != build_classes:
            model.reset_classifier(int(num_classes))
        return model

    cfg = JenithVisionConfig.from_preset(name, num_classes=num_classes, **overrides)
    return JenithVisionNet(cfg)


def build_v33(
    name: str = "m2_gBs",
    num_classes: int = 1000,
    *,
    pretrained: bool = False,
    map_location: str | torch.device = "cpu",
    **overrides,
) -> JenithVisionNet33:
    """Build a three-stage V3.3 `JenithVisionNet33` (used by Jenith-Video `m2_gBs` trunk)."""
    cfg = dict(V33_CONFIGS[name])
    build_classes = 1000 if pretrained else num_classes
    cfg.update(num_classes=build_classes)
    cfg.update(overrides)
    model = JenithVisionNet33(**cfg)
    if pretrained:
        from .hub import load_pretrained_weights

        load_pretrained_weights(model, name="jenith_v33", variant="ema", map_location=map_location, strict=True)
        if int(num_classes) != build_classes:
            model.reset_classifier(int(num_classes))
    return model


build_v34 = build_jenith_vision


if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(2, 3, 224, 224)
    for name in ("jenith_v33", "jenith_tiny", "jenith_small"):
        m = build_jenith_vision(name).eval()
        n = sum(p.numel() for p in m.parameters())
        found, _ = check_rules(m)
        with torch.no_grad():
            out = m(x)
        print(
            f"{name:10s} params={n / 1e6:6.2f}M  GMACs@224={count_macs(m) / 1e9:5.3f}  "
            f"out={tuple(out.shape)}  prohibited={found or 'none'}"
        )
