"""Jenith Vision building blocks: ``JenithBaseBlock``, ``JenithVisionBlock``, and ``CascadeBlock``.

Every block operates on ``(B, H, W, C)`` token grids and can be instantiated directly
for custom vision architectures:

    from jenith_vision.blocks import CascadeBlock, JenithVisionBlock

    blk = CascadeBlock(dim=384, expansion=1.5, steps=1, dilations=(1,), cas_dils=(1, 2))
    y = blk(x)  # (B, H, W, 384)
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _activation_checkpoint

from .stencils import DropPath, _OFFSETS, _stencil_init, b3_taps, stencil9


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
        kw.setdefault("gate_groups", 0)
        kw.setdefault("stencil_backend", "depthwise")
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
    """JenithVisionBlock whose mixer reads LN2(x) through a cascade of dilated per-channel stencils.

    Can be constructed directly as a standalone module (e.g. ``CascadeBlock(dim=384, cas_dils=(1, 2))``)
    or converted in-place from an existing ``JenithVisionBlock`` via ``CascadeBlock.convert(...)``.
    """

    v34_auto = True

    MODES = {
        "full": (1.0, 1.0, 1.0, 1.0),
        "gate": (0.0, 0.0, 1.0, 1.0),
        "gate1": (0.0, 0.0, 1.0, 0.0),
        "both1": (1.0, 0.0, 1.0, 0.0),
        "value": (1.0, 1.0, 0.0, 0.0),
    }

    def __init__(
        self,
        dim: int,
        expansion: float = 1.5,
        steps: int = 1,
        dilations: Tuple[int, ...] = (1,),
        cas_dils: Sequence[int] = (1, 2),
        cascade_mode: str = "full",
        **kw,
    ):
        super().__init__(dim=dim, expansion=expansion, steps=steps, dilations=dilations, **kw)
        self.cas_dils = tuple(int(d) for d in cas_dils)
        J = len(self.cas_dils)
        self.cstencil = nn.Parameter(b3_taps(J, dim))
        self.cas_a = nn.ParameterList([nn.Parameter(torch.zeros(dim)) for _ in range(J)])
        self.cas_b = nn.ParameterList([nn.Parameter(torch.zeros(dim)) for _ in range(J)])
        self.cas_mask = self.MODES[cascade_mode][:2 * J] if J == 2 else (
            self.MODES[cascade_mode][0], self.MODES[cascade_mode][2]
        )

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


__all__ = [
    "JenithBaseBlock",
    "JenithVisionBlock",
    "CascadeBlock",
]
