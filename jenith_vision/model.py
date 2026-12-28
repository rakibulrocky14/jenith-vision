"""
Jenith Vision — Attention-Free, SSM-Free Stencil-Cascade Vision Backbone
========================================================================

Network definitions, MAC counter, architecture rule checker, and preset builders.
Standalone primitives, blocks, and presets live in dedicated modules for easy reading
and reuse (and are re-exported here for backwards compatibility):

  - ``jenith_vision.stencils`` : ``stencil9``, ``b3_taps``, ``PatchEmbed``, ``PatchMerge``, ``StagePosition``
  - ``jenith_vision.blocks``   : ``JenithBaseBlock``, ``JenithVisionBlock``, ``CascadeBlock``
  - ``jenith_vision.configs``  : ``JenithVisionConfig``, ``JENITH_VISION_CONFIGS``

Checkpoint compatibility:
  Every module attribute, parameter name, buffer name, and mathematical operation matches saved
  ImageNet-1K and CIFAR-100 checkpoints bit-for-bit, so pretrained weights load directly
  with ``load_state_dict(..., strict=True)``.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import CascadeBlock, JenithBaseBlock, JenithVisionBlock
from .configs import (
    ABLATION_CONFIGS,
    JENITH_VISION_CONFIGS,
    LEGACY_PRESET_ALIASES,
    V33_CONFIGS,
    V34_CONFIGS,
    JenithVisionConfig,
)
from .stencils import (
    DropPath,
    FinePatchEmbed,
    FineSidecar,
    LiftMerge,
    MomentMerge,
    MomentPatchEmbed,
    PatchEmbed,
    PatchMerge,
    StagePosition,
    _OFFSETS,
    _lift_init,
    _per_stage,
    _per_stage_dilations,
    _stencil_init,
    b3_taps,
    stencil9,
)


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
                if proj is None or fc is None:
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
            if self.head_spp and getattr(self, "head_fc_spp", None) is not None:
                t = taps[self.num_stages - 1].to(self.head_fc_spp.weight.dtype)
                cells = F.adaptive_avg_pool2d(t.permute(0, 3, 1, 2), self.head_spp).flatten(1)
                l3 = self.head_fc_spp(self.head_drop_spp(self.head_norm_spp(cells)))
                out = l3 if out is None else out + l3
            if self.ms_head and getattr(self, "head_fc_ms", None) is not None:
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
    """Compact 3-stage Jenith Vision network (second-moment patch embed + neighbourhood-gated GLU)."""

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


class JenithVisionNet(JenithVisionNet33):
    """Jenith Vision flagship network (stencil-cascade read, optional lifting/moment merges).

    Can be constructed either from a ``JenithVisionConfig`` instance or from explicit keyword arguments:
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
    """Multiply-accumulates of one forward pass at ``img_size`` (per image)."""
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
    if isinstance(model.head_fc, nn.Linear):
        macs += model.head_fc.in_features * model.head_fc.out_features
    for proj, fc, stage in (
        (getattr(model, "head_proj_cov", None), getattr(model, "head_fc_cov", None), getattr(model, "cov_stage", 0)),
        (getattr(model, "head_proj_cov2", None), getattr(model, "head_fc_cov2", None), getattr(model, "cov2_stage", 0)),
    ):
        if proj is None or fc is None:
            continue
        d = proj.out_features
        n_tok = (grid * grid) // (4 ** stage)
        macs += n_tok * (proj.in_features * d + d * d)
        macs += 3 * model.cov_iters * d ** 3 + fc.in_features * fc.out_features
    if getattr(model, "ms_head", False) and getattr(model, "head_fc_ms", None) is not None:
        macs += model.head_fc_ms.in_features * model.head_fc_ms.out_features
    if getattr(model, "head_spp", 0) and getattr(model, "head_fc_spp", None) is not None:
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
# Builders
# ==============================================================================

def build_jenith_vision(
    name: str = "jenith_tiny",
    num_classes: int = 1000,
    *,
    pretrained: bool = False,
    pretrained_variant: str = "ema",
    map_location: str | torch.device = "cpu",
    **overrides,
) -> JenithVisionNet:
    """Build a ``JenithVisionNet`` from a named preset (default: flagship ``jenith_tiny``).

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
    """Build a compact 3-stage ``JenithVisionNet33`` (``jenith_v33`` / ``m2_gBs``)."""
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
