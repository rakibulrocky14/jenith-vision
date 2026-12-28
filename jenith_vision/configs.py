"""Configuration dataclass and canonical model presets for Jenith Vision."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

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


@dataclass
class JenithVisionConfig:
    """Configuration for ``JenithVisionNet`` (defaults to flagship ``jenith_tiny``, 28.5M / 3.37 GMACs)."""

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


__all__ = [
    "JenithVisionConfig",
    "JENITH_VISION_CONFIGS",
    "LEGACY_PRESET_ALIASES",
    "ABLATION_CONFIGS",
    "V33_CONFIGS",
    "V34_CONFIGS",
]
