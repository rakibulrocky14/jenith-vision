"""Drop-in patch for Jenith Vision networks (`JenithVisionNet`): `patch_jenith34(model)`.

Same contract as patch3.patch_jenith33 (untouched; it still serves V3.3): nothing is added to or removed from the
module tree, `jenith_vision.kernels.set_fused(model, False)` returns to the reference forward.

Blocks with `v34_auto = True` (stencil-cascade read) run their mixer through the autograd core (fused4, "auto4");
plain GLU blocks use the round-2 kernels, gated GLU blocks the V3.3 "sgate" kernel; lifting merges run their
lifting transform in PyTorch in front of the fused merge entry.
"""

import types

import torch

from . import fused3 as _fused3
from . import fused4 as _fused4
from .fused import build_plan, unsupported_reason
from .fused2 import WeightCache
from .patch import get_ops
from .patch3 import _ops3

fused_forward4 = torch._dynamo.disable(_fused4.fused_forward, recursive=True)


def _ops4(backend):
    """The V3.3 ops plus the cascade kernels (st_fwd / cas_fwd / cas_bwd): triton_ops4, or its specification emu4."""
    ops = _ops3(backend)
    if ops.__name__.endswith("emu3"):
        from . import emu4
        return emu4
    try:
        from . import triton_ops4
        return triton_ops4
    except Exception:
        return ops


def _forward(self, x, return_aux=False):
    st = self.__dict__.get("_zk")
    if st is None or not st["enabled"] or return_aux:
        return type(self).forward(self, x, return_aux=return_aux)
    ag = st.get("autograph")               # round 4: eval / no-grad calls replay one CUDA graph per input shape
    if (ag is not None and x.is_cuda and not self.training and not torch.is_grad_enabled()
            and not torch.cuda.is_current_stream_capturing()):
        out = ag(self, x)
        if out is not None:
            return out
    ops = _ops4(st["backend"])
    if not x.is_cuda and not getattr(ops, "CPU_OK", False):
        from . import emu4
        ops = emu4
    out = fused_forward4(self, st["plan"], ops, x, True, st)
    if out is None:
        st["fallbacks"] += 1
        if ag is not None:
            ag.note_fallback()
        return type(self).forward(self, x, return_aux=return_aux)
    return out


def _normalize_intermediates_args(model, indices, output_fmt):
    fmt = output_fmt.upper()
    if fmt not in ("NCHW", "NHWC"):
        raise ValueError(f"output_fmt must be 'NCHW' or 'NHWC', got {output_fmt!r}")
    n = model.num_stages
    keep = set(range(n)) if indices is None else {int(i) % n for i in indices}
    return keep, fmt


def _forward_features(self, x):
    st = self.__dict__.get("_zk")
    if st is None or not st["enabled"]:
        return type(self).forward_features(self, x)
    ops = _ops4(st["backend"])
    if not x.is_cuda and not getattr(ops, "CPU_OK", False):
        from . import emu4
        ops = emu4
    out = fused_forward4(self, st["plan"], ops, x, True, st, return_features=True)
    if out is None:
        st["fallbacks"] += 1
        return type(self).forward_features(self, x)
    return out


def _forward_intermediates(self, x, indices=None, output_fmt="NCHW", intermediates_only=False):
    keep, fmt = _normalize_intermediates_args(self, indices, output_fmt)
    st = self.__dict__.get("_zk")
    if st is None or not st["enabled"]:
        return type(self).forward_intermediates(
            self, x, indices=indices, output_fmt=output_fmt, intermediates_only=intermediates_only,
        )
    ops = _ops4(st["backend"])
    if not x.is_cuda and not getattr(ops, "CPU_OK", False):
        from . import emu4
        ops = emu4
    out = fused_forward4(
        self, st["plan"], ops, x, True, st,
        return_intermediates=(keep, fmt, bool(intermediates_only)),
    )
    if out is None:
        st["fallbacks"] += 1
        return type(self).forward_intermediates(
            self, x, indices=indices, output_fmt=output_fmt, intermediates_only=intermediates_only,
        )
    return out


def patch_jenith34(model, backend="auto", ffn="kernel", m2="torch", strict=True, cascade="kernel", auto_graph=False):
    """Route `model.forward` through the fused Jenith Vision path. Returns `model`.
    cascade="kernel": cascade-read blocks the kernels cover run in mode "cas4"; "auto": through the autograd core."""
    model = getattr(model, "_orig_mod", model)
    get_ops(backend, 2)
    why = unsupported_reason(model)
    if why is not None:
        if strict:
            raise ValueError(f"jenith_vision.kernels: cannot fuse this model: {why}")
        return model
    plan = build_plan(model)
    modes = []
    for st_ in plan:
        st_["modes"] = []
        for c in st_["blocks"]:
            if getattr(c.block, "v34_auto", False):
                mode, extras = "auto4", list(c.block.v34_extra_params())
                if cascade == "kernel" and _fused4.cas_kernel_ok(c.block) and hasattr(_ops4(backend), "cas_fwd"):
                    mode = "cas4"                        # extras: [cstencil, al1, al2, be1, be2]
            else:
                mode = _fused3.block_mode(c.block, prefer=ffn)
                extras = _fused3.extra_params(c.block, mode)
            st_["modes"].append((mode, extras))
            modes.append(mode)
    st = {
        "enabled": True, "backend": backend, "plan": plan, "fuse_transitions": True, "fallbacks": 0,
        "version": 4, "freeze_weights": False, "wcache": WeightCache(), "autograph": None,
        "m2_mode": m2, "ffn": ffn, "modes": modes,
    }
    object.__setattr__(model, "_zk", st)
    object.__setattr__(model, "forward", types.MethodType(_forward, model))
    object.__setattr__(model, "forward_features", types.MethodType(_forward_features, model))
    object.__setattr__(model, "forward_intermediates", types.MethodType(_forward_intermediates, model))
    if auto_graph:
        from .graph import AutoGraph
        st["autograph"] = AutoGraph()
    return model
