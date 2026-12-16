"""Drop-in patch for Jenith Vision V3.3 networks (`JenithVisionNet33`): `patch_jenith33(model)`.

Same contract as patch.patch_jenith (which is untouched and still serves V3.1 / V3.2 / V3.2b): nothing is
added to or removed from the module tree, `set_fused(model, False)` returns to the reference forward.

    patch_jenith33(model)                    # kernels wherever they exist (gated GLU: "sgate")
    patch_jenith33(model, ffn="auto")        # every non-GLU mixer through the autograd core (reference numerics)
    patch_jenith33(model, m2="kernel")       # second-moment embed through ops.m2_fwd / m2_bwd (triton_ops3 / emu3)
"""

import types

import torch

from . import emu2
from . import fused3 as _fused3
from .fused import build_plan, unsupported_reason
from .fused2 import WeightCache
from .patch import get_ops

fused_forward3 = torch._dynamo.disable(_fused3.fused_forward, recursive=True)


def _ops3(backend):
    """The round-2 ops plus the V3.3 kernels (m2_fwd / m2_bwd) when they are available."""
    ops = get_ops(backend, 2)
    if ops is emu2:
        from . import emu3
        return emu3
    try:
        from . import triton_ops3
        return triton_ops3
    except Exception:
        return ops


def _forward(self, x, return_aux=False):
    st = self.__dict__.get("_zk")
    if st is None or not st["enabled"] or return_aux:
        return type(self).forward(self, x, return_aux=return_aux)
    ops = _ops3(st["backend"])
    if not x.is_cuda and not getattr(ops, "CPU_OK", False):
        from . import emu3
        ops = emu3
    out = fused_forward3(self, st["plan"], ops, x, True, st)
    if out is None:
        st["fallbacks"] += 1
        return type(self).forward(self, x, return_aux=return_aux)
    return out


def patch_jenith33(model, backend="auto", ffn="kernel", m2="torch", strict=True):
    """Route `model.forward` through the fused V3.3 path. Returns `model`."""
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
            mode = _fused3.block_mode(c.block, prefer=ffn)
            st_["modes"].append((mode, _fused3.extra_params(c.block, mode)))
            modes.append(mode)
    st = {
        "enabled": True, "backend": backend, "plan": plan, "fuse_transitions": True, "fallbacks": 0,
        "version": 3, "freeze_weights": False, "wcache": WeightCache(), "autograph": None,
        "m2_mode": m2, "ffn": ffn, "modes": modes,
    }
    object.__setattr__(model, "_zk", st)
    object.__setattr__(model, "forward", types.MethodType(_forward, model))
    return model
