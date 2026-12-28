"""Drop-in patch: swap a built JenithVisionNet onto the fused kernel path.

    from jenith_vision.kernels import patch_jenith, set_fused
    model = JenithVisionNet(...); model.load_state_dict(sd)   # unchanged state_dict
    patch_jenith(model)            # fused Triton path (same parameters, no retraining)
    set_fused(model, False)        # flag: back to the reference path
    unpatch_jenith(model)          # remove the patch entirely

    patch_jenith(model, version=1)             # the round-1 kernels (kept for comparison)
    patch_jenith(model, auto_graph=True)       # eval/no-grad calls replay a CUDA graph per input shape
    patch_jenith(model, freeze_weights=True)   # inference: cache the bf16 copies of the GEMM weights

Nothing is added to or removed from the module tree, so `state_dict()`,
optimizers, EMA copies (`copy.deepcopy`) and checkpoints are unaffected.
"""

import os
import types

import torch

from . import emu, emu2
from . import fused as _fused1
from . import fused2 as _fused2
from .fused import build_plan, unsupported_reason

# Round 2 is the default; JENITH_VERSION=1 (or patch_jenith(version=1)) selects the round-1 path.
DEFAULT_VERSION = int(os.environ.get("JENITH_VERSION", os.environ.get("ZK_VERSION", "2")))

# The fused trunk is hand-fused kernels + cuBLAS calls: there is nothing left
# for TorchDynamo/Inductor to optimise, and tracing through raw kernel launches
# only produces graph breaks. Marking it opaque makes `torch.compile(model)`
# on a patched model (what the trainers do when USE_COMPILE=True) safe and
# essentially free. JENITH_DYNAMO_TRACE=1 removes the marker (experiments only).
fused_forward = _fused1.fused_forward
fused_forward2 = _fused2.fused_forward
if os.environ.get("JENITH_DYNAMO_TRACE", os.environ.get("ZK_DYNAMO_TRACE", "0")) != "1":
    fused_forward = torch._dynamo.disable(fused_forward, recursive=True)
    fused_forward2 = torch._dynamo.disable(fused_forward2, recursive=True)


_OPS = {("emu", 1): emu, ("emu", 2): emu2}


def get_ops(backend="auto", version=None):
    """backend: 'triton' | 'emu' | 'auto' (triton when it can be imported)."""
    version = DEFAULT_VERSION if version is None else int(version)
    key = (backend, version)
    if key in _OPS:
        return _OPS[key]
    if backend in ("auto", "triton"):
        try:
            if version >= 2:
                from . import triton_ops2 as mod
            else:
                from . import triton_ops as mod
            _OPS[key] = mod
        except Exception:
            if backend == "triton":
                raise
            _OPS[key] = _OPS[("emu", 2 if version >= 2 else 1)]
        return _OPS[key]
    raise ValueError(f"unknown backend {backend!r}")


def _is_emu(ops):
    return ops is emu or ops is emu2


def _forward(self, x, return_aux=False):
    st = self.__dict__.get("_zk")
    if st is None or not st["enabled"] or return_aux:
        return type(self).forward(self, x, return_aux=return_aux)
    ag = st.get("autograph")
    if (ag is not None and x.is_cuda and not self.training and not torch.is_grad_enabled()
            and not torch.cuda.is_current_stream_capturing()):
        out = ag(self, x)
        if out is not None:
            return out
    v2 = st["version"] >= 2
    ops = get_ops(st["backend"], st["version"])
    if not _is_emu(ops) and not x.is_cuda and not getattr(ops, "CPU_OK", False):
        ops = emu2 if v2 else emu          # Triton kernels are CUDA-only
    if v2:
        out = fused_forward2(self, st["plan"], ops, x, st["fuse_transitions"], st)
    else:
        out = fused_forward(self, st["plan"], ops, x, st["fuse_transitions"])
    if out is None:                    # unsupported input for the fused path
        st["fallbacks"] += 1
        if ag is not None:
            ag.note_fallback()
        return type(self).forward(self, x, return_aux=return_aux)
    return out


def v32b_features(model):
    """True if the model uses options (`head_expand`, `step_mix=False`) that only the round-2 path implements."""
    if getattr(model, "head_expand", None) is not None:
        return True
    for mod in model.stages:
        if isinstance(mod, torch.nn.ModuleList):
            for blk in mod:
                if blk.steps > 1 and len(blk.step_mix) != blk.steps - 1:
                    return True
    return False


def patch_jenith(model, backend="auto", fuse_transitions=True, strict=True, version=None,
                 auto_graph=False, freeze_weights=False):
    """Route `model.forward` through the fused kernels. Returns `model`.

    backend           'auto' | 'triton' | 'emu' (pure-PyTorch emulation of the kernels)
    fuse_transitions  also fuse patch-embed / patch-merge (False = reference modules)
    strict            raise if the architecture config is unsupported (else leave unpatched)
    version           2 = round-2 path (default), 1 = round-1 path
    auto_graph        eval + no_grad forward calls are captured once per input shape as a
                      CUDA graph and replayed (no Python between kernels); see graph.py
    freeze_weights    inference only: keep bf16 copies of the GEMM weights instead of casting
                      them on every call. Copies follow in-place parameter updates through the
                      autograd version counter; after writing through `param.data` call
                      `jenith_vision.kernels.refresh_weights(model)`
    """
    model = getattr(model, "_orig_mod", model)
    version = DEFAULT_VERSION if version is None else int(version)
    get_ops(backend, version)          # fail early on an unknown / unavailable backend
    why = unsupported_reason(model)
    if why is None and version < 2 and v32b_features(model):
        why = "mix-less stencil steps / head_expand need the round-2 path (version=2)"
    if why is not None:
        if strict:
            raise ValueError(f"jenith_vision.kernels: cannot fuse this model: {why}")
        return model
    st = {
        "enabled": True, "backend": backend, "plan": build_plan(model),
        "fuse_transitions": bool(fuse_transitions), "fallbacks": 0, "version": version,
        "freeze_weights": bool(freeze_weights) and version >= 2, "wcache": _fused2.WeightCache(),
        "autograph": None,
    }
    object.__setattr__(model, "_zk", st)
    object.__setattr__(model, "forward", types.MethodType(_forward, model))
    if auto_graph:
        from .graph import AutoGraph
        st["autograph"] = AutoGraph()
    return model


def set_fused(model, enabled=True):
    """Fallback flag: False runs the untouched reference forward."""
    model = getattr(model, "_orig_mod", model)
    model.__dict__["_zk"]["enabled"] = bool(enabled)
    return model


def is_fused(model):
    model = getattr(model, "_orig_mod", model)
    st = model.__dict__.get("_zk")
    return bool(st and st["enabled"])


def refresh_weights(model):
    """Frozen-weight inference: re-read every parameter into its bf16 copy
    (needed only after writes that bypass autograd's version counter, e.g.
    `param.data.copy_(...)`), and drop any auto-captured graphs."""
    model = getattr(model, "_orig_mod", model)
    st = model.__dict__["_zk"]
    st["wcache"].invalidate()
    st["wcache"].refresh()
    if st.get("autograph") is not None:
        st["autograph"].clear()
    return model


def unpatch_jenith(model):
    model = getattr(model, "_orig_mod", model)
    model.__dict__.pop("_zk", None)
    model.__dict__.pop("forward", None)
    model.__dict__.pop("forward_features", None)
    model.__dict__.pop("forward_intermediates", None)
    return model
