"""Hopper / Blackwell fast-path kernel registry for `jenith_vision.kernels`.

Why: Triton hashes a kernel's source together with its line number, so the base kernel files are kept untouched.
Architecture-specific kernels register themselves as replacements of base functions; the integration layer
(fused5.py, infer5.py, ...) queries the registry at each call site:

    from . import h100
    v, z = h100.get("ffn1r", O5T.ffn1r, K, M)(h2.view(N, C), W1t, P["bf1"], r2, HW)

    # in a plugin module (e.g. jenith_vision/kernels/h100_prod.py), at import:
    from . import h100
    h100.register("ffn1r", my_ffn1r, when=lambda K, M: K >= 384, owner="h100_prod")

Rules
  * a replacement has the SAME signature, return values, dtypes and semantics as the function it replaces (same
    mathematics; only rounding-level differences), and must launch on the current CUDA stream (CUDA-graph capture);
  * `when(*key)` (optional) says for which shapes it should be used; the key of each call site is documented there;
  * switches (for A/B measurements; legacy ZK_* aliases are also accepted):
        JENITH_H100=0                 every replacement off  (= runs on the base Triton kernels)
        JENITH_H100_OFF=name1,name2   these replacements off
        JENITH_H100_ONLY=name1,name2  only these on
  * plugins are imported on first use; a plugin that fails to import is skipped and recorded in ERRORS (the model
    then runs on the previous kernels: nothing raises).
"""
import importlib
import os

PLUGINS = ["h100_flow", "h100_prod", "h100_tok", "h100_cas", "h100_ksx",
           "h100_wgmma_ffn", "h100_ksx_cas", "h100_token_ops", "h100_ks_bwd3",
           "hb_stencil", "hb_cutlass"]   # Dual-arch Hopper/Blackwell CUTLASS EVT + stencils
# (CUDA C++ extensions need nvcc, i.e. the devel image; without it they stay off cleanly)
IMPL = {}                                              # name -> [(fn, when, owner)], later registrations win
ERRORS = {}
USED = {}                                              # name -> number of dispatches that picked a replacement
_loaded = [False]
# Round 2: high-res fused cascade forward (whole-image <24,24>/<12,12>/<16,16> + 1D row-band) is ON by default!
CAS_TILED = os.environ.get("JENITH_CAS_TILED", os.environ.get("ZK_CAS_TILED", "1")) == "1"


def enabled():
    return os.environ.get("JENITH_H100", os.environ.get("ZK_H100", "1")) != "0"


def _names(var):
    val = os.environ.get("JENITH_" + var, os.environ.get("ZK_" + var, ""))
    return set(filter(None, val.split(",")))


def register(name, fn, when=None, owner=""):
    IMPL.setdefault(name, []).append((fn, when, owner))


def load():
    if _loaded[0]:
        return
    _loaded[0] = True
    for mod in PLUGINS:
        try:
            importlib.import_module("." + mod, __package__)
        except ModuleNotFoundError as e:
            if e.name is None or not e.name.endswith(mod):
                ERRORS[mod] = repr(e)
        except Exception as e:   # noqa: BLE001
            ERRORS[mod] = repr(e)


def on(name):
    if not enabled() or name in _names("H100_OFF"):
        return False
    only = _names("H100_ONLY")
    return not only or name in only


def get(name, default, *key):
    """The replacement registered for `name` whose `when(*key)` holds, else `default`."""
    if not on(name):
        return default
    load()
    for fn, when, _ in reversed(IMPL.get(name, ())):
        try:
            if when is None or when(*key):
                USED[name] = USED.get(name, 0) + 1
                return fn
        except Exception as e:   # noqa: BLE001
            ERRORS[name] = repr(e)
    return default


def flag(name, default=True):
    """A boolean feature switch of the integration layer itself (e.g. "chunk"): on unless switched off as above."""
    return on(name) and default


def summary():
    load()
    return dict(enabled=enabled(), registered={k: [o for _, _, o in v] for k, v in IMPL.items()}, used=dict(USED),
                errors=dict(ERRORS), off=sorted(_names("H100_OFF")), only=sorted(_names("H100_ONLY")))
