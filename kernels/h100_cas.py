"""Hopper (sm_90a) & Blackwell (sm_100a) in-SMEM fused Cascade Forward & Backward Megakernels.

Replaces:
  * Forward : st_fwd + cas_fwd                            (5 HBM passes -> 3 HBM passes, c1 stays in SMEM)
  * Backward: cas_bwd2 + ks_bwd_t + add + ks_bwd_c + add  (14 HBM passes -> 4 HBM passes, recomputes c1 in SMEM!)

Registers into `jenith_vision.kernels.h100` under:
  * "cas_fwd_mega": (h2, cs, al1, al2, be1, be2, d1, d2, save_c1) -> (a, b, c1_or_None)
  * "cas_bwd_mega": (ga, gb, h2, cs, al1, al2, be1, be2, d1, d2)  -> (g_h2, g_cs, g_al1, g_al2, g_be1, g_be2)
"""
import hashlib
import os

import torch

from . import hb_ext


def _load_ext():
    return hb_ext.load_cuda("jenith_cas_mega", "cuda/cas_mega.cu")


def can_fwd(h2, d1, d2, save_c1=False):
    if not h2.is_cuda or h2.ndim != 4:
        return False
    B, H, W, C = h2.shape
    if d1 >= min(H, W) or d2 >= min(H, W) or d1 < 1 or d2 < 1:
        return False
    if h2.dtype == torch.bfloat16:
        if C % 2 != 0:
            return False
        if H * W <= 256 or (H == 24 and W == 24 and d1 == 1 and d2 == 2):
            return True
        # 1D row-band wins on 32x32 C<=384, 64x64, 128x128; skip 32x32 C>=768 (0.95x vs Triton)
        if H == 32 and W == 32 and C >= 768:
            return False
        return (not save_c1) and (d1 == 1 and d2 == 2)
    if h2.dtype == torch.float32:
        return H * W <= 256
    return False


def can_bwd(h2, d1, d2):
    if not h2.is_cuda or h2.ndim != 4:
        return False
    B, H, W, C = h2.shape
    if d1 >= min(H, W) or d2 >= min(H, W) or d1 < 1 or d2 < 1:
        return False
    if H * W > 256:
        return False
    if h2.dtype == torch.bfloat16:
        return C % 2 == 0
    return h2.dtype == torch.float32


def cas_fwd_mega(h2, cs, al1, al2, be1, be2, d1, d2, save_c1=False):
    """Fused 2-level cascade forward: h2 -> (a, b, c1_or_None)."""
    ext = _load_ext()
    if ext is None:
        raise RuntimeError(f"cas_mega CUDA extension unavailable: {hb_ext.error_of('jenith_cas_mega')}")
    h2c = h2.contiguous()
    csc = cs.detach().float().contiguous()
    out = ext.cas_fwd_mega(
        h2c, csc,
        al1.detach().float().contiguous(), al2.detach().float().contiguous(),
        be1.detach().float().contiguous(), be2.detach().float().contiguous(),
        int(d1), int(d2), bool(save_c1),
    )
    if save_c1:
        return out[0], out[1], out[2]
    return out[0], out[1], None


def cas_bwd_mega(ga, gb, h2, cs, al1, al2, be1, be2, d1, d2):
    """Fused 2-level cascade backward: (ga, gb, h2, ...) -> (g_h2, g_cs (2,9,C), g_al1, g_al2, g_be1, g_be2)."""
    ext = _load_ext()
    if ext is None:
        raise RuntimeError(f"cas_mega CUDA extension unavailable: {hb_ext.error_of('jenith_cas_mega')}")
    out = ext.cas_bwd_mega(
        ga.contiguous(), gb.contiguous(), h2.contiguous(),
        cs.detach().float().contiguous(),
        al1.detach().float().contiguous(), al2.detach().float().contiguous(),
        be1.detach().float().contiguous(), be2.detach().float().contiguous(),
        int(d1), int(d2),
    )
    return out[0], out[1], out[2], out[3], out[4], out[5]


def register():
    from . import h100
    h100.register("cas_fwd_mega", cas_fwd_mega, when=lambda h2, d1, d2, save_c1=False: _load_ext() is not None and can_fwd(h2, d1, d2, save_c1), owner="h100_cas")
    h100.register("cas_bwd_mega", cas_bwd_mega, when=lambda h2, d1, d2: _load_ext() is not None and can_bwd(h2, d1, d2), owner="h100_cas")


register()
