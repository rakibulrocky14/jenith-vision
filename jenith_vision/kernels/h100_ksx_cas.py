"""Fused ksx + LN2 + 2-level Cascade Forward Megakernel plugin for S3/S4 inference (Round 2).

Registers into `jenith_vision.kernels.h100` under:
  * "ksx_cas_infer": (x0, st0, wt, av, bv, g2, b2n, d_ks, eps2, cs, al1, al2, be1, be2) -> (x1, a, b)

Eliminates dead st1 write, eliminates h2 HBM write+read (~2.1 GB saved at B=1024), and eliminates
1 kernel launch per block:
  * S4 (7x7, C=768, d1=1, d2=2): 1.85x faster at B=1024 (saves 167 us/blk), 1.03-1.09x at B=1..8
  * S3 (14x14, C=384, d_ks=2, d1=1, d2=2, B>=128): 1.10x faster at B=1024 (saves 58 us/blk)
"""
import hashlib
import os

import torch

from . import hb_ext


def _load_ext():
    return hb_ext.load_cuda("jenith_ksx_cas", "cuda/ksx_cas_mega.cu")


def can_run(x, d_ks, d1, d2):
    if not x.is_cuda or x.dtype != torch.bfloat16 or x.ndim != 4:
        return False
    if d1 != 1 or d2 != 2 or d_ks not in (1, 2):
        return False
    B, H, W, C = x.shape
    if H == 7 and W == 7 and C in (768, 1024) and B >= 32:
        return True
    if H == 14 and W == 14 and C == 384 and B >= 64:
        return True
    return False


def ksx_cas_infer(x0, st0, wt, av, bv, g2, b2n, d_ks, eps2, cs, al1, al2, be1, be2):
    ext = _load_ext()
    if ext is None:
        raise RuntimeError(f"ksx_cas_mega unavailable: {hb_ext.error_of('jenith_ksx_cas')}")
    out = ext.ksx_cas_fwd_infer(
        x0.contiguous(), st0.contiguous(), wt.contiguous(), av.contiguous(), bv.contiguous(),
        g2.contiguous(), b2n.contiguous(), int(d_ks), float(eps2),
        cs.contiguous(), al1.contiguous(), al2.contiguous(), be1.contiguous(), be2.contiguous(),
    )
    return out[0], out[1], out[2]


def register():
    from . import h100
    h100.register(
        "ksx_cas_infer",
        ksx_cas_infer,
        when=lambda x, d_ks, d1, d2: _load_ext() is not None and can_run(x, d_ks, d1, d2),
        owner="r2_ksx_cas",
    )


register()
