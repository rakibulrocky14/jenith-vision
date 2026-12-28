"""PyTorch specification of the Jenith Vision kernels (same API as `triton_ops4.py`): the V3.3 ops re-exported unchanged,
plus the three ops of the stencil-cascade read (jenith_vision.model.CascadeBlock, two levels):

    c1 = S1 h                                        st_fwd
    a  = h + al1 * c1 + al2 * S2 c1                  cas_fwd   (S2 c1 = c2 is computed in registers, never stored)
    b  = h + be1 * c1 + be2 * S2 c1
    backward of cas_fwd up to the transposed stencil cas_bwd

All stencils are per-channel 9-tap with reflect padding (emu._taps / emu._stencil), dilation d.
"""

import torch

from .emu3 import *  # noqa: F401,F403
from .emu3 import use_ffn1, use_gvglu  # noqa: F401
from .emu import _stencil, _taps

CPU_OK = True


def st_fwd(h, w, d, br):
    """h (B, H, W, C) -> S_d(h; w) in the branch dtype. w (9, C) fp32."""
    wd = w.dtype
    return _stencil(_taps(h.to(wd), d), w).to(br)


def cas_fwd(c1, h, w, al1, al2, be1, be2, d, br):
    """-> (a, b) in the branch dtype (see the module docstring). w (9, C); al*, be* (C,) fp32."""
    wd = w.dtype
    c1f, hf = c1.to(wd), h.to(wd)
    c2 = _stencil(_taps(c1f, d), w)
    return (hf + al1 * c1f + al2 * c2).to(br), (hf + be1 * c1f + be2 * c2).to(br)


def cas_bwd(ga, gb, c1, w, al1, al2, be1, be2, d, br):
    """Backward of cas_fwd from ga = dL/da, gb = dL/db. Returns
        gS (dL/dc2, to be sent through the transposed stencil), gC (the direct part of dL/dc1), both `br`;
        dL/dw (9, C); dL/dal1, dL/dal2, dL/dbe1, dL/dbe2 (C,).   (dL/dh = ga + gb is left to the caller.)"""
    wd = w.dtype
    gaf, gbf, c1f = ga.to(wd), gb.to(wd), c1.to(wd)
    taps = _taps(c1f, d)
    c2 = _stencil(taps, w)
    gS = al2 * gaf + be2 * gbf
    gC = al1 * gaf + be1 * gbf
    g_w = torch.stack([(gS * t).sum((0, 1, 2)) for t in taps])
    return (gS.to(br), gC.to(br), g_w, (gaf * c1f).sum((0, 1, 2)), (gaf * c2).sum((0, 1, 2)),
            (gbf * c1f).sum((0, 1, 2)), (gbf * c2).sum((0, 1, 2)))


def cas_bwd2(ga, gb, c1, w, al1, al2, be1, be2, d, br):
    """cas_bwd with gC in fp32 and the extra output gH = ga + gb (the direct part of dL/dh)."""
    gS, gC, g_w, s1, s2, s3, s4 = cas_bwd(ga, gb, c1, w, al1, al2, be1, be2, d, torch.float32)
    return gS.to(br), gC, (ga.to(w.dtype) + gb.to(w.dtype)).to(br), g_w, s1, s2, s3, s4


def glu2_fwd(zg, zv, b1, br):
    """v = silu(zg + b1[:M]) * (zv + b1[M:]); zg, zv (N, M). Same arithmetic as emu.glu_fwd on cat([zg, zv])."""
    from .emu import glu_fwd
    return glu_fwd(torch.cat([zg, zv], dim=-1), b1, br)


def glu2_bwd(gv, zg, zv, b1, br):
    from .emu import glu_bwd
    M = zg.shape[-1]
    gz, gb = glu_bwd(gv, torch.cat([zg, zv], dim=-1), b1, br)
    return gz[..., :M].contiguous(), gz[..., M:].contiguous(), gb


# ---- round 3: cascade GEMMs with a fused GLU epilogue (triton_gemm4.py). Specification = GEMM, then the GLU. ----

def use_ffn2(K, br, like, training):
    return False


def use_gvglu2(K, br, like):
    return False


def ffn2(a, b, Wt, b1, save_z, br):
    """a (value input), b (gate input) (N, K); Wt = W1^T (K, 2M), columns [gate | value] -> (v, zg, zv)."""
    M = Wt.shape[1] // 2
    zg, zv = b @ Wt[:, :M], a @ Wt[:, M:]
    v = glu2_fwd(zg, zv, b1, br)
    return v, (zg if save_z else None), (zv if save_z else None)


def gvglu2(gy, W2b, zg, zv, b1, br):
    """gy (N, K), W2b (K, M) -> (g_zg, g_zv (N, M), d/db1 (2M,))."""
    return glu2_bwd(gy @ W2b, zg, zv, b1, br)
