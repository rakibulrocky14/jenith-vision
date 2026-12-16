"""V3.3 additions to the pure-PyTorch specification of the fused ops (see emu.py / emu2.py, re-exported
unchanged). `triton_ops3.py` implements the same two functions with Triton kernels.

Second moment of the cell responses of a patch (jenith_vision.model.MomentPatchEmbed.moment_from_cells):

    a (B, 2h, 2w, d)   responses of the 2 x 2 cells of every patch, branch dtype
    S_ij = 1/4 sum_c a_ci a_cj                      i <= j, T = d (d + 1) / 2 pairs, row-major upper triangle
    s    = sign(S) (sqrt(|S| + eps) - sqrt(eps))    (B, h, w, T), branch dtype

Backward:  dL/dS = g_s / (2 sqrt(|S| + eps)),  with  sqrt(|S| + eps) = |s| + sqrt(eps)  (no recomputation
of S needed), and  dL/da_ci = 1/4 sum_j Gsym_ij a_cj  with  Gsym = Gu + Gu^T  (Gu: dL/dS as an upper
triangular matrix; the diagonal is counted twice, which is the derivative of a_ci^2).
"""

import math

import torch

from .emu2 import *  # noqa: F401,F403
from .emu2 import use_ffn1, use_gvglu  # noqa: F401
from .emu import _stencil, _stencil_t, _taps


def _triu(d, device):
    iu = torch.triu_indices(d, d, device=device)
    return iu[0], iu[1]


def _cells(a):
    B, H2, W2, d = a.shape
    h, w = H2 // 2, W2 // 2
    return a.reshape(B, h, 2, w, 2, d).permute(0, 1, 3, 2, 4, 5).reshape(B, h, w, 4, d)


def m2_fwd(a, eps, br):
    d = a.shape[-1]
    i, j = _triu(d, a.device)
    c = _cells(a).float() if a.dtype in (torch.bfloat16, torch.float16) else _cells(a)
    S = (c[..., i] * c[..., j]).mean(dim=3)
    return (torch.sign(S) * (torch.sqrt(S.abs() + eps) - math.sqrt(eps))).to(br)


def m2_bwd(g_s, a, s, eps, br):
    """g_s, s (B, h, w, T); a (B, 2h, 2w, d) -> dL/da, same layout and dtype as a."""
    B, H2, W2, d = a.shape
    h, w = H2 // 2, W2 // 2
    i, j = _triu(d, a.device)
    wd = torch.float32 if a.dtype in (torch.bfloat16, torch.float16) else a.dtype
    gS = g_s.to(wd) / (2.0 * (s.to(wd).abs() + math.sqrt(eps)))
    G = torch.zeros((B, h, w, d, d), dtype=wd, device=a.device)
    G[..., i, j] = gS
    G = G + G.transpose(-1, -2)
    ga = 0.25 * torch.einsum("bhwij,bhwcj->bhwci", G, _cells(a).to(wd))
    ga = ga.reshape(B, h, w, 2, 2, d).permute(0, 1, 3, 2, 4, 5).reshape(B, H2, W2, d)
    return ga.to(a.dtype)


# ----------------------------------------------------------------------------
# neighbourhood-gated GLU:  v = silu(stencil_d(zg + bg; w)) * (zv + bv)
# zg, zv: raw GEMM outputs of the gate / value rows of fc1 (B, H, W, M), b1 = [bg; bv]
# ----------------------------------------------------------------------------

def sg_fwd(zg, zv, w, b1, d, br):
    wd = w.dtype
    M = zg.shape[-1]
    pre = _stencil(_taps(zg.to(wd) + b1[:M], d), w)
    return (torch.nn.functional.silu(pre) * (zv.to(wd) + b1[M:])).to(br)


def sg_bwd(gv, zg, zv, w, b1, d, br):
    """-> (dL/dzg, dL/dzv, dL/dw (9, M), dL/db1 (2M,))."""
    wd = w.dtype
    M = zg.shape[-1]
    taps = _taps(zg.to(wd) + b1[:M], d)
    pre = _stencil(taps, w)
    g = gv.to(wd)
    sg = torch.sigmoid(pre)
    g_zv = g * (pre * sg)
    gS = g * (zv.to(wd) + b1[M:]) * (sg * (1 + pre * (1 - sg)))
    g_w = torch.stack([(gS * t).sum((0, 1, 2)) for t in taps])
    g_zg = _stencil_t(gS, w, d)
    g_b1 = torch.cat([g_zg.sum((0, 1, 2)), g_zv.sum((0, 1, 2))])
    return g_zg.to(br), g_zv.to(br), g_w, g_b1
