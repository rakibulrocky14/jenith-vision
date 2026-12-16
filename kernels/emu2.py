"""Round-2 additions to the pure-PyTorch specification (see emu.py).

Everything round 1 defined is re-exported unchanged; this file adds the ops the
round-2 backward uses. `triton_ops2.py` implements the same functions with
Triton kernels and tests/test_ops2.py compares the two element by element.

Round-2 backward of the spatial half of a block
-----------------------------------------------
Round 1 ran `ks_bwd_a` (LayerNorm-2 backward + stencil recompute + 14 parameter
sums, the slowest kernel: it runs out of registers) followed by `ks_bwd_b`
(transposed stencil of the bf16-rounded gradient). Round 2 splits the work
along a different line:

    ln_bwd     G1 = G2 + LN2^T(g_h2)                 a pure streaming kernel
    ks_bwd_c   everything that needs the stencil, computed from G1 itself

`ks_bwd_c` uses the identity  sum_n G[n] * h[refl(n + off_k)]
                            = sum_p h[p] * T_k(G)[p],
where T_k(G) is tap k's term of the transposed stencil. The transposed stencil
has to slide a window over the gradient anyway, so the nine stencil-weight
gradients (and, through them, the FiLM-scale and LayerScale gradients) cost
one extra load of the centre `h` instead of nine taps of `h`. Nothing is
rounded on the way: the transposed stencil now reads the fp32 stream gradient
instead of a bf16 copy of it, so this path is never less precise than round 1.

The FiLM-mean gradient (a per-sample, per-channel constant added to d/dh1) is
only known after `ks_bwd_c` has run, so it is handed to the producer of h1 as
the gradient of `gsum` (`gm` below) and added there in fp32.
"""

import torch

from .emu import *  # noqa: F401,F403  (the round-1 specification is unchanged)
from .emu import _bview, _stencil, _stencil_t, _taps
from . import emu as _e


def _add_gm(gh, gm, wd):
    """d/dh plus the per-sample channel constant `gm` (B, C), in the work dtype."""
    g = gh.to(wd)
    if gm is None:
        return g
    return g + gm.to(wd).view(gm.shape[0], *([1] * (g.ndim - 2)), gm.shape[-1])


def epi_bwd(Gd, gh, x2, st, gamma, y, bias, ls, r, br, gm=None):
    """emu.epi_bwd with the FiLM-mean gradient `gm` added to d/dh."""
    if gh is not None and gm is not None:
        gh = _add_gm(gh, gm, x2.dtype)
    return _e.epi_bwd(Gd, gh, x2, st, gamma, y, bias, ls, r, br)


def ln_bwd(Gd, gh, x, st, gamma, br):
    """G = Gd + LN^T(gh). Returns (G, d/dgamma, d/dbeta)."""
    G, _, g_gamma, g_beta, _, _ = _e.epi_bwd(Gd, gh, x, st, gamma, None, None, None, None, br)
    return G, g_gamma, g_beta


def embed_bwd(Gd, gh, x, y, st, bias, ge, g1, br, gm=None):
    """emu.embed_bwd with the FiLM-mean gradient `gm` added to d/dh."""
    if gm is not None:
        gh = _add_gm(gh, gm, bias.dtype)
    return _e.embed_bwd(Gd, gh, x, y, st, bias, ge, g1, br)


def ks_bwd_c(G, r, hin, w, mod, ls, d, br):
    """Backward of the final stencil step from the stream gradient G = d/dx1.

        x1 = x0 + r * ls * q,   q = (1 + scale) * S + shift,   S = stencil_d(hin; w)

    Returns (d/dhin as `br`, d/dw (9, C), d/dls (C,), d/dmod (B, 2C))."""
    wd = G.dtype
    C = G.shape[-1]
    taps = _taps(hin.to(wd), d)
    S = _stencil(taps, w)
    Fl = 1 + _bview(mod[:, :C].to(wd), G)
    q = Fl * S + _bview(mod[:, C:].to(wd), G)
    e = G if r is None else G * _bview(r, G)
    g_ls = (e * q).sum((0, 1, 2))
    gq = e * ls
    g_mod = torch.cat([(gq * S).sum((1, 2)), gq.sum((1, 2))], dim=-1)
    gS = gq * Fl
    g_w = torch.stack([(gS * t).sum((0, 1, 2)) for t in taps])
    return _stencil_t(gS, w, d).to(br), g_w, g_ls, g_mod


def ks_bwd_t(gS, w, d, br):
    """Transposed stencil only (round-1 `ks_bwd_b` without the FiLM-mean term)."""
    return _e.ks_bwd_b(gS, w, d, None, br)


# ----------------------------------------------------------------------------
# GEMMs with a fused epilogue (triton_gemm.py). The specification is simply the
# GEMM followed by the round-1 kernel: the GEMM result is rounded to `br` where
# cuBLAS rounds it, and the epilogue continues from the rounded value.
# ----------------------------------------------------------------------------

def use_ffn1(K, br, like, training):
    return False


def use_gvglu(K, br, like):
    return False


def ffn1(h2, Wt, b1, save_z, br):
    """h2 (N, K), Wt = W1^T (K, 2M) -> (v (N, M), z (N, 2M) or None)."""
    z = h2 @ Wt
    v = _e.glu_fwd(z, b1, br)
    return v, (z if save_z else None)


def gvglu(gy, W2b, z, b1, br):
    """gy (N, K), W2b (K, M) -> (g_z (N, 2M), d/db1 (2M,))."""
    return _e.glu_bwd(gy @ W2b, z, b1, br)
