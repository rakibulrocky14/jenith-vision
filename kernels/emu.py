"""Pure-PyTorch emulation of every fused Jenith kernel (forward + hand-written backward).

This file is the *specification* of the fused ops: `triton_ops.py` implements
exactly the same functions with Triton kernels, and the tests compare the two
element by element. It also runs on CPU/MPS (no Triton needed), which is how
the hand-derived backward formulas are validated against PyTorch autograd in
float64, and it is the automatic fallback when Triton is unavailable.

Conventions
-----------
* Feature maps are contiguous BHWC. The residual stream ("work" dtype, `wd`)
  is float32 (float64 in the tests). Branch tensors use `br` (bfloat16 under
  AMP, otherwise the work dtype). All arithmetic is done in the work dtype and
  rounded to `br` only when a branch tensor is stored - never less precise
  than the reference path, which rounds after every op.
* `st` tensors hold per-token LayerNorm statistics (mean, 1/std) so backward
  never has to recompute a reduction.
* Stencil weights `w` are (9, C) in the reference `_OFFSETS` tap order.
"""

import torch
import torch.nn.functional as F

OFFSETS = [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1),
           (-1, -1), (-1, 1), (1, -1), (1, 1)]

# Experiment switch (bench/exp_rounding.py, forward only): re-create the bf16
# rounding points of the *eager* reference inside the fused math, to measure
# how much of the fused-vs-reference logit difference is pure rounding noise.
#   "params": parameters / FiLM vectors rounded to the branch dtype before use
#   "ops":    every intermediate the eager reference materialises is rounded
EMULATE = frozenset()


def _qp(t, br):
    return t.to(br).to(t.dtype) if "params" in EMULATE else t


def _qo(t, br):
    return t.to(br).to(t.dtype) if "ops" in EMULATE else t


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------

def _reflect_idx(n, d, device):
    """Index tables for offsets (-d, 0, +d) with reflect padding (d < n)."""
    i = torch.arange(n, device=device)
    out = []
    for o in (-d, 0, d):
        j = i + o
        j = torch.where(j < 0, -j, j)
        j = torch.where(j > n - 1, 2 * (n - 1) - j, j)
        out.append(j)
    return out


def _taps(h, d):
    """The 9 reflect-shifted copies of h (B,H,W,C), reference tap order."""
    _, H, W, _ = h.shape
    iy = _reflect_idx(H, d, h.device)
    ix = _reflect_idx(W, d, h.device)
    return [h.index_select(1, iy[dy + 1]).index_select(2, ix[dx + 1]) for dy, dx in OFFSETS]


def _stencil(taps, w):
    s = w[0] * taps[0]
    for k in range(1, 9):
        s = s + w[k] * taps[k]
    return s


def _stencil_t(g, w, d):
    """Exact adjoint of `_stencil(_taps(h, d), w)` with respect to h."""
    _, H, W, _ = g.shape
    iy = _reflect_idx(H, d, g.device)
    ix = _reflect_idx(W, d, g.device)
    out = torch.zeros_like(g)
    for k, (dy, dx) in enumerate(OFFSETS):
        t = torch.zeros_like(g).index_add_(1, iy[dy + 1], g * w[k])
        out = out + torch.zeros_like(g).index_add_(2, ix[dx + 1], t)
    return out


def _ln_fwd(x, gamma, beta, eps):
    mean = x.mean(-1, keepdim=True)
    dlt = x - mean
    rstd = ((dlt * dlt).mean(-1, keepdim=True) + eps).rsqrt()
    return dlt * rstd * gamma + beta, mean, rstd


def _ln_bwd(gh, xhat, rstd, gamma):
    """Returns (grad wrt LN input, grad gamma, grad beta) for h = xhat*gamma+beta."""
    a = gh * gamma
    gx = rstd * (a - a.mean(-1, keepdim=True) - xhat * (a * xhat).mean(-1, keepdim=True))
    red = tuple(range(gh.ndim - 1))
    return gx, (gh * xhat).sum(red), gh.sum(red)


def _bview(v, x):
    return v.view(x.shape[0], 1, 1, -1)


def _dsilu(pre):
    sg = torch.sigmoid(pre)
    return sg * (1 + pre * (1 - sg))


# ----------------------------------------------------------------------------
# patch embedding / patch merging gathers
# ----------------------------------------------------------------------------

def patchify_fwd(img, ppos, p, br):
    """img (B,Cin,Hi,Wi) -> tokens (B,Hi/p,Wi/p,Cin*p*p), + flat patch_pos, as `br`.

    Token channel i holds img[b, i // p^2, p*I + (i % p^2) // p, p*J + i % p]
    (PixelUnshuffle order) and gets ppos[i] added - exactly what the reference
    PatchEmbed computes before its Linear.
    """
    t = F.pixel_unshuffle(img, p).permute(0, 2, 3, 1)
    return (t + ppos).to(br).contiguous()


def merge_fwd(x, mpos, br):
    """x (B,H,W,C) -> tokens (B,H/2,W/2,4C): channel i = x[b,2I+(i%4)//2,2J+i%2,i//4] + mpos[i//C]."""
    C = x.shape[-1]
    t = F.pixel_unshuffle(x.permute(0, 3, 1, 2), 2).permute(0, 2, 3, 1)
    return (t + mpos.repeat_interleave(C)).to(br).contiguous()


def merge_bwd(g_tok, wd):
    C = g_tok.shape[-1] // 4
    g = g_tok.to(wd)
    G = F.pixel_shuffle(g.permute(0, 3, 1, 2), 2).permute(0, 2, 3, 1).contiguous()
    return G, g.reshape(-1, 4, C).sum((0, 2))


# ----------------------------------------------------------------------------
# stem / merge epilogue:  x = LN_e(y + bias) + pos ;  h = LN_1(x)
# ----------------------------------------------------------------------------

def embed_fwd(y, bias, ge, be, pos, g1, b1, eps_e, eps_1, br):
    wd = bias.dtype
    xe, m1, r1 = _ln_fwd(_qo(y.to(wd) + _qp(bias, br), br), ge, be, eps_e)
    x = xe + pos
    hf, m2, r2 = _ln_fwd(x, g1, b1, eps_1)
    st = torch.stack([m1.flatten(), r1.flatten(), m2.flatten(), r2.flatten()])
    return x, hf.to(br), hf.sum((1, 2)), st


def embed_bwd(Gd, gh, x, y, st, bias, ge, g1, br):
    wd = bias.dtype
    sh = x.shape[:-1] + (1,)
    m1, r1, m2, r2 = (st[i].view(sh) for i in range(4))
    gl, g_g1, g_b1 = _ln_bwd(gh.to(wd), (x - m2) * r2, r2, g1)
    G = Gd + gl
    g_pos = G.sum(0)
    gy, g_ge, g_be = _ln_bwd(G, (y.to(wd) + bias - m1) * r1, r1, ge)
    return gy.to(br), gy.sum((0, 1, 2)), g_ge, g_be, g_pos, g_g1, g_b1


# ----------------------------------------------------------------------------
# block epilogue:  x2 = xprev + r*ls*(y + bias) ;  h = LN(x2)   (both optional)
# ----------------------------------------------------------------------------

def epi_fwd(xprev, y, bias, ls, r, gamma, beta, eps, br):
    if y is not None:
        s = _qp(ls, br) if r is None else ls * _bview(r, xprev)
        x2 = xprev + _qo(s * _qo(y.to(xprev.dtype) + _qp(bias, br), br), br)
    else:
        x2 = xprev
    if gamma is None:
        return x2, None, None, None
    hf, mean, rstd = _ln_fwd(x2, gamma, beta, eps)
    return x2, hf.to(br), hf.sum((1, 2)), torch.stack([mean.flatten(), rstd.flatten()])


def epi_bwd(Gd, gh, x2, st, gamma, y, bias, ls, r, br):
    wd = x2.dtype
    g_gamma = g_beta = g_y = g_ls = g_bias = None
    G = Gd
    if gamma is not None:
        sh = x2.shape[:-1] + (1,)
        mean, rstd = st[0].view(sh), st[1].view(sh)
        gl, g_gamma, g_beta = _ln_bwd(gh.to(wd), (x2 - mean) * rstd, rstd, gamma)
        G = gl if Gd is None else Gd + gl
    if y is not None:
        e = G if r is None else G * _bview(r, G)
        g_ls = (e * (y.to(wd) + bias)).sum((0, 1, 2))
        gy = e * ls
        g_bias = gy.sum((0, 1, 2))
        g_y = gy.to(br)
    return G, g_y, g_gamma, g_beta, g_ls, g_bias


# ----------------------------------------------------------------------------
# stencil steps
# ----------------------------------------------------------------------------

def ks_fwd(hin, x0, w, mod, ls, r, gamma, beta, d, eps, br):
    """Last stencil step fused with FiLM, LayerScale, DropPath, residual, LN2."""
    wd = x0.dtype
    C = x0.shape[-1]
    scale, shift = _bview(mod[:, :C].to(wd), x0), _bview(mod[:, C:].to(wd), x0)
    q = _qo(_qo(_qp(1 + scale, br) * _qo(_stencil(_taps(hin.to(wd), d), _qp(w, br)), br), br) + _qp(shift, br), br)
    s = _qp(ls, br) if r is None else ls * _bview(r, x0)
    x1 = x0 + _qo(s * q, br)
    hf, mean, rstd = _ln_fwd(x1, gamma, beta, eps)
    return x1, hf.to(br), torch.stack([mean.flatten(), rstd.flatten()])


def ks_mid_fwd(hin, w, mod, d, br):
    """Non-final stencil step: silu(flux_scale * stencil(h))."""
    wd = w.dtype
    C = hin.shape[-1]
    scale = _bview(mod[:, :C].to(wd), hin)
    return F.silu(_qo(_qp(1 + scale, br) * _qo(_stencil(_taps(hin.to(wd), d), _qp(w, br)), br), br)).to(br)


def ks_bwd_a(Gd, gh2, x1, st, gamma, hin, w, mod, ls, r, d, br):
    wd = Gd.dtype
    C = x1.shape[-1]
    sh = x1.shape[:-1] + (1,)
    mean, rstd = st[0].view(sh), st[1].view(sh)
    gl, g_gamma, g_beta = _ln_bwd(gh2.to(wd), (x1 - mean) * rstd, rstd, gamma)
    G = Gd + gl
    taps = _taps(hin.to(wd), d)
    S = _stencil(taps, w)
    Fl = 1 + _bview(mod[:, :C].to(wd), x1)
    q = Fl * S + _bview(mod[:, C:].to(wd), x1)
    e = G if r is None else G * _bview(r, G)
    g_ls = (e * q).sum((0, 1, 2))
    gq = e * ls
    g_mod = torch.cat([(gq * S).sum((1, 2)), gq.sum((1, 2))], dim=-1)
    gS = gq * Fl
    g_w = torch.stack([(gS * t).sum((0, 1, 2)) for t in taps])
    return G, gS.to(br), g_gamma, g_beta, g_ls, g_w, g_mod


def ks_mid_bwd_a(gt, hin, w, mod, d, br):
    wd = w.dtype
    C = hin.shape[-1]
    taps = _taps(hin.to(wd), d)
    S = _stencil(taps, w)
    Fl = 1 + _bview(mod[:, :C].to(wd), hin)
    gpre = gt.to(wd) * _dsilu(Fl * S)
    gS = gpre * Fl
    g_w = torch.stack([(gS * t).sum((0, 1, 2)) for t in taps])
    return gS.to(br), g_w, (gpre * S).sum((1, 2))


def ks_bwd_b(gS, w, d, gmean, br):
    """Transposed stencil; `gmean` (B,C) adds the FiLM global-mean path."""
    g = _stencil_t(gS.to(w.dtype), w, d)
    if gmean is not None:
        g = g + _bview(gmean, g)
    return g.to(br)


# ----------------------------------------------------------------------------
# GLU:  v = silu(za + ba) * (zb + bb)
# ----------------------------------------------------------------------------

def glu_fwd(z, b1, br):
    wd = b1.dtype
    M = z.shape[-1] // 2
    b1 = _qp(b1, br)
    za = _qo(z[..., :M].to(wd) + b1[:M], br)
    zb = _qo(z[..., M:].to(wd) + b1[M:], br)
    return (_qo(F.silu(za), br) * zb).to(br)


def glu_bwd(gv, z, b1, br):
    wd = b1.dtype
    M = z.shape[-1] // 2
    za = z[..., :M].to(wd) + b1[:M]
    zb = z[..., M:].to(wd) + b1[M:]
    g = gv.to(wd)
    g_za = g * zb * _dsilu(za)
    g_zb = g * F.silu(za)
    gz = torch.cat([g_za, g_zb], dim=-1)
    red = tuple(range(gz.ndim - 1))
    return gz.to(br), gz.sum(red)


# ----------------------------------------------------------------------------
# GAP + GMP head
# ----------------------------------------------------------------------------

def head_fwd(x):
    return torch.cat([x.mean((1, 2)), x.amax((1, 2))], dim=-1)


def head_bwd(gp, x, pooled):
    """amax gradient is split evenly between ties, like torch.amax."""
    B, H, W, C = x.shape
    eq = (x == pooled[:, C:].view(B, 1, 1, C)).to(x.dtype)
    cnt = eq.sum((1, 2))
    return gp[:, :C].view(B, 1, 1, C) / (H * W) + eq * (gp[:, C:] / cnt).view(B, 1, 1, C)
