"""Round-2 Triton kernels (same API as `emu2.py`).

Round-1 kernels live in `triton_ops.py`, which is deliberately left untouched:
Triton hashes a kernel's source together with its line number, so editing that
file would invalidate every cached round-1 binary. Everything round 1 defined
is re-exported from here; the round-2 path (`fused2.py`) uses this module.

New kernels
-----------
ks_bwd2_k   transposed 9-tap stencil as a stride-D sliding window.
            * FULL=False: plain transpose (`ks_bwd_t`, replaces ks_bwd_b).
            * FULL=True : `ks_bwd_c`, which reads the fp32 stream gradient and
              also produces the stencil-weight, FiLM and LayerScale gradient
              sums (see emu2.py), replacing round 1's ks_bwd_a + ks_bwd_b.
            Differences against round 1's ks_bwd_b_k:
            - the window advances D columns per step over the D residue
              classes of a row, so dilation 2 carries 2 columns per row like
              dilation 1 (round 1 carried 4);
            - reflected source rows are always one of the three rows already
              loaded, so there are 3 loads per token (round 1: 5);
            - border terms are scalar-flag multiply-adds, not selects.
epi_bwd2_k  round-1 epi_bwd_k + the FiLM-mean gradient added to d/dh.
embed_bwd2_k  round-1 embed_bwd_k + the same.
ffn1 / gvglu  GEMMs with a fused GLU epilogue live in triton_gemm.py.
"""

import torch
import triton.language as tl

from . import emu2 as _emu2
from . import triton_gemm as _G
from . import triton_ops as T
from .triton_ops import *  # noqa: F401,F403  (round-1 ops, unchanged)
from .triton_ops import _kernel, _ldv

del CPU_OK                             # noqa: F821  (served live by __getattr__ below)


def __getattr__(name):                 # CPU_OK flips when compile-only mode is enabled
    if name == "CPU_OK":
        return T.CPU_OK
    raise AttributeError(name)


def _cfg_name(name, alt, C):
    """Tuned settings of `name`, falling back to those of the round-1 kernel
    with the same structure."""
    return name if ((name, C) in T.TUNED or (name, C) in T.TUNE) else alt


# ----------------------------------------------------------------------------
# kernels
# ----------------------------------------------------------------------------

@_kernel
def ks_bwd2_k(g_ptr, h_ptr, w_sp, mod_sp, ls_sp, r_sp, out_ptr, part_ptr,
              H, W, RPP, RCH, NCT,
              C: tl.constexpr, BC: tl.constexpr, D: tl.constexpr,
              FULL: tl.constexpr, HAS_R: tl.constexpr):
    """Adjoint of the reflect-padded dilated 9-tap stencil, D in {1, 2}.

    Along one axis of length L, target p receives
        tap(-D) from n = p + D (direct) and n = D - p (reflected, 1 <= p <= D),
        tap(+D) from n = p - D (direct) and n = 2(L-1) - D - p (reflected, L-1-D <= p <= L-2).
    For D <= 2 the reflected source is always p - D, p or p + D, i.e. one of
    the three window slots, on both axes. Row combinations are applied to each
    newly loaded column (scalar flags ya_*, yb_*), column combinations to the
    window (xa_*, xb_*).

    FULL: out = (r * ls * (1 + scale)) * stencil^T(g), plus partial rows
        0..8  (r ls fl) * sum_p T_k(g)[p] h[p]     -> d/dw_k        (sum over all programs)
        9     (r ls) * sum_k w_k W_k               -> d/dscale      (per sample)
        10    (r ls) * sum_p g[p]                  -> d/dshift      (per sample)
        11    r * (fl * sum_k w_k W_k + shift * sum_p g[p])  -> d/dls
    """
    pid = tl.program_id(0)
    b = pid // RCH
    y0 = (pid % RCH) * RPP
    nrow = tl.minimum(RPP, H - y0)
    base = b * H * W
    for j in range(NCT):
        c = j * BC + tl.arange(0, BC)
        cm = c < C
        w0 = tl.load(w_sp + c, mask=cm, other=0.0)
        w1 = tl.load(w_sp + 1 * C + c, mask=cm, other=0.0)
        w2 = tl.load(w_sp + 2 * C + c, mask=cm, other=0.0)
        w3 = tl.load(w_sp + 3 * C + c, mask=cm, other=0.0)
        w4 = tl.load(w_sp + 4 * C + c, mask=cm, other=0.0)
        w5 = tl.load(w_sp + 5 * C + c, mask=cm, other=0.0)
        w6 = tl.load(w_sp + 6 * C + c, mask=cm, other=0.0)
        w7 = tl.load(w_sp + 7 * C + c, mask=cm, other=0.0)
        w8 = tl.load(w_sp + 8 * C + c, mask=cm, other=0.0)
        if FULL:
            rls = tl.load(ls_sp + c, mask=cm, other=0.0)
            if HAS_R:
                rls = rls * tl.load(r_sp + b)
            mult = rls * (1.0 + tl.load(mod_sp + b * 2 * C + c, mask=cm, other=0.0).to(tl.float32))
            # one zeros op per accumulator (see the Triton note in triton_ops.ks_bwd_b_k)
            a0 = tl.zeros([BC], dtype=tl.float32)
            a1 = tl.zeros([BC], dtype=tl.float32)
            a2 = tl.zeros([BC], dtype=tl.float32)
            a3 = tl.zeros([BC], dtype=tl.float32)
            a4 = tl.zeros([BC], dtype=tl.float32)
            a5 = tl.zeros([BC], dtype=tl.float32)
            a6 = tl.zeros([BC], dtype=tl.float32)
            a7 = tl.zeros([BC], dtype=tl.float32)
            a8 = tl.zeros([BC], dtype=tl.float32)
            a_g = tl.zeros([BC], dtype=tl.float32)
        for ri in range(nrow):
            ty = y0 + ri
            va = cm & (ty + D < H)                  # row ty + D exists
            vb = cm & (ty >= D)                     # row ty - D exists
            ba = base + (ty + D) * W
            bm = base + ty * W
            bb = base + (ty - D) * W
            ya_b = (ty == D).to(tl.float32)         # tap dy=-1 also reads row ty - D
            yb_a = (ty == H - 1 - D).to(tl.float32)  # tap dy=+1 also reads row ty + D
            if D == 2:
                ya_e = (ty == 1).to(tl.float32)     # ... or the centre row
                yb_e = (ty == H - 2).to(tl.float32)
            for par in range(D):
                ra0 = _ldv(g_ptr, ba + par, C, c, va)
                re0 = _ldv(g_ptr, bm + par, C, c, cm)
                rb0 = _ldv(g_ptr, bb + par, C, c, vb)
                if D == 2:
                    sCa = ra0 + ya_b * rb0 + ya_e * re0
                    sCb = rb0 + yb_a * ra0 + yb_e * re0
                else:
                    sCa = ra0 + ya_b * rb0
                    sCb = rb0 + yb_a * ra0
                sCe = re0
                sLa = tl.zeros([BC], dtype=tl.float32)
                sLe = tl.zeros([BC], dtype=tl.float32)
                sLb = tl.zeros([BC], dtype=tl.float32)
                nstep = (W - par + D - 1) // D
                for i in range(nstep):
                    tx = par + i * D
                    xn = tx + D
                    vn = xn < W
                    ra = _ldv(g_ptr, ba + xn, C, c, va & vn)
                    re = _ldv(g_ptr, bm + xn, C, c, cm & vn)
                    rb = _ldv(g_ptr, bb + xn, C, c, vb & vn)
                    if D == 2:
                        aR = ra + ya_b * rb + ya_e * re
                        bR = rb + yb_a * ra + yb_e * re
                    else:
                        aR = ra + ya_b * rb
                        bR = rb + yb_a * ra
                    eR = re
                    aL = sLa
                    aC = sCa
                    sLa = aC
                    sCa = aR
                    eL = sLe
                    eC = sCe
                    sLe = eC
                    sCe = eR
                    bL = sLb
                    bC = sCb
                    sLb = bC
                    sCb = bR
                    xa_l = (tx == D).to(tl.float32)             # tap dx=-1 also reads column tx - D
                    xb_r = (tx == W - 1 - D).to(tl.float32)     # tap dx=+1 also reads column tx + D
                    if D == 2:
                        xa_c = (tx == 1).to(tl.float32)
                        xb_c = (tx == W - 2).to(tl.float32)
                        t3 = eR + xa_l * eL + xa_c * eC
                        t4 = eL + xb_r * eR + xb_c * eC
                        t5 = aR + xa_l * aL + xa_c * aC
                        t6 = aL + xb_r * aR + xb_c * aC
                        t7 = bR + xa_l * bL + xa_c * bC
                        t8 = bL + xb_r * bR + xb_c * bC
                    else:
                        t3 = eR + xa_l * eL
                        t4 = eL + xb_r * eR
                        t5 = aR + xa_l * aL
                        t6 = aL + xb_r * aR
                        t7 = bR + xa_l * bL
                        t8 = bL + xb_r * bR
                    acc = (w0 * eC + w1 * aC + w2 * bC + w3 * t3 + w4 * t4
                           + w5 * t5 + w6 * t6 + w7 * t7 + w8 * t8)
                    offs = (bm + tx) * C + c
                    if FULL:
                        hc = tl.load(h_ptr + offs, mask=cm, other=0.0).to(tl.float32)
                        a0 += eC * hc
                        a1 += aC * hc
                        a2 += bC * hc
                        a3 += t3 * hc
                        a4 += t4 * hc
                        a5 += t5 * hc
                        a6 += t6 * hc
                        a7 += t7 * hc
                        a8 += t8 * hc
                        a_g += eC
                        acc = acc * mult
                    tl.store(out_ptr + offs, acc, mask=cm)
        if FULL:
            fl = 1.0 + tl.load(mod_sp + b * 2 * C + c, mask=cm, other=0.0).to(tl.float32)
            shift = tl.load(mod_sp + b * 2 * C + C + c, mask=cm, other=0.0).to(tl.float32)
            sw = (w0 * a0 + w1 * a1 + w2 * a2 + w3 * a3 + w4 * a4
                  + w5 * a5 + w6 * a6 + w7 * a7 + w8 * a8)
            q = fl * sw + shift * a_g
            if HAS_R:
                q = q * tl.load(r_sp + b)
            pp = part_ptr + pid * 12 * C + c
            tl.store(pp, mult * a0, mask=cm)
            tl.store(pp + 1 * C, mult * a1, mask=cm)
            tl.store(pp + 2 * C, mult * a2, mask=cm)
            tl.store(pp + 3 * C, mult * a3, mask=cm)
            tl.store(pp + 4 * C, mult * a4, mask=cm)
            tl.store(pp + 5 * C, mult * a5, mask=cm)
            tl.store(pp + 6 * C, mult * a6, mask=cm)
            tl.store(pp + 7 * C, mult * a7, mask=cm)
            tl.store(pp + 8 * C, mult * a8, mask=cm)
            tl.store(pp + 9 * C, rls * sw, mask=cm)
            tl.store(pp + 10 * C, rls * a_g, mask=cm)
            tl.store(pp + 11 * C, q, mask=cm)


@_kernel
def epi_bwd2_k(gd_ptr, gh_ptr, x2_ptr, st_ptr, gamma_sp, y_ptr, bias_sp, ls_sp, r_sp, gm_sp,
               g_ptr, gy_ptr, part_ptr,
               HW, NTOK, TPC, CH, NT,
               C: tl.constexpr, BT: tl.constexpr, BC: tl.constexpr,
               HAS_GD: tl.constexpr, HAS_RES: tl.constexpr, HAS_R: tl.constexpr,
               HAS_GM: tl.constexpr, NP: tl.constexpr):
    """Round-1 epi_bwd_k with a LayerNorm (always) and the FiLM-mean gradient
    gm (B, C) added to d/dh. Partial rows: 0 d/dgamma, 1 d/dbeta, [2 d/dls, 3 d/dbias]."""
    pid = tl.program_id(0)
    b = pid // CH
    t0 = (pid % CH) * TPC
    t1 = tl.minimum(t0 + TPC, HW)
    c = tl.arange(0, BC)
    cmask = c < C
    a_gam = tl.zeros([BC], dtype=tl.float32)
    a_bet = tl.zeros([BC], dtype=tl.float32)
    a_ls = tl.zeros([BC], dtype=tl.float32)
    a_bias = tl.zeros([BC], dtype=tl.float32)
    gamma = tl.load(gamma_sp + c, mask=cmask, other=0.0)
    if HAS_GM:
        gm = tl.load(gm_sp + b * C + c, mask=cmask, other=0.0)
    if HAS_RES:
        bias = tl.load(bias_sp + c, mask=cmask, other=0.0)
        ls = tl.load(ls_sp + c, mask=cmask, other=0.0)
        if HAS_R:
            ls_r = tl.load(r_sp + b)
    for i in range(NT):
        tok = t0 + i * BT + tl.arange(0, BT)
        tmask = tok < t1
        n = b * HW + tok
        offs = (n * C)[:, None] + c[None, :]
        m = tmask[:, None] & cmask[None, :]
        if HAS_GD:
            G = tl.load(gd_ptr + offs, mask=m, other=0.0).to(tl.float32)
        else:
            G = tl.zeros([BT, BC], dtype=tl.float32)
        x = tl.load(x2_ptr + offs, mask=m, other=0.0).to(tl.float32)
        mean = tl.load(st_ptr + n, mask=tmask, other=0.0)
        rstd = tl.load(st_ptr + NTOK + n, mask=tmask, other=0.0)
        xhat = tl.where(m, (x - mean[:, None]) * rstd[:, None], 0.0)
        gh = tl.load(gh_ptr + offs, mask=m, other=0.0).to(tl.float32)
        if HAS_GM:
            gh = tl.where(m, gh + gm[None, :], 0.0)
        a_gam += tl.sum(gh * xhat, axis=0)
        a_bet += tl.sum(gh, axis=0)
        a = gh * gamma[None, :]
        m1 = tl.sum(a, axis=1) * (1.0 / C)
        m2 = tl.sum(a * xhat, axis=1) * (1.0 / C)
        G = G + rstd[:, None] * (a - m1[:, None] - xhat * m2[:, None])
        G = tl.where(m, G, 0.0)
        tl.store(g_ptr + offs, G, mask=m)
        if HAS_RES:
            y = tl.load(y_ptr + offs, mask=m, other=0.0).to(tl.float32)
            e = G
            if HAS_R:
                e = G * ls_r
            a_ls += tl.sum(e * (y + bias[None, :]), axis=0)
            gy = e * ls[None, :]
            a_bias += tl.sum(gy, axis=0)
            tl.store(gy_ptr + offs, gy, mask=m)
    pp = part_ptr + pid * NP * C + c
    tl.store(pp, a_gam, mask=cmask)
    tl.store(pp + C, a_bet, mask=cmask)
    if HAS_RES:
        tl.store(pp + 2 * C, a_ls, mask=cmask)
        tl.store(pp + 3 * C, a_bias, mask=cmask)


@_kernel
def embed_bwd2_k(gd_ptr, gh_ptr, x_ptr, y_ptr, st_ptr, bias_sp, ge_sp, g1_sp, gm_sp,
                 gy_ptr, gpos_sp, part_ptr,
                 B, HW, NTOK, NPOS, BPC, NBC,
                 C: tl.constexpr, BT: tl.constexpr, BC: tl.constexpr):
    """Round-1 embed_bwd_k with the FiLM-mean gradient gm (B, C) added to d/dh."""
    pid = tl.program_id(0)
    pc = pid // NBC
    bc = pid % NBC
    b0 = bc * BPC
    b1 = tl.minimum(b0 + BPC, B)
    tok = pc * BT + tl.arange(0, BT)
    tmask = tok < HW
    c = tl.arange(0, BC)
    cmask = c < C
    m = tmask[:, None] & cmask[None, :]
    bias = tl.load(bias_sp + c, mask=cmask, other=0.0)
    ge = tl.load(ge_sp + c, mask=cmask, other=0.0)
    g1 = tl.load(g1_sp + c, mask=cmask, other=0.0)
    a_pos = tl.zeros([BT, BC], dtype=tl.float32)
    a_g1 = tl.zeros([BC], dtype=tl.float32)
    a_b1 = tl.zeros([BC], dtype=tl.float32)
    a_ge = tl.zeros([BC], dtype=tl.float32)
    a_be = tl.zeros([BC], dtype=tl.float32)
    a_ys = tl.zeros([BC], dtype=tl.float32)
    for b in range(b0, b1):
        n = b * HW + tok
        offs = (n * C)[:, None] + c[None, :]
        x = tl.load(x_ptr + offs, mask=m, other=0.0).to(tl.float32)
        m2 = tl.load(st_ptr + 2 * NTOK + n, mask=tmask, other=0.0)
        r2 = tl.load(st_ptr + 3 * NTOK + n, mask=tmask, other=0.0)
        xhat = tl.where(m, (x - m2[:, None]) * r2[:, None], 0.0)
        gm = tl.load(gm_sp + b * C + c, mask=cmask, other=0.0)
        gh = tl.load(gh_ptr + offs, mask=m, other=0.0).to(tl.float32)
        gh = tl.where(m, gh + gm[None, :], 0.0)
        a_g1 += tl.sum(gh * xhat, axis=0)
        a_b1 += tl.sum(gh, axis=0)
        a = gh * g1[None, :]
        s1 = tl.sum(a, axis=1) * (1.0 / C)
        s2 = tl.sum(a * xhat, axis=1) * (1.0 / C)
        G = tl.load(gd_ptr + offs, mask=m, other=0.0).to(tl.float32)
        G = tl.where(m, G + r2[:, None] * (a - s1[:, None] - xhat * s2[:, None]), 0.0)
        a_pos += G
        a_be += tl.sum(G, axis=0)
        yv = tl.load(y_ptr + offs, mask=m, other=0.0).to(tl.float32) + bias[None, :]
        m1 = tl.load(st_ptr + n, mask=tmask, other=0.0)
        r1 = tl.load(st_ptr + NTOK + n, mask=tmask, other=0.0)
        yhat = tl.where(m, (yv - m1[:, None]) * r1[:, None], 0.0)
        a_ge += tl.sum(G * yhat, axis=0)
        a2 = G * ge[None, :]
        s3 = tl.sum(a2, axis=1) * (1.0 / C)
        s4 = tl.sum(a2 * yhat, axis=1) * (1.0 / C)
        gy = tl.where(m, r1[:, None] * (a2 - s3[:, None] - yhat * s4[:, None]), 0.0)
        tl.store(gy_ptr + offs, gy, mask=m)
        a_ys += tl.sum(gy, axis=0)
    tl.store(gpos_sp + ((bc * HW + tok) * C)[:, None] + c[None, :], a_pos, mask=m)
    pp = part_ptr + pid * 5 * C + c
    tl.store(pp, a_g1, mask=cmask)
    tl.store(pp + C, a_b1, mask=cmask)
    tl.store(pp + 2 * C, a_ge, mask=cmask)
    tl.store(pp + 3 * C, a_be, mask=cmask)
    tl.store(pp + 4 * C, a_ys, mask=cmask)


# ----------------------------------------------------------------------------
# public ops (same signatures as emu2.py)
# ----------------------------------------------------------------------------

def _bwd2_cfg(name, C):
    BC, NCT, warps, mt, tgt = T._sct_cfg(name, C, True)
    return BC, NCT, warps, mt, tgt


def ks_bwd_c(G, r, hin, w, mod, ls, d, br):
    if d not in (1, 2):
        return _emu2.ks_bwd_c(G, r, hin, w, mod, ls, d, br)
    B, H, W, C = G.shape
    T._f32(G, w, mod, ls)
    BC, NCT, warps, mt, tgt = _bwd2_cfg(f"ks_bwd_c{d}", C)
    RCH, RPP = T._srow_grid(B, H, W, mt, tgt, True)
    dev = G.device
    out = torch.empty((B, H, W, C), dtype=br, device=dev)
    part = torch.empty((B, RCH, 12, C), dtype=torch.float32, device=dev)
    ks_bwd2_k(B * RCH, warps, G, hin, w, mod, ls, r, out, part,
              H, W, RPP, RCH, NCT, C, BC, int(d), True, r is not None)
    ps = part.sum(1)                       # (B, 12, C) per sample
    pc = ps.sum(0)                         # (12, C)    per channel
    return out, pc[:9], pc[11], ps[:, 9:11].reshape(B, 2 * C)


def ks_bwd_t(gS, w, d, br):
    if d not in (1, 2):
        return _emu2.ks_bwd_t(gS, w, d, br)
    B, H, W, C = gS.shape
    T._f32(w)
    BC, NCT, warps, mt, tgt = _bwd2_cfg(f"ks_bwd_t{d}", C)
    RCH, RPP = T._srow_grid(B, H, W, mt, tgt)
    out = torch.empty((B, H, W, C), dtype=br, device=gS.device)
    ks_bwd2_k(B * RCH, warps, gS, None, w, None, None, None, out, None,
              H, W, RPP, RCH, NCT, C, BC, int(d), False, False)
    return out


def _epi_bwd2(name, Gd, gh, x2, st, gamma, y, bias, ls, r, br, gm):
    B, H, W, C = x2.shape
    has_res = y is not None
    HW, N = H * W, B * H * W
    BT, BC, warps, mt, tgt = T._row_cfg(_cfg_name(name, "epi_bwd", C), C, True)
    CH, TPC, NT = T._grid(B, HW, BT, mt, tgt, True)
    dev = x2.device
    G = torch.empty_like(x2)
    gy = torch.empty((B, H, W, C), dtype=br, device=dev) if has_res else None
    NP = 4 if has_res else 2
    part = torch.empty((B * CH, NP, C), dtype=torch.float32, device=dev)
    epi_bwd2_k(B * CH, warps, Gd, gh, x2, st, gamma, y, bias, ls, r, gm, G, gy, part,
               HW, N, TPC, CH, NT, C, BT, BC, Gd is not None, has_res, r is not None,
               gm is not None, NP)
    p = part.sum(0)
    return G, gy, p[0], p[1], (p[2] if has_res else None), (p[3] if has_res else None)


def epi_bwd(Gd, gh, x2, st, gamma, y, bias, ls, r, br, gm=None):
    if gamma is None:                      # no LayerNorm: nothing to add gm to
        return T.epi_bwd(Gd, gh, x2, st, gamma, y, bias, ls, r, br)
    return _epi_bwd2("epi_bwd2", Gd, gh, x2, st, gamma, y, bias, ls, r, br, gm)


def ln_bwd(Gd, gh, x, st, gamma, br):
    G, _, g_gamma, g_beta, _, _ = _epi_bwd2("ln_bwd", Gd, gh, x, st, gamma, None, None, None, None, br, None)
    return G, g_gamma, g_beta


def embed_bwd(Gd, gh, x, y, st, bias, ge, g1, br, gm=None):
    if gm is None:
        return T.embed_bwd(Gd, gh, x, y, st, bias, ge, g1, br)
    B, H, W, C = x.shape
    HW, N = H * W, B * H * W
    BC = T._pow2(C)
    cfg = dict(BT=1, warps=max(1, BC // 128), target=T.TARGET_PROGRAMS, min_b=8)
    cfg.update(T.TUNED.get(("embed_bwd", C), {}))
    cfg.update(T.TUNE.get(("embed_bwd", C), {}))
    BT = T.FORCE_BT or cfg["BT"]
    NPOS = -(-HW // BT)
    min_b = 1 if T.FORCE_MIN_TOK else cfg["min_b"]
    NBC = max(1, min(B // max(1, min(min_b, B)), -(-cfg["target"] // NPOS)))   # batch chunks
    BPC = -(-B // NBC)
    NBC = -(-B // BPC)
    dev = x.device
    gy = torch.empty((B, H, W, C), dtype=br, device=dev)
    gpos = torch.empty((NBC, H, W, C), dtype=torch.float32, device=dev)
    part = torch.empty((NPOS * NBC, 5, C), dtype=torch.float32, device=dev)
    embed_bwd2_k(NPOS * NBC, cfg["warps"], Gd, gh, x, y, st, bias, ge, g1, gm, gy, gpos, part,
                 B, HW, N, NPOS, BPC, NBC, C, BT, BC)
    p = part.sum(0)
    return gy, p[4], p[2], p[3], gpos.sum(0), p[0], p[1]


# ---- GEMMs with a fused epilogue (bf16 branch only; see triton_gemm.py) ---------------

def use_ffn1(K, br, like, training):
    return _G.use("ffn1z" if training else "ffn1", K, br, like)


def use_gvglu(K, br, like):
    return _G.use("gvglu", K, br, like)


def ffn1(h2, Wt, b1, save_z, br):
    return _G.ffn1(h2, Wt, b1, save_z)


def gvglu(gy, W2b, z, b1, br):
    return _G.gvglu(gy, W2b, z, b1)
