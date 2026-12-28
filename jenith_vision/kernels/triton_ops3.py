"""V3.3 Triton kernels (same API as `emu3.py`): the round-2 ops re-exported unchanged, plus the two kernels
of the in-patch second-moment embed (`MomentPatchEmbed`).

m2_fwd_k   one program walks a run of patches; per patch it loads the 4 x d cell responses, forms the d x d
           second moment in registers and stores the signed square root of its upper triangle (d(d+1)/2
           values). Reads 4 d, writes d(d+1)/2 values per patch: no (B, h, w, 4, T) product tensor exists.
m2_bwd_k   the adjoint: loads g_s and s (to rebuild dS/ds without recomputing S), symmetrises, and writes
           dL/da for the four cells.

Both are plain row kernels without reductions across programs (bit-deterministic).
"""

import math

import torch
import triton.language as tl

from . import emu3 as _emu3
from . import triton_ops as T
from .triton_ops2 import *  # noqa: F401,F403  (round-1 and round-2 ops, unchanged)
from .triton_ops2 import (embed_bwd, epi_bwd, ffn1, gvglu, ks_bwd_c, ks_bwd_t, ln_bwd, use_ffn1,  # noqa: F401
                          use_gvglu)
from .triton_ops import _kernel, _ld, _ldv, _refl  # noqa: F401  (Triton helpers are resolved from this module's globals)


def __getattr__(name):                 # CPU_OK flips when compile-only mode is enabled
    if name == "CPU_OK":
        return T.CPU_OK
    raise AttributeError(name)


@_kernel
def m2_fwd_k(a_ptr, s_ptr,
             NP, H, W, PPP, NT, EPS, SEPS,
             D: tl.constexpr, DP: tl.constexpr, TT: tl.constexpr, BT: tl.constexpr):
    pid = tl.program_id(0)
    p0 = pid * PPP
    i = tl.arange(0, DP)
    im = i < D
    ii = i[:, None]
    jj = i[None, :]
    tri = ii * D - (ii * (ii - 1)) // 2 + (jj - ii)            # flat index of the pair (i, j), i <= j
    um = (ii <= jj) & (jj < D)
    W2 = 2 * W
    HW = H * W
    for n in range(NT):
        p = p0 + n * BT + tl.arange(0, BT)
        pm = p < NP
        b = p // HW
        r = p % HW
        py = r // W
        px = r % W
        base = ((b * 2 * H + 2 * py) * W2 + 2 * px) * D        # cell (0, 0) of the patch
        m = pm[:, None] & im[None, :]
        a0 = tl.load(a_ptr + base[:, None] + i[None, :], mask=m, other=0.0).to(tl.float32)
        a1 = tl.load(a_ptr + (base + D)[:, None] + i[None, :], mask=m, other=0.0).to(tl.float32)
        a2 = tl.load(a_ptr + (base + W2 * D)[:, None] + i[None, :], mask=m, other=0.0).to(tl.float32)
        a3 = tl.load(a_ptr + (base + W2 * D + D)[:, None] + i[None, :], mask=m, other=0.0).to(tl.float32)
        S = 0.25 * (a0[:, :, None] * a0[:, None, :] + a1[:, :, None] * a1[:, None, :]
                    + a2[:, :, None] * a2[:, None, :] + a3[:, :, None] * a3[:, None, :])
        rt = tl.sqrt(tl.abs(S) + EPS) - SEPS
        out = tl.where(S < 0.0, -rt, rt)
        tl.store(s_ptr + (p * TT)[:, None, None] + tri[None, :, :], out, mask=pm[:, None, None] & um[None, :, :])


@_kernel
def m2_bwd_k(gs_ptr, a_ptr, s_ptr, ga_ptr,
             NP, H, W, PPP, NT, SEPS,
             D: tl.constexpr, DP: tl.constexpr, TT: tl.constexpr, BT: tl.constexpr):
    pid = tl.program_id(0)
    p0 = pid * PPP
    i = tl.arange(0, DP)
    im = i < D
    ii = i[:, None]
    jj = i[None, :]
    lo = tl.minimum(ii, jj)
    hi = tl.maximum(ii, jj)
    tri = lo * D - (lo * (lo - 1)) // 2 + (hi - lo)            # the pair (min, max): both triangles read the same value
    vm = (ii < D) & (jj < D)
    dg = tl.where(ii == jj, 2.0, 1.0)                          # d(a_i^2) = 2 a_i da_i
    W2 = 2 * W
    HW = H * W
    for n in range(NT):
        p = p0 + n * BT + tl.arange(0, BT)
        pm = p < NP
        off = (p * TT)[:, None, None] + tri[None, :, :]
        m3 = pm[:, None, None] & vm[None, :, :]
        g = tl.load(gs_ptr + off, mask=m3, other=0.0).to(tl.float32)
        sv = tl.load(s_ptr + off, mask=m3, other=0.0).to(tl.float32)
        G = g / (2.0 * (tl.abs(sv) + SEPS)) * dg[None, :, :] * 0.25
        b = p // HW
        r = p % HW
        py = r // W
        px = r % W
        base = ((b * 2 * H + 2 * py) * W2 + 2 * px) * D
        m = pm[:, None] & im[None, :]
        o0 = base[:, None] + i[None, :]
        a0 = tl.load(a_ptr + o0, mask=m, other=0.0).to(tl.float32)
        tl.store(ga_ptr + o0, tl.sum(G * a0[:, None, :], axis=2), mask=m)
        o1 = (base + D)[:, None] + i[None, :]
        a1 = tl.load(a_ptr + o1, mask=m, other=0.0).to(tl.float32)
        tl.store(ga_ptr + o1, tl.sum(G * a1[:, None, :], axis=2), mask=m)
        o2 = (base + W2 * D)[:, None] + i[None, :]
        a2 = tl.load(a_ptr + o2, mask=m, other=0.0).to(tl.float32)
        tl.store(ga_ptr + o2, tl.sum(G * a2[:, None, :], axis=2), mask=m)
        o3 = (base + W2 * D + D)[:, None] + i[None, :]
        a3 = tl.load(a_ptr + o3, mask=m, other=0.0).to(tl.float32)
        tl.store(ga_ptr + o3, tl.sum(G * a3[:, None, :], axis=2), mask=m)


M2_BT, M2_WARPS = 4, 4


def _m2_grid(NP):
    ppp = M2_BT * max(1, -(-NP // (T.TARGET_PROGRAMS * M2_BT)))
    return -(-NP // ppp), ppp, ppp // M2_BT


def m2_fwd(a, eps, br):
    if not a.is_cuda and not T.CPU_OK:
        return _emu3.m2_fwd(a, eps, br)
    B, H2, W2, d = a.shape
    H, W = H2 // 2, W2 // 2
    T._chk(a)
    a = a.contiguous()
    TT = d * (d + 1) // 2
    NP = B * H * W
    grid, ppp, nt = _m2_grid(NP)
    s = torch.empty((B, H, W, TT), dtype=br, device=a.device)
    T._chk(s)
    m2_fwd_k(grid, M2_WARPS, a, s, NP, H, W, ppp, nt, float(eps), float(math.sqrt(eps)), d, T._pow2(d), TT, M2_BT)
    return s


def m2_bwd(g_s, a, s, eps, br):
    if not a.is_cuda and not T.CPU_OK:
        return _emu3.m2_bwd(g_s, a, s, eps, br)
    B, H2, W2, d = a.shape
    H, W = H2 // 2, W2 // 2
    TT = d * (d + 1) // 2
    NP = B * H * W
    grid, ppp, nt = _m2_grid(NP)
    ga = torch.empty_like(a)
    m2_bwd_k(grid, M2_WARPS, g_s.contiguous(), a, s, ga, NP, H, W, ppp, nt, float(math.sqrt(eps)), d, T._pow2(d), TT, M2_BT)
    return ga


# ----------------------------------------------------------------------------
# neighbourhood-gated GLU (`JenithVisionBlock`):
#     v = silu(stencil_d(zg + bg; w)) * (zv + bv)
# zg / zv are the raw GEMM outputs of the gate / value rows of fc1 (no bias). A constant survives the
# reflect-padded stencil as bg * sum_k w_k, so the kernels add that to the stencil of zg instead of adding
# the bias to the tensor first. Same sliding-window structure as round 1's ks_mid_fwd_k / ks_mid_bwd_a_k.
# ----------------------------------------------------------------------------

@_kernel
def sg_fwd_k(zg_ptr, zv_ptr, w_sp, bg_sp, bv_sp, v_ptr,
             H, W, RPP, RCH, NCT,
             C: tl.constexpr, BC: tl.constexpr, D: tl.constexpr):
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
        bs = tl.load(bg_sp + c, mask=cm, other=0.0) * (w0 + w1 + w2 + w3 + w4 + w5 + w6 + w7 + w8)
        bv = tl.load(bv_sp + c, mask=cm, other=0.0)
        for ri in range(nrow):
            ty = y0 + ri
            bu = base + _refl(ty - D, H) * W
            bm = base + ty * W
            bd = base + _refl(ty + D, H) * W
            if D == 1:
                hu1 = _ldv(zg_ptr, bu + 1, C, c, cm)
                hu2 = _ldv(zg_ptr, bu, C, c, cm)
                hm1 = _ldv(zg_ptr, bm + 1, C, c, cm)
                hm2 = _ldv(zg_ptr, bm, C, c, cm)
                hd1 = _ldv(zg_ptr, bd + 1, C, c, cm)
                hd2 = _ldv(zg_ptr, bd, C, c, cm)
            else:
                hu1 = _ldv(zg_ptr, bu + 2, C, c, cm)
                hu2 = _ldv(zg_ptr, bu + 1, C, c, cm)
                hu3 = _ldv(zg_ptr, bu, C, c, cm)
                hu4 = hu2
                hm1 = _ldv(zg_ptr, bm + 2, C, c, cm)
                hm2 = _ldv(zg_ptr, bm + 1, C, c, cm)
                hm3 = _ldv(zg_ptr, bm, C, c, cm)
                hm4 = hm2
                hd1 = _ldv(zg_ptr, bd + 2, C, c, cm)
                hd2 = _ldv(zg_ptr, bd + 1, C, c, cm)
                hd3 = _ldv(zg_ptr, bd, C, c, cm)
                hd4 = hd2
            for tx in range(W):
                xn = _refl(tx + D, W)
                huR = _ldv(zg_ptr, bu + xn, C, c, cm)
                hmR = _ldv(zg_ptr, bm + xn, C, c, cm)
                hdR = _ldv(zg_ptr, bd + xn, C, c, cm)
                if D == 1:
                    huL = hu1
                    hu1 = hu2
                    hu2 = huR
                    huC = hu1
                    hmL = hm1
                    hm1 = hm2
                    hm2 = hmR
                    hmC = hm1
                    hdL = hd1
                    hd1 = hd2
                    hd2 = hdR
                    hdC = hd1
                else:
                    huL = hu1
                    hu1 = hu2
                    hu2 = hu3
                    hu3 = hu4
                    hu4 = huR
                    huC = hu2
                    hmL = hm1
                    hm1 = hm2
                    hm2 = hm3
                    hm3 = hm4
                    hm4 = hmR
                    hmC = hm2
                    hdL = hd1
                    hd1 = hd2
                    hd2 = hd3
                    hd3 = hd4
                    hd4 = hdR
                    hdC = hd2
                pre = (w0 * hmC + w1 * huC + w2 * hdC
                       + w3 * hmL + w4 * hmR + w5 * huL
                       + w6 * huR + w7 * hdL + w8 * hdR) + bs
                offs = (bm + tx) * C + c
                val = tl.load(zv_ptr + offs, mask=cm, other=0.0).to(tl.float32) + bv
                tl.store(v_ptr + offs, pre * tl.sigmoid(pre) * val, mask=cm)


@_kernel
def sg_bwd_k(gv_ptr, zg_ptr, zv_ptr, w_sp, bg_sp, bv_sp, gs_ptr, gzv_ptr, part_ptr,
             H, W, RPP, RCH, NCT,
             C: tl.constexpr, BC: tl.constexpr, D: tl.constexpr):
    """Backward of sg_fwd up to the transposed stencil: writes gS = dL/d(stencil output) and dL/dzv.
    Partial rows: 0..8 sum gS * tap_k(zg), 9 sum gS, 10 sum dL/dzv."""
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
        bs = tl.load(bg_sp + c, mask=cm, other=0.0) * (w0 + w1 + w2 + w3 + w4 + w5 + w6 + w7 + w8)
        bv = tl.load(bv_sp + c, mask=cm, other=0.0)
        a_g = tl.zeros([BC], dtype=tl.float32)
        a_v = tl.zeros([BC], dtype=tl.float32)
        a_w0 = tl.zeros([BC], dtype=tl.float32)
        a_w1 = tl.zeros([BC], dtype=tl.float32)
        a_w2 = tl.zeros([BC], dtype=tl.float32)
        a_w3 = tl.zeros([BC], dtype=tl.float32)
        a_w4 = tl.zeros([BC], dtype=tl.float32)
        a_w5 = tl.zeros([BC], dtype=tl.float32)
        a_w6 = tl.zeros([BC], dtype=tl.float32)
        a_w7 = tl.zeros([BC], dtype=tl.float32)
        a_w8 = tl.zeros([BC], dtype=tl.float32)
        for ri in range(nrow):
            ty = y0 + ri
            bu = base + _refl(ty - D, H) * W
            bm = base + ty * W
            bd = base + _refl(ty + D, H) * W
            if D == 1:
                hu1 = _ldv(zg_ptr, bu + 1, C, c, cm)
                hu2 = _ldv(zg_ptr, bu, C, c, cm)
                hm1 = _ldv(zg_ptr, bm + 1, C, c, cm)
                hm2 = _ldv(zg_ptr, bm, C, c, cm)
                hd1 = _ldv(zg_ptr, bd + 1, C, c, cm)
                hd2 = _ldv(zg_ptr, bd, C, c, cm)
            else:
                hu1 = _ldv(zg_ptr, bu + 2, C, c, cm)
                hu2 = _ldv(zg_ptr, bu + 1, C, c, cm)
                hu3 = _ldv(zg_ptr, bu, C, c, cm)
                hu4 = hu2
                hm1 = _ldv(zg_ptr, bm + 2, C, c, cm)
                hm2 = _ldv(zg_ptr, bm + 1, C, c, cm)
                hm3 = _ldv(zg_ptr, bm, C, c, cm)
                hm4 = hm2
                hd1 = _ldv(zg_ptr, bd + 2, C, c, cm)
                hd2 = _ldv(zg_ptr, bd + 1, C, c, cm)
                hd3 = _ldv(zg_ptr, bd, C, c, cm)
                hd4 = hd2
            for tx in range(W):
                xn = _refl(tx + D, W)
                huR = _ldv(zg_ptr, bu + xn, C, c, cm)
                hmR = _ldv(zg_ptr, bm + xn, C, c, cm)
                hdR = _ldv(zg_ptr, bd + xn, C, c, cm)
                if D == 1:
                    huL = hu1
                    hu1 = hu2
                    hu2 = huR
                    huC = hu1
                    hmL = hm1
                    hm1 = hm2
                    hm2 = hmR
                    hmC = hm1
                    hdL = hd1
                    hd1 = hd2
                    hd2 = hdR
                    hdC = hd1
                else:
                    huL = hu1
                    hu1 = hu2
                    hu2 = hu3
                    hu3 = hu4
                    hu4 = huR
                    huC = hu2
                    hmL = hm1
                    hm1 = hm2
                    hm2 = hm3
                    hm3 = hm4
                    hm4 = hmR
                    hmC = hm2
                    hdL = hd1
                    hd1 = hd2
                    hd2 = hd3
                    hd3 = hd4
                    hd4 = hdR
                    hdC = hd2
                pre = (w0 * hmC + w1 * huC + w2 * hdC
                       + w3 * hmL + w4 * hmR + w5 * huL
                       + w6 * huR + w7 * hdL + w8 * hdR) + bs
                sg = tl.sigmoid(pre)
                offs = (bm + tx) * C + c
                gv = tl.load(gv_ptr + offs, mask=cm, other=0.0).to(tl.float32)
                val = tl.load(zv_ptr + offs, mask=cm, other=0.0).to(tl.float32) + bv
                gzv = gv * (pre * sg)
                gS = gv * val * (sg * (1.0 + pre * (1.0 - sg)))
                tl.store(gzv_ptr + offs, gzv, mask=cm)
                tl.store(gs_ptr + offs, gS, mask=cm)
                a_v += gzv
                a_g += gS
                a_w0 += gS * hmC
                a_w1 += gS * huC
                a_w2 += gS * hdC
                a_w3 += gS * hmL
                a_w4 += gS * hmR
                a_w5 += gS * huL
                a_w6 += gS * huR
                a_w7 += gS * hdL
                a_w8 += gS * hdR
        pp = part_ptr + pid * 11 * C + c
        tl.store(pp, a_w0, mask=cm)
        tl.store(pp + 1 * C, a_w1, mask=cm)
        tl.store(pp + 2 * C, a_w2, mask=cm)
        tl.store(pp + 3 * C, a_w3, mask=cm)
        tl.store(pp + 4 * C, a_w4, mask=cm)
        tl.store(pp + 5 * C, a_w5, mask=cm)
        tl.store(pp + 6 * C, a_w6, mask=cm)
        tl.store(pp + 7 * C, a_w7, mask=cm)
        tl.store(pp + 8 * C, a_w8, mask=cm)
        tl.store(pp + 9 * C, a_g, mask=cm)
        tl.store(pp + 10 * C, a_v, mask=cm)


def sg_fwd(zg, zv, w, b1, d, br):
    """zg, zv (B, H, W, M) branch dtype; w (9, M), b1 (2M,) fp32 -> v (B, H, W, M)."""
    if d not in (1, 2) or (not zg.is_cuda and not T.CPU_OK):
        return _emu3.sg_fwd(zg, zv, w, b1, d, br)
    B, H, W, M = zg.shape
    T._f32(w, b1)
    T._chk(zg)
    BC, NCT, warps, mt, tgt = T._sct_cfg("ks_mid_fwd", M)
    RCH, RPP = T._srow_grid(B, H, W, mt, tgt)
    v = torch.empty((B, H, W, M), dtype=br, device=zg.device)
    sg_fwd_k(B * RCH, warps, zg, zv, w, b1[:M], b1[M:], v, H, W, RPP, RCH, NCT, M, BC, int(d))
    return v


def sg_bwd(gv, zg, zv, w, b1, d, br):
    """-> (dL/dzg, dL/dzv (B, H, W, M) branch dtype, dL/dw (9, M), dL/db1 (2M,))."""
    if d not in (1, 2) or (not zg.is_cuda and not T.CPU_OK):
        return _emu3.sg_bwd(gv, zg, zv, w, b1, d, br)
    B, H, W, M = zg.shape
    BC, NCT, warps, mt, tgt = T._sct_cfg("ks_mid_bwd_a", M, True)
    RCH, RPP = T._srow_grid(B, H, W, mt, tgt, True)
    dev = zg.device
    gS = torch.empty((B, H, W, M), dtype=br, device=dev)
    gzv = torch.empty((B, H, W, M), dtype=br, device=dev)
    part = torch.empty((B * RCH, 11, M), dtype=torch.float32, device=dev)
    sg_bwd_k(B * RCH, warps, gv, zg, zv, w, b1[:M], b1[M:], gS, gzv, part, H, W, RPP, RCH, NCT, M, BC, int(d))
    p = part.sum(0)                                        # (11, M)
    g_w = p[:9] + b1[:M] * p[9]                            # d pre / d w_k = tap_k(zg) + bg
    g_b1 = torch.cat([w.sum(0) * p[9], p[10]])             # d pre / d bg = sum_k w_k
    return ks_bwd_t(gS, w, d, br), gzv, g_w, g_b1
