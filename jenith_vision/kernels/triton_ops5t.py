"""Round 5 kernels for TRAINING (jenith_vision.kernels/fused5.py). NEW file; rounds 1-4 are not changed.

What changes against the round-4 training step of a block, and why it is the same function:

  forward   cuBLAS fc2 -> y;  epi_fwd(x1, y) -> x2, hn = LN1'(x2)        (y and hn written, read once each)
     now    f2t: x2 = x1 + v' W2'^T + r2 b2' in the GEMM's epilogue, W2' = diag(ls2) W2, b2' = ls2 b2, v' = r2 v
            (LayerScale folded into the bf16 weights, the DropPath scale r2 into v when v is produced);
            rsx (triton_ops5): statistics of x2; the next block's stencil normalises its nine taps on load (ksx).
  backward  epi_bwd(Gd, gh, x2, y) -> G, gy = r2 ls2 G                      (y read, gy written)
     now    lnb: G = Gd + LN-backward(gh + gm); the GEMMs read G itself:
            dL/dW2' = G^T v',  dL/dv' = G W2',  dL/db2' = sum_n r2 G   and from them, by the chain rule on
            weight-sized tensors,  dL/dW2 = diag(ls2) dL/dW2',  dL/dls2 = rowsum(W2 * dL/dW2') + b2 * dL/db2',
            dL/db2 = ls2 * dL/db2'.
            ks_bwd_cn: the transposed stencil with its tap sums, reading x0 and normalising it on load instead of
            reading the stored LN1 output.

Kernels: ffn1r / ffn2r (round-2/3 fc1 + GLU with v scaled by r2), gvglu_r / gvglu2_r (fc2^T + GLU backward with the
row scale r2), f2t, lnb, ks_bwd2n. Each is the round-2..4 kernel of the same name with the lines marked `# r5`.
"""

import torch
import triton
import triton.language as tl

from . import triton_gemm as G
from . import triton_gemm4 as G4
from . import triton_ops as T
from .triton_ops import _kernel, _ldv  # noqa: F401


def ffn1r_k(a_ptr, w_ptr, b_sp, r_sp, v_ptr, z_ptr, NROWS, NTN, HW,
            K: tl.constexpr, M: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
            HAS_R: tl.constexpr):
    """triton_gemm.ffn1_k (z always written) with v = r[row // HW] * GLU."""
    pid = tl.program_id(0)
    pm = pid // NTN
    pn = pid % NTN
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    mm = rm < NROWS
    mn = rn < M
    accA = tl.zeros([BM, BN], dtype=tl.float32)
    accB = tl.zeros([BM, BN], dtype=tl.float32)
    for k0 in range(0, K, BK):
        rk = k0 + tl.arange(0, BK)
        mk = rk < K
        a = tl.load(a_ptr + (rm * K)[:, None] + rk[None, :], mask=mm[:, None] & mk[None, :], other=0.0)
        wm = mk[:, None] & mn[None, :]
        wA = tl.load(w_ptr + (rk * (2 * M))[:, None] + rn[None, :], mask=wm, other=0.0)
        wB = tl.load(w_ptr + (rk * (2 * M))[:, None] + (rn + M)[None, :], mask=wm, other=0.0)
        accA = tl.dot(a, wA, accA)
        accB = tl.dot(a, wB, accB)
    zA = accA.to(tl.bfloat16)
    zB = accB.to(tl.bfloat16)
    om = mm[:, None] & mn[None, :]
    zo = (rm * (2 * M))[:, None] + rn[None, :]
    tl.store(z_ptr + zo, zA, mask=om)
    tl.store(z_ptr + zo + M, zB, mask=om)
    za = zA.to(tl.float32) + tl.load(b_sp + rn, mask=mn, other=0.0)[None, :]
    zb = zB.to(tl.float32) + tl.load(b_sp + M + rn, mask=mn, other=0.0)[None, :]
    v = za * tl.sigmoid(za) * zb
    if HAS_R:                                                                      # r5
        v = v * tl.load(r_sp + rm // HW, mask=mm, other=0.0)[:, None]
    tl.store(v_ptr + (rm * M)[:, None] + rn[None, :], v, mask=om)


def ffn2r_k(a_ptr, b_ptr, w_ptr, b_sp, r_sp, v_ptr, zg_ptr, zv_ptr, NROWS, NTN, HW,
            K: tl.constexpr, M: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
            HAS_R: tl.constexpr):
    """triton_gemm4.ffn2_k (zg, zv always written) with v = r[row // HW] * GLU."""
    pid = tl.program_id(0)
    pm = pid // NTN
    pn = pid % NTN
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    mm = rm < NROWS
    mn = rn < M
    accA = tl.zeros([BM, BN], dtype=tl.float32)
    accB = tl.zeros([BM, BN], dtype=tl.float32)
    for k0 in range(0, K, BK):
        rk = k0 + tl.arange(0, BK)
        mk = rk < K
        im = mm[:, None] & mk[None, :]
        io = (rm * K)[:, None] + rk[None, :]
        xb = tl.load(b_ptr + io, mask=im, other=0.0)
        xa = tl.load(a_ptr + io, mask=im, other=0.0)
        wm = mk[:, None] & mn[None, :]
        wA = tl.load(w_ptr + (rk * (2 * M))[:, None] + rn[None, :], mask=wm, other=0.0)
        wB = tl.load(w_ptr + (rk * (2 * M))[:, None] + (rn + M)[None, :], mask=wm, other=0.0)
        accA = tl.dot(xb, wA, accA)
        accB = tl.dot(xa, wB, accB)
    zA = accA.to(tl.bfloat16)
    zB = accB.to(tl.bfloat16)
    om = mm[:, None] & mn[None, :]
    zo = (rm * M)[:, None] + rn[None, :]
    tl.store(zg_ptr + zo, zA, mask=om)
    tl.store(zv_ptr + zo, zB, mask=om)
    za = zA.to(tl.float32) + tl.load(b_sp + rn, mask=mn, other=0.0)[None, :]
    zb = zB.to(tl.float32) + tl.load(b_sp + M + rn, mask=mn, other=0.0)[None, :]
    v = za * tl.sigmoid(za) * zb
    if HAS_R:                                                                      # r5
        v = v * tl.load(r_sp + rm // HW, mask=mm, other=0.0)[:, None]
    tl.store(v_ptr + zo, v, mask=om)


def gvglu_r_k(gy_ptr, w_ptr, z_ptr, b_sp, r_sp, gz_ptr, part_ptr, NROWS, NTN, HW,
              K: tl.constexpr, M: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
              HAS_R: tl.constexpr):
    """triton_gemm.gvglu_k with the product scaled by r[row // HW] (dL/dv = r2 * dL/dv')."""
    pid = tl.program_id(0)
    pm = pid // NTN
    pn = pid % NTN
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    mm = rm < NROWS
    mn = rn < M
    acc = tl.zeros([BM, BN], dtype=tl.float32)
    for k0 in range(0, K, BK):
        rk = k0 + tl.arange(0, BK)
        mk = rk < K
        a = tl.load(gy_ptr + (rm * K)[:, None] + rk[None, :], mask=mm[:, None] & mk[None, :], other=0.0)
        w = tl.load(w_ptr + (rk * M)[:, None] + rn[None, :], mask=mk[:, None] & mn[None, :], other=0.0)
        acc = tl.dot(a, w, acc)
    g = acc.to(tl.bfloat16).to(tl.float32)
    if HAS_R:                                                                      # r5
        g = g * tl.load(r_sp + rm // HW, mask=mm, other=0.0)[:, None]
    om = mm[:, None] & mn[None, :]
    zo = (rm * (2 * M))[:, None] + rn[None, :]
    za = tl.load(z_ptr + zo, mask=om, other=0.0).to(tl.float32) + tl.load(b_sp + rn, mask=mn, other=0.0)[None, :]
    zb = tl.load(z_ptr + zo + M, mask=om, other=0.0).to(tl.float32) \
        + tl.load(b_sp + M + rn, mask=mn, other=0.0)[None, :]
    sg = tl.sigmoid(za)
    gza = tl.where(om, g * zb * (sg * (1.0 + za * (1.0 - sg))), 0.0)
    gzb = tl.where(om, g * (za * sg), 0.0)
    tl.store(gz_ptr + zo, gza, mask=om)
    tl.store(gz_ptr + zo + M, gzb, mask=om)
    bn = tl.arange(0, BN)
    tl.store(part_ptr + pid * 2 * BN + bn, tl.sum(gza, axis=0))
    tl.store(part_ptr + pid * 2 * BN + BN + bn, tl.sum(gzb, axis=0))


def gvglu2_r_k(gy_ptr, w_ptr, zg_ptr, zv_ptr, b_sp, r_sp, gzg_ptr, gzv_ptr, part_ptr, NROWS, NTN, HW,
               K: tl.constexpr, M: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
               HAS_R: tl.constexpr):
    """triton_gemm4.gvglu2_k with the product scaled by r[row // HW]."""
    pid = tl.program_id(0)
    pm = pid // NTN
    pn = pid % NTN
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    mm = rm < NROWS
    mn = rn < M
    acc = tl.zeros([BM, BN], dtype=tl.float32)
    for k0 in range(0, K, BK):
        rk = k0 + tl.arange(0, BK)
        mk = rk < K
        a = tl.load(gy_ptr + (rm * K)[:, None] + rk[None, :], mask=mm[:, None] & mk[None, :], other=0.0)
        w = tl.load(w_ptr + (rk * M)[:, None] + rn[None, :], mask=mk[:, None] & mn[None, :], other=0.0)
        acc = tl.dot(a, w, acc)
    g = acc.to(tl.bfloat16).to(tl.float32)
    if HAS_R:                                                                      # r5
        g = g * tl.load(r_sp + rm // HW, mask=mm, other=0.0)[:, None]
    om = mm[:, None] & mn[None, :]
    zo = (rm * M)[:, None] + rn[None, :]
    za = tl.load(zg_ptr + zo, mask=om, other=0.0).to(tl.float32) + tl.load(b_sp + rn, mask=mn, other=0.0)[None, :]
    zb = tl.load(zv_ptr + zo, mask=om, other=0.0).to(tl.float32) \
        + tl.load(b_sp + M + rn, mask=mn, other=0.0)[None, :]
    sg = tl.sigmoid(za)
    gza = tl.where(om, g * zb * (sg * (1.0 + za * (1.0 - sg))), 0.0)
    gzb = tl.where(om, g * (za * sg), 0.0)
    tl.store(gzg_ptr + zo, gza, mask=om)
    tl.store(gzv_ptr + zo, gzb, mask=om)
    bn = tl.arange(0, BN)
    tl.store(part_ptr + pid * 2 * BN + bn, tl.sum(gza, axis=0))
    tl.store(part_ptr + pid * 2 * BN + BN + bn, tl.sum(gzb, axis=0))


def f2t_k(v_ptr, w_ptr, x_ptr, b_sp, r_sp, o_ptr, NROWS, NTN, HW,
          K: tl.constexpr, M: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
          HAS_R: tl.constexpr):
    """o = x + v w + r[row // HW] * b   (v (N, K) bf16 already carries r; w = W2'^T (K, M) bf16; x, o stream)."""
    pid = tl.program_id(0)
    pm = pid // NTN
    pn = pid % NTN
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    mm = rm < NROWS
    mn = rn < M
    acc = tl.zeros([BM, BN], dtype=tl.float32)
    for k0 in range(0, K, BK):
        rk = k0 + tl.arange(0, BK)
        mk = rk < K
        a = tl.load(v_ptr + (rm * K)[:, None] + rk[None, :], mask=mm[:, None] & mk[None, :], other=0.0)
        w = tl.load(w_ptr + (rk * M)[:, None] + rn[None, :], mask=mk[:, None] & mn[None, :], other=0.0)
        acc = tl.dot(a, w, acc)
    om = mm[:, None] & mn[None, :]
    oo = (rm * M)[:, None] + rn[None, :]
    bias = tl.load(b_sp + rn, mask=mn, other=0.0)[None, :]
    if HAS_R:
        acc = acc + tl.load(r_sp + rm // HW, mask=mm, other=0.0)[:, None] * bias
    else:
        acc = acc + bias
    x = tl.load(x_ptr + oo, mask=om, other=0.0).to(tl.float32)
    tl.store(o_ptr + oo, x + acc, mask=om)


_ffn1r = triton.jit(ffn1r_k, do_not_specialize=["NROWS", "NTN", "HW", "b_sp", "r_sp"])
_ffn2r = triton.jit(ffn2r_k, do_not_specialize=["NROWS", "NTN", "HW", "b_sp", "r_sp"])
_gvglu_r = triton.jit(gvglu_r_k, do_not_specialize=["NROWS", "NTN", "HW", "b_sp", "r_sp"])
_gvglu2_r = triton.jit(gvglu2_r_k, do_not_specialize=["NROWS", "NTN", "HW", "b_sp", "r_sp"])
_f2t = triton.jit(f2t_k, do_not_specialize=["NROWS", "NTN", "HW", "b_sp", "r_sp"])


@_kernel
def lnb_k(gd_ptr, gh_ptr, x2_ptr, st_ptr, gamma_sp, gm_sp, g_ptr, part_ptr,
          HW, NTOK, TPC, CH, NT,
          C: tl.constexpr, BT: tl.constexpr, BC: tl.constexpr, HAS_GM: tl.constexpr):
    """G = Gd + LayerNorm-backward(gh + gm) at x2 (triton_ops2.epi_bwd2_k without the residual branch), plus the
    program's sum of G. Partial rows: 0 d/dgamma, 1 d/dbeta, 2 sum G."""
    pid = tl.program_id(0)
    b = pid // CH
    t0 = (pid % CH) * TPC
    t1 = tl.minimum(t0 + TPC, HW)
    c = tl.arange(0, BC)
    cmask = c < C
    a_gam = tl.zeros([BC], dtype=tl.float32)
    a_bet = tl.zeros([BC], dtype=tl.float32)
    a_g = tl.zeros([BC], dtype=tl.float32)
    gamma = tl.load(gamma_sp + c, mask=cmask, other=0.0)
    if HAS_GM:
        gm = tl.load(gm_sp + b * C + c, mask=cmask, other=0.0)
    for i in range(NT):
        tok = t0 + i * BT + tl.arange(0, BT)
        tmask = tok < t1
        n = b * HW + tok
        offs = (n * C)[:, None] + c[None, :]
        m = tmask[:, None] & cmask[None, :]
        G = tl.load(gd_ptr + offs, mask=m, other=0.0).to(tl.float32)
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
        Gb = G.to(tl.bfloat16)
        tl.store(g_ptr + offs, Gb, mask=m)
        a_g += tl.sum(tl.where(m, Gb.to(tl.float32), 0.0), axis=0)      # of G as stored (what the GEMMs read)
    pp = part_ptr + pid * 3 * C + c
    tl.store(pp, a_gam, mask=cmask)
    tl.store(pp + C, a_bet, mask=cmask)
    tl.store(pp + 2 * C, a_g, mask=cmask)


@_kernel
def ks_bwd2n_k(g_ptr, x_ptr, st_sp, gamma_sp, beta_sp, w_sp, mod_sp, ls_sp, r_sp, out_ptr, part_ptr,
               H, W, NTOK, RPP, RCH, NCT,
               C: tl.constexpr, BC: tl.constexpr, D: tl.constexpr, HAS_R: tl.constexpr):
    """triton_ops2.ks_bwd2_k with FULL = True, where the stencil's input h = LN1(x0) is not read but rebuilt from
    x0 and its stored statistics: hc = gamma * (x0 - mean) * rstd + beta (lines marked r5)."""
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
        gam = tl.load(gamma_sp + c, mask=cm, other=0.0)                                 # r5
        bet = tl.load(beta_sp + c, mask=cm, other=0.0)                                  # r5
        rls = tl.load(ls_sp + c, mask=cm, other=0.0)
        if HAS_R:
            rls = rls * tl.load(r_sp + b)
        mult = rls * (1.0 + tl.load(mod_sp + b * 2 * C + c, mask=cm, other=0.0).to(tl.float32))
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
            va = cm & (ty + D < H)
            vb = cm & (ty >= D)
            ba = base + (ty + D) * W
            bm = base + ty * W
            bb = base + (ty - D) * W
            ya_b = (ty == D).to(tl.float32)
            yb_a = (ty == H - 1 - D).to(tl.float32)
            if D == 2:
                ya_e = (ty == 1).to(tl.float32)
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
                    xa_l = (tx == D).to(tl.float32)
                    xb_r = (tx == W - 1 - D).to(tl.float32)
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
                    tok = bm + tx
                    offs = tok * C + c
                    xc = tl.load(x_ptr + offs, mask=cm, other=0.0).to(tl.float32)                        # r5
                    hc = tl.where(cm, gam * ((xc - tl.load(st_sp + tok)) * tl.load(st_sp + NTOK + tok)) + bet, 0.0)  # r5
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


# ---- wrappers ------------------------------------------------------------------------------------------------------

def _own(name, shared, key):
    c = G.cfg_for(shared, key)
    c.update(T.TUNED.get((name, key), {}))
    c.update(G.TUNE.get((name, key), {}))
    return c


def ffn1r(h2, Wt, b1, r, HW, cfg=None):
    """h2 (N, K) bf16, Wt = W1^T (K, 2M) bf16, b1 (2M,) fp32, r (B,) fp32 or None -> (v' = r * GLU (N, M), z (N, 2M))."""
    N, K = h2.shape
    M = Wt.shape[1] // 2
    cfg = cfg or _own("ffn1r", "ffn1z", K)
    BM, BN, BK = cfg["BM"], cfg["BN"], cfg["BK"]
    NTN = -(-M // BN)
    v = torch.empty((N, M), dtype=h2.dtype, device=h2.device)
    z = torch.empty((N, 2 * M), dtype=h2.dtype, device=h2.device)
    key = ("ffn1r", K, M, BM, BN, BK, cfg["warps"], cfg["stages"], r is not None)
    G._launch(_ffn1r, "ffn1r", key, (-(-N // BM)) * NTN, cfg,
              (h2, Wt, b1, r, v, z, N, NTN, HW, K, M, BM, BN, BK, r is not None))
    return v, z


def ffn2r(a, b, Wt, b1, r, HW, cfg=None):
    """-> (v' (N, M), zg, zv (N, M))."""
    N, K = a.shape
    M = Wt.shape[1] // 2
    cfg = cfg or _own("ffn2r", "ffn2z", K)
    BM, BN, BK = cfg["BM"], cfg["BN"], cfg["BK"]
    NTN = -(-M // BN)
    v = torch.empty((N, M), dtype=a.dtype, device=a.device)
    zg = torch.empty((N, M), dtype=a.dtype, device=a.device)
    zv = torch.empty((N, M), dtype=a.dtype, device=a.device)
    key = ("ffn2r", K, M, BM, BN, BK, cfg["warps"], cfg["stages"], r is not None)
    G._launch(_ffn2r, "ffn2r", key, (-(-N // BM)) * NTN, cfg,
              (a, b, Wt, b1, r, v, zg, zv, N, NTN, HW, K, M, BM, BN, BK, r is not None))
    return v, zg, zv


def gvglu_r(gy, W2b, z, b1, r, HW, cfg=None):
    """gy = G (N, K) bf16, W2b = W2' (K, M) bf16, z (N, 2M), b1 (2M,) -> (g_z (N, 2M) bf16, d/db1 (2M,) fp32)."""
    N, K = gy.shape
    M = W2b.shape[1]
    cfg = cfg or _own("gvglu_r", "gvglu", K)
    BM, BN, BK = cfg["BM"], cfg["BN"], cfg["BK"]
    NTN = -(-M // BN)
    PM = -(-N // BM)
    gz = torch.empty((N, 2 * M), dtype=gy.dtype, device=gy.device)
    part = torch.empty((PM, NTN, 2, BN), dtype=torch.float32, device=gy.device)
    key = ("gvglu_r", K, M, BM, BN, BK, cfg["warps"], cfg["stages"], r is not None)
    G._launch(_gvglu_r, "gvglu_r", key, PM * NTN, cfg,
              (gy, W2b, z, b1, r, gz, part, N, NTN, HW, K, M, BM, BN, BK, r is not None))
    p = part.sum(0)
    return gz, p.permute(1, 0, 2).reshape(2, NTN * BN)[:, :M].reshape(2 * M)


def gvglu2_r(gy, W2b, zg, zv, b1, r, HW, cfg=None):
    """-> (g_zg, g_zv (N, M) bf16, d/db1 (2M,) fp32)."""
    N, K = gy.shape
    M = W2b.shape[1]
    cfg = cfg or _own("gvglu2_r", "gvglu2", K)
    BM, BN, BK = cfg["BM"], cfg["BN"], cfg["BK"]
    NTN = -(-M // BN)
    PM = -(-N // BM)
    gzg = torch.empty((N, M), dtype=gy.dtype, device=gy.device)
    gzv = torch.empty((N, M), dtype=gy.dtype, device=gy.device)
    part = torch.empty((PM, NTN, 2, BN), dtype=torch.float32, device=gy.device)
    key = ("gvglu2_r", K, M, BM, BN, BK, cfg["warps"], cfg["stages"], r is not None)
    G._launch(_gvglu2_r, "gvglu2_r", key, PM * NTN, cfg,
              (gy, W2b, zg, zv, b1, r, gzg, gzv, part, N, NTN, HW, K, M, BM, BN, BK, r is not None))
    p = part.sum(0)
    return gzg, gzv, p.permute(1, 0, 2).reshape(2, NTN * BN)[:, :M].reshape(2 * M)


def f2t_cfg(K, M):
    c = dict(G.DEFAULT)
    c.update(T.TUNED.get(("mm", G4.mm_key(K, M)), {}))
    c.update(T.TUNED.get(("f2x", G4.mm_key(K, M)), {}))
    c.update(T.TUNED.get(("f2t", G4.mm_key(K, M)), {}))
    c.update(G.TUNE.get(("f2t", G4.mm_key(K, M)), {}))
    return c


def f2t(v, Wt, x, b, r, HW, cfg=None):
    """v (N, K) bf16, Wt = W2'^T (K, M) bf16, x (N, M) stream, b (M,) fp32, r (B,) or None -> x + v Wt + r b (new)."""
    N, K = v.shape
    M = Wt.shape[1]
    cfg = cfg or f2t_cfg(K, M)
    BM, BN, BK = cfg["BM"], cfg["BN"], cfg["BK"]
    NTN = -(-M // BN)
    out = torch.empty_like(x)
    key = ("f2t", K, M, BM, BN, BK, cfg["warps"], cfg["stages"], x.dtype, r is not None)
    G._launch(_f2t, "f2t", key, (-(-N // BM)) * NTN, cfg, (v, Wt, x, b, r, out, N, NTN, HW, K, M, BM, BN, BK, r is not None))
    return out


def lnb(Gd, gh, x2, st, gamma, gm):
    """-> (G (stream dtype of x2), d/dgamma (C,), d/dbeta (C,), per-sample sum of G (B, C))."""
    B, H, W, C = x2.shape
    HW, N = H * W, B * H * W
    name = "lnb" if (("lnb", C) in T.TUNED or ("lnb", C) in T.TUNE) else (
        "epi_bwd2" if (("epi_bwd2", C) in T.TUNED or ("epi_bwd2", C) in T.TUNE) else "epi_bwd")
    BT, BC, warps, mt, tgt = T._row_cfg(name, C, True)
    CH, TPC, NT = T._grid(B, HW, BT, mt, tgt, True)
    Gout = torch.empty_like(x2)
    part = torch.empty((B, CH, 3, C), dtype=torch.float32, device=x2.device)
    lnb_k(B * CH, warps, Gd, gh, x2, st, gamma, gm, Gout, part, HW, N, TPC, CH, NT, C, BT, BC, gm is not None)
    ps = part.sum(1)                                   # (B, 3, C)
    pc = ps.sum(0)
    return Gout, pc[0], pc[1], ps[:, 2]


def ks_bwd_cn(Gst, r, x0, st0, gamma, beta, w, mod, ls, d, br):
    """triton_ops2.ks_bwd_c with the stencil input rebuilt from (x0, st0, gamma, beta). Same returns."""
    B, H, W, C = Gst.shape
    N = B * H * W
    nm = f"ks_bwd_c{d}"
    own = f"ks_bwd_cn{d}"
    BC, NCT, warps, mt, tgt = T._sct_cfg(own if ((own, C) in T.TUNED or (own, C) in T.TUNE) else nm, C, True)
    RCH, RPP = T._srow_grid(B, H, W, mt, tgt, True)
    dev = Gst.device
    out = torch.empty((B, H, W, C), dtype=br, device=dev)
    part = torch.empty((B, RCH, 12, C), dtype=torch.float32, device=dev)
    ks_bwd2n_k(B * RCH, warps, Gst, x0, st0, gamma, beta, w, mod, ls, r, out, part,
               H, W, N, RPP, RCH, NCT, C, BC, int(d), r is not None)
    ps = part.sum(1)
    pc = ps.sum(0)
    return out, pc[:9], pc[11], ps[:, 9:11].reshape(B, 2 * C)
