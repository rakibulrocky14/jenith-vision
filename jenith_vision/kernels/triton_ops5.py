"""Round 5 kernels: the lean INFERENCE path of Jenith Vision (jenith_vision.kernels/infer5.py). NEW file; nothing of rounds
1-4 is changed and the training path does not use these kernels.

The round-1..4 forward of a plain block makes four passes over memory and writes five block-sized tensors:

    ks_fwd   reads h1 = LN1(x0), x0          writes x1, h2 = LN2(x1)
    ffn1     reads h2                        writes v                       (GEMM + GLU)
    cuBLAS   reads v                         writes y
    epi_fwd  reads x1, y                     writes x2, h1' = LN1'(x2)

Both LayerNorm outputs and y exist only to be read once. Here they are never written:

    ksx      reads x0 (nine taps, normalised in registers with the per-token statistics)    writes x1 (+ its statistics)
    f1x      GEMM on x1 itself; LayerNorm applied to the PRODUCT, not to the operand:
                 W1 LN2(x)_n = rstd_n (W1' x_n - mu_n s) + W1 beta,   W1' = W1 diag(gamma), s = W1' 1
             then bias + GLU                                                                writes v
    f2x      GEMM with the residual in its epilogue: x2 = x1 + v W2'^T + b2', W2' = diag(ls2) W2      writes x2 in place
    rsx      reads x2: per-token mean / rstd and the per-sample channel sums of the normalised tokens (FiLM input)

Same function as the reference in exact arithmetic. Rounding differs (the GEMM operand is the bf16 stream itself
instead of a bf16-rounded LayerNorm output; LayerScale and the LayerNorm gain are folded into the bf16 weights), so
the path is validated on the full ImageNet-1K 50k validation set, not bit for bit.

Statistics are computed from the stream values AS STORED (bf16-rounded), so the normalisation is exactly the
LayerNorm of the tensor the next kernel reads.
"""

import torch
import triton
import triton.language as tl

from . import triton_gemm as G
from . import triton_gemm4 as G4
from . import triton_ops as T
from .triton_ops import _kernel, _refl  # noqa: F401


@triton.jit
def _ldn(ptr, st_sp, NTOK, base, y, x, v, W, C, c, m):
    """Tokens (y, x) of sample `base`: (value - mean) * rstd with the token's stored statistics, fp32 [BT, BC]."""
    n = base + y * W + x
    xv = tl.load(ptr + (n * C)[:, None] + c[None, :], mask=m & v[:, None], other=0.0).to(tl.float32)
    mu = tl.load(st_sp + n, mask=v, other=0.0)
    rs = tl.load(st_sp + NTOK + n, mask=v, other=0.0)
    return (xv - mu[:, None]) * rs[:, None]


@_kernel
def ksx_k(x_ptr, st_sp, w_sp, a_sp, b_sp, gamma_sp, beta_sp,
          x1_ptr, h2_ptr, st1_ptr,
          H, W, NTOK, TPC, CH, NT, D, eps,
          C: tl.constexpr, BT: tl.constexpr, BC: tl.constexpr, HAS_H2: tl.constexpr):
    """x1 = x0 + A_b * sum_k w'_k xhat0_k + B_b (stencil of LN1(x0) with gain folded into the taps; FiLM, LayerScale
    and the shift folded into the per-sample vectors A, B); statistics of x1; optionally h2 = LN2(x1)."""
    pid = tl.program_id(0)
    HW = H * W
    b = pid // CH
    t0 = (pid % CH) * TPC
    t1 = tl.minimum(t0 + TPC, HW)
    base = b * HW
    c = tl.arange(0, BC)
    cmask = c < C
    w0 = tl.load(w_sp + c, mask=cmask, other=0.0)
    w1 = tl.load(w_sp + C + c, mask=cmask, other=0.0)
    w2 = tl.load(w_sp + 2 * C + c, mask=cmask, other=0.0)
    w3 = tl.load(w_sp + 3 * C + c, mask=cmask, other=0.0)
    w4 = tl.load(w_sp + 4 * C + c, mask=cmask, other=0.0)
    w5 = tl.load(w_sp + 5 * C + c, mask=cmask, other=0.0)
    w6 = tl.load(w_sp + 6 * C + c, mask=cmask, other=0.0)
    w7 = tl.load(w_sp + 7 * C + c, mask=cmask, other=0.0)
    w8 = tl.load(w_sp + 8 * C + c, mask=cmask, other=0.0)
    av = tl.load(a_sp + b * C + c, mask=cmask, other=0.0)
    bv = tl.load(b_sp + b * C + c, mask=cmask, other=0.0)
    if HAS_H2:
        gamma = tl.load(gamma_sp + c, mask=cmask, other=0.0)
        beta = tl.load(beta_sp + c, mask=cmask, other=0.0)
    for i in range(NT):
        tok = t0 + i * BT + tl.arange(0, BT)
        tmask = tok < t1
        ty = tok // W
        tx = tok % W
        yu = _refl(ty - D, H)
        yd = _refl(ty + D, H)
        xl = _refl(tx - D, W)
        xr = _refl(tx + D, W)
        m = tmask[:, None] & cmask[None, :]
        n = base + tok
        offs = (n * C)[:, None] + c[None, :]
        xc = tl.load(x_ptr + offs, mask=m, other=0.0).to(tl.float32)
        mu = tl.load(st_sp + n, mask=tmask, other=0.0)
        rs = tl.load(st_sp + NTOK + n, mask=tmask, other=0.0)
        acc = w0[None, :] * ((xc - mu[:, None]) * rs[:, None])
        acc += w1[None, :] * _ldn(x_ptr, st_sp, NTOK, base, yu, tx, tmask, W, C, c, m)
        acc += w2[None, :] * _ldn(x_ptr, st_sp, NTOK, base, yd, tx, tmask, W, C, c, m)
        acc += w3[None, :] * _ldn(x_ptr, st_sp, NTOK, base, ty, xl, tmask, W, C, c, m)
        acc += w4[None, :] * _ldn(x_ptr, st_sp, NTOK, base, ty, xr, tmask, W, C, c, m)
        acc += w5[None, :] * _ldn(x_ptr, st_sp, NTOK, base, yu, xl, tmask, W, C, c, m)
        acc += w6[None, :] * _ldn(x_ptr, st_sp, NTOK, base, yu, xr, tmask, W, C, c, m)
        acc += w7[None, :] * _ldn(x_ptr, st_sp, NTOK, base, yd, xl, tmask, W, C, c, m)
        acc += w8[None, :] * _ldn(x_ptr, st_sp, NTOK, base, yd, xr, tmask, W, C, c, m)
        x = xc + av[None, :] * acc + bv[None, :]
        xb = x.to(tl.bfloat16)
        tl.store(x1_ptr + offs, xb, mask=m)
        x = tl.where(m, xb.to(tl.float32), 0.0)            # statistics of the stream as stored
        mean = tl.sum(x, axis=1) * (1.0 / C)
        dlt = tl.where(m, x - mean[:, None], 0.0)
        rstd = 1.0 / tl.sqrt(tl.sum(dlt * dlt, axis=1) * (1.0 / C) + eps)
        tl.store(st1_ptr + n, mean, mask=tmask)
        tl.store(st1_ptr + NTOK + n, rstd, mask=tmask)
        if HAS_H2:
            tl.store(h2_ptr + offs, dlt * rstd[:, None] * gamma[None, :] + beta[None, :], mask=m)


@_kernel
def rsx_k(x_ptr, st_ptr, part_ptr,
          HW, NTOK, TPC, CH, NT, eps,
          C: tl.constexpr, BT: tl.constexpr, BC: tl.constexpr):
    """Per-token mean / rstd of x (as stored) and the program's partial channel sums of (x - mean) * rstd."""
    pid = tl.program_id(0)
    b = pid // CH
    t0 = (pid % CH) * TPC
    t1 = tl.minimum(t0 + TPC, HW)
    c = tl.arange(0, BC)
    cmask = c < C
    acc = tl.zeros([BC], dtype=tl.float32)
    for i in range(NT):
        tok = t0 + i * BT + tl.arange(0, BT)
        tmask = tok < t1
        n = b * HW + tok
        offs = (n * C)[:, None] + c[None, :]
        m = tmask[:, None] & cmask[None, :]
        x = tl.load(x_ptr + offs, mask=m, other=0.0).to(tl.float32)
        mean = tl.sum(x, axis=1) * (1.0 / C)
        dlt = tl.where(m, x - mean[:, None], 0.0)
        rstd = 1.0 / tl.sqrt(tl.sum(dlt * dlt, axis=1) * (1.0 / C) + eps)
        tl.store(st_ptr + n, mean, mask=tmask)
        tl.store(st_ptr + NTOK + n, rstd, mask=tmask)
        acc += tl.sum(dlt * rstd[:, None], axis=0)
    tl.store(part_ptr + pid * C + c, acc, mask=cmask)


def f1x_k(a_ptr, w_ptr, s_sp, b_sp, st_ptr, v_ptr, NROWS, NTN,
          K: tl.constexpr, M: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """a = x1 (N, K) bf16 stream; w = W1'^T contiguous (K, 2M) bf16, W1' = W1 diag(gamma2); s (2M,) = row sums of the
    bf16 W1'; b (2M,) = b1 + W1 beta2; st (2, N) mean / rstd of the rows of a. v (N, M) = GLU(W1 LN2(a) + b1)."""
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
    mu = tl.load(st_ptr + rm, mask=mm, other=0.0)
    rs = tl.load(st_ptr + NROWS + rm, mask=mm, other=0.0)
    sA = tl.load(s_sp + rn, mask=mn, other=0.0)
    sB = tl.load(s_sp + M + rn, mask=mn, other=0.0)
    za = rs[:, None] * (accA - mu[:, None] * sA[None, :]) + tl.load(b_sp + rn, mask=mn, other=0.0)[None, :]
    zb = rs[:, None] * (accB - mu[:, None] * sB[None, :]) + tl.load(b_sp + M + rn, mask=mn, other=0.0)[None, :]
    tl.store(v_ptr + (rm * M)[:, None] + rn[None, :], za * tl.sigmoid(za) * zb, mask=mm[:, None] & mn[None, :])


def f2x_k(v_ptr, w_ptr, x_ptr, b_sp, o_ptr, NROWS, NTN,
          K: tl.constexpr, M: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """v (N, K) bf16; w = W2'^T contiguous (K, M) bf16, W2' = diag(ls2) W2; b (M,) = ls2 * b2; x (N, M) stream.
    o (N, M) = x + v w + b (o may be x: a program reads and writes only its own tile)."""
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
    x = tl.load(x_ptr + oo, mask=om, other=0.0).to(tl.float32)
    tl.store(o_ptr + oo, x + acc + tl.load(b_sp + rn, mask=mn, other=0.0)[None, :], mask=om)


_f1x = triton.jit(f1x_k, do_not_specialize=["NROWS", "NTN", "s_sp", "b_sp", "st_ptr"])
_f2x = triton.jit(f2x_k, do_not_specialize=["NROWS", "NTN", "b_sp"])


# ---- wrappers ------------------------------------------------------------------------------------------------------

def _rc(own, shared, C):
    return own if ((own, C) in T.TUNED or (own, C) in T.TUNE) else shared


def ksx(x0, st0, w, av, bv, gamma, beta, d, eps, br, want_h2):
    """x0 (B, H, W, C) bf16 stream, st0 (2, N) fp32; w (9, C) folded taps; av, bv (B, C) fp32.
    -> (x1, st1 (2, N), h2 or None)."""
    B, H, W, C = x0.shape
    T._chk(x0)
    N = B * H * W
    BT, BC, warps, mt, tgt = T._row_cfg(_rc("ksx", "ks_fwd", C), C)
    CH, TPC, NT = T._grid(B, H * W, BT, mt, tgt)
    dev = x0.device
    x1 = torch.empty_like(x0)
    st1 = torch.empty((2, N), dtype=torch.float32, device=dev)
    h2 = torch.empty((B, H, W, C), dtype=br, device=dev) if want_h2 else None
    ksx_k(B * CH, warps, x0, st0, w, av, bv, gamma if want_h2 else None, beta if want_h2 else None, x1, h2, st1,
          H, W, N, TPC, CH, NT, int(d), float(eps), C, BT, BC, bool(want_h2))
    return x1, st1, h2


def rsx(x, eps):
    """x (B, H, W, C) -> (st (2, N) fp32, sum over the tokens of a sample of (x - mean) * rstd, (B, C) fp32)."""
    B, H, W, C = x.shape
    HW, N = H * W, B * H * W
    BT, BC, warps, mt, tgt = T._row_cfg(_rc("rsx", "epi_fwd", C), C)
    CH, TPC, NT = T._grid(B, HW, BT, mt, tgt)
    st = torch.empty((2, N), dtype=torch.float32, device=x.device)
    part = torch.empty((B, CH, C), dtype=torch.float32, device=x.device)
    rsx_k(B * CH, warps, x, st, part, HW, N, TPC, CH, NT, float(eps), C, BT, BC)
    return st, part.sum(1)


def f1x_cfg(K):
    c = G.cfg_for("ffn1", K)
    c.update(T.TUNED.get(("f1x", K), {}))
    c.update(G.TUNE.get(("f1x", K), {}))
    return c


def f1x(x1, Wt, s, b, st, cfg=None):
    """x1 (N, K) bf16, Wt = W1'^T (K, 2M) bf16 contiguous, s, b (2M,) fp32, st (2, N) fp32 -> v (N, M) bf16."""
    N, K = x1.shape
    M = Wt.shape[1] // 2
    cfg = cfg or f1x_cfg(K)
    BM, BN, BK = cfg["BM"], cfg["BN"], cfg["BK"]
    NTN = -(-M // BN)
    v = torch.empty((N, M), dtype=x1.dtype, device=x1.device)
    key = ("f1x", K, M, BM, BN, BK, cfg["warps"], cfg["stages"])
    G._launch(_f1x, "f1x", key, (-(-N // BM)) * NTN, cfg, (x1, Wt, s, b, st, v, N, NTN, K, M, BM, BN, BK))
    return v


def f2x_cfg(K, M):
    c = dict(G.DEFAULT)
    c.update(T.TUNED.get(("mm", G4.mm_key(K, M)), {}))
    c.update(T.TUNED.get(("f2x", G4.mm_key(K, M)), {}))
    c.update(G.TUNE.get(("f2x", G4.mm_key(K, M)), {}))
    return c


def f2x(v, Wt, x, b, out=None, cfg=None):
    """v (N, K) bf16, Wt = W2'^T (K, M) bf16 contiguous, x (N, M) stream, b (M,) fp32 -> x + v Wt + b
    (written into `out`, default: in place into x)."""
    N, K = v.shape
    M = Wt.shape[1]
    cfg = cfg or f2x_cfg(K, M)
    BM, BN, BK = cfg["BM"], cfg["BN"], cfg["BK"]
    NTN = -(-M // BN)
    out = x if out is None else out
    key = ("f2x", K, M, BM, BN, BK, cfg["warps"], cfg["stages"], x.dtype, out.dtype)
    G._launch(_f2x, "f2x", key, (-(-N // BM)) * NTN, cfg, (v, Wt, x, b, out, N, NTN, K, M, BM, BN, BK))
    return out


# ---- round 5b ------------------------------------------------------------------------------------------------------
# (appended: Triton hashes a kernel's source together with its line number)

@triton.jit
def _ldn1(ptr, st_sp, NTOK, tok, C, c, cm):
    """One token row, normalised with its stored statistics."""
    xv = tl.load(ptr + tok * C + c, mask=cm, other=0.0).to(tl.float32)
    return (xv - tl.load(st_sp + tok)) * tl.load(st_sp + NTOK + tok)


@_kernel
def ksw_k(x_ptr, st_sp, w_sp, a_sp, b_sp, gamma_sp, beta_sp,
          x1_ptr, h2_ptr, st1_ptr,
          H, W, NTOK, RPP, RCH, eps,
          C: tl.constexpr, BC: tl.constexpr, D: tl.constexpr, HAS_H2: tl.constexpr):
    """ksx_k in sliding-window form: a program walks whole image rows, one token (a full row of C channels) per
    step, and keeps the normalised 3 x (2D+1) neighbourhood in registers: three new token rows are loaded and
    normalised per step instead of nine."""
    pid = tl.program_id(0)
    b = pid // RCH
    y0 = (pid % RCH) * RPP
    nrow = tl.minimum(RPP, H - y0)
    base = b * H * W
    c = tl.arange(0, BC)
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
    av = tl.load(a_sp + b * C + c, mask=cm, other=0.0)
    bv = tl.load(b_sp + b * C + c, mask=cm, other=0.0)
    if HAS_H2:
        gamma = tl.load(gamma_sp + c, mask=cm, other=0.0)
        beta = tl.load(beta_sp + c, mask=cm, other=0.0)
    for ri in range(nrow):
        ty = y0 + ri
        bu = base + _refl(ty - D, H) * W
        bm = base + ty * W
        bd = base + _refl(ty + D, H) * W
        if D == 1:
            hu1 = _ldn1(x_ptr, st_sp, NTOK, bu + 1, C, c, cm)
            hu2 = _ldn1(x_ptr, st_sp, NTOK, bu, C, c, cm)
            hm1 = _ldn1(x_ptr, st_sp, NTOK, bm + 1, C, c, cm)
            hm2 = _ldn1(x_ptr, st_sp, NTOK, bm, C, c, cm)
            hd1 = _ldn1(x_ptr, st_sp, NTOK, bd + 1, C, c, cm)
            hd2 = _ldn1(x_ptr, st_sp, NTOK, bd, C, c, cm)
        else:
            hu1 = _ldn1(x_ptr, st_sp, NTOK, bu + 2, C, c, cm)
            hu2 = _ldn1(x_ptr, st_sp, NTOK, bu + 1, C, c, cm)
            hu3 = _ldn1(x_ptr, st_sp, NTOK, bu, C, c, cm)
            hu4 = hu2
            hm1 = _ldn1(x_ptr, st_sp, NTOK, bm + 2, C, c, cm)
            hm2 = _ldn1(x_ptr, st_sp, NTOK, bm + 1, C, c, cm)
            hm3 = _ldn1(x_ptr, st_sp, NTOK, bm, C, c, cm)
            hm4 = hm2
            hd1 = _ldn1(x_ptr, st_sp, NTOK, bd + 2, C, c, cm)
            hd2 = _ldn1(x_ptr, st_sp, NTOK, bd + 1, C, c, cm)
            hd3 = _ldn1(x_ptr, st_sp, NTOK, bd, C, c, cm)
            hd4 = hd2
        for tx in range(W):
            xn = _refl(tx + D, W)
            huR = _ldn1(x_ptr, st_sp, NTOK, bu + xn, C, c, cm)
            hmR = _ldn1(x_ptr, st_sp, NTOK, bm + xn, C, c, cm)
            hdR = _ldn1(x_ptr, st_sp, NTOK, bd + xn, C, c, cm)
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
                   + w6 * huR + w7 * hdL + w8 * hdR)
            n = bm + tx
            offs = n * C + c
            xc = tl.load(x_ptr + offs, mask=cm, other=0.0).to(tl.float32)
            xb = (xc + av * pre + bv).to(tl.bfloat16)
            tl.store(x1_ptr + offs, xb, mask=cm)
            x = tl.where(cm, xb.to(tl.float32), 0.0)
            mean = tl.sum(x, axis=0) * (1.0 / C)
            dlt = tl.where(cm, x - mean, 0.0)
            rstd = 1.0 / tl.sqrt(tl.sum(dlt * dlt, axis=0) * (1.0 / C) + eps)
            tl.store(st1_ptr + n, mean)
            tl.store(st1_ptr + NTOK + n, rstd)
            if HAS_H2:
                tl.store(h2_ptr + offs, dlt * rstd * gamma + beta, mask=cm)


def ksw(x0, st0, w, av, bv, gamma, beta, d, eps, br, want_h2):
    """Same contract as `ksx` (sliding-window kernel; dilation 1 or 2)."""
    B, H, W, C = x0.shape
    T._chk(x0)
    N = B * H * W
    BC = T._pow2(C)
    cfg = dict(warps=max(1, BC // 128), min_tok=16, target=T.TARGET_PROGRAMS)
    cfg.update(T.TUNED.get(("ksw", C), {}))
    cfg.update(T.TUNE.get(("ksw", C), {}))
    RCH, RPP = T._srow_grid(B, H, W, cfg["min_tok"], cfg["target"])
    dev = x0.device
    x1 = torch.empty_like(x0)
    st1 = torch.empty((2, N), dtype=torch.float32, device=dev)
    h2 = torch.empty((B, H, W, C), dtype=br, device=dev) if want_h2 else None
    ksw_k(B * RCH, cfg["warps"], x0, st0, w, av, bv, gamma if want_h2 else None, beta if want_h2 else None,
          x1, h2, st1, H, W, N, RPP, RCH, float(eps), C, BC, int(d), bool(want_h2))
    return x1, st1, h2


def f2r_k(v_ptr, w_ptr, x_ptr, b_sp, o_ptr, st_ptr, part_ptr, NROWS, HW, eps,
          K: tl.constexpr, M: tl.constexpr, BM: tl.constexpr, BN1: tl.constexpr, BN2: tl.constexpr,
          BK: tl.constexpr, HAS2: tl.constexpr):
    """f2x_k with FULL rows per program (column tiles BN1 [+ BN2] cover all M output channels), so the epilogue
    also has the LayerNorm statistics of the result and the per-sample channel sums of the normalised rows:
    o = x + v w + b;  st = mean / rstd of the rows of o (as stored);  part[pid, j] = sum over the program's rows
    that belong to sample (first row's sample + j) of (o - mean) * rstd. Needs BM <= HW."""
    pid = tl.program_id(0)
    rm = pid * BM + tl.arange(0, BM)
    mm = rm < NROWS
    rn1 = tl.arange(0, BN1)
    mn1 = rn1 < M
    acc1 = tl.zeros([BM, BN1], dtype=tl.float32)
    if HAS2:
        rn2 = BN1 + tl.arange(0, BN2)
        mn2 = rn2 < M
        acc2 = tl.zeros([BM, BN2], dtype=tl.float32)
    for k0 in range(0, K, BK):
        rk = k0 + tl.arange(0, BK)
        mk = rk < K
        a = tl.load(v_ptr + (rm * K)[:, None] + rk[None, :], mask=mm[:, None] & mk[None, :], other=0.0)
        wa = tl.load(w_ptr + (rk * M)[:, None] + rn1[None, :], mask=mk[:, None] & mn1[None, :], other=0.0)
        acc1 = tl.dot(a, wa, acc1)
        if HAS2:
            wb = tl.load(w_ptr + (rk * M)[:, None] + rn2[None, :], mask=mk[:, None] & mn2[None, :], other=0.0)
            acc2 = tl.dot(a, wb, acc2)
    om1 = mm[:, None] & mn1[None, :]
    o1 = (rm * M)[:, None] + rn1[None, :]
    y1 = (tl.load(x_ptr + o1, mask=om1, other=0.0).to(tl.float32) + acc1
          + tl.load(b_sp + rn1, mask=mn1, other=0.0)[None, :]).to(tl.bfloat16)
    tl.store(o_ptr + o1, y1, mask=om1)
    r1 = tl.where(om1, y1.to(tl.float32), 0.0)
    tot = tl.sum(r1, axis=1)
    if HAS2:
        om2 = mm[:, None] & mn2[None, :]
        o2 = (rm * M)[:, None] + rn2[None, :]
        y2 = (tl.load(x_ptr + o2, mask=om2, other=0.0).to(tl.float32) + acc2
              + tl.load(b_sp + rn2, mask=mn2, other=0.0)[None, :]).to(tl.bfloat16)
        tl.store(o_ptr + o2, y2, mask=om2)
        r2 = tl.where(om2, y2.to(tl.float32), 0.0)
        tot += tl.sum(r2, axis=1)
    mean = tot * (1.0 / M)
    d1 = tl.where(om1, r1 - mean[:, None], 0.0)
    var = tl.sum(d1 * d1, axis=1)
    if HAS2:
        d2 = tl.where(om2, r2 - mean[:, None], 0.0)
        var += tl.sum(d2 * d2, axis=1)
    rstd = 1.0 / tl.sqrt(var * (1.0 / M) + eps)
    tl.store(st_ptr + rm, mean, mask=mm)
    tl.store(st_ptr + NROWS + rm, rstd, mask=mm)
    first = ((rm // HW) == ((pid * BM) // HW))[:, None]
    pp = part_ptr + pid * 2 * M
    xh1 = d1 * rstd[:, None]
    tl.store(pp + rn1, tl.sum(tl.where(first, xh1, 0.0), axis=0), mask=mn1)
    tl.store(pp + M + rn1, tl.sum(tl.where(first, 0.0, xh1), axis=0), mask=mn1)
    if HAS2:
        xh2 = d2 * rstd[:, None]
        tl.store(pp + rn2, tl.sum(tl.where(first, xh2, 0.0), axis=0), mask=mn2)
        tl.store(pp + M + rn2, tl.sum(tl.where(first, 0.0, xh2), axis=0), mask=mn2)


_f2r = triton.jit(f2r_k, do_not_specialize=["NROWS", "HW", "eps", "b_sp"])
F2R_DEFAULT = dict(BM=32, BK=32, warps=4, stages=3, use=False)
_F2R_IDX = {}


def f2r_cfg(K, M):
    c = dict(F2R_DEFAULT)
    c.update(T.TUNED.get(("f2r", G4.mm_key(K, M)), {}))
    c.update(G.TUNE.get(("f2r", G4.mm_key(K, M)), {}))
    return c


def f2r_split(M):
    """Column tiles covering M channels: one power of two, or two (M = 3 * 2^k: 2^(k+1) + 2^k)."""
    p = T._pow2(M)
    if p == M:
        return p, 0
    if 3 * (p // 4) == M:
        return p // 2, p // 4
    return p, 0


def f2r_use(K, M, HW):
    c = f2r_cfg(K, M)
    return bool(c.get("use", False)) and c["BM"] <= HW


def f2r(v, Wt, x, b, B, HW, eps, cfg=None):
    """v (N, K) bf16, Wt (K, M) bf16, x (N, M) stream (overwritten with x + v Wt + b), b (M,) fp32.
    -> (st (2, N), sum over the tokens of each sample of the normalised result (B, M))."""
    N, K = v.shape
    M = Wt.shape[1]
    cfg = cfg or f2r_cfg(K, M)
    BM, BK = cfg["BM"], cfg["BK"]
    BN1, BN2 = cfg.get("BN1"), cfg.get("BN2")
    if BN1 is None:
        BN1, BN2 = f2r_split(M)
    PM = -(-N // BM)
    dev = x.device
    st = torch.empty((2, N), dtype=torch.float32, device=dev)
    part = torch.empty((PM, 2, M), dtype=torch.float32, device=dev)
    key = ("f2r", K, M, BM, BN1, BN2, BK, cfg["warps"], cfg["stages"])
    G._launch(_f2r, "f2r", key, PM, cfg, (v, Wt, x, b, x, st, part, N, HW, float(eps), K, M, BM, BN1, BN2, BK, BN2 > 0))
    ik = (PM, BM, HW, B, dev)
    idx = _F2R_IDX.get(ik)
    if idx is None:
        s0 = (torch.arange(PM, device=dev) * BM) // HW
        idx = _F2R_IDX[ik] = torch.stack([s0, s0 + 1], dim=1).reshape(-1).clamp_(max=B)
    gs = torch.zeros((B + 1, M), dtype=torch.float32, device=dev).index_add_(0, idx, part.view(2 * PM, M))
    return st, gs[:B]
