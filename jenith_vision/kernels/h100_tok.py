"""Exact-width token kernels for Hopper / Blackwell (registers into `jenith_vision.kernels.h100`).

Why: the LayerNorm-type kernels need all C channels of a token in one tile and Triton tiles are powers of two, so
ksx / rsx run on a [BT, BC] tile with BC = next power of two above C: 128 for 96, 256 for 192, 512 for 384, 1024
for 768, i.e. 25% of the lanes are masked out in every stage. The census says these kernels are instruction-bound
on the H100 (0.8-1.0 TB/s on tensors that stream at 2.9 TB/s), so dead lanes cost time directly. All four widths
of Jenith Vision are 3 x 2^k: here a tile is three exact sub-tiles of C / 3 channels and nothing is masked along C.

Same mathematics as triton_ops5.ksx_k / rsx_k, element for element (x1 is bit-identical; the per-token statistics
are summed in a different order: fp32 rounding level).

    ksx3     replaces "ksx"     key (C, x)          when C % 3 == 0, C // 3 a power of two >= 16, bf16 stream
    lnb3     replaces "lnb"     key (C, x, Gd, gh)  same condition, all three tensors bf16
    ln_bwd3  replaces "ln_bwd"  key (C, x, Gd, gh)
    rsx3     written and measured, not registered (no gain: rsx is bandwidth-bound)
"""
import os

import torch
import triton
import triton.language as tl

from . import h100
from . import triton_ops as T
from .triton_ops import _kernel, _refl

CFG = {}            # (name, C) -> dict(BT=, warps=, min_tok=, target=): overrides (microbench sweeps, tuned entries)


def thirds_ok(C):
    c3 = C // 3
    return C % 3 == 0 and c3 >= 16 and (c3 & (c3 - 1)) == 0


@triton.jit
def _nrm(ptr, off, c, vm, mu, rs):
    """(value - mean) * rstd of one exact sub-tile [BT, BC] of the tokens at `off`, fp32."""
    return (tl.load(ptr + off + c[None, :], mask=vm, other=0.0).to(tl.float32) - mu[:, None]) * rs[:, None]


@_kernel
def ksx3_k(x_ptr, st_sp, w_sp, a_sp, b_sp, gamma_sp, beta_sp,
           x1_ptr, h2_ptr, st1_ptr,
           H, W, NTOK, TPC, CH, NT, D, eps,
           C: tl.constexpr, BT: tl.constexpr, BC: tl.constexpr, HAS_H2: tl.constexpr):
    """triton_ops5.ksx_k on three exact sub-tiles of BC = C / 3 channels."""
    pid = tl.program_id(0)
    HW = H * W
    b = pid // CH
    t0 = (pid % CH) * TPC
    t1 = tl.minimum(t0 + TPC, HW)
    base = b * HW
    ca = tl.arange(0, BC)
    cb = ca + BC
    cc = ca + 2 * BC
    # taps (9, C): centre, up, down, left, right, UL, UR, DL, DR
    w0a = tl.load(w_sp + ca)
    w0b = tl.load(w_sp + cb)
    w0c = tl.load(w_sp + cc)
    w1a = tl.load(w_sp + C + ca)
    w1b = tl.load(w_sp + C + cb)
    w1c = tl.load(w_sp + C + cc)
    w2a = tl.load(w_sp + 2 * C + ca)
    w2b = tl.load(w_sp + 2 * C + cb)
    w2c = tl.load(w_sp + 2 * C + cc)
    w3a = tl.load(w_sp + 3 * C + ca)
    w3b = tl.load(w_sp + 3 * C + cb)
    w3c = tl.load(w_sp + 3 * C + cc)
    w4a = tl.load(w_sp + 4 * C + ca)
    w4b = tl.load(w_sp + 4 * C + cb)
    w4c = tl.load(w_sp + 4 * C + cc)
    w5a = tl.load(w_sp + 5 * C + ca)
    w5b = tl.load(w_sp + 5 * C + cb)
    w5c = tl.load(w_sp + 5 * C + cc)
    w6a = tl.load(w_sp + 6 * C + ca)
    w6b = tl.load(w_sp + 6 * C + cb)
    w6c = tl.load(w_sp + 6 * C + cc)
    w7a = tl.load(w_sp + 7 * C + ca)
    w7b = tl.load(w_sp + 7 * C + cb)
    w7c = tl.load(w_sp + 7 * C + cc)
    w8a = tl.load(w_sp + 8 * C + ca)
    w8b = tl.load(w_sp + 8 * C + cb)
    w8c = tl.load(w_sp + 8 * C + cc)
    ava = tl.load(a_sp + b * C + ca)
    avb = tl.load(a_sp + b * C + cb)
    avc = tl.load(a_sp + b * C + cc)
    bva = tl.load(b_sp + b * C + ca)
    bvb = tl.load(b_sp + b * C + cb)
    bvc = tl.load(b_sp + b * C + cc)
    if HAS_H2:
        gma = tl.load(gamma_sp + ca)
        gmb = tl.load(gamma_sp + cb)
        gmc = tl.load(gamma_sp + cc)
        bta = tl.load(beta_sp + ca)
        btb = tl.load(beta_sp + cb)
        btc = tl.load(beta_sp + cc)
    for i in range(NT):
        tok = t0 + i * BT + tl.arange(0, BT)
        tmask = tok < t1
        vm = tl.broadcast_to(tmask[:, None], (BT, BC))
        ty = tok // W
        tx = tok % W
        yu = _refl(ty - D, H)
        yd = _refl(ty + D, H)
        xl = _refl(tx - D, W)
        xr = _refl(tx + D, W)
        n = base + tok
        off = (n * C)[:, None]
        xa = tl.load(x_ptr + off + ca[None, :], mask=vm, other=0.0).to(tl.float32)
        xb = tl.load(x_ptr + off + cb[None, :], mask=vm, other=0.0).to(tl.float32)
        xc = tl.load(x_ptr + off + cc[None, :], mask=vm, other=0.0).to(tl.float32)
        mu = tl.load(st_sp + n, mask=tmask, other=0.0)
        rs = tl.load(st_sp + NTOK + n, mask=tmask, other=0.0)
        acca = w0a[None, :] * ((xa - mu[:, None]) * rs[:, None])
        accb = w0b[None, :] * ((xb - mu[:, None]) * rs[:, None])
        accc = w0c[None, :] * ((xc - mu[:, None]) * rs[:, None])
        # up
        nk = base + yu * W + tx
        mu = tl.load(st_sp + nk, mask=tmask, other=0.0)
        rs = tl.load(st_sp + NTOK + nk, mask=tmask, other=0.0)
        ok = (nk * C)[:, None]
        acca += w1a[None, :] * _nrm(x_ptr, ok, ca, vm, mu, rs)
        accb += w1b[None, :] * _nrm(x_ptr, ok, cb, vm, mu, rs)
        accc += w1c[None, :] * _nrm(x_ptr, ok, cc, vm, mu, rs)
        # down
        nk = base + yd * W + tx
        mu = tl.load(st_sp + nk, mask=tmask, other=0.0)
        rs = tl.load(st_sp + NTOK + nk, mask=tmask, other=0.0)
        ok = (nk * C)[:, None]
        acca += w2a[None, :] * _nrm(x_ptr, ok, ca, vm, mu, rs)
        accb += w2b[None, :] * _nrm(x_ptr, ok, cb, vm, mu, rs)
        accc += w2c[None, :] * _nrm(x_ptr, ok, cc, vm, mu, rs)
        # left
        nk = base + ty * W + xl
        mu = tl.load(st_sp + nk, mask=tmask, other=0.0)
        rs = tl.load(st_sp + NTOK + nk, mask=tmask, other=0.0)
        ok = (nk * C)[:, None]
        acca += w3a[None, :] * _nrm(x_ptr, ok, ca, vm, mu, rs)
        accb += w3b[None, :] * _nrm(x_ptr, ok, cb, vm, mu, rs)
        accc += w3c[None, :] * _nrm(x_ptr, ok, cc, vm, mu, rs)
        # right
        nk = base + ty * W + xr
        mu = tl.load(st_sp + nk, mask=tmask, other=0.0)
        rs = tl.load(st_sp + NTOK + nk, mask=tmask, other=0.0)
        ok = (nk * C)[:, None]
        acca += w4a[None, :] * _nrm(x_ptr, ok, ca, vm, mu, rs)
        accb += w4b[None, :] * _nrm(x_ptr, ok, cb, vm, mu, rs)
        accc += w4c[None, :] * _nrm(x_ptr, ok, cc, vm, mu, rs)
        # up-left
        nk = base + yu * W + xl
        mu = tl.load(st_sp + nk, mask=tmask, other=0.0)
        rs = tl.load(st_sp + NTOK + nk, mask=tmask, other=0.0)
        ok = (nk * C)[:, None]
        acca += w5a[None, :] * _nrm(x_ptr, ok, ca, vm, mu, rs)
        accb += w5b[None, :] * _nrm(x_ptr, ok, cb, vm, mu, rs)
        accc += w5c[None, :] * _nrm(x_ptr, ok, cc, vm, mu, rs)
        # up-right
        nk = base + yu * W + xr
        mu = tl.load(st_sp + nk, mask=tmask, other=0.0)
        rs = tl.load(st_sp + NTOK + nk, mask=tmask, other=0.0)
        ok = (nk * C)[:, None]
        acca += w6a[None, :] * _nrm(x_ptr, ok, ca, vm, mu, rs)
        accb += w6b[None, :] * _nrm(x_ptr, ok, cb, vm, mu, rs)
        accc += w6c[None, :] * _nrm(x_ptr, ok, cc, vm, mu, rs)
        # down-left
        nk = base + yd * W + xl
        mu = tl.load(st_sp + nk, mask=tmask, other=0.0)
        rs = tl.load(st_sp + NTOK + nk, mask=tmask, other=0.0)
        ok = (nk * C)[:, None]
        acca += w7a[None, :] * _nrm(x_ptr, ok, ca, vm, mu, rs)
        accb += w7b[None, :] * _nrm(x_ptr, ok, cb, vm, mu, rs)
        accc += w7c[None, :] * _nrm(x_ptr, ok, cc, vm, mu, rs)
        # down-right
        nk = base + yd * W + xr
        mu = tl.load(st_sp + nk, mask=tmask, other=0.0)
        rs = tl.load(st_sp + NTOK + nk, mask=tmask, other=0.0)
        ok = (nk * C)[:, None]
        acca += w8a[None, :] * _nrm(x_ptr, ok, ca, vm, mu, rs)
        accb += w8b[None, :] * _nrm(x_ptr, ok, cb, vm, mu, rs)
        accc += w8c[None, :] * _nrm(x_ptr, ok, cc, vm, mu, rs)
        # residual, FiLM / LayerScale / shift folded into (A_b, B_b); round to the stream dtype
        ra = (xa + ava[None, :] * acca + bva[None, :]).to(tl.bfloat16)
        rb = (xb + avb[None, :] * accb + bvb[None, :]).to(tl.bfloat16)
        rc = (xc + avc[None, :] * accc + bvc[None, :]).to(tl.bfloat16)
        tl.store(x1_ptr + off + ca[None, :], ra, mask=vm)
        tl.store(x1_ptr + off + cb[None, :], rb, mask=vm)
        tl.store(x1_ptr + off + cc[None, :], rc, mask=vm)
        fa = ra.to(tl.float32)                              # statistics of the stream as stored
        fb = rb.to(tl.float32)
        fc = rc.to(tl.float32)
        mean = (tl.sum(fa, axis=1) + tl.sum(fb, axis=1) + tl.sum(fc, axis=1)) * (1.0 / C)
        da = fa - mean[:, None]
        db = fb - mean[:, None]
        dc = fc - mean[:, None]
        var = (tl.sum(da * da, axis=1) + tl.sum(db * db, axis=1) + tl.sum(dc * dc, axis=1)) * (1.0 / C)
        rstd = 1.0 / tl.sqrt(var + eps)
        tl.store(st1_ptr + n, mean, mask=tmask)
        tl.store(st1_ptr + NTOK + n, rstd, mask=tmask)
        if HAS_H2:
            tl.store(h2_ptr + off + ca[None, :], da * rstd[:, None] * gma[None, :] + bta[None, :], mask=vm)
            tl.store(h2_ptr + off + cb[None, :], db * rstd[:, None] * gmb[None, :] + btb[None, :], mask=vm)
            tl.store(h2_ptr + off + cc[None, :], dc * rstd[:, None] * gmc[None, :] + btc[None, :], mask=vm)


@_kernel
def rsx3_k(x_ptr, st_ptr, part_ptr,
           HW, NTOK, TPC, CH, NT, eps,
           C: tl.constexpr, BT: tl.constexpr, BC: tl.constexpr):
    """triton_ops5.rsx_k on three exact sub-tiles."""
    pid = tl.program_id(0)
    b = pid // CH
    t0 = (pid % CH) * TPC
    t1 = tl.minimum(t0 + TPC, HW)
    ca = tl.arange(0, BC)
    cb = ca + BC
    cc = ca + 2 * BC
    acca = tl.zeros([BC], dtype=tl.float32)
    accb = tl.zeros([BC], dtype=tl.float32)
    accc = tl.zeros([BC], dtype=tl.float32)
    for i in range(NT):
        tok = t0 + i * BT + tl.arange(0, BT)
        tmask = tok < t1
        vm = tl.broadcast_to(tmask[:, None], (BT, BC))
        n = b * HW + tok
        off = (n * C)[:, None]
        fa = tl.load(x_ptr + off + ca[None, :], mask=vm, other=0.0).to(tl.float32)
        fb = tl.load(x_ptr + off + cb[None, :], mask=vm, other=0.0).to(tl.float32)
        fc = tl.load(x_ptr + off + cc[None, :], mask=vm, other=0.0).to(tl.float32)
        mean = (tl.sum(fa, axis=1) + tl.sum(fb, axis=1) + tl.sum(fc, axis=1)) * (1.0 / C)
        da = tl.where(vm, fa - mean[:, None], 0.0)
        db = tl.where(vm, fb - mean[:, None], 0.0)
        dc = tl.where(vm, fc - mean[:, None], 0.0)
        var = (tl.sum(da * da, axis=1) + tl.sum(db * db, axis=1) + tl.sum(dc * dc, axis=1)) * (1.0 / C)
        rstd = 1.0 / tl.sqrt(var + eps)
        tl.store(st_ptr + n, mean, mask=tmask)
        tl.store(st_ptr + NTOK + n, rstd, mask=tmask)
        acca += tl.sum(da * rstd[:, None], axis=0)
        accb += tl.sum(db * rstd[:, None], axis=0)
        accc += tl.sum(dc * rstd[:, None], axis=0)
    tl.store(part_ptr + pid * C + ca, acca)
    tl.store(part_ptr + pid * C + cb, accb)
    tl.store(part_ptr + pid * C + cc, accc)


# ---- wrappers (signatures of triton_ops5.ksx / rsx) -----------------------------------------------------------------

def _cfg(name, shared, C, bwd=False):
    BT, _, warps, mt, tgt = T._row_cfg(name if ((name, C) in T.TUNED or (name, C) in T.TUNE) else shared, C, bwd)
    c = dict(BT=BT, warps=warps, min_tok=mt, target=tgt)
    c.update(globals().get("H100_DEFAULTS", {}).get((name + "3", C), {}))
    c.update(T.TUNED.get((name + "3", C), {}))
    c.update(CFG.get((name + "3", C), {}))
    return c["BT"], c["warps"], c["min_tok"], c["target"]


def ksx3(x0, st0, w, av, bv, gamma, beta, d, eps, br, want_h2):
    B, H, W, C = x0.shape
    T._chk(x0)
    N = B * H * W
    BT, warps, mt, tgt = _cfg("ksx", "ks_fwd", C)
    CH, TPC, NT = T._grid(B, H * W, BT, mt, tgt)
    dev = x0.device
    x1 = torch.empty_like(x0)
    st1 = torch.empty((2, N), dtype=torch.float32, device=dev)
    h2 = torch.empty((B, H, W, C), dtype=br, device=dev) if want_h2 else None
    ksx3_k(B * CH, warps, x0, st0, w, av, bv, gamma if want_h2 else None, beta if want_h2 else None, x1, h2, st1,
           H, W, N, TPC, CH, NT, int(d), float(eps), C, BT, C // 3, bool(want_h2))
    return x1, st1, h2


def rsx3(x, eps):
    B, H, W, C = x.shape
    HW, N = H * W, B * H * W
    BT, warps, mt, tgt = _cfg("rsx", "epi_fwd", C)
    CH, TPC, NT = T._grid(B, HW, BT, mt, tgt)
    st = torch.empty((2, N), dtype=torch.float32, device=x.device)
    part = torch.empty((B, CH, C), dtype=torch.float32, device=x.device)
    rsx3_k(B * CH, warps, x, st, part, HW, N, TPC, CH, NT, float(eps), C, BT, C // 3)
    return st, part.sum(1)


def _stream_ok(C, x):
    return thirds_ok(C) and x.dtype == torch.bfloat16 and x.is_cuda


# ---- LayerNorm backward on exact sub-tiles (triton_ops5t.lnb_k and the residual-free triton_ops2.epi_bwd2_k) ---------

@_kernel
def lnb3_k(gd_ptr, gh_ptr, x2_ptr, st_ptr, gamma_sp, gm_sp, g_ptr, part_ptr,
           HW, NTOK, TPC, CH, NT,
           C: tl.constexpr, BT: tl.constexpr, BC: tl.constexpr, HAS_GM: tl.constexpr, NP: tl.constexpr):
    """G = Gd + LayerNorm-backward(gh [+ gm]) at x2. Partial rows: 0 d/dgamma, 1 d/dbeta, [2 sum of G as stored]."""
    pid = tl.program_id(0)
    b = pid // CH
    t0 = (pid % CH) * TPC
    t1 = tl.minimum(t0 + TPC, HW)
    ca = tl.arange(0, BC)
    cb = ca + BC
    cc = ca + 2 * BC
    gama = tl.zeros([BC], dtype=tl.float32)
    gamb = tl.zeros([BC], dtype=tl.float32)
    gamc = tl.zeros([BC], dtype=tl.float32)
    beta = tl.zeros([BC], dtype=tl.float32)
    betb = tl.zeros([BC], dtype=tl.float32)
    betc = tl.zeros([BC], dtype=tl.float32)
    sga = tl.zeros([BC], dtype=tl.float32)
    sgb = tl.zeros([BC], dtype=tl.float32)
    sgc = tl.zeros([BC], dtype=tl.float32)
    gma = tl.load(gamma_sp + ca)
    gmb = tl.load(gamma_sp + cb)
    gmc = tl.load(gamma_sp + cc)
    if HAS_GM:
        fma = tl.load(gm_sp + b * C + ca)
        fmb = tl.load(gm_sp + b * C + cb)
        fmc = tl.load(gm_sp + b * C + cc)
    for i in range(NT):
        tok = t0 + i * BT + tl.arange(0, BT)
        tmask = tok < t1
        vm = tl.broadcast_to(tmask[:, None], (BT, BC))
        n = b * HW + tok
        off = (n * C)[:, None]
        mean = tl.load(st_ptr + n, mask=tmask, other=0.0)
        rstd = tl.load(st_ptr + NTOK + n, mask=tmask, other=0.0)
        Ga = tl.load(gd_ptr + off + ca[None, :], mask=vm, other=0.0).to(tl.float32)
        Gb = tl.load(gd_ptr + off + cb[None, :], mask=vm, other=0.0).to(tl.float32)
        Gc = tl.load(gd_ptr + off + cc[None, :], mask=vm, other=0.0).to(tl.float32)
        xa = (tl.load(x2_ptr + off + ca[None, :], mask=vm, other=0.0).to(tl.float32) - mean[:, None]) * rstd[:, None]
        xb = (tl.load(x2_ptr + off + cb[None, :], mask=vm, other=0.0).to(tl.float32) - mean[:, None]) * rstd[:, None]
        xc = (tl.load(x2_ptr + off + cc[None, :], mask=vm, other=0.0).to(tl.float32) - mean[:, None]) * rstd[:, None]
        ha = tl.load(gh_ptr + off + ca[None, :], mask=vm, other=0.0).to(tl.float32)
        hb = tl.load(gh_ptr + off + cb[None, :], mask=vm, other=0.0).to(tl.float32)
        hc = tl.load(gh_ptr + off + cc[None, :], mask=vm, other=0.0).to(tl.float32)
        if HAS_GM:
            ha = tl.where(vm, ha + fma[None, :], 0.0)
            hb = tl.where(vm, hb + fmb[None, :], 0.0)
            hc = tl.where(vm, hc + fmc[None, :], 0.0)
        gama += tl.sum(ha * xa, axis=0)
        gamb += tl.sum(hb * xb, axis=0)
        gamc += tl.sum(hc * xc, axis=0)
        beta += tl.sum(ha, axis=0)
        betb += tl.sum(hb, axis=0)
        betc += tl.sum(hc, axis=0)
        aa = ha * gma[None, :]
        ab = hb * gmb[None, :]
        ac = hc * gmc[None, :]
        m1 = (tl.sum(aa, axis=1) + tl.sum(ab, axis=1) + tl.sum(ac, axis=1)) * (1.0 / C)
        m2 = (tl.sum(aa * xa, axis=1) + tl.sum(ab * xb, axis=1) + tl.sum(ac * xc, axis=1)) * (1.0 / C)
        oa = (Ga + rstd[:, None] * (aa - m1[:, None] - xa * m2[:, None])).to(tl.bfloat16)
        ob = (Gb + rstd[:, None] * (ab - m1[:, None] - xb * m2[:, None])).to(tl.bfloat16)
        oc = (Gc + rstd[:, None] * (ac - m1[:, None] - xc * m2[:, None])).to(tl.bfloat16)
        tl.store(g_ptr + off + ca[None, :], oa, mask=vm)
        tl.store(g_ptr + off + cb[None, :], ob, mask=vm)
        tl.store(g_ptr + off + cc[None, :], oc, mask=vm)
        if NP == 3:
            sga += tl.sum(tl.where(vm, oa.to(tl.float32), 0.0), axis=0)
            sgb += tl.sum(tl.where(vm, ob.to(tl.float32), 0.0), axis=0)
            sgc += tl.sum(tl.where(vm, oc.to(tl.float32), 0.0), axis=0)
    pp = part_ptr + pid * NP * C
    tl.store(pp + ca, gama)
    tl.store(pp + cb, gamb)
    tl.store(pp + cc, gamc)
    tl.store(pp + C + ca, beta)
    tl.store(pp + C + cb, betb)
    tl.store(pp + C + cc, betc)
    if NP == 3:
        tl.store(pp + 2 * C + ca, sga)
        tl.store(pp + 2 * C + cb, sgb)
        tl.store(pp + 2 * C + cc, sgc)


def lnb3(Gd, gh, x2, st, gamma, gm):
    """triton_ops5t.lnb: -> (G, d/dgamma (C,), d/dbeta (C,), per-sample sum of G (B, C))."""
    B, H, W, C = x2.shape
    HW, N = H * W, B * H * W
    name = "lnb" if (("lnb", C) in T.TUNED or ("lnb", C) in T.TUNE) else (
        "epi_bwd2" if (("epi_bwd2", C) in T.TUNED or ("epi_bwd2", C) in T.TUNE) else "epi_bwd")
    BT, _, warps, mt, tgt = T._row_cfg(name, C, True)
    c = dict(BT=BT, warps=warps, min_tok=mt, target=tgt)
    c.update(CFG.get(("lnb3", C), {}))
    CH, TPC, NT = T._grid(B, HW, c["BT"], c["min_tok"], c["target"], True)
    Gout = torch.empty_like(x2)
    part = torch.empty((B, CH, 3, C), dtype=torch.float32, device=x2.device)
    lnb3_k(B * CH, c["warps"], Gd, gh, x2, st, gamma, gm, Gout, part, HW, N, TPC, CH, NT, C, c["BT"], C // 3, gm is not None, 3)
    ps = part.sum(1)
    pc = ps.sum(0)
    return Gout, pc[0], pc[1], ps[:, 2]


def ln_bwd3(Gd, gh, x, st, gamma, br):
    """triton_ops2.ln_bwd: -> (G, d/dgamma, d/dbeta)."""
    B, H, W, C = x.shape
    HW, N = H * W, B * H * W
    from . import triton_ops2 as O2
    BT, _, warps, mt, tgt = T._row_cfg(O2._cfg_name("ln_bwd", "epi_bwd", C), C, True)
    c = dict(BT=BT, warps=warps, min_tok=mt, target=tgt)
    c.update(CFG.get(("ln_bwd3", C), {}))
    CH, TPC, NT = T._grid(B, HW, c["BT"], c["min_tok"], c["target"], True)
    G = torch.empty_like(x)
    part = torch.empty((B * CH, 2, C), dtype=torch.float32, device=x.device)
    lnb3_k(B * CH, c["warps"], Gd, gh, x, st, gamma, None, G, part, HW, N, TPC, CH, NT, C, c["BT"], C // 3, False, 2)
    p = part.sum(0)
    return G, p[0], p[1]


def _bwd_ok(C, x, Gd, gh):
    return (thirds_ok(C) and x.dtype == torch.bfloat16 and x.is_cuda and Gd is not None and Gd.dtype == torch.bfloat16
            and gh.dtype == torch.bfloat16)


# best settings of the kbench1 sweep on the H100 (batch 256; 384 and 768 keep the ksx entries of the tuning table)
H100_DEFAULTS = {("ksx3", 96): dict(BT=4, warps=1, min_tok=32, target=16384),
                 ("ksx3", 192): dict(BT=4, warps=2, min_tok=32, target=16384)}

if os.environ.get("JENITH_TOK3", os.environ.get("ZK_TOK3", "1")) == "1":
    h100.register("ksx", ksx3, when=lambda C, x: _stream_ok(C, x), owner="h100_tok")
    # rsx3 is NOT registered: measured equal to rsx (bandwidth-bound: 75 us for 154 MB at 56x56)
    # lnb3 / ln_bwd3 are NOT registered by default: measured slower in-model (LayerNorm backward already runs at
    # 2.2-4.3 TB/s, so masked lanes cost nothing and the 3-subtile layout adds layout conversions). JENITH_TOK3_BWD=1 enables.
    if os.environ.get("JENITH_TOK3_BWD", os.environ.get("ZK_TOK3_BWD", "0")) == "1":
        h100.register("lnb", lnb3, when=lambda C, x, Gd, gh: _bwd_ok(C, x, Gd, gh), owner="h100_tok")
        h100.register("ln_bwd", ln_bwd3, when=lambda C, x, Gd, gh: _bwd_ok(C, x, Gd, gh), owner="h100_tok")
