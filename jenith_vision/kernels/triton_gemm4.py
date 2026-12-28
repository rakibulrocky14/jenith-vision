"""Jenith Vision round 3: GEMMs with a fused GLU epilogue for the CASCADE block (bf16 branch only).

The cascade block feeds the gate and the value half of fc1 from two different tensors (b and a), so the fused
GEMMs of triton_gemm.py (one input, z = [gate | value] in one tensor) do not apply and the block ran on
cuBLAS + separate GLU kernels (glu2_fwd / glu2_bwd): zg and zv were written by the GEMMs and read straight back.

    ffn2    v = silu(zg + bg) * (zv + bv),   zg = bf16(b @ Wg^T),  zv = bf16(a @ Wv^T)      (fc1 halves + bias + GLU)
    gvglu2  g_zg, g_zv, d/db = glu_bwd(bf16(g_y @ W2), zg, zv)                              (fc2^T + GLU backward)

Numerics as in triton_gemm.py: products accumulate in fp32, the GEMM result is rounded to bf16 exactly where
cuBLAS would round it and the epilogue continues from the rounded value (same formulas as glu2_fwd_k / glu2_bwd_k),
so the only difference from the cuBLAS path is the summation order inside the GEMM.

Tuned-file keys: "ffn2|K" (inference, zg / zv not written), "ffn2z|K" (training), "gvglu2|K"; used only where the
entry says "use": true (stored in `kernels/tuned/<gpu>.json` after measuring against cuBLAS + kernel on the same shapes).
"""

import torch
import triton
import triton.language as tl

from . import triton_gemm as G
from . import triton_ops as T


def ffn2_k(a_ptr, b_ptr, w_ptr, b_sp, v_ptr, zg_ptr, zv_ptr, NROWS, NTN,
           K: tl.constexpr, M: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
           SAVE_Z: tl.constexpr):
    """a (N, K) value input, b (N, K) gate input, bf16; w = W1^T contiguous (K, 2M) bf16, columns [gate | value];
    b_sp (2M,) fp32 [gate; value]; v, zg, zv (N, M)."""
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
    if SAVE_Z:
        tl.store(zg_ptr + zo, zA, mask=om)
        tl.store(zv_ptr + zo, zB, mask=om)
    za = zA.to(tl.float32) + tl.load(b_sp + rn, mask=mn, other=0.0)[None, :]
    zb = zB.to(tl.float32) + tl.load(b_sp + M + rn, mask=mn, other=0.0)[None, :]
    tl.store(v_ptr + zo, za * tl.sigmoid(za) * zb, mask=om)


def gvglu2_k(gy_ptr, w_ptr, zg_ptr, zv_ptr, b_sp, gzg_ptr, gzv_ptr, part_ptr, NROWS, NTN,
             K: tl.constexpr, M: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """gy (N, K) bf16; w = W2 (K, M) bf16 [nn.Linear(M, K).weight]; zg, zv (N, M) bf16; b_sp (2M,) fp32.
    g_zg, g_zv (N, M); part (programs, 2, BN): column sums of g_zg / g_zv over the program's rows."""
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
    g = acc.to(tl.bfloat16).to(tl.float32)          # g_v, rounded where cuBLAS would round it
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


_ffn2 = triton.jit(ffn2_k, do_not_specialize=["NROWS", "NTN", "b_sp"])
_gvglu2 = triton.jit(gvglu2_k, do_not_specialize=["NROWS", "NTN", "b_sp"])


def use(name, K, br, like):
    """Whether the fused cascade GEMM `name` ("ffn2", "ffn2z", "gvglu2") runs for width K."""
    return G.use(name, K, br, like)


def ffn2(a, b, Wt, b1, save_z=False, cfg=None):
    """a, b (N, K) bf16, Wt = W1^T (K, 2M) bf16 contiguous, b1 (2M,) fp32 -> (v, zg, zv) (N, M) bf16
    (zg = zv = None unless save_z)."""
    N, K = a.shape
    M = Wt.shape[1] // 2
    cfg = cfg or G.cfg_for("ffn2z" if save_z else "ffn2", K)
    BM, BN, BK = cfg["BM"], cfg["BN"], cfg["BK"]
    NTN = -(-M // BN)
    grid = (-(-N // BM)) * NTN
    v = torch.empty((N, M), dtype=a.dtype, device=a.device)
    zg = torch.empty((N, M), dtype=a.dtype, device=a.device) if save_z else None
    zv = torch.empty((N, M), dtype=a.dtype, device=a.device) if save_z else None
    key = ("ffn2", K, M, BM, BN, BK, cfg["warps"], cfg["stages"], bool(save_z))
    G._launch(_ffn2, "ffn2", key, grid, cfg, (a, b, Wt, b1, v, zg, zv, N, NTN, K, M, BM, BN, BK, bool(save_z)))
    return v, zg, zv


def gvglu2(gy, W2b, zg, zv, b1, cfg=None):
    """gy (N, K) bf16, W2b (K, M) bf16 contiguous, zg, zv (N, M) bf16, b1 (2M,) fp32
    -> (g_zg, g_zv (N, M) bf16, d/db1 (2M,) fp32)."""
    N, K = gy.shape
    M = W2b.shape[1]
    cfg = cfg or G.cfg_for("gvglu2", K)
    BM, BN, BK = cfg["BM"], cfg["BN"], cfg["BK"]
    NTN = -(-M // BN)
    PM = -(-N // BM)
    gzg = torch.empty((N, M), dtype=gy.dtype, device=gy.device)
    gzv = torch.empty((N, M), dtype=gy.dtype, device=gy.device)
    part = torch.empty((PM, NTN, 2, BN), dtype=torch.float32, device=gy.device)
    key = ("gvglu2", K, M, BM, BN, BK, cfg["warps"], cfg["stages"])
    G._launch(_gvglu2, "gvglu2", key, PM * NTN, cfg, (gy, W2b, zg, zv, b1, gzg, gzv, part, N, NTN, K, M, BM, BN, BK))
    p = part.sum(0)                                  # (NTN, 2, BN)
    gb = p.permute(1, 0, 2).reshape(2, NTN * BN)[:, :M].reshape(2 * M)
    return gzg, gzv, gb


# ---- round 4: plain GEMM (no epilogue) for the products that still went to cuBLAS ----------------------------
# On the RTX 5070 the tl.dot kernels above run tall bf16 products at 58-67 TFLOP/s where cuBLAS reaches 35-50, so
# the remaining forward / input-gradient products (fc2, g_h2 = g_z W1, the cascade's g_a / g_b) can use one too.
#     out (N, M) = bf16(a (N, K) @ w (K, M)),  w any 2-D view (strides SK, SN): W^T views need no copy.

def mm_k(a_ptr, w_ptr, o_ptr, NROWS, NTN, SK, SN,
         K: tl.constexpr, M: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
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
        a = tl.load(a_ptr + (rm * K)[:, None] + rk[None, :], mask=mm[:, None] & mk[None, :], other=0.0)
        w = tl.load(w_ptr + (rk * SK)[:, None] + (rn * SN)[None, :], mask=mk[:, None] & mn[None, :], other=0.0)
        acc = tl.dot(a, w, acc)
    tl.store(o_ptr + (rm * M)[:, None] + rn[None, :], acc, mask=mm[:, None] & mn[None, :])


_mm_jit = triton.jit(mm_k, do_not_specialize=["NROWS", "NTN", "SK", "SN"])


def mm_key(K, M):
    """Tuned-file width of a plain product with contraction K and output width M ("mm|<K * 100000 + M>")."""
    return K * 100000 + M


def mm(a, w, cfg=None):
    """a (N, K) bf16 contiguous, w (K, M) bf16 (any strides) -> bf16 (N, M)."""
    N, K = a.shape
    M = w.shape[1]
    cfg = cfg or G.cfg_for("mm", mm_key(K, M))
    BM, BN, BK = cfg["BM"], cfg["BN"], cfg["BK"]
    NTN = -(-M // BN)
    out = torch.empty((N, M), dtype=a.dtype, device=a.device)
    key = ("mm", K, M, BM, BN, BK, cfg["warps"], cfg["stages"])
    G._launch(_mm_jit, "mm", key, (-(-N // BM)) * NTN, cfg,
              (a, w, out, N, NTN, w.stride(0), w.stride(1), K, M, BM, BN, BK))
    return out


def mm_use(a, w):
    """Tall bf16 product with a tuned, enabled entry (CUDA only)."""
    return (G.ENABLED and a.dtype == torch.bfloat16 and a.is_cuda and a.ndim == 2 and a.shape[0] >= 2048
            and a.is_contiguous() and w.dtype == torch.bfloat16
            and bool(G.cfg_for("mm", mm_key(a.shape[1], w.shape[1])).get("use", False)))


# ---- round 4: weight-gradient product  out (K1, K2) = a^T b,  a (N, K1), b (N, K2), both tall bf16 ----------------
# The contraction runs over the N rows. A program owns one (BM x BN) tile of the output and one of P row chunks and
# writes an fp32 partial; the P partials are summed afterwards (P small: the partials are a few MB).

def wg_k(a_ptr, b_ptr, part_ptr, NROWS, RPP, NTM, NTN, NIT,
         K1: tl.constexpr, K2: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    pr = pid // (NTM * NTN)
    pt = pid % (NTM * NTN)
    pm = pt // NTN
    pn = pt % NTN
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    mm = rm < K1
    mn = rn < K2
    r0 = pr * RPP
    r1 = tl.minimum(r0 + RPP, NROWS)
    acc = tl.zeros([BM, BN], dtype=tl.float32)
    for i in range(NIT):
        rk = r0 + i * BK + tl.arange(0, BK)
        mk = rk < r1
        at = tl.load(a_ptr + rm[:, None] + (rk * K1)[None, :], mask=mm[:, None] & mk[None, :], other=0.0)   # a^T tile
        bt = tl.load(b_ptr + (rk * K2)[:, None] + rn[None, :], mask=mk[:, None] & mn[None, :], other=0.0)
        acc = tl.dot(at, bt, acc)
    tl.store(part_ptr + (pr * K1 + rm)[:, None] * K2 + rn[None, :], acc, mask=mm[:, None] & mn[None, :])


_wg_jit = triton.jit(wg_k, do_not_specialize=["NROWS", "RPP", "NTM", "NTN", "NIT"])
WG_DEFAULT = dict(BM=64, BN=64, BK=64, warps=4, stages=3, P=8)


def wg_cfg(K1, K2):
    c = dict(WG_DEFAULT)
    c.update(T.TUNED.get(("wg", mm_key(K1, K2)), {}))
    c.update(G.TUNE.get(("wg", mm_key(K1, K2)), {}))
    return c


def wg(a, b, cfg=None):
    """a (N, K1), b (N, K2) bf16 contiguous -> fp32 (K1, K2) = a^T b."""
    N, K1 = a.shape
    K2 = b.shape[1]
    cfg = cfg or wg_cfg(K1, K2)
    BM, BN, BK, P = cfg["BM"], cfg["BN"], cfg["BK"], cfg["P"]
    P = max(1, min(P, N // BK))
    RPP = -(-N // P)
    NIT = -(-RPP // BK)
    NTM, NTN = -(-K1 // BM), -(-K2 // BN)
    part = torch.empty((P, K1, K2), dtype=torch.float32, device=a.device)
    key = ("wg", K1, K2, BM, BN, BK, cfg["warps"], cfg["stages"])
    G._launch(_wg_jit, "wg", key, P * NTM * NTN, cfg, (a, b, part, N, RPP, NTM, NTN, NIT, K1, K2, BM, BN, BK))
    return part.sum(0) if P > 1 else part[0]


def wg_use(at, b):
    """`at` is the transposed view a.t() of a contiguous tall bf16 (N, K1) tensor (how the fused paths call _mm for
    a weight gradient); a tuned, enabled entry must exist."""
    return (G.ENABLED and at.dtype == torch.bfloat16 and at.is_cuda and at.ndim == 2 and at.shape[1] >= 2048
            and at.shape[1] == b.shape[0] and at.stride(0) == 1 and at.stride(1) == at.shape[0]
            and b.dtype == torch.bfloat16 and b.is_contiguous()
            and bool(wg_cfg(at.shape[0], b.shape[1]).get("use", False)))
