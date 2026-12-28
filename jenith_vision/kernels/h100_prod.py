"""Hopper (sm_90) & Blackwell (sm_100) TMA + WGMMA persistent fused product kernels for Jenith Vision.

Targets every product in Jenith Vision V3.4 (inference and training):
  * Inference: f1x, f2x, ffn2
  * Training : ffn1r, ffn2r, f2t, gvglu_r, gvglu2_r, wg (split-K weight-gradient)

Key Hopper optimizations over rounds 2-5 Triton GEMMs:
  1. Host-side Hopper TMA TensorDescriptors (zero per-launch device allocation, 100% CUDA-graph safe,
     zero software K-loop masks, 128B-swizzled async bulk transfers into SMEM).
  2. WGMMA-friendly tiles (BM=128/256, BN=64/128/256, BK=64, num_warps=4/8, num_stages=3..5).
  3. L2-cache-friendly tile swizzling (GROUP_SIZE_M=8) so weights stay resident in L2 across M tiles.
  4. Two-phase sequential WGMMA for dual-input cascade `ffn2` / `ffn2r` (`b @ Wg^T` then `a @ Wv^T`):
     halves live accumulator registers and SMEM staging pressure so BOTH dots run at full WGMMA speed!
  5. Persistent zero-atomic bias-gradient reduction for `gvglu_r` / `gvglu2_r`:
     132 persistent CTAs accumulate `d/db1` in registers across all their M-tiles, shrinking the partial
     buffer from ~10 MB (thousands of CTAs) to ~135 KB (132 CTAs) with bit-deterministic reduction!
  6. Split-K TMA+WGMMA `wg` (`a^T @ b` via native transposed SMEM descriptor `tl.dot(tl.trans(a), b)`)
     saturating all 132 H100 SMs on tall-K weight-gradient GEMMs.

All kernels maintain exact fp32 accumulation and identical bf16 rounding boundaries to the originals.
"""
import os

import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

from . import hb_ext

BF = torch.bfloat16
NUM_SMS = hb_ext.num_sms()

# ============================================================================
# Helper: TMA alignment check (inner stride * element_size must be multiple of 16B)
# ============================================================================

def _tma_ok(*tensors):
    for t in tensors:
        if t is None:
            continue
        if not t.is_cuda or t.dtype != BF or not t.is_contiguous():
            return False
        if (t.shape[-1] * 2) % 16 != 0:
            return False
    return True


def _tma_2d(t, block_m, block_n):
    return TensorDescriptor.from_tensor(t, block_shape=[block_m, block_n])


# ============================================================================
# 1. F2X / F2T: o = bf16(x + v @ Wt + [r] * b)  (Hopper TMA + WGMMA + L2 swizzle)
# ============================================================================

@triton.jit
def _f2_tma_k(
    v_desc, w_desc, x_ptr, b_sp, r_sp, o_ptr,
    NROWS, HW,
    K: tl.constexpr, M: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    GROUP_M: tl.constexpr, HAS_R: tl.constexpr, WARP_SPEC: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(NROWS, BM)
    num_pid_n = tl.cdiv(M, BN)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
    pm = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pn = (pid % num_pid_in_group) // group_size_m

    m0 = pm * BM
    n0 = pn * BN
    acc = tl.zeros([BM, BN], dtype=tl.float32)
    for k0 in tl.range(0, K, BK, warp_specialize=WARP_SPEC):
        a = v_desc.load([m0, k0])
        w = w_desc.load([k0, n0])
        acc = tl.dot(a, w, acc)

    rm = m0 + tl.arange(0, BM)
    rn = n0 + tl.arange(0, BN)
    mm = rm < NROWS
    mn = rn < M
    om = mm[:, None] & mn[None, :]
    oo = (rm.to(tl.int64) * M)[:, None] + rn[None, :]
    bias = tl.load(b_sp + rn, mask=mn, other=0.0)[None, :]
    if HAS_R:
        r = tl.load(r_sp + rm // HW, mask=mm, other=0.0)[:, None]
        acc = acc + r * bias
    else:
        acc = acc + bias
    xv = tl.load(x_ptr + oo, mask=om, other=0.0).to(tl.float32)
    tl.store(o_ptr + oo, (xv + acc).to(tl.bfloat16), mask=om)


# ============================================================================
# 2. FFN2 / FFN2R: two-phase sequential WGMMA + TMA (b @ Wg^T, then a @ Wv^T + GLU)
#    Note: Wg_t = Wt[:, :M].contiguous() or 2D strided TMA on Wt (K, 2M) ->
#    actually Wt has shape (K, 2M), so cols [0..M) and [M..2M) are directly addressable
#    in ONE TMA descriptor w_desc([K, 2M]) via offset n0 and n0 + M!
#    Check: M is 576 or 1536 (multiples of 64!), so n0 + M is ALWAYS 128B aligned!
# ============================================================================

@triton.jit
def _ffn2_seq_tma_k(
    a_desc, b_desc, w_desc, b_sp, r_sp, v_ptr, zg_ptr, zv_ptr,
    NROWS, HW,
    K: tl.constexpr, M: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    GROUP_M: tl.constexpr, SAVE_Z: tl.constexpr, HAS_R: tl.constexpr,
    WARP_SPEC: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(NROWS, BM)
    num_pid_n = tl.cdiv(M, BN)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
    pm = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pn = (pid % num_pid_in_group) // group_size_m

    m0 = pm * BM
    n0 = pn * BN

    # Phase 1: gate product zA = bf16(b @ Wg^T) — full WGMMA pipeline!
    accA = tl.zeros([BM, BN], dtype=tl.float32)
    for k0 in tl.range(0, K, BK, warp_specialize=WARP_SPEC):
        xb = b_desc.load([m0, k0])
        wA = w_desc.load([k0, n0])
        accA = tl.dot(xb, wA, accA)
    zA = accA.to(tl.bfloat16)

    # Phase 2: value product zB = bf16(a @ Wv^T) — full WGMMA pipeline!
    accB = tl.zeros([BM, BN], dtype=tl.float32)
    for k0 in tl.range(0, K, BK, warp_specialize=WARP_SPEC):
        xa = a_desc.load([m0, k0])
        wB = w_desc.load([k0, n0 + M])
        accB = tl.dot(xa, wB, accB)
    zB = accB.to(tl.bfloat16)

    rm = m0 + tl.arange(0, BM)
    rn = n0 + tl.arange(0, BN)
    mm = rm < NROWS
    mn = rn < M
    om = mm[:, None] & mn[None, :]
    zo = (rm.to(tl.int64) * M)[:, None] + rn[None, :]
    if SAVE_Z:
        tl.store(zg_ptr + zo, zA, mask=om)
        tl.store(zv_ptr + zo, zB, mask=om)
    za = zA.to(tl.float32) + tl.load(b_sp + rn, mask=mn, other=0.0)[None, :]
    zb = zB.to(tl.float32) + tl.load(b_sp + M + rn, mask=mn, other=0.0)[None, :]
    v = za * tl.sigmoid(za) * zb
    if HAS_R:
        v = v * tl.load(r_sp + rm // HW, mask=mm, other=0.0)[:, None]
    tl.store(v_ptr + zo, v.to(tl.bfloat16), mask=om)


@triton.jit
def _ffn2_half_tma_k(
    a_desc, w_desc, zg_ptr, b_sp, r_sp, v_ptr, zv_ptr,
    NROWS, HW,
    K: tl.constexpr, M: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    GROUP_M: tl.constexpr, SAVE_ZV: tl.constexpr, HAS_R: tl.constexpr,
):
    """Second half of Split-cuBLAS+TMA ffn2/ffn2r: ONLY ONE WGMMA accumulator (accB = a @ Wv),
    loads cuBLAS-computed zg in the epilogue, computes v = [r*] silu(zg+bA)*(zv+bB)."""
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(NROWS, BM)
    num_pid_n = tl.cdiv(M, BN)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
    pm = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pn = (pid % num_pid_in_group) // group_size_m

    m0 = pm * BM
    n0 = pn * BN
    accB = tl.zeros([BM, BN], dtype=tl.float32)
    for k0 in range(0, K, BK):
        xa = a_desc.load([m0, k0])
        wB = w_desc.load([k0, n0 + M])
        accB = tl.dot(xa, wB, accB)

    zB = accB.to(tl.bfloat16)
    rm = m0 + tl.arange(0, BM)
    rn = n0 + tl.arange(0, BN)
    mm = rm < NROWS
    mn = rn < M
    om = mm[:, None] & mn[None, :]
    zo = (rm.to(tl.int64) * M)[:, None] + rn[None, :]
    if SAVE_ZV:
        tl.store(zv_ptr + zo, zB, mask=om)
    za = tl.load(zg_ptr + zo, mask=om, other=0.0).to(tl.float32) + tl.load(b_sp + rn, mask=mn, other=0.0)[None, :]
    zb = zB.to(tl.float32) + tl.load(b_sp + M + rn, mask=mn, other=0.0)[None, :]
    v = za * tl.sigmoid(za) * zb
    if HAS_R:
        v = v * tl.load(r_sp + rm // HW, mask=mm, other=0.0)[:, None]
    tl.store(v_ptr + zo, v.to(tl.bfloat16), mask=om)


@triton.jit
def _ffn2_inter_tma_k(
    a_desc, b_desc, w_desc, b_sp, r_sp, v_ptr, zg_ptr, zv_ptr,
    NROWS, HW,
    K: tl.constexpr, M: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    GROUP_M: tl.constexpr, SAVE_Z: tl.constexpr, HAS_R: tl.constexpr,
    WARP_SPEC: tl.constexpr,
):
    """Interleaved alternative for comparison: loads xb, xa, wA, wB in one K loop."""
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(NROWS, BM)
    num_pid_n = tl.cdiv(M, BN)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
    pm = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pn = (pid % num_pid_in_group) // group_size_m

    m0 = pm * BM
    n0 = pn * BN
    accA = tl.zeros([BM, BN], dtype=tl.float32)
    accB = tl.zeros([BM, BN], dtype=tl.float32)
    for k0 in tl.range(0, K, BK, warp_specialize=WARP_SPEC):
        xb = b_desc.load([m0, k0])
        wA = w_desc.load([k0, n0])
        accA = tl.dot(xb, wA, accA)
        xa = a_desc.load([m0, k0])
        wB = w_desc.load([k0, n0 + M])
        accB = tl.dot(xa, wB, accB)

    zA = accA.to(tl.bfloat16)
    zB = accB.to(tl.bfloat16)
    rm = m0 + tl.arange(0, BM)
    rn = n0 + tl.arange(0, BN)
    mm = rm < NROWS
    mn = rn < M
    om = mm[:, None] & mn[None, :]
    zo = (rm.to(tl.int64) * M)[:, None] + rn[None, :]
    if SAVE_Z:
        tl.store(zg_ptr + zo, zA, mask=om)
        tl.store(zv_ptr + zo, zB, mask=om)
    za = zA.to(tl.float32) + tl.load(b_sp + rn, mask=mn, other=0.0)[None, :]
    zb = zB.to(tl.float32) + tl.load(b_sp + M + rn, mask=mn, other=0.0)[None, :]
    v = za * tl.sigmoid(za) * zb
    if HAS_R:
        v = v * tl.load(r_sp + rm // HW, mask=mm, other=0.0)[:, None]
    tl.store(v_ptr + zo, v.to(tl.bfloat16), mask=om)


# ============================================================================
# 3. F1X (inference) and FFN1R (training): shared input h2/x1 -> [wA, wB] + GLU
#    Works for K=96, M=144 (2M=288) and K=192, M=288 (2M=576).
#    Note: n0 + M is ALWAYS a multiple of 16 bytes (144*2=288B, 288*2=576B)!
# ============================================================================

@triton.jit
def _f1x_tma_k(
    a_desc, w_desc, s_sp, b_sp, st_ptr, v_ptr,
    NROWS,
    K: tl.constexpr, M: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    GROUP_M: tl.constexpr, WARP_SPEC: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(NROWS, BM)
    num_pid_n = tl.cdiv(M, BN)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
    pm = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pn = (pid % num_pid_in_group) // group_size_m

    m0 = pm * BM
    n0 = pn * BN
    accA = tl.zeros([BM, BN], dtype=tl.float32)
    accB = tl.zeros([BM, BN], dtype=tl.float32)
    for k0 in tl.range(0, K, BK, warp_specialize=WARP_SPEC):
        a = a_desc.load([m0, k0])
        wA = w_desc.load([k0, n0])
        wB = w_desc.load([k0, n0 + M])
        accA = tl.dot(a, wA, accA)
        accB = tl.dot(a, wB, accB)

    rm = m0 + tl.arange(0, BM)
    rn = n0 + tl.arange(0, BN)
    mm = rm < NROWS
    mn = rn < M
    mu = tl.load(st_ptr + rm, mask=mm, other=0.0)
    rs = tl.load(st_ptr + NROWS + rm, mask=mm, other=0.0)
    sA = tl.load(s_sp + rn, mask=mn, other=0.0)
    sB = tl.load(s_sp + M + rn, mask=mn, other=0.0)
    za = rs[:, None] * (accA - mu[:, None] * sA[None, :]) + tl.load(b_sp + rn, mask=mn, other=0.0)[None, :]
    zb = rs[:, None] * (accB - mu[:, None] * sB[None, :]) + tl.load(b_sp + M + rn, mask=mn, other=0.0)[None, :]
    tl.store(v_ptr + (rm.to(tl.int64) * M)[:, None] + rn[None, :], (za * tl.sigmoid(za) * zb).to(tl.bfloat16),
             mask=mm[:, None] & mn[None, :])


@triton.jit
def _ffn1r_tma_k(
    a_desc, w_desc, b_sp, r_sp, v_ptr, z_ptr,
    NROWS, HW,
    K: tl.constexpr, M: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    GROUP_M: tl.constexpr, HAS_R: tl.constexpr, WARP_SPEC: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(NROWS, BM)
    num_pid_n = tl.cdiv(M, BN)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
    pm = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pn = (pid % num_pid_in_group) // group_size_m

    m0 = pm * BM
    n0 = pn * BN
    accA = tl.zeros([BM, BN], dtype=tl.float32)
    accB = tl.zeros([BM, BN], dtype=tl.float32)
    for k0 in tl.range(0, K, BK, warp_specialize=WARP_SPEC):
        a = a_desc.load([m0, k0])
        wA = w_desc.load([k0, n0])
        wB = w_desc.load([k0, n0 + M])
        accA = tl.dot(a, wA, accA)
        accB = tl.dot(a, wB, accB)

    zA = accA.to(tl.bfloat16)
    zB = accB.to(tl.bfloat16)
    rm = m0 + tl.arange(0, BM)
    rn = n0 + tl.arange(0, BN)
    mm = rm < NROWS
    mn = rn < M
    om = mm[:, None] & mn[None, :]
    zo = (rm.to(tl.int64) * (2 * M))[:, None] + rn[None, :]
    tl.store(z_ptr + zo, zA, mask=om)
    tl.store(z_ptr + zo + M, zB, mask=om)
    za = zA.to(tl.float32) + tl.load(b_sp + rn, mask=mn, other=0.0)[None, :]
    zb = zB.to(tl.float32) + tl.load(b_sp + M + rn, mask=mn, other=0.0)[None, :]
    v = za * tl.sigmoid(za) * zb
    if HAS_R:
        v = v * tl.load(r_sp + rm // HW, mask=mm, other=0.0)[:, None]
    tl.store(v_ptr + (rm.to(tl.int64) * M)[:, None] + rn[None, :], v.to(tl.bfloat16), mask=om)


# ============================================================================
# 4. GVGLU_R & GVGLU2_R: Persistent Hopper TMA + WGMMA with ZERO-ATOMIC in-register db1!
#    Each persistent CTA owns one fixed column tile `pn` and loops over a strided set
#    of row tiles `pm`, accumulating `ba` and `bb` in registers across ALL rows it handles!
#    Writes ONLY `(P_per_col, NTN, 2, BN)` fp32 partials (~135 KB total instead of 10+ MB!).
# ============================================================================

@triton.jit
def _gvglu_persist_tma_k(
    gy_desc, w_desc, zg_ptr, zv_ptr, b_sp, r_sp, gzg_ptr, gzv_ptr, part_ptr,
    NROWS, HW, NTN, PPC,
    K: tl.constexpr, M: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    SPLIT_Z: tl.constexpr, HAS_R: tl.constexpr, WARP_SPEC: tl.constexpr,
):
    """SPLIT_Z=False -> gvglu_r (z/gz packed as (N, 2M)); SPLIT_Z=True -> gvglu2_r (separate zg, zv)."""
    pid = tl.program_id(0)
    pn = pid % NTN
    pc = pid // NTN          # 0 .. PPC-1: chunk index within this column tile
    n0 = pn * BN
    rn = n0 + tl.arange(0, BN)
    mn = rn < M
    ba_bias = tl.load(b_sp + rn, mask=mn, other=0.0)
    bb_bias = tl.load(b_sp + M + rn, mask=mn, other=0.0)

    sum_a = tl.zeros([BN], dtype=tl.float32)
    sum_b = tl.zeros([BN], dtype=tl.float32)

    num_pm = tl.cdiv(NROWS, BM)
    pm_per_cta = tl.cdiv(num_pm, PPC)
    pm_start = pc * pm_per_cta
    pm_end = tl.minimum(pm_start + pm_per_cta, num_pm)

    stride_z = M if SPLIT_Z else (2 * M)

    for pm in range(pm_start, pm_end):
        m0 = pm * BM
        acc = tl.zeros([BM, BN], dtype=tl.float32)
        for k0 in tl.range(0, K, BK, warp_specialize=WARP_SPEC):
            a = gy_desc.load([m0, k0])
            w = w_desc.load([k0, n0])
            acc = tl.dot(a, w, acc)
        g = acc.to(tl.bfloat16).to(tl.float32)
        rm = m0 + tl.arange(0, BM)
        mm = rm < NROWS
        if HAS_R:
            g = g * tl.load(r_sp + rm // HW, mask=mm, other=0.0)[:, None]
        om = mm[:, None] & mn[None, :]
        zo = (rm.to(tl.int64) * stride_z)[:, None] + rn[None, :]
        if SPLIT_Z:
            za = tl.load(zg_ptr + zo, mask=om, other=0.0).to(tl.float32) + ba_bias[None, :]
            zb = tl.load(zv_ptr + zo, mask=om, other=0.0).to(tl.float32) + bb_bias[None, :]
        else:
            za = tl.load(zg_ptr + zo, mask=om, other=0.0).to(tl.float32) + ba_bias[None, :]
            zb = tl.load(zg_ptr + zo + M, mask=om, other=0.0).to(tl.float32) + bb_bias[None, :]
        sg = tl.sigmoid(za)
        gza = tl.where(om, g * zb * (sg * (1.0 + za * (1.0 - sg))), 0.0)
        gzb = tl.where(om, g * (za * sg), 0.0)
        if SPLIT_Z:
            tl.store(gzg_ptr + zo, gza.to(tl.bfloat16), mask=om)
            tl.store(gzv_ptr + zo, gzb.to(tl.bfloat16), mask=om)
        else:
            tl.store(gzg_ptr + zo, gza.to(tl.bfloat16), mask=om)
            tl.store(gzg_ptr + zo + M, gzb.to(tl.bfloat16), mask=om)
        sum_a += tl.sum(gza, axis=0)
        sum_b += tl.sum(gzb, axis=0)

    bn_idx = tl.arange(0, BN)
    base_p = (pc * NTN + pn) * 2 * BN
    tl.store(part_ptr + base_p + bn_idx, sum_a)
    tl.store(part_ptr + base_p + BN + bn_idx, sum_b)


# ============================================================================
# 5. WG (Split-K Hopper TMA + WGMMA): out (K1, K2) fp32 = a^T @ b
#    a: (N, K1) bf16 contiguous, b: (N, K2) bf16 contiguous
#    TMA loads [BK, BM] from a and [BK, BN] from b; WGMMA runs tl.dot(tl.trans(a), b)!
# ============================================================================

@triton.jit
def _wg_tma_k(
    a_desc, b_desc, part_ptr,
    NROWS, RPP, NTM, NTN,
    K1: tl.constexpr, K2: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    WARP_SPEC: tl.constexpr,
):
    pid = tl.program_id(0)
    nt = NTM * NTN
    pr = pid // nt
    pt = pid % nt
    pm = pt // NTN
    pn = pt % NTN

    m0 = pm * BM
    n0 = pn * BN
    r0 = pr * RPP
    r1 = tl.minimum(r0 + RPP, NROWS)

    acc = tl.zeros([BM, BN], dtype=tl.float32)
    for k0 in tl.range(r0, r1, BK, warp_specialize=WARP_SPEC):
        # TMA automatically zero-fills if k0 + BK > NROWS, EXCEPT for interior split boundaries!
        # We ensure RPP is a multiple of BK so every split boundary is exact!
        at = a_desc.load([k0, m0])   # [BK, BM]
        bt = b_desc.load([k0, n0])   # [BK, BN]
        acc = tl.dot(tl.trans(at), bt, acc)

    rm = m0 + tl.arange(0, BM)
    rn = n0 + tl.arange(0, BN)
    mm = rm < K1
    mn = rn < K2
    tl.store(part_ptr + ((pr * K1 + rm).to(tl.int64) * K2)[:, None] + rn[None, :], acc,
             mask=mm[:, None] & mn[None, :])


# ============================================================================
# 6. PLAIN MM (Hopper TMA + WGMMA + L2 swizzle) for benchmarking against cuBLAS
# ============================================================================

@triton.jit
def _mm_tma_k(
    a_desc, w_desc, o_ptr,
    NROWS,
    K: tl.constexpr, M: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    GROUP_M: tl.constexpr, WARP_SPEC: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(NROWS, BM)
    num_pid_n = tl.cdiv(M, BN)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
    pm = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pn = (pid % num_pid_in_group) // group_size_m

    m0 = pm * BM
    n0 = pn * BN
    acc = tl.zeros([BM, BN], dtype=tl.float32)
    for k0 in tl.range(0, K, BK, warp_specialize=WARP_SPEC):
        a = a_desc.load([m0, k0])
        w = w_desc.load([k0, n0])
        acc = tl.dot(a, w, acc)

    rm = m0 + tl.arange(0, BM)
    rn = n0 + tl.arange(0, BN)
    om = (rm < NROWS)[:, None] & (rn < M)[None, :]
    tl.store(o_ptr + (rm.to(tl.int64) * M)[:, None] + rn[None, :], acc.to(tl.bfloat16), mask=om)


# ============================================================================
# Default per-shape Hopper/Blackwell tile configs
# ============================================================================

CFG_F2 = {
    (144, 96):   dict(BM=128, BN=64,  BK=64, warps=4, stages=4, group_m=8, ws=False),
    (288, 192):  dict(BM=128, BN=64,  BK=64, warps=4, stages=4, group_m=8, ws=False),
    (576, 384):  dict(BM=128, BN=128, BK=64, warps=8, stages=4, group_m=8, ws=False),
    (1536, 768): dict(BM=128, BN=128, BK=64, warps=8, stages=4, group_m=8, ws=False),
}
CFG_FFN2 = {
    (384, 576):  dict(BM=128, BN=64,  BK=64, warps=4, stages=4, group_m=8, ws=False, seq=True),
    (768, 1536): dict(BM=128, BN=128, BK=64, warps=8, stages=3, group_m=8, ws=False, seq=False),
}
CFG_F1 = {
    (96, 144):   dict(BM=128, BN=64, BK=64, warps=4, stages=3, group_m=8, ws=False),
    (192, 288):  dict(BM=128, BN=64, BK=64, warps=4, stages=3, group_m=8, ws=False),
}
CFG_GVGLU = {
    (96, 144):   dict(BM=128, BN=64,  BK=64, warps=4, stages=4, ws=False),
    (192, 288):  dict(BM=128, BN=64,  BK=64, warps=4, stages=4, ws=False),
    (384, 576):  dict(BM=128, BN=128, BK=64, warps=8, stages=4, ws=False),
    (768, 1536): dict(BM=128, BN=128, BK=64, warps=8, stages=4, ws=False),
}
CFG_WG = {
    (96, 144):   dict(BM=64,  BN=64,  BK=64, warps=4, stages=4, ws=False, splits=32),
    (144, 96):   dict(BM=64,  BN=64,  BK=64, warps=4, stages=4, ws=False, splits=32),
    (288, 96):   dict(BM=128, BN=128, BK=64, warps=8, stages=4, ws=False, splits=32),
    (192, 288):  dict(BM=64,  BN=64,  BK=64, warps=4, stages=4, ws=False, splits=16),
    (288, 192):  dict(BM=64,  BN=64,  BK=64, warps=4, stages=4, ws=False, splits=16),
    (576, 192):  dict(BM=128, BN=64,  BK=64, warps=4, stages=4, ws=False, splits=16),
    (384, 576):  dict(BM=128, BN=128, BK=64, warps=8, stages=4, ws=False, splits=16),
    (576, 384):  dict(BM=128, BN=128, BK=64, warps=8, stages=4, ws=False, splits=16),
    (768, 1536): dict(BM=128, BN=128, BK=64, warps=8, stages=4, ws=False, splits=4),
    (1536, 768): dict(BM=128, BN=128, BK=64, warps=8, stages=4, ws=False, splits=4),
}


# ============================================================================
# Python wrappers (exact signatures matching triton_ops5 / triton_ops5t / triton_gemm4)
# ============================================================================

def f2x(v, Wt, x, b, out=None, cfg=None):
    N, K = v.shape
    M = Wt.shape[1]
    c = cfg or CFG_F2.get((K, M), dict(BM=128, BN=128, BK=64, warps=8, stages=4, group_m=8, ws=False))
    BM, BN, BK = c["BM"], c["BN"], c["BK"]
    out = x if out is None else out
    grid = (triton.cdiv(N, BM) * triton.cdiv(M, BN),)
    v_desc = _tma_2d(v, BM, BK)
    w_desc = _tma_2d(Wt, BK, BN)
    _f2_tma_k[grid](
        v_desc, w_desc, x, b, None, out,
        N, 1, K, M, BM, BN, BK, c.get("group_m", 8), False, c.get("ws", False),
        num_warps=c["warps"], num_stages=c["stages"],
    )
    return out


def f2t(v, Wt, x, b, r, HW, cfg=None):
    N, K = v.shape
    M = Wt.shape[1]
    c = cfg or CFG_F2.get((K, M), dict(BM=128, BN=128, BK=64, warps=8, stages=4, group_m=8, ws=False))
    BM, BN, BK = c["BM"], c["BN"], c["BK"]
    out = torch.empty_like(x)
    grid = (triton.cdiv(N, BM) * triton.cdiv(M, BN),)
    v_desc = _tma_2d(v, BM, BK)
    w_desc = _tma_2d(Wt, BK, BN)
    _f2_tma_k[grid](
        v_desc, w_desc, x, b, r, out,
        N, HW, K, M, BM, BN, BK, c.get("group_m", 8), r is not None, c.get("ws", False),
        num_warps=c["warps"], num_stages=c["stages"],
    )
    return out


def ffn2(a, b, Wt, b1, save_z=False, cfg=None):
    N, K = a.shape
    M = Wt.shape[1] // 2
    c = cfg or CFG_FFN2.get((K, M), dict(BM=128, BN=128, BK=64, warps=8, stages=4, group_m=8, ws=False, seq=True))
    BM, BN, BK = c["BM"], c["BN"], c["BK"]
    v = torch.empty((N, M), dtype=a.dtype, device=a.device)
    zg = torch.empty((N, M), dtype=a.dtype, device=a.device) if save_z else None
    zv = torch.empty((N, M), dtype=a.dtype, device=a.device) if save_z else None
    grid = (triton.cdiv(N, BM) * triton.cdiv(M, BN),)
    a_desc = _tma_2d(a, BM, BK)
    b_desc = _tma_2d(b, BM, BK)
    w_desc = _tma_2d(Wt, BK, BN)
    kern = _ffn2_seq_tma_k if c.get("seq", True) else _ffn2_inter_tma_k
    kern[grid](
        a_desc, b_desc, w_desc, b1, None, v, zg, zv,
        N, 1, K, M, BM, BN, BK, c.get("group_m", 8), bool(save_z), False, c.get("ws", False),
        num_warps=c["warps"], num_stages=c["stages"],
    )
    return v, zg, zv


def ffn2r(a, b, Wt, b1, r, HW, cfg=None):
    N, K = a.shape
    M = Wt.shape[1] // 2
    c = cfg or CFG_FFN2.get((K, M), dict(BM=128, BN=128, BK=64, warps=8, stages=4, group_m=8, ws=False, seq=True))
    BM, BN, BK = c["BM"], c["BN"], c["BK"]
    v = torch.empty((N, M), dtype=a.dtype, device=a.device)
    zg = torch.empty((N, M), dtype=a.dtype, device=a.device)
    zv = torch.empty((N, M), dtype=a.dtype, device=a.device)
    grid = (triton.cdiv(N, BM) * triton.cdiv(M, BN),)
    a_desc = _tma_2d(a, BM, BK)
    b_desc = _tma_2d(b, BM, BK)
    w_desc = _tma_2d(Wt, BK, BN)
    kern = _ffn2_seq_tma_k if c.get("seq", True) else _ffn2_inter_tma_k
    kern[grid](
        a_desc, b_desc, w_desc, b1, r, v, zg, zv,
        N, HW, K, M, BM, BN, BK, c.get("group_m", 8), True, r is not None, c.get("ws", False),
        num_warps=c["warps"], num_stages=c["stages"],
    )
    return v, zg, zv


def f1x(x1, Wt, s, b, st, cfg=None):
    N, K = x1.shape
    M = Wt.shape[1] // 2
    c = cfg or CFG_F1.get((K, M), dict(BM=128, BN=64, BK=64, warps=4, stages=4, group_m=8, ws=False))
    BM, BN, BK = c["BM"], c["BN"], c["BK"]
    v = torch.empty((N, M), dtype=x1.dtype, device=x1.device)
    grid = (triton.cdiv(N, BM) * triton.cdiv(M, BN),)
    a_desc = _tma_2d(x1, BM, BK)
    w_desc = _tma_2d(Wt, BK, BN)
    _f1x_tma_k[grid](
        a_desc, w_desc, s, b, st, v,
        N, K, M, BM, BN, BK, c.get("group_m", 8), c.get("ws", False),
        num_warps=c["warps"], num_stages=c["stages"],
    )
    return v


def ffn1r(h2, Wt, b1, r, HW, cfg=None):
    N, K = h2.shape
    M = Wt.shape[1] // 2
    c = cfg or CFG_F1.get((K, M), dict(BM=128, BN=64, BK=64, warps=4, stages=4, group_m=8, ws=False))
    BM, BN, BK = c["BM"], c["BN"], c["BK"]
    v = torch.empty((N, M), dtype=h2.dtype, device=h2.device)
    z = torch.empty((N, 2 * M), dtype=h2.dtype, device=h2.device)
    grid = (triton.cdiv(N, BM) * triton.cdiv(M, BN),)
    a_desc = _tma_2d(h2, BM, BK)
    w_desc = _tma_2d(Wt, BK, BN)
    _ffn1r_tma_k[grid](
        a_desc, w_desc, b1, r, v, z,
        N, HW, K, M, BM, BN, BK, c.get("group_m", 8), r is not None, c.get("ws", False),
        num_warps=c["warps"], num_stages=c["stages"],
    )
    return v, z


def _gvglu_common(gy, W2b, zg, zv, b1, r, HW, split_z, cfg=None):
    N, K = gy.shape
    M = W2b.shape[1]
    c = cfg or CFG_GVGLU.get((K, M), dict(BM=128, BN=128, BK=64, warps=8, stages=4, ws=False))
    BM, BN, BK = c["BM"], c["BN"], c["BK"]
    NTN = triton.cdiv(M, BN)
    num_pm = triton.cdiv(N, BM)
    # Choose PPC (persistent CTAs per column tile) to saturate 132 SMs (or 264 for better wave balance)
    target_ctas = c.get("target_ctas", NUM_SMS)
    PPC = max(1, min(num_pm, max(1, target_ctas // NTN)))
    if split_z:
        gzg = torch.empty((N, M), dtype=gy.dtype, device=gy.device)
        gzv = torch.empty((N, M), dtype=gy.dtype, device=gy.device)
    else:
        gzg = torch.empty((N, 2 * M), dtype=gy.dtype, device=gy.device)
        gzv = None
    part = torch.empty((PPC, NTN, 2, BN), dtype=torch.float32, device=gy.device)
    gy_desc = _tma_2d(gy, BM, BK)
    w_desc = _tma_2d(W2b, BK, BN)
    _gvglu_persist_tma_k[(PPC * NTN,)](
        gy_desc, w_desc, zg, zv, b1, r, gzg, gzv, part,
        N, HW, NTN, PPC, K, M, BM, BN, BK,
        bool(split_z), r is not None, c.get("ws", False),
        num_warps=c["warps"], num_stages=c["stages"],
    )
    p = part.sum(0) if PPC > 1 else part[0]     # (NTN, 2, BN)
    gb = p.permute(1, 0, 2).reshape(2, NTN * BN)[:, :M].reshape(2 * M)
    if split_z:
        return gzg, gzv, gb
    return gzg, gb


def gvglu_r(gy, W2b, z, b1, r, HW, cfg=None):
    return _gvglu_common(gy, W2b, z, None, b1, r, HW, split_z=False, cfg=cfg)


def gvglu2_r(gy, W2b, zg, zv, b1, r, HW, cfg=None):
    return _gvglu_common(gy, W2b, zg, zv, b1, r, HW, split_z=True, cfg=cfg)


def wg(a, b, cfg=None):
    """a (N, K1), b (N, K2) bf16 contiguous -> fp32 (K1, K2) = a^T @ b."""
    N, K1 = a.shape
    K2 = b.shape[1]
    c = cfg or CFG_WG.get((K1, K2), dict(BM=128, BN=128, BK=64, warps=8, stages=4, ws=False, splits=8))
    BM, BN, BK = c["BM"], c["BN"], c["BK"]
    NTM = triton.cdiv(K1, BM)
    NTN = triton.cdiv(K2, BN)
    splits = c.get("splits", max(1, NUM_SMS // max(1, NTM * NTN)))
    # Ensure RPP is an exact multiple of BK so TMA never overlaps across split boundaries!
    n_k_tiles = triton.cdiv(N, BK)
    P = max(1, min(splits, n_k_tiles))
    RPP = triton.cdiv(n_k_tiles, P) * BK
    P = triton.cdiv(N, RPP)
    part = torch.empty((P, K1, K2), dtype=torch.float32, device=a.device)
    a_desc = _tma_2d(a, BK, BM)
    b_desc = _tma_2d(b, BK, BN)
    _wg_tma_k[(P * NTM * NTN,)](
        a_desc, b_desc, part,
        N, RPP, NTM, NTN, K1, K2, BM, BN, BK, c.get("ws", False),
        num_warps=c["warps"], num_stages=c["stages"],
    )
    return part.sum(0) if P > 1 else part[0]


def ffn2_split(a, b, Wt, b1, save_z=False, cfg=None):
    """Hybrid cuBLAS (zg = b @ Wg) + 1-acc Hopper TMA+WGMMA (a @ Wv + glu(zg))."""
    N, K = a.shape
    M = Wt.shape[1] // 2
    c = cfg or dict(BM=256, BN=128, BK=64, warps=8, stages=3, group_m=8)
    BM, BN, BK = c["BM"], c["BN"], c["BK"]
    zg = torch.mm(b, Wt[:, :M])
    v = torch.empty((N, M), dtype=a.dtype, device=a.device)
    zv = torch.empty((N, M), dtype=a.dtype, device=a.device) if save_z else None
    grid = (triton.cdiv(N, BM) * triton.cdiv(M, BN),)
    a_desc = _tma_2d(a, BM, BK)
    w_desc = _tma_2d(Wt, BK, BN)
    _ffn2_half_tma_k[grid](
        a_desc, w_desc, zg, b1, None, v, zv,
        N, 1, K, M, BM, BN, BK, c.get("group_m", 8), bool(save_z), False,
        num_warps=c["warps"], num_stages=c["stages"],
    )
    return v, (zg if save_z else None), zv


def ffn2r_split(a, b, Wt, b1, r, HW, cfg=None):
    """Training hybrid cuBLAS (zg = b @ Wg) + 1-acc Hopper TMA+WGMMA (zv = a @ Wv; v = r*glu(zg,zv))."""
    N, K = a.shape
    M = Wt.shape[1] // 2
    c = cfg or dict(BM=128, BN=128, BK=64, warps=8, stages=4, group_m=8)
    BM, BN, BK = c["BM"], c["BN"], c["BK"]
    zg = torch.mm(b, Wt[:, :M])
    v = torch.empty((N, M), dtype=a.dtype, device=a.device)
    zv = torch.empty((N, M), dtype=a.dtype, device=a.device)
    grid = (triton.cdiv(N, BM) * triton.cdiv(M, BN),)
    a_desc = _tma_2d(a, BM, BK)
    w_desc = _tma_2d(Wt, BK, BN)
    _ffn2_half_tma_k[grid](
        a_desc, w_desc, zg, b1, r, v, zv,
        N, HW, K, M, BM, BN, BK, c.get("group_m", 8), True, r is not None,
        num_warps=c["warps"], num_stages=c["stages"],
    )
    return v, zg, zv


def mm_tma(a, w, cfg=None):
    """Plain bf16 GEMM a (N, K) @ w (K, M) -> (N, M) bf16 (both contiguous)."""
    N, K = a.shape
    M = w.shape[1]
    c = cfg or dict(BM=128, BN=128, BK=64, warps=8, stages=4, group_m=8, ws=False)
    BM, BN, BK = c["BM"], c["BN"], c["BK"]
    out = torch.empty((N, M), dtype=a.dtype, device=a.device)
    grid = (triton.cdiv(N, BM) * triton.cdiv(M, BN),)
    a_desc = _tma_2d(a, BM, BK)
    w_desc = _tma_2d(w, BK, BN)
    _mm_tma_k[grid](
        a_desc, w_desc, out, N, K, M, BM, BN, BK, c.get("group_m", 8), c.get("ws", False),
        num_warps=c["warps"], num_stages=c["stages"],
    )
    return out


# ============================================================================
# Registry hookup (N1 proven microbench winners only; guarded for bf16/sm_90)
# ============================================================================

def _register_winners():
    from . import h100 as _H
    from . import triton_ops5 as O5
    from . import triton_ops5t as O5T

    try:
        from . import h100_lt as _LT
    except Exception:  # noqa: BLE001
        _LT = None

    def _lt_ok():
        return _LT is not None and _LT._load_ext() is not None

    if not hb_ext.is_hopper_or_newer():
        return

    is_bw = hb_ext.is_blackwell()
    use_gvglu_lt = os.environ.get("JENITH_GVGLU_LT", os.environ.get("ZK_GVGLU_LT", "1")) == "1"
    use_f2t_lt = os.environ.get("JENITH_F2T_LT", os.environ.get("ZK_F2T_LT", "1")) == "1"

    # 1. ffn1r (train S1/S2): Blackwell -> cuBLAS + uint4 SwiGLU; Hopper -> TMA for w96, cuBLAS+uint4 for wider
    def _ffn1r_reg(h2, Wt, b1, r, HW):
        if h2.dtype == torch.bfloat16 and h2.is_contiguous() and Wt.is_contiguous():
            K, M = h2.shape[1], Wt.shape[1] // 2
            if _lt_ok() and (is_bw or (K, M) not in ((96, 144), (192, 288))):
                return _LT.ffn1r_lt(h2, Wt, b1, r, HW)
            return ffn1r(h2, Wt, b1, r, HW)
        return O5T.ffn1r(h2, Wt, b1, r, HW)

    _H.register(
        "ffn1r", _ffn1r_reg,
        when=lambda K, M, N: (K % 8 == 0) and (M % 8 == 0) and (is_bw or N >= 16384),
        owner="hb_prod",
    )

    # 2. f1x (infer S1 on H100 where TMA won) + ffn1_h2_infer (Blackwell S0/S1: 1.5-2.33x faster than TMA!)
    def _f1x_reg(x1, Wt, s, b, st):
        if x1.dtype == torch.bfloat16 and x1.is_contiguous() and Wt.is_contiguous():
            return f1x(x1, Wt, s, b, st)
        return O5.f1x(x1, Wt, s, b, st)

    if not is_bw:
        _H.register(
            "f1x", _f1x_reg,
            when=lambda K, M, N: (K, M) == (192, 288) and N >= 65536,
            owner="hb_prod",
        )
    else:
        _H.register(
            "ffn1_h2_infer", _LT.ffn1_h2_lt,
            when=lambda K, M, N: _lt_ok() and (K % 8 == 0) and (M % 8 == 0),
            owner="bw_ffn1_h2",
        )

    # 3. f2x (infer S1-S4): cuBLASLt fused x + v @ Wt + b across all widths
    def _f2x_reg(v, Wt, x, b, out=None):
        if v.dtype == torch.bfloat16 and v.is_contiguous() and Wt.is_contiguous() and x.is_contiguous():
            return _LT.f2x_lt(v, Wt, x, b, out=out)
        return O5.f2x(v, Wt, x, b, out=out)

    _H.register(
        "f2x", _f2x_reg,
        when=lambda K, M, N: (
            _lt_ok() and (K % 8 == 0) and (M % 8 == 0)
            and (is_bw or (K >= 384 and M >= 256) or (K >= 192 and M >= 128 and N >= 8192))
        ),
        owner="hb_prod",
    )

    # 4. f2t (train S1-S4): cuBLASLt fused x + v @ Wt + [r *] b (huge win on B200 & H100 S3/S4!)
    _F2T_S2_CFG = dict(BM=128, BN=64, BK=64, warps=4, stages=3, group_m=8, ws=False)

    def _f2t_reg(v, Wt, x, b, r, HW):
        if v.dtype == torch.bfloat16 and v.is_contiguous() and Wt.is_contiguous() and x.is_contiguous():
            K, M = v.shape[1], Wt.shape[1]
            if _lt_ok() and (is_bw or (use_f2t_lt and (K >= 384 or (K >= 288 and r is None))) or (K >= 1536 and r is None)):
                return _LT.f2t_lt_drop(v, Wt, x, b, r, HW)
            cfg = _F2T_S2_CFG if K == 288 else None
            return f2t(v, Wt, x, b, r, HW, cfg=cfg)
        return O5T.f2t(v, Wt, x, b, r, HW)

    _H.register(
        "f2t", _f2t_reg,
        when=lambda K, M, N: (
            (K % 8 == 0) and (M % 8 == 0) and (
                (is_bw and _lt_ok())
                or (use_f2t_lt and _lt_ok() and K >= 384 and N >= 2048)
                or ((K, M) == (1536, 768) and N >= 4096)
                or ((K, M) == (288, 192) and N >= 65536)
            )
        ),
        owner="hb_prod",
    )

    # 5. ffn2 (infer S3/S4): Blackwell -> cuBLAS + uint4 SwiGLU; Hopper -> split/cuBLAS across all widths
    _FFN2_S3_SPLIT_CFG = dict(BM=128, BN=128, BK=64, warps=8, stages=3, group_m=8)

    def _ffn2_reg(a, b, Wt, b1, save_z=False):
        if a.dtype == torch.bfloat16 and a.is_contiguous() and b.is_contiguous() and Wt.is_contiguous():
            N, K = a.shape
            M = Wt.shape[1] // 2
            if is_bw and _lt_ok():
                return _LT.ffn2_lt(a, b, Wt, b1, save_z=save_z)
            if K == 768 and M == 1536:
                if N < 8192 and _lt_ok():
                    return _LT.ffn2_lt(a, b, Wt, b1, save_z=save_z)
                return ffn2_split(a, b, Wt, b1, save_z=save_z)
            if K == 384 and M == 576:
                return ffn2_split(a, b, Wt, b1, save_z=save_z, cfg=_FFN2_S3_SPLIT_CFG)
            if _lt_ok():
                return _LT.ffn2_lt(a, b, Wt, b1, save_z=save_z)
            return ffn2(a, b, Wt, b1, save_z=save_z)
        from . import triton_ops4 as O4
        return O4.ffn2(a, b, Wt, b1, save_z, a.dtype)

    _H.register(
        "ffn2", _ffn2_reg,
        when=lambda K, M, N: (
            (K % 8 == 0) and (M % 8 == 0) and (
                (is_bw and _lt_ok())
                or (_lt_ok() and K >= 512)
                or ((K, M) == (768, 1536) and (N >= 8192 or _lt_ok()))
                or ((K, M) == (384, 576) and N >= 8192)
            )
        ),
        owner="hb_prod",
    )

    # 6. ffn2r (train S3/S4): cuBLAS + 128-bit uint4 SwiGLU across all widths on H100 & B200
    def _ffn2r_reg(a, b, Wt, b1, r, HW):
        if a.dtype == torch.bfloat16 and a.is_contiguous() and b.is_contiguous() and Wt.is_contiguous():
            if _lt_ok():
                return _LT.ffn2r_lt(a, b, Wt, b1, r, HW)
            return ffn2r(a, b, Wt, b1, r, HW)
        return O5T.ffn2r(a, b, Wt, b1, r, HW)

    _H.register(
        "ffn2r", _ffn2r_reg,
        when=lambda K, M, N: (K % 8 == 0) and (M % 8 == 0) and (_lt_ok() or N >= 4096),
        owner="hb_prod",
    )

    # 7. gvglu_r & gvglu2_r (train S1-S4 backward): cuBLAS + 128-bit uint4 SwiGLU bwd + 1-launch bias reduce!
    if use_gvglu_lt:
        def _gvglu_r_reg(gy, W2f, z, b1, r, HW):
            if gy.dtype == torch.bfloat16 and gy.is_contiguous() and W2f.is_contiguous() and z.is_contiguous():
                return _LT.gvglu_r_lt(gy, W2f, z, b1, r, HW)
            return O5T.gvglu_r(gy, W2f, z, b1, r, HW)

        def _gvglu2_r_reg(gy, W2f, zg, zv, b1, r, HW):
            if (gy.dtype == torch.bfloat16 and gy.is_contiguous() and W2f.is_contiguous()
                    and zg.is_contiguous() and zv.is_contiguous()):
                return _LT.gvglu2_r_lt(gy, W2f, zg, zv, b1, r, HW)
            return O5T.gvglu2_r(gy, W2f, zg, zv, b1, r, HW)

        _H.register(
            "gvglu_r", _gvglu_r_reg,
            when=lambda K, M, N: _lt_ok() and (K % 8 == 0) and (M % 8 == 0) and (is_bw or K >= 256),
            owner="hb_gvglu_lt",
        )
        _H.register(
            "gvglu2_r", _gvglu2_r_reg,
            when=lambda K, M, N: _lt_ok() and (K % 8 == 0) and (M % 8 == 0),
            owner="hb_gvglu_lt",
        )

    # 8. wg & wg_into (train weight-gradient a^T @ b -> fp32): cuBLASLt wins on ALL shapes on BOTH H100 & B200!
    def _wg_lt_reg(a, b):
        return _LT.wg_lt_fp32(a, b)

    def _wg_lt_into_reg(a, b, out):
        return _LT.wg_lt_fp32_into(a, b, out)

    _H.register(
        "wg", _wg_lt_reg,
        when=lambda K1, K2, N: _lt_ok() and (K1 % 8 == 0) and (K2 % 8 == 0),
        owner="hb_wg_lt",
    )
    _H.register(
        "wg_into", _wg_lt_into_reg,
        when=lambda K1, K2, N: _lt_ok() and (K1 % 8 == 0) and (K2 % 8 == 0),
        owner="hb_wg_lt",
    )
    if is_bw:
        # Never fall through to old non-TMA triton_gemm4.mm on B200 (15x slower than cuBLAS!)
        _H.register("mm", torch.mm, when=lambda K, M, N, c: True, owner="bw_cublas")


_register_winners()
