"""Round 2: GEMMs with a fused epilogue (Triton `tl.dot`), bf16 branch only.

    ffn1    v = silu(za + ba) * (zb + bb),  [za | zb] = bf16(h2 @ W1^T)        (fc1 + bias + GLU)
    gvglu   g_z, d/db = glu_bwd(bf16(g_y @ W2), z)                             (fc2^T + GLU backward)

Why: cuBLAS + a separate streaming kernel writes the GEMM result to memory and
reads it straight back. For fc1 that intermediate is z (N x 2M), the widest
tensor of a block. With the GLU in the epilogue, inference never materialises
z, and the backward pass never materialises g_v.

Why it can win although Triton only has mma.sync (cuBLAS on sm_90 uses wgmma):
these products are short (K = 176..512 for fc1) and their operands are tall,
so cuBLAS spends much of its time streaming; measured on the H100 the fused
kernels reach 0.65-0.8x of cuBLAS' TFLOP/s while replacing GEMM + epilogue kernel.

Numerics: products accumulate in fp32 (as in cuBLAS). The GEMM result is
rounded to bf16 exactly where cuBLAS would round it (z, g_v) and the epilogue
continues from the rounded value, so the only difference from round 1 is the
summation order inside the GEMM. The fp32 / fp64 branch never comes here.
"""

import os

import torch
import triton
import triton.language as tl

from . import triton_ops as T


def ffn1_k(a_ptr, w_ptr, b_sp, v_ptr, z_ptr, NROWS, NTN,
           K: tl.constexpr, M: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
           SAVE_Z: tl.constexpr):
    """a (N, K) bf16; w = W1^T contiguous (K, 2M) bf16; b (2M,) fp32; v (N, M); z (N, 2M)."""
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
    if SAVE_Z:
        zo = (rm * (2 * M))[:, None] + rn[None, :]
        tl.store(z_ptr + zo, zA, mask=om)
        tl.store(z_ptr + zo + M, zB, mask=om)
    za = zA.to(tl.float32) + tl.load(b_sp + rn, mask=mn, other=0.0)[None, :]
    zb = zB.to(tl.float32) + tl.load(b_sp + M + rn, mask=mn, other=0.0)[None, :]
    tl.store(v_ptr + (rm * M)[:, None] + rn[None, :], za * tl.sigmoid(za) * zb, mask=om)


def gvglu_k(gy_ptr, w_ptr, z_ptr, b_sp, gz_ptr, part_ptr, NROWS, NTN,
            K: tl.constexpr, M: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """gy (N, K) bf16; w = W2 (K, M) bf16 [nn.Linear(M, K).weight]; z (N, 2M) bf16; b (2M,) fp32.
    gz (N, 2M); part (programs, 2, BN): column sums of gz over the program's rows."""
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


_ffn1 = triton.jit(ffn1_k, do_not_specialize=["NROWS", "NTN", "b_sp"])
_gvglu = triton.jit(gvglu_k, do_not_specialize=["NROWS", "NTN", "b_sp"])
_cache = {}

ENABLED = os.environ.get("JENITH_FUSED_GEMM", os.environ.get("ZK_FUSED_GEMM", "1")) == "1"
DEFAULT = dict(BM=128, BN=64, BK=64, warps=4, stages=3)
TUNE = {}            # (name, K) -> cfg override (benchmarks / tests)
# Kernel names: "ffn1" (inference, z not written), "ffn1z" (training, z written), "gvglu".
# Whether a fused GEMM is used for a width comes from the per-GPU tuned file
# ("ffn1|176": {..., "use": true}, stored in kernels/tuned/<gpu>.json);
# on a GPU without an entry the default below applies (off: cuBLAS + separate kernel,
# i.e. exactly the round-1 arithmetic, until the card has been measured).
USE_DEFAULT = os.environ.get("JENITH_FUSED_GEMM_DEFAULT", os.environ.get("ZK_FUSED_GEMM_DEFAULT", "0")) == "1"


def cfg_for(name, K):
    c = dict(DEFAULT)
    c.update(T.TUNED.get((name, K), {}))
    c.update(TUNE.get((name, K), {}))
    return c


def use(name, K, br, like):
    """Whether the fused GEMM `name` runs for width K (bf16 branch, CUDA or compile-only)."""
    if not ENABLED or br != torch.bfloat16:
        return False
    if not like.is_cuda and not compile_only_active():
        return False
    return bool(cfg_for(name, K).get("use", USE_DEFAULT))


def compile_only_active():
    """True after triton_ops.enable_compile_only(): CPU box, kernels are compiled, not launched."""
    return T.CPU_OK and os.environ.get("TRITON_INTERPRET", "0") != "1"


def _launch(jit, name, key, grid, cfg, args):
    if not args[0].is_cuda:                         # compile-only mode: warm the cache, launch nothing
        if key not in _cache:
            margs = [x.dtype if isinstance(x, torch.Tensor) else x for x in args]
            jit.warmup(*margs, grid=(1,), num_warps=cfg["warps"], num_stages=cfg["stages"])
            _cache[key] = None
            T.STATS["first_calls"] += 1
        return
    key = key + (args[0].device.index,)
    ck = _cache.get(key)
    if ck is not None:
        ck.run(grid, 1, 1, T._raw_stream(args[0].device.index), ck.function, ck.packed_metadata,
               None, None, None, *args)
        return
    ck = jit[(grid,)](*args, num_warps=cfg["warps"], num_stages=cfg["stages"])
    T.STATS["first_calls"] += 1
    if ck is not None and hasattr(ck, "packed_metadata"):
        _cache[key] = ck


def ffn1(h2, Wt, b1, save_z=False, cfg=None):
    """h2 (N, K) bf16, Wt = W1^T (K, 2M) bf16 contiguous, b1 (2M,) fp32 -> (v (N, M) bf16, z or None)."""
    N, K = h2.shape
    M = Wt.shape[1] // 2
    cfg = cfg or cfg_for("ffn1z" if save_z else "ffn1", K)
    BM, BN, BK = cfg["BM"], cfg["BN"], cfg["BK"]
    NTN = -(-M // BN)
    grid = (-(-N // BM)) * NTN
    v = torch.empty((N, M), dtype=h2.dtype, device=h2.device)
    z = torch.empty((N, 2 * M), dtype=h2.dtype, device=h2.device) if save_z else None
    key = ("ffn1", K, M, BM, BN, BK, cfg["warps"], cfg["stages"], bool(save_z))
    _launch(_ffn1, "ffn1", key, grid, cfg, (h2, Wt, b1, v, z, N, NTN, K, M, BM, BN, BK, bool(save_z)))
    return v, z


def gvglu(gy, W2b, z, b1, cfg=None):
    """gy (N, K) bf16, W2b (K, M) bf16 contiguous, z (N, 2M) bf16, b1 (2M,) fp32
    -> (g_z (N, 2M) bf16, d/db1 (2M,) fp32)."""
    N, K = gy.shape
    M = W2b.shape[1]
    cfg = cfg or cfg_for("gvglu", K)
    BM, BN, BK = cfg["BM"], cfg["BN"], cfg["BK"]
    NTN = -(-M // BN)
    PM = -(-N // BM)
    gz = torch.empty((N, 2 * M), dtype=gy.dtype, device=gy.device)
    part = torch.empty((PM, NTN, 2, BN), dtype=torch.float32, device=gy.device)
    key = ("gvglu", K, M, BM, BN, BK, cfg["warps"], cfg["stages"])
    _launch(_gvglu, "gvglu", key, PM * NTN, cfg, (gy, W2b, z, b1, gz, part, N, NTN, K, M, BM, BN, BK))
    p = part.sum(0)                                  # (NTN, 2, BN)
    gb = p.permute(1, 0, 2).reshape(2, NTN * BN)[:, :M].reshape(2 * M)
    return gz, gb
