"""Launch-count reductions for the Hopper / Blackwell fast path (registers into `jenith_vision.kernels.h100`).

The lean inference forward of Jenith Vision is 445 launches whatever the batch (census_inf: 1.70 ms of device time at
batch 1 plus about 1.2 ms of gaps between the nodes of the CUDA graph). About 250 of them are the FiLM arithmetic
of the 23 blocks, each a handful of tiny PyTorch kernels on (B, C) tensors:

    gmean = gsum * inv [* g1 + b1]          token mean of LN1(x) per sample
    mod   = W2 silu(W1 gmean + c1) + c2     the FiLM MLP, (B, C) -> (B, C/4) -> (B, 2C)
    A     = ls1 * (1 + mod[:, :C])          what the stencil kernel takes
    Bv    = ls1 * ((1 + mod[:, :C]) * cb + mod[:, C:])

film_infer does all of it in TWO launches, each fully parallel: (sample x 16 hidden units) programs for
t = W1 gmean + c1, s = silu(t), then (sample x 16 channels) programs for mod, A, Bv. (A first version with one
program per sample was one launch but slower: 59 us per call at batch 1, its loops are sequential.)
Same fp32 arithmetic, sums in a different order.

    "film_infer"  key (C, R, B)  [used for B <= 64 only] ->  fn(gsum, inv, g1, b1, Wg1, bg1, Wg2, bg2, ls1, cb) -> (A (B, C), Bv (B, C))
    "film_train"  key (C, R)  ->  fn(sx, HW, g1, b1, Wg1, bg1, Wg2, bg2, ls1, w (9, C), r1) -> (mod, (g, t, s), A, Bv)
                                  (training forward of the blocks after the first of a stage: 17 launches -> 2)
"""
import os

import torch
import triton
import triton.language as tl

from . import h100
from .triton_ops import _kernel


def _pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


@_kernel
def film_t_k(src_sp, g1_sp, b1_sp, w1_sp, c1_sp, g_sp, t_sp, s_sp,
             inv, HWF, NRT, NCT,
             C: tl.constexpr, R: tl.constexpr, BR: tl.constexpr, BC: tl.constexpr,
             MODE: tl.constexpr, STORE_G: tl.constexpr, STORE_T: tl.constexpr):
    """One program = one sample x BR hidden units: t = W1 g + c1, s = silu(t).
    MODE 0: g = src * inv;  1: g = src * inv * g1 + b1;  2 (training): g = (src * g1 + HW * b1) * inv."""
    pid = tl.program_id(0)
    b = pid // NRT
    rt = pid % NRT
    r = rt * BR + tl.arange(0, BR)
    rm = r < R
    t = tl.zeros([BR], dtype=tl.float32)
    for j in range(NCT):
        c = j * BC + tl.arange(0, BC)
        cm = c < C
        g = tl.load(src_sp + b * C + c, mask=cm, other=0.0)
        if MODE == 0:
            g = g * inv
        elif MODE == 1:
            g = g * inv * tl.load(g1_sp + c, mask=cm, other=0.0) + tl.load(b1_sp + c, mask=cm, other=0.0)
        else:
            g = (g * tl.load(g1_sp + c, mask=cm, other=0.0) + HWF * tl.load(b1_sp + c, mask=cm, other=0.0)) * inv
        if STORE_G:
            tl.store(g_sp + b * C + c, g, mask=cm & (rt == 0))
        w = tl.load(w1_sp + (r * C)[:, None] + c[None, :], mask=rm[:, None] & cm[None, :], other=0.0)
        t += tl.sum(w * g[None, :], axis=1)
    t = t + tl.load(c1_sp + r, mask=rm, other=0.0)
    if STORE_T:
        tl.store(t_sp + b * R + r, t, mask=rm)
    tl.store(s_sp + b * R + r, t * tl.sigmoid(t), mask=rm)


@_kernel
def film_o_k(s_sp, w2_sp, c2_sp, ls_sp, cb_sp, b1_sp, wt_sp, r_sp, mod_sp, a_sp, bv_sp,
             NOT,
             C: tl.constexpr, R: tl.constexpr, RP: tl.constexpr, BO: tl.constexpr,
             TRAIN: tl.constexpr, HAS_R: tl.constexpr):
    """One program = one sample x BO channels: mod = W2 s + c2 (both halves of the channel), A = ls1 (1 + mod_a),
    Bv = ls1 ((1 + mod_a) cb + mod_b), cb given (inference) or b1 * sum of the nine taps (training), [* r1]."""
    pid = tl.program_id(0)
    b = pid // NOT
    o = (pid % NOT) * BO + tl.arange(0, BO)
    om = o < C
    r = tl.arange(0, RP)
    rm = r < R
    s = tl.load(s_sp + b * R + r, mask=rm, other=0.0)
    m2 = om[:, None] & rm[None, :]
    wa = tl.load(w2_sp + (o * R)[:, None] + r[None, :], mask=m2, other=0.0)
    wb = tl.load(w2_sp + ((o + C) * R)[:, None] + r[None, :], mask=m2, other=0.0)
    ma = tl.sum(wa * s[None, :], axis=1) + tl.load(c2_sp + o, mask=om, other=0.0)
    mb = tl.sum(wb * s[None, :], axis=1) + tl.load(c2_sp + C + o, mask=om, other=0.0)
    if TRAIN:
        tl.store(mod_sp + b * 2 * C + o, ma, mask=om)
        tl.store(mod_sp + b * 2 * C + C + o, mb, mask=om)
        ws = tl.load(wt_sp + o, mask=om, other=0.0)
        ws += tl.load(wt_sp + C + o, mask=om, other=0.0)
        ws += tl.load(wt_sp + 2 * C + o, mask=om, other=0.0)
        ws += tl.load(wt_sp + 3 * C + o, mask=om, other=0.0)
        ws += tl.load(wt_sp + 4 * C + o, mask=om, other=0.0)
        ws += tl.load(wt_sp + 5 * C + o, mask=om, other=0.0)
        ws += tl.load(wt_sp + 6 * C + o, mask=om, other=0.0)
        ws += tl.load(wt_sp + 7 * C + o, mask=om, other=0.0)
        ws += tl.load(wt_sp + 8 * C + o, mask=om, other=0.0)
        cb = tl.load(b1_sp + o, mask=om, other=0.0) * ws
    else:
        cb = tl.load(cb_sp + o, mask=om, other=0.0)
    ls = tl.load(ls_sp + o, mask=om, other=0.0)
    fl = 1.0 + ma
    av = ls * fl
    bv = ls * (fl * cb + mb)
    if HAS_R:
        rr = tl.load(r_sp + b).to(tl.float32)               # DropPath scale of the sample (stream dtype or fp32)
        av = av * rr
        bv = bv * rr
    tl.store(a_sp + b * C + o, av, mask=om)
    tl.store(bv_sp + b * C + o, bv, mask=om)


def _tiles(C, R):
    RP = _pow2(R)
    BR = min(RP, 16)
    BC = max(16, min(_pow2(C), 4096 // BR))
    BO = max(16, min(_pow2(C), 4096 // RP))
    return RP, BR, BC, BO


def film_infer(gsum, inv, g1, b1, Wg1, bg1, Wg2, bg2, ls1, cb):
    B, C = gsum.shape
    R = Wg1.shape[0]
    RP, BR, BC, BO = _tiles(C, R)
    dev = gsum.device
    s = torch.empty((B, R), dtype=torch.float32, device=dev)
    a = torch.empty((B, C), dtype=torch.float32, device=dev)
    bv = torch.empty((B, C), dtype=torch.float32, device=dev)
    NRT, NOT = -(-R // BR), -(-C // BO)
    film_t_k(B * NRT, 4, gsum, g1, b1, Wg1, bg1, None, None, s, float(inv), 0.0, NRT, -(-C // BC),
             C, R, BR, BC, 0 if g1 is None else 1, False, False)
    film_o_k(B * NOT, 4, s, Wg2, bg2, ls1, cb, None, None, None, None, a, bv, NOT, C, R, RP, BO, False, False)
    return a, bv


def film_train(sx, HW, g1, b1, Wg1, bg1, Wg2, bg2, ls1, w, r1):
    """-> (mod (B, 2C), (g, t, s) [what fused._film_bwd takes], A (B, C), Bv (B, C)). All inputs fp32, contiguous."""
    B, C = sx.shape
    R = Wg1.shape[0]
    RP, BR, BC, BO = _tiles(C, R)
    dev = sx.device
    g = torch.empty((B, C), dtype=torch.float32, device=dev)
    t = torch.empty((B, R), dtype=torch.float32, device=dev)
    s = torch.empty((B, R), dtype=torch.float32, device=dev)
    mod = torch.empty((B, 2 * C), dtype=torch.float32, device=dev)
    a = torch.empty((B, C), dtype=torch.float32, device=dev)
    bv = torch.empty((B, C), dtype=torch.float32, device=dev)
    NRT, NOT = -(-R // BR), -(-C // BO)
    film_t_k(B * NRT, 4, sx, g1, b1, Wg1, bg1, g, t, s, 1.0 / HW, float(HW), NRT, -(-C // BC),
             C, R, BR, BC, 2, True, True)
    film_o_k(B * NOT, 4, s, Wg2, bg2, ls1, None, b1, w, r1, mod, a, bv, NOT, C, R, RP, BO, True, r1 is not None)
    return mod, (g, t, s), a, bv


def _f32c(*ts):
    return all(t is None or (t.dtype == torch.float32 and t.is_contiguous()) for t in ts)


SMALL_B = int(os.environ.get("JENITH_FILM_MAXB", os.environ.get("ZK_FILM_MAXB", "64")))


def _ok_infer(C, R, B):
    # measured (after2 / after3): batch 1-8 latency -6% .. -13%; at batch 1024 the per-sample fp32 matvecs lose to the
    # cuBLAS products of the PyTorch path (-4% throughput), so the fused form is used for small batches only
    return R <= 256 and C <= 4096 and B <= SMALL_B


def _ok_train(C, R):
    return R <= 256 and C <= 4096


if os.environ.get("JENITH_FILM1", os.environ.get("ZK_FILM1", "1")) == "1":
    h100.register("film_infer", film_infer, when=_ok_infer, owner="h100_flow")
if os.environ.get("JENITH_FILM_TRAIN", os.environ.get("ZK_FILM_TRAIN", "0")) == "1":      # measured: no gain in the training step at batch 256; off by default
    h100.register("film_train", film_train, when=_ok_train, owner="h100_flow")
