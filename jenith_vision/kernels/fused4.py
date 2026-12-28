"""Fused execution path for Jenith Vision (`jenith_vision.model.JenithVisionNet`). `fused.py` / `fused2.py` / `fused3.py` are untouched,
and everything Jenith Vision did not change runs through their Functions unchanged.

What Jenith Vision adds, and how it runs here:

* blocks with `v34_auto = True` (`CascadeBlock`: the mixer reads a stencil cascade), mode "auto4":
  the block's own `_ffn_core` runs as a small autograd graph inside the Function (forward under enable_grad on a
  detached LN2 output, backward through torch.autograd.grad), exactly as fused3's mode "auto", but with the list of
  extra parameters supplied by the block (`blk.v34_extra_params()`), so any new mixer works without a kernel.
  The rest of the block (FiLM, stencil step, LayerScale, DropPath, both LayerNorms, residuals) is the round-2 code.
* lifting merges (`LiftMerge`): `mg.lift(x)` (plain PyTorch autograd on the fp32 stream, eight per-channel
  stencils on a quarter of the tokens) in front of the unchanged fused merge entry (merge kernel -> GEMM -> LN +
  pos + LN1).

`fused_forward` is a copy of fused3.fused_forward with those two additions (marked V34).
"""

from contextlib import nullcontext

import torch
from torch.autograd import Function

from . import fused as _f
from . import fused2 as _f2
from .fused import BLOCK_KEYS, HeadFn, _block_params, _cast, _pack_block, _stage_pos, _stream_grad, _unpack_block
from .fused2 import BlockFn2, StemFn2, _mm, cast_weight, drop_plan, drop_scales
from .fused3 import BlockFn3, MomentFn, StemFn3, _amp_ctx, _spatial_bwd, _spatial_fwd, block_fwd3, moment_term


def block_fwd4(ops, cfg, br, x0, h1, gsum, r1, r2, P, keep, wb):
    """Forward of a block whose mixer is the module's own `_ffn_core`. Returns ((x2, hn, gsum_n), saved)."""
    blk = cfg.block
    x1, h2, st2, sp = _spatial_fwd(ops, cfg, br, x0, h1, gsum, r1, P, wb)
    if keep:
        with torch.enable_grad(), _amp_ctx(br, h2):
            h2r = h2.detach().requires_grad_(True)
            y_in = blk._ffn_core(h2r)
        fs = (h2r, y_in)
        y = y_in.detach()
    else:
        with _amp_ctx(br, h2):
            y = blk._ffn_core(h2)
        fs = None
    if y.dtype != br:
        y = y.to(br)
    y = y.contiguous()
    bias = torch.zeros_like(P["bf2"])               # (the module's fc2 already added its bias)
    x2, hn, gsum_n, stn = ops.epi_fwd(x1, y, bias, P["ls2"], r2, P.get("gn"), P.get("bn"), cfg.eps_next, br)
    saved = (sp, x1, h2, st2, fs, y, bias, stn) if keep else None
    return (x2, hn, gsum_n), saved


def block_bwd4(ops, cfg, br, G2d, g_hn, g_gsn, x2, r1, r2, P, mods, saved):
    sp, x1, h2, st2, fs, y, bias, stn = saved
    blk = cfg.block
    G2, g_y, g_gn, g_bn, g_ls2, _ = ops.epi_bwd(G2d, g_hn, x2, stn, P.get("gn"), y, bias, P["ls2"], r2, br, gm=g_gsn)
    h2r, y_in = fs
    plist = [blk.fc1.weight, blk.fc1.bias, blk.fc2.weight, blk.fc2.bias] + list(mods)
    need = [p for p in plist if p is not None and p.requires_grad]
    grads = torch.autograd.grad(y_in, [h2r] + need, grad_outputs=g_y.to(y_in.dtype), allow_unused=True)
    by_id = {id(p): gr for p, gr in zip(need, grads[1:])}
    g_h2 = grads[0]
    if g_h2.dtype != br:
        g_h2 = g_h2.to(br)
    g_h2 = g_h2.contiguous()
    g_W1, g_bf1, g_W2, g_bf2 = (by_id.get(id(p)) for p in plist[:4])
    g_extra = [by_id.get(id(p)) for p in mods]
    G1, g_h1, g_gsum, g = _spatial_bwd(ops, cfg, br, G2, g_h2, x1, st2, r1, P, sp)
    g.update(W1=g_W1, bf1=g_bf1, W2=g_W2, bf2=g_bf2, ls2=g_ls2, gn=g_gn, bn=g_bn)
    return G1, g_h1, g_gsum, g, g_extra


class BlockFn4(Function):
    @staticmethod
    def forward(ctx, ops, cfg, n_extra, br, r1, r2, wb, x0, h1, gsum, *flat):
        ctx.set_materialize_grads(False)
        base = flat[:len(flat) - n_extra] if n_extra else flat
        P = _unpack_block(base, cfg)
        outs, saved = block_fwd4(ops, cfg, br, x0, h1, gsum, r1, r2, P, True, wb)
        ctx.zk = (ops, cfg, n_extra, br, r1, r2, saved)
        ctx.save_for_backward(outs[0], *flat)
        return outs if cfg.has_next else outs[0]

    @staticmethod
    def backward(ctx, G2d, g_hn=None, g_gsn=None):
        ops, cfg, n_extra, br, r1, r2, saved = _f._take(ctx)
        x2, *flat = ctx.saved_tensors
        mods = list(cfg.block.v34_extra_params())    # the module's own tensors: the leaves of the mixer graph
        base = flat[:len(flat) - n_extra] if n_extra else flat
        P = _unpack_block(base, cfg)
        G2d = _stream_grad(G2d, x2)
        if cfg.has_next and g_hn is None:
            g_hn = torch.zeros(x2.shape, dtype=br, device=x2.device)
        G1, g_h1, g_gsum, g, g_extra = block_bwd4(ops, cfg, br, G2d, g_hn, g_gsn, x2, r1, r2, P, mods, saved)
        gflat = [g[k] for k in BLOCK_KEYS] + list(g["Wmix"])
        if cfg.has_next:
            gflat += [g["gn"], g["bn"]]
        gflat += g_extra
        gflat = [_cast(a, b) for a, b in zip(gflat, flat)]
        return (None, None, None, None, None, None, None, G1, g_h1, g_gsum, *gflat)


# ----------------------------------------------------------------------------
# mode "cas4": the two-level cascade read on kernels (ops.st_fwd / cas_fwd / cas_bwd of triton_ops4 / emu4)
# ----------------------------------------------------------------------------

def cas_kernel_ok(blk):
    """A CascadeBlock the kernels cover: two levels, dilations 1 or 2, no gate stencil, a GLU with biases."""
    return (len(getattr(blk, "cas_dils", ())) == 2 and all(d in (1, 2) for d in blk.cas_dils)
            and not blk.gate_dilation and blk.ffn_kind == "glu" and blk.fc1.bias is not None)


def _gid(cfg, M, dev):
    """Identity taps for ops.sg_fwd: with them the gated-GLU kernel is the plain GLU v = silu(zg + bg) * (zv + bv)
    on SEPARATE gate / value maps (the round-2 GLU kernels read both halves from one GEMM result)."""
    g = _GID.get((M, dev))
    if g is None:
        g = torch.zeros((9, M), dtype=torch.float32, device=dev)
        g[0] = 1.0
        _GID[(M, dev)] = g
    return g


_GID = {}


# ---- round 4: tall bf16 products through a tuned tl.dot kernel where the tuned file enables it (triton_gemm4.mm);
# everything else (fp32 branch, weight gradients, untuned shapes, CPU) stays on cuBLAS exactly as before. The three
# fused modules share the entry point, so V3.3-style blocks (fused2 / fused3) get it too. --------------------------
from . import fused2 as _f2m  # noqa: E402
from . import fused3 as _f3m  # noqa: E402
try:                                    # Triton is not installed on CPU-only machines (emulation backend)
    from . import triton_gemm4 as _G4m  # noqa: E402
except ImportError:
    _G4m = None

from . import h100 as _H  # noqa: E402
_mm_cublas = _mm


def _mm(a, b):          # noqa: F811
    # Fast-path registry hooks (`jenith_vision.kernels.h100`). "wg": a is the transposed view of a contiguous tall bf16 (N, K1)
    # tensor and b a contiguous (N, K2) one, key (K1, K2, N) -> fn(a.t(), b) = fp32 (K1, K2).
    # "mm": a contiguous tall bf16 (N, K), b bf16 (K, M), key (K, M, N, b.is_contiguous()) -> fn(a, b) = bf16 (N, M).
    if a.is_cuda and a.dtype == torch.bfloat16 and b.dtype == torch.bfloat16 and a.ndim == 2 and _H.enabled():
        if (a.shape[1] >= 2048 and a.shape[1] == b.shape[0] and a.shape[0] < a.shape[1] and a.stride(0) == 1
                and a.stride(1) == a.shape[0] and b.is_contiguous()):
            fn = _H.get("wg", None, a.shape[0], b.shape[1], a.shape[1])
            if fn is not None:
                return fn(a.t(), b)
        elif a.shape[0] >= 2048 and a.is_contiguous():
            fn = _H.get("mm", None, a.shape[1], b.shape[1], a.shape[0], b.is_contiguous())
            if fn is not None:
                return fn(a, b)
    if _G4m is not None:
        if _G4m.mm_use(a, b):
            return _G4m.mm(a, b)
        if _G4m.wg_use(a, b):                    # weight gradient a^T b (fp32 result instead of a bf16-rounded one)
            return _G4m.wg(a.t(), b)
    return _mm_cublas(a, b)


_f2m._mm = _mm
_f3m._mm = _mm


def _cas_masked(blk, v1, v2, v3, v4):
    """Apply the block's read mask (`CascadeBlock.MODES`) to (al1, al2, be1, be2) or to their gradients."""
    m = getattr(blk, "cas_mask", None)
    if m is None or all(x == 1.0 for x in m):
        return v1, v2, v3, v4
    return v1 * m[0], v2 * m[1], v3 * m[2], v4 * m[3]


def _cas_fwd(ops, cfg, br, h2, P, ex, wb, keep=True):
    """ex = [cstencil (2, 9, C), al1, al2, be1, be2]. Returns y2d (N, C) and what backward needs."""
    blk = cfg.block
    B, H, W, C = h2.shape
    N = B * H * W
    d1, d2 = blk.cas_dils
    cs, al1, al2, be1, be2 = ex
    al1, al2, be1, be2 = _cas_masked(blk, al1, al2, be1, be2)
    c1 = ops.st_fwd(h2, cs[0], d1, br)
    a, b = ops.cas_fwd(c1, h2, cs[1], al1, al2, be1, be2, d2, br)
    W1b = wb(P["W1"])                               # (2M, C): rows [gate; value]
    M = W1b.shape[0] // 2
    if hasattr(ops, "use_ffn2") and ops.use_ffn2(C, br, h2, keep):     # round 3: fc1 halves + bias + GLU in one kernel
        v, zg, zv = ops.ffn2(a.view(N, C), b.view(N, C), wb(P["W1"], True), P["bf1"], keep, br)
        W2b = wb(P["W2"])
        return _mm(v, W2b.t()), (W1b, W2b, c1, a, b, zg, zv, v, M)
    zg = _mm(b.view(N, C), W1b[:M].t()).view(B, H, W, M)
    zv = _mm(a.view(N, C), W1b[M:].t()).view(B, H, W, M)
    if hasattr(ops, "glu2_fwd"):                    # round 2: two-input GLU kernel (no identity stencil)
        zg, zv = zg.view(N, M), zv.view(N, M)
        v = ops.glu2_fwd(zg, zv, P["bf1"], br)
    else:
        v = ops.sg_fwd(zg, zv, _gid(cfg, M, h2.device), P["bf1"], 1, br).view(N, M)
    W2b = wb(P["W2"])
    y = _mm(v, W2b.t())
    return y, (W1b, W2b, c1, a, b, zg, zv, v, M)


def _cas_bwd(ops, cfg, br, gy2, h2, P, ex, saved):
    """Returns (g_h2 (B, H, W, C), g_W1, g_bf1, g_W2, [g_cstencil, g_al1, g_al2, g_be1, g_be2])."""
    blk = cfg.block
    W1b, W2b, c1, a, b, zg, zv, v, M = saved
    B, H, W, C = h2.shape
    N = B * H * W
    d1, d2 = blk.cas_dils
    cs, al1, al2, be1, be2 = ex
    al1, al2, be1, be2 = _cas_masked(blk, al1, al2, be1, be2)
    g_W2 = _mm(gy2.t(), v)
    r2 = hasattr(ops, "glu2_bwd") and hasattr(ops, "cas_bwd2")
    r3 = r2 and hasattr(ops, "use_gvglu2") and ops.use_gvglu2(C, br, gy2)
    if r3:                                          # round 3: fc2^T GEMM with the GLU backward in its epilogue
        g_zg, g_zv, g_b1 = ops.gvglu2(gy2, W2b, zg.reshape(N, M), zv.reshape(N, M), P["bf1"], br)
    else:
        g_v = _mm(gy2, W2b).view(B, H, W, M)
    if r3:
        pass
    elif r2:
        g_zg, g_zv, g_b1 = ops.glu2_bwd(g_v.view(N, M), zg, zv, P["bf1"], br)
    else:
        g_zg, g_zv, _, g_b1 = ops.sg_bwd(g_v, zg, zv, _gid(cfg, M, h2.device), P["bf1"], 1, br)
        g_zg, g_zv = g_zg.view(N, M), g_zv.view(N, M)
    g_W1 = torch.cat([_mm(g_zg.t(), b.view(N, C)), _mm(g_zv.t(), a.view(N, C))], dim=0)
    g_b = _mm(g_zg, W1b[:M]).view(B, H, W, C)
    g_a = _mm(g_zv, W1b[M:]).view(B, H, W, C)
    dev = h2.device
    mod = torch.zeros((B, 2 * C), dtype=torch.float32, device=dev)
    one = torch.ones(C, dtype=torch.float32, device=dev)
    if r2:                                          # round 2: gC in fp32, gH = g_a + g_b from the same kernel
        gS, g_c1, g_h2, g_w2, g_al1, g_al2, g_be1, g_be2 = ops.cas_bwd2(g_a, g_b, c1, cs[1], al1, al2, be1, be2, d2, br)
        g_c1 += ops.ks_bwd_t(gS, cs[1], d2, br)
        g_h1, g_w1, _, _ = ops.ks_bwd_c(g_c1, None, h2, cs[0], mod, one, d1, br)
        g_h2 += g_h1
    else:
        gS, gC, g_w2, g_al1, g_al2, g_be1, g_be2 = ops.cas_bwd(g_a, g_b, c1, cs[1], al1, al2, be1, be2, d2, br)
        g_c1 = gC + ops.ks_bwd_t(gS, cs[1], d2, br)
        # level 1: transposed stencil + tap sums in one existing kernel (unit FiLM, unit LayerScale, no DropPath scale)
        g_h1, g_w1, _, _ = ops.ks_bwd_c(g_c1.float(), None, h2, cs[0], mod, one, d1, br)
        g_h2 = g_a + g_b + g_h1
    g_al1, g_al2, g_be1, g_be2 = _cas_masked(blk, g_al1, g_al2, g_be1, g_be2)      # masked vectors: zero gradient
    return g_h2, g_W1, g_b1, g_W2, [torch.stack([g_w1, g_w2]), g_al1, g_al2, g_be1, g_be2]


def block_fwd_cas(ops, cfg, br, x0, h1, gsum, r1, r2, P, ex, keep, wb):
    B, H, W, C = x0.shape
    x1, h2, st2, sp = _spatial_fwd(ops, cfg, br, x0, h1, gsum, r1, P, wb)
    y2d, fs = _cas_fwd(ops, cfg, br, h2, P, ex, wb, keep)
    y, bias = y2d.view(B, H, W, C), P["bf2"]
    x2, hn, gsum_n, stn = ops.epi_fwd(x1, y, bias, P["ls2"], r2, P.get("gn"), P.get("bn"), cfg.eps_next, br)
    saved = (sp, x1, h2, st2, fs, y, bias, stn) if keep else None
    return (x2, hn, gsum_n), saved


def block_bwd_cas(ops, cfg, br, G2d, g_hn, g_gsn, x2, r1, r2, P, ex, saved):
    sp, x1, h2, st2, fs, y, bias, stn = saved
    B, H, W, C = x1.shape
    N = B * H * W
    G2, g_y, g_gn, g_bn, g_ls2, g_bf2 = ops.epi_bwd(G2d, g_hn, x2, stn, P.get("gn"), y, bias, P["ls2"], r2, br, gm=g_gsn)
    g_h2, g_W1, g_bf1, g_W2, g_extra = _cas_bwd(ops, cfg, br, g_y.view(N, C), h2, P, ex, fs)
    if g_h2.dtype != br:
        g_h2 = g_h2.to(br)
    G1, g_h1, g_gsum, g = _spatial_bwd(ops, cfg, br, G2, g_h2.contiguous(), x1, st2, r1, P, sp)
    g.update(W1=g_W1, bf1=g_bf1, W2=g_W2, bf2=g_bf2, ls2=g_ls2, gn=g_gn, bn=g_bn)
    return G1, g_h1, g_gsum, g, g_extra


class BlockFnCas(Function):
    @staticmethod
    def forward(ctx, ops, cfg, n_extra, br, r1, r2, wb, x0, h1, gsum, *flat):
        ctx.set_materialize_grads(False)
        ex = list(flat[len(flat) - n_extra:])
        P = _unpack_block(flat[:len(flat) - n_extra], cfg)
        outs, saved = block_fwd_cas(ops, cfg, br, x0, h1, gsum, r1, r2, P, ex, True, wb)
        ctx.zk = (ops, cfg, n_extra, br, r1, r2, saved)
        ctx.save_for_backward(outs[0], *flat)
        return outs if cfg.has_next else outs[0]

    @staticmethod
    def backward(ctx, G2d, g_hn=None, g_gsn=None):
        ops, cfg, n_extra, br, r1, r2, saved = _f._take(ctx)
        x2, *flat = ctx.saved_tensors
        ex = list(flat[len(flat) - n_extra:])
        P = _unpack_block(flat[:len(flat) - n_extra], cfg)
        G2d = _stream_grad(G2d, x2)
        if cfg.has_next and g_hn is None:
            g_hn = torch.zeros(x2.shape, dtype=br, device=x2.device)
        G1, g_h1, g_gsum, g, g_extra = block_bwd_cas(ops, cfg, br, G2d, g_hn, g_gsn, x2, r1, r2, P, ex, saved)
        gflat = [g[k] for k in BLOCK_KEYS] + list(g["Wmix"])
        if cfg.has_next:
            gflat += [g["gn"], g["bn"]]
        gflat += g_extra
        gflat = [_cast(a, b) for a, b in zip(gflat, flat)]
        return (None, None, None, None, None, None, None, G1, g_h1, g_gsum, *gflat)


class AxpyStencilFn(Function):
    """x1 = x0 + sign * S(hin; w): one lifting step (dilation 1, reflect padding) through the fused stencil
    kernels. `ops.ks_fwd` computes x0 + ls * ((1 + scale) * S(hin) + shift) and a LayerNorm of the result; with
    scale = shift = 0 and ls = sign the first output is the lifting step (the LayerNorm output is not used).
    Backward: `ops.ks_bwd_c` returns the transposed stencil of the incoming gradient and the tap gradients."""

    @staticmethod
    def forward(ctx, ops, sign, hin, x0, w):
        ctx.set_materialize_grads(False)
        B, _, _, C = x0.shape
        dev, dt = x0.device, x0.dtype
        mod = torch.zeros((B, 2 * C), dtype=torch.float32, device=dev)
        ls = torch.full((C,), float(sign), dtype=torch.float32, device=dev)
        one, zero = torch.ones(C, dtype=torch.float32, device=dev), torch.zeros(C, dtype=torch.float32, device=dev)
        x1, _, _ = ops.ks_fwd(hin, x0, w, mod, ls, None, one, zero, 1, 1e-5, dt)
        ctx.zk = (ops, mod, ls, dt)
        ctx.save_for_backward(hin, w)
        return x1

    @staticmethod
    def backward(ctx, G):
        if G is None:
            return None, None, None, None, None
        ops, mod, ls, dt = ctx.zk
        hin, w = ctx.saved_tensors
        G = G.contiguous()
        g_in, g_w, _, _ = ops.ks_bwd_c(G, None, hin, w, mod, ls, 1, dt)
        return None, None, g_in.to(hin.dtype), G, g_w


def lift_fused(mg, ops, x):
    """`LiftMerge.lift` on the fused stencil kernels: x (B, H, W, C) fp32 -> same shape, cells holding
    (s, g h_b, g d_c, g d_e). Same function as the module's `lift` (eight lifting steps)."""
    w = mg.lstencil
    if w.dtype != torch.float32 or x.dtype != torch.float32:
        return mg.lift(x)
    a = x[:, 0::2, 0::2].contiguous()
    b = x[:, 0::2, 1::2].contiguous()
    c = x[:, 1::2, 0::2].contiguous()
    e = x[:, 1::2, 1::2].contiguous()
    st = AxpyStencilFn.apply
    d_b = st(ops, -1.0, a, b, w[0])
    d_e = st(ops, -1.0, c, e, w[1])
    a = st(ops, 1.0, d_b, a, w[2])
    c = st(ops, 1.0, d_e, c, w[3])
    d_c = st(ops, -1.0, a, c, w[4])
    d_e = st(ops, -1.0, d_b, d_e, w[5])
    s = st(ops, 1.0, d_c, a, w[6])
    h_b = st(ops, 1.0, d_e, d_b, w[7])
    g = mg.detail_gain
    B, H2, W2, C = s.shape
    top = torch.stack([s, g * h_b], dim=3)
    bot = torch.stack([g * d_c, g * d_e], dim=3)
    return torch.stack([top, bot], dim=2).reshape(B, H2 * 2, W2 * 2, C)


LIFT_KERNEL = [True]            # False: the lifting transform runs as plain PyTorch (`LiftMerge.lift`)


class MergeFn4(Function):
    """fused2.StemFn2 in mode 'merge' with one more addend `extra` (B, H/2, W/2, C_out) on the GEMM result
    (the second-moment term of `MomentMerge`)."""

    @staticmethod
    def forward(ctx, ops, p, eps_e, eps_1, br, wb, xin, ppos, Wp, bp, ge, be, pos, g1, b1, extra):
        ctx.set_materialize_grads(False)
        tok = ops.merge_fwd(xin, ppos.reshape(-1), br)
        Wb = wb(Wp)
        B, H, W, K = tok.shape
        N = B * H * W
        y = _mm(tok.view(N, K), Wb.t()).view(B, H, W, -1)
        y += extra.to(br)
        x, h, gsum, st = ops.embed_fwd(y, bp, ge, be, pos, g1, b1, eps_e, eps_1, br)
        ctx.zk = (ops, br, tok, Wb, y, st, extra.dtype)
        ctx.save_for_backward(x, ppos, Wp, bp, ge, g1)
        return x, h, gsum

    @staticmethod
    def backward(ctx, Gd, gh, g_gs=None):
        ops, br, tok, Wb, y, st, edt = _f._take(ctx)
        x, ppos, Wp, bp, ge, g1 = ctx.saved_tensors
        Gd = _stream_grad(Gd, x)
        if gh is None:
            gh = torch.zeros(x.shape, dtype=br, device=x.device)
        g_y, g_ysum, g_ge, g_be, g_pos, g_g1, g_b1 = ops.embed_bwd(Gd, gh, x, y, st, bp, ge, g1, br, gm=g_gs)
        B, H, W, K = tok.shape
        N = B * H * W
        gy2 = g_y.view(N, -1)
        g_W = _cast(_mm(gy2.t(), tok.view(N, K)), Wp)
        g_tok = _mm(gy2, Wb).view(B, H, W, K)
        g_xin, g_mpos = ops.merge_bwd(g_tok, x.dtype)
        return (None, None, None, None, None, None,
                g_xin, g_mpos.view(ppos.shape), g_W, g_ysum, g_ge, g_be, g_pos, g_g1, g_b1, g_y.to(edt))


def merge_moment_term(mg, ops, x, br, amp, grad, mode):
    """Q s of `MomentMerge` for the fused merge entry: (B, H/2, W/2, C_out). The responses a = V x and the
    pooled products stay in float32 (as in the stem: products of bf16-rounded responses under the signed root
    lose precision); V and Q get their gradients through autograd (F.linear), the pooling through the stem's
    second-moment kernel when it is available."""
    lin = torch.nn.functional.linear
    with torch.autocast("cuda", enabled=False):
        xf = x.float()
        if mode != "kernel" or not hasattr(ops, "m2_fwd"):
            return mg.m2_Q(mg.moment_from_tokens(mg.m2_V(xf)))
        a = lin(xf, mg.m2_V.weight).contiguous()
        s = MomentFn.apply(ops, mg.mm_eps, br, a) if grad else ops.m2_fwd(a, mg.mm_eps, br)
    with (torch.autocast("cuda", dtype=torch.bfloat16) if amp else nullcontext()):
        return lin(s, mg.m2_Q.weight.to(s.dtype) if not amp else mg.m2_Q.weight)


def fused_forward(
    model, plan, ops, img, fuse_transitions=True, state=None,
    *, return_features=False, return_intermediates=None,
):
    """Jenith Vision fused forward (logits, final features, or multi-stage intermediates); None = caller falls back."""
    dev = img.device
    amp = dev.type == "cuda" and torch.is_autocast_enabled("cuda")
    if amp and torch.get_autocast_dtype("cuda") != torch.bfloat16:
        return None
    wd = model.patch_embed.proj.weight.dtype
    if img.dtype != wd or img.ndim != 4:
        return None
    br = _f.FORCE_BR or (torch.bfloat16 if amp else wd)
    pe = model.patch_embed
    p = pe.patch_size
    B, _, Hi, Wi = img.shape
    if Hi % p or Wi % p:
        return None
    H, W = Hi // p, Wi // p
    for st in plan:
        dmax = max(max(c.dilations) for c in st["blocks"])
        dmax = max([dmax] + [int(getattr(c.block, "gate_dilation", 0)) for c in st["blocks"]])
        dmax = max([dmax] + [max(c.block.cas_dils) for c, (m_, _) in zip(st["blocks"], st["modes"]) if m_ == "cas4"])   # V34
        if dmax >= min(H, W):
            return None          # reference switches to replicate padding here
        if st["merge"] is not None:
            if H % 2 or W % 2:
                return None
            H, W = H // 2, W // 2
    H, W = Hi // p, Wi // p

    state = state if state is not None else {}
    training = model.training
    grad = torch.is_grad_enabled()

    def wb(w, transposed=False):
        return cast_weight(w, br, transposed)

    x = h = gsum = None
    need_head = (not return_features) and (return_intermediates is None)
    is_identity_head = isinstance(model.head_fc, torch.nn.Identity)
    want = model.tap_stages() if (need_head and not is_identity_head and hasattr(model, "tap_stages")) else ()
    taps = {}
    intermediates = [] if return_intermediates is not None else None
    ac_off = torch.autocast("cuda", enabled=False) if amp else nullcontext()
    with ac_off:
        scales = None
        if training:
            key = ("drop", dev, br, wd)
            dp = state.get(key)
            if dp is None:
                dp = state[key] = drop_plan(plan, dev, br, wd)
            scales = drop_scales(dp, plan, True, B, br, wd, dev)
        bidx = 0
        for si, st in enumerate(plan):
            blocks = st["blocks"]
            b0 = blocks[0].block
            pos = _stage_pos(model.stage_pos[si], H, W)
            # ---- stage entry -------------------------------------------------
            m2 = si == 0 and getattr(pe, "m2_dim", 0)
            extra = moment_term(pe, ops, img, br, amp, grad, state.get("m2_mode", "torch"), wb) if m2 else None
            if m2 and getattr(pe, "fine", None) is not None:                 # V34: fine sidecar (autograd; added to
                with (torch.autocast("cuda", dtype=torch.bfloat16) if amp else nullcontext()):   # the stem's term)
                    extra = extra + pe.fine(img).to(extra.dtype)
            mm = si > 0 and hasattr(plan[si - 1]["merge"], "m2_V")          # V34: second-moment merge
            if mm:
                extra = merge_moment_term(plan[si - 1]["merge"], ops, x, br, amp, grad, state.get("m2_mode", "torch"))
            if si == 0:
                args = ("stem", p, pe.norm.eps, b0.norm1.eps, br, wb, img, pe.patch_pos,
                        pe.proj.weight, pe.proj.bias, pe.norm.weight, pe.norm.bias,
                        pos, b0.norm1.weight, b0.norm1.bias)
            else:
                mg = plan[si - 1]["merge"]
                if hasattr(mg, "lift"):                         # V34: wavelet lifting of the token grid
                    x = (lift_fused(mg, ops, x) if LIFT_KERNEL[0] else mg.lift(x)).contiguous()
                args = ("merge", 2, mg.norm.eps, b0.norm1.eps, br, wb, x, mg.merge_pos,
                        mg.proj.weight, mg.proj.bias, mg.norm.weight, mg.norm.bias,
                        pos, b0.norm1.weight, b0.norm1.bias)
            if grad:
                if m2:
                    x, h, gsum = StemFn3.apply(ops, *args[1:], extra)
                elif mm:
                    x, h, gsum = MergeFn4.apply(ops, *args[1:], extra)
                else:
                    x, h, gsum = StemFn2.apply(ops, *args)
            else:
                mode, pp, ee, e1, _, _, xin, ppos, Wp, bp, ge, be, _, g1, b1 = args
                tok = (ops.patchify_fwd(xin, ppos.reshape(-1), pp, br) if mode == "stem"
                       else ops.merge_fwd(xin, ppos.reshape(-1), br))
                Bt, Ht, Wt, K = tok.shape
                y = _mm(tok.view(-1, K), wb(Wp).t()).view(Bt, Ht, Wt, -1)
                del tok
                if m2 or mm:
                    y += extra.to(br)
                x, h, gsum, _ = ops.embed_fwd(y, bp, ge, be, pos, g1, b1, ee, e1, br)
                del y
            # ---- blocks ------------------------------------------------------
            hook5 = state.get("stage5") if grad else None          # round 5: the whole stage as one Function
            out5 = hook5(ops, st, blocks, br, scales, bidx, wb, x, h, gsum) if hook5 is not None else None
            if out5 is not None:
                x, h, gsum, bidx, blocks = out5, None, None, bidx + len(blocks), ()
            for bi, cfg in enumerate(blocks):
                P = _block_params(cfg)
                if cfg.has_next:
                    nb = blocks[bi + 1].block
                    P["gn"], P["bn"] = nb.norm1.weight, nb.norm1.bias
                r1, r2 = scales[bidx] if scales is not None else (None, None)
                bidx += 1
                mode, extras = st["modes"][bi]
                if mode == "glu":
                    if grad:
                        out = BlockFn2.apply(ops, cfg, br, r1, r2, wb, x, h, gsum, *_pack_block(P, cfg))
                    else:
                        out, _ = _f2.block_fwd(ops, cfg, br, x, h, gsum, r1, r2, P, False, wb)
                        out = out if cfg.has_next else out[0]
                elif mode == "cas4":                            # V34: cascade read on kernels
                    if grad:
                        out = BlockFnCas.apply(ops, cfg, len(extras), br, r1, r2, wb, x, h, gsum,
                                               *_pack_block(P, cfg), *extras)
                    else:
                        out, _ = block_fwd_cas(ops, cfg, br, x, h, gsum, r1, r2, P, extras, False, wb)
                        out = out if cfg.has_next else out[0]
                elif mode == "auto4":                           # V34
                    if grad:
                        out = BlockFn4.apply(ops, cfg, len(extras), br, r1, r2, wb, x, h, gsum,
                                             *_pack_block(P, cfg), *extras)
                    else:
                        out, _ = block_fwd4(ops, cfg, br, x, h, gsum, r1, r2, P, False, wb)
                        out = out if cfg.has_next else out[0]
                elif grad:
                    out = BlockFn3.apply(ops, cfg, mode, len(extras), br, r1, r2, wb, x, h, gsum,
                                         *_pack_block(P, cfg), *extras)
                else:
                    out, _ = block_fwd3(ops, cfg, mode, br, x, h, gsum, r1, r2, P, extras, False, wb)
                    out = out if cfg.has_next else out[0]
                if cfg.has_next:
                    x, h, gsum = out
                else:
                    x, h, gsum = out, None, None
            if return_intermediates is not None:
                keep, fmt, _ = return_intermediates
                if si in keep:
                    feat = x.permute(0, 3, 1, 2).contiguous() if fmt == "NCHW" else x
                    intermediates.append(feat)
            if si in want:
                taps[si] = x
            if st["merge"] is not None:
                H, W = H // 2, W // 2
        if return_features:
            return x
        if return_intermediates is not None:
            _, _, intermediates_only = return_intermediates
            return intermediates if intermediates_only else (x, intermediates)
        pooled = HeadFn.apply(ops, x) if grad else ops.head_fwd(x)
    pooled = model.head_norm(pooled)
    pooled = model.head_drop(pooled)
    pooled = model.head_proj(pooled)
    if is_identity_head:
        return pooled
    logits = model.head_fc(pooled)
    if taps:
        logits = logits + model.extra_logits(taps).to(logits.dtype)
    return logits
