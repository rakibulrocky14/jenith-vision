"""Fused execution path for Jenith Vision built on the kernel ops.

The network is cut into a handful of autograd.Functions with hand-written
backward passes. Inside each Function the only things that touch a full
feature map are (a) the fused kernels from `ops` and (b) cuBLAS GEMMs:

    StemFn   patchify -> GEMM -> [LN_embed + pos + LN1 of block 0]
    BlockFn  FiLM MLP (tiny) -> [stencil step(s) + FiLM + LayerScale + DropPath
             + residual + LN2] -> GEMM fc1 -> [bias + GLU] -> GEMM fc2
             -> [bias + LayerScale + DropPath + residual + LN1 of next block]
    MergeFn  2x2 gather -> GEMM -> [LN_merge + pos + LN1 of next block]
    HeadFn   GAP + GMP

Private protocol between consecutive Functions: a producer hands the consumer
(x, h1, gsum) where h1 = LN1(x) rounded to the branch dtype and gsum is the
per-sample channel sum of h1 (FiLM input). The consumer returns d/dx through
the residual path and d/dh1 *including* the FiLM-mean path, and no gradient
for gsum. The producer's backward kernel adds LN1^T(d/dh1) to d/dx.
"""

from contextlib import nullcontext

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function

try:  # single-op SiLU derivative (falls back to the closed form)
    _silu_backward = torch.ops.aten.silu_backward
except Exception:  # pragma: no cover
    _silu_backward = None


# Debug/precompile hook: force the branch dtype regardless of device/autocast.
FORCE_BR = None

# Intermediate activations are dropped as soon as a Function's backward has
# run (the autograd node itself lives until the loss tensor dies, which in a
# training loop is the *next* step). Set False to allow retain_graph=True.
FREE_AFTER_BACKWARD = True


def _take(ctx):
    zk = ctx.zk
    if zk is None:
        raise RuntimeError("jenith_vision.kernels: second backward through the fused path; set "
                           "jenith_vision.kernels.fused.FREE_AFTER_BACKWARD = False to use retain_graph")
    if FREE_AFTER_BACKWARD:
        ctx.zk = None
    return zk


def _dsilu_mul(g, t):
    if _silu_backward is not None:
        return _silu_backward(g, t)
    sg = torch.sigmoid(t)
    return g * (sg * (1 + t * (1 - sg)))


def _mm(a2d, b2d):
    return torch.mm(a2d, b2d)


# ----------------------------------------------------------------------------
# cores (shared by the autograd Functions and the no-grad inference path)
# ----------------------------------------------------------------------------

FILM_DTYPE = None      # experiment: run the FiLM MLP in this dtype (None = fp32)


def _film_fwd(gsum, Wg1, bg1, Wg2, bg2, inv_hw):
    g = gsum * inv_hw
    if FILM_DTYPE is not None:               # forward-only experiment path
        d = FILM_DTYPE
        t = F.linear(g.to(d), Wg1.to(d), bg1.to(d))
        return F.linear(F.silu(t), Wg2.to(d), bg2.to(d)).to(gsum.dtype), None
    t = F.linear(g, Wg1, bg1)
    s = F.silu(t)
    return F.linear(s, Wg2, bg2), (g, t, s)


def _film_bwd(g_mod, saved, Wg1, Wg2, inv_hw):
    g, t, s = saved
    g_Wg2 = _mm(g_mod.t(), s)
    g_bg2 = g_mod.sum(0)
    g_t = _dsilu_mul(_mm(g_mod, Wg2), t)
    g_Wg1 = _mm(g_t.t(), g)
    g_bg1 = g_t.sum(0)
    g_gsum = _mm(g_t, Wg1) * inv_hw
    return g_gsum, g_Wg1, g_bg1, g_Wg2, g_bg2


def block_fwd(ops, cfg, br, x0, h1, gsum, r1, r2, P, keep):
    """P: dict of parameter tensors. Returns (x2, hn, gsum_n), saved-or-None."""
    B, H, W, C = x0.shape
    N = B * H * W
    S = cfg.steps
    mod, film_saved = _film_fwd(gsum, P["Wg1"], P["bg1"], P["Wg2"], P["bg2"], 1.0 / (H * W))
    hin = h1
    mids = []
    for s in range(S - 1):
        t = ops.ks_mid_fwd(hin, P["stencil"][s], mod, cfg.dilations[s], br)
        Wmb = P["Wmix"][s].to(br)
        u = _mm(t.view(N, C), Wmb.t()).view(B, H, W, C)
        mids.append((hin, t, Wmb))
        hin = u
    x1, h2, st2 = ops.ks_fwd(hin, x0, P["stencil"][S - 1], mod, P["ls1"], r1,
                             P["g2"], P["b2"], cfg.dilations[S - 1], cfg.eps2, br)
    W1b = P["W1"].to(br)
    z = _mm(h2.view(N, C), W1b.t())
    v = ops.glu_fwd(z, P["bf1"], br)
    W2b = P["W2"].to(br)
    y = _mm(v, W2b.t()).view(B, H, W, C)
    x2, hn, gsum_n, stn = ops.epi_fwd(x1, y, P["bf2"], P["ls2"], r2,
                                      P.get("gn"), P.get("bn"), cfg.eps_next, br)
    saved = None
    if keep:
        saved = (mod, film_saved, mids, hin, x1, h2, st2, W1b, z, v, W2b, y, stn)
    return (x2, hn, gsum_n), saved


def block_bwd(ops, cfg, br, G2d, g_hn, x2, h1, r1, r2, P, saved):
    """Returns (G wrt x0, g wrt h1, dict of parameter grads)."""
    mod, film_saved, mids, hin, x1, h2, st2, W1b, z, v, W2b, y, stn = saved
    B, H, W, C = x1.shape
    N = B * H * W
    S = cfg.steps
    g = {}
    G2, g_y, g["gn"], g["bn"], g["ls2"], g["bf2"] = ops.epi_bwd(
        G2d, g_hn, x2, stn, P.get("gn"), y, P["bf2"], P["ls2"], r2, br)
    gy2 = g_y.view(N, C)
    g["W2"] = _mm(gy2.t(), v)
    g_v = _mm(gy2, W2b)
    g_z, g["bf1"] = ops.glu_bwd(g_v, z, P["bf1"], br)
    g["W1"] = _mm(g_z.t(), h2.view(N, C))
    g_h2 = _mm(g_z, W1b).view(B, H, W, C)
    g_w = [None] * S
    G1, gS, g["g2"], g["b2"], g["ls1"], g_w[S - 1], g_mod = ops.ks_bwd_a(
        G2, g_h2, x1, st2, P["g2"], hin, P["stencil"][S - 1], mod, P["ls1"], r1,
        cfg.dilations[S - 1], br)
    g_mix = [None] * (S - 1)
    for s in range(S - 2, -1, -1):
        hin_s, t, Wmb = mids[s]
        g_u = ops.ks_bwd_b(gS, P["stencil"][s + 1], cfg.dilations[s + 1], None, br).view(N, C)
        g_mix[s] = _mm(g_u.t(), t.view(N, C))
        g_t = _mm(g_u, Wmb).view(B, H, W, C)
        gS, g_w[s], g_scale = ops.ks_mid_bwd_a(g_t, hin_s, P["stencil"][s], mod,
                                               cfg.dilations[s], br)
        g_mod[:, :C] += g_scale
    g_gsum, g["Wg1"], g["bg1"], g["Wg2"], g["bg2"] = _film_bwd(
        g_mod, film_saved, P["Wg1"], P["Wg2"], 1.0 / (H * W))
    g_h1 = ops.ks_bwd_b(gS, P["stencil"][0], cfg.dilations[0], g_gsum, br)
    g["stencil"] = torch.stack(g_w)
    g["Wmix"] = g_mix
    return G1, g_h1, g


# ----------------------------------------------------------------------------
# autograd Functions
# ----------------------------------------------------------------------------

BLOCK_KEYS = ("g2", "b2", "stencil", "Wg1", "bg1", "Wg2", "bg2", "ls1",
              "W1", "bf1", "W2", "bf2", "ls2")


def _pack_block(P, cfg):
    """Flat tensor list in a fixed order: BLOCK_KEYS, mix weights, [gn, bn]."""
    out = [P[k] for k in BLOCK_KEYS] + list(P["Wmix"])
    if cfg.has_next:
        out += [P["gn"], P["bn"]]
    return out


def _unpack_block(flat, cfg):
    P = dict(zip(BLOCK_KEYS, flat))
    nb = len(BLOCK_KEYS)
    P["Wmix"] = list(flat[nb:nb + cfg.n_mix])
    if cfg.has_next:
        P["gn"], P["bn"] = flat[nb + cfg.n_mix], flat[nb + cfg.n_mix + 1]
    return P


def _cast(g, ref):
    if g is None:
        return None
    return g if g.dtype == ref.dtype else g.to(ref.dtype)


def _stream_grad(G, x):
    """Incoming residual-stream gradient -> dense fp32 BHWC. Gradients that
    arrive from ordinary autograd nodes (e.g. the reference PatchMerge) can be
    strided views or another dtype; the kernels index raw contiguous memory."""
    if G is None:
        return torch.zeros_like(x)
    if G.dtype != x.dtype:
        G = G.to(x.dtype)
    return G if G.is_contiguous() else G.contiguous()


class BlockFn(Function):
    @staticmethod
    def forward(ctx, ops, cfg, br, r1, r2, x0, h1, gsum, *flat):
        ctx.set_materialize_grads(False)
        P = _unpack_block(flat, cfg)
        outs, saved = block_fwd(ops, cfg, br, x0, h1, gsum, r1, r2, P, True)
        ctx.zk = (ops, cfg, br, r1, r2, saved)
        ctx.save_for_backward(outs[0], h1, *flat)
        return outs if cfg.has_next else outs[0]

    @staticmethod
    def backward(ctx, G2d, g_hn=None, _g_gsum=None):
        ops, cfg, br, r1, r2, saved = _take(ctx)
        x2, h1, *flat = ctx.saved_tensors
        P = _unpack_block(flat, cfg)
        G2d = _stream_grad(G2d, x2)
        if cfg.has_next and g_hn is None:
            g_hn = torch.zeros(x2.shape, dtype=br, device=x2.device)
        G1, g_h1, g = block_bwd(ops, cfg, br, G2d, g_hn, x2, h1, r1, r2, P, saved)
        gflat = [g[k] for k in BLOCK_KEYS] + list(g["Wmix"])
        if cfg.has_next:
            gflat += [g["gn"], g["bn"]]
        gflat = [_cast(a, b) for a, b in zip(gflat, flat)]
        return (None, None, None, None, None, G1, g_h1, None, *gflat)


class StemFn(Function):
    """patchify -> GEMM -> LN_embed + pos + LN1. Also used for PatchMerge
    (mode='merge'), where the input is the previous stage's fp32 stream."""

    @staticmethod
    def forward(ctx, ops, mode, p, eps_e, eps_1, br, xin, ppos, Wp, bp, ge, be, pos, g1, b1):
        ctx.set_materialize_grads(False)
        if mode == "stem":
            tok = ops.patchify_fwd(xin, ppos.reshape(-1), p, br)
        else:
            tok = ops.merge_fwd(xin, ppos.reshape(-1), br)
        Wb = Wp.to(br)
        B, H, W, K = tok.shape
        N = B * H * W
        y = _mm(tok.view(N, K), Wb.t()).view(B, H, W, -1)
        x, h, gsum, st = ops.embed_fwd(y, bp, ge, be, pos, g1, b1, eps_e, eps_1, br)
        ctx.zk = (ops, mode, br, tok, Wb, y, st, xin.shape)
        ctx.save_for_backward(x, ppos, Wp, bp, ge, g1)
        return x, h, gsum

    @staticmethod
    def backward(ctx, Gd, gh, _g_gsum=None):
        ops, mode, br, tok, Wb, y, st, in_shape = _take(ctx)
        x, ppos, Wp, bp, ge, g1 = ctx.saved_tensors
        Gd = _stream_grad(Gd, x)
        if gh is None:
            gh = torch.zeros(x.shape, dtype=br, device=x.device)
        g_y, g_ysum, g_ge, g_be, g_pos, g_g1, g_b1 = ops.embed_bwd(
            Gd, gh, x, y, st, bp, ge, g1, br)
        B, H, W, K = tok.shape
        N = B * H * W
        gy2 = g_y.view(N, -1)
        g_W = _cast(_mm(gy2.t(), tok.view(N, K)), Wp)
        g_xin = None
        if mode == "stem":
            # patch_pos is added to every token, so its gradient is the
            # column-sum of d/dtok = (sum_n d/dy[n]) @ W: no N x K GEMM needed.
            g_ppos = (g_ysum @ Wp).view(ppos.shape)
            if ctx.needs_input_grad[6]:
                raise NotImplementedError("fused stem does not propagate gradients to the image")
        else:
            g_tok = _mm(gy2, Wb).view(B, H, W, K)
            g_xin, g_mpos = ops.merge_bwd(g_tok, x.dtype)
            g_ppos = g_mpos.view(ppos.shape)
        return (None, None, None, None, None, None,
                g_xin, g_ppos, g_W, g_ysum, g_ge, g_be, g_pos, g_g1, g_b1)


class EntryFn(Function):
    """Stage entry when transitions are NOT fused: h1 = LN1(x), gsum."""

    @staticmethod
    def forward(ctx, ops, eps, br, x, g1, b1):
        ctx.set_materialize_grads(False)
        _, h, gsum, st = ops.epi_fwd(x, None, None, None, None, g1, b1, eps, br)
        ctx.zk = (ops, br, st)
        ctx.save_for_backward(x, g1)
        return h, gsum

    @staticmethod
    def backward(ctx, gh, _g_gsum=None):
        ops, br, st = _take(ctx)
        x, g1 = ctx.saved_tensors
        if gh is None:
            return None, None, None, None, None, None
        G, _, g_g1, g_b1, _, _ = ops.epi_bwd(None, gh, x, st, g1, None, None, None, None, br)
        return None, None, None, G, g_g1, g_b1


class HeadFn(Function):
    @staticmethod
    def forward(ctx, ops, x):
        pooled = ops.head_fwd(x)
        ctx.zk = ops
        ctx.save_for_backward(x, pooled)
        return pooled

    @staticmethod
    def backward(ctx, gp):
        x, pooled = ctx.saved_tensors
        return None, ctx.zk.head_bwd(_cast(gp, x).contiguous(), x, pooled)


# ----------------------------------------------------------------------------
# plan + runner
# ----------------------------------------------------------------------------

class _BlockCfg:
    __slots__ = ("steps", "dilations", "eps2", "eps_next", "has_next", "drop_prob", "block", "n_mix")


def unsupported_reason(model):
    """None if `model` (a JenithVisionNet) can run on the fused path."""
    pe = model.patch_embed
    if not isinstance(pe.proj, nn.Linear):
        return "patch_mlp=True is not supported"
    if model.head_pool != "gap_gmp":
        return f"head_pool={model.head_pool!r} is not supported (gap_gmp only)"
    for mod in model.stages:
        if not isinstance(mod, nn.ModuleList):
            continue
        for blk in mod:
            if blk.stencil_backend != "depthwise" or blk.gate_proj is not None:
                return "needs stencil_backend='depthwise' with gate_groups=0"
            if blk.group_stencil is not None or blk.global_stencil is not None:
                return "group_stencil / global_pool_factor are not supported"
            if blk.checkpoint_spatial or blk.checkpoint_ffn or blk.res_norm is not None:
                return "activation checkpointing / residual_norm are not supported"
            if not blk.fast_branch_dtype:
                return "needs fast_branch_dtype=True"
    return None


def build_plan(model):
    stages = []
    for mod in model.stages:
        if isinstance(mod, nn.ModuleList):
            cfgs = []
            for i, blk in enumerate(mod):
                c = _BlockCfg()
                c.block = blk
                c.steps = blk.steps
                # V3.2b blocks may run their stencil steps without the C x C mixing matrix
                # (step_mix=False): then there are no mix weights at all
                c.n_mix = len(blk.step_mix)
                c.dilations = tuple(int(d) for d in blk.dilations)
                c.eps2 = blk.norm2.eps
                c.has_next = i + 1 < len(mod)
                c.eps_next = mod[i + 1].norm1.eps if c.has_next else 0.0
                dp = blk.drop_path
                c.drop_prob = float(getattr(dp, "drop_prob", 0.0))
                cfgs.append(c)
            stages.append({"blocks": cfgs, "merge": None})
        else:
            stages[-1]["merge"] = mod
    return stages


def _block_params(cfg):
    b = cfg.block
    P = {
        "g2": b.norm2.weight, "b2": b.norm2.bias, "stencil": b.stencil,
        "Wg1": b.global_mod[0].weight, "bg1": b.global_mod[0].bias,
        "Wg2": b.global_mod[2].weight, "bg2": b.global_mod[2].bias,
        "ls1": b.ls1, "W1": b.fc1.weight, "bf1": b.fc1.bias,
        "W2": b.fc2.weight, "bf2": b.fc2.bias, "ls2": b.ls2,
        "Wmix": [lin.weight for lin in b.step_mix],
    }
    return P


def _drop_scale(cfg, training, B, br, wd, device):
    """Same RNG consumption and keep/drop decision as the reference DropPath."""
    if not training or cfg.drop_prob == 0.0:
        return None
    keep = 1.0 - cfg.drop_prob
    rt = torch.rand((B, 1, 1, 1), dtype=br, device=device)
    return (torch.floor(rt + keep).to(wd) / keep).view(B)


def _stage_pos(pos_mod, H, W):
    p = pos_mod.pos
    if p.shape[1] != H or p.shape[2] != W:
        p = F.interpolate(p.permute(0, 3, 1, 2), size=(H, W), mode="bilinear",
                          align_corners=False).permute(0, 2, 3, 1)
    return p.reshape(H, W, -1)


def fused_forward(model, plan, ops, img, fuse_transitions=True):
    """Fused replacement for JenithVisionNet.forward (logits only).

    Returns None when this call cannot use the fused path (caller falls back).
    """
    dev = img.device
    amp = dev.type == "cuda" and torch.is_autocast_enabled("cuda")
    if amp and torch.get_autocast_dtype("cuda") != torch.bfloat16:
        return None
    wd = model.head_fc.weight.dtype
    if img.dtype != wd or img.ndim != 4:
        return None
    br = FORCE_BR or (torch.bfloat16 if amp else wd)
    pe = model.patch_embed
    p = pe.patch_size
    B, _, Hi, Wi = img.shape
    if Hi % p or Wi % p:
        return None
    H, W = Hi // p, Wi // p
    for st in plan:
        dmax = max(max(c.dilations) for c in st["blocks"])
        if dmax >= min(H, W):
            return None          # reference switches to replicate padding here
        if st["merge"] is not None:
            if H % 2 or W % 2:
                return None
            H, W = H // 2, W // 2
    H, W = Hi // p, Wi // p

    training = model.training
    grad = torch.is_grad_enabled()
    x = h = gsum = None
    want = model.tap_stages() if hasattr(model, "tap_stages") else ()       # V3.2b head extensions
    taps = {}
    ac_off = torch.autocast("cuda", enabled=False) if amp else nullcontext()
    with ac_off:
        for si, st in enumerate(plan):
            blocks = st["blocks"]
            b0 = blocks[0].block
            pos = _stage_pos(model.stage_pos[si], H, W)
            # ---- stage entry -------------------------------------------------
            if fuse_transitions:
                if si == 0:
                    args = ("stem", p, pe.norm.eps, b0.norm1.eps, br, img, pe.patch_pos,
                            pe.proj.weight, pe.proj.bias, pe.norm.weight, pe.norm.bias,
                            pos, b0.norm1.weight, b0.norm1.bias)
                else:
                    mg = plan[si - 1]["merge"]
                    args = ("merge", 2, mg.norm.eps, b0.norm1.eps, br, x, mg.merge_pos,
                            mg.proj.weight, mg.proj.bias, mg.norm.weight, mg.norm.bias,
                            pos, b0.norm1.weight, b0.norm1.bias)
                if grad:
                    x, h, gsum = StemFn.apply(ops, *args)
                else:
                    mode, pp, ee, e1, _, xin, ppos, Wp, bp, ge, be, _, g1, b1 = args
                    tok = (ops.patchify_fwd(xin, ppos.reshape(-1), pp, br) if mode == "stem"
                           else ops.merge_fwd(xin, ppos.reshape(-1), br))
                    Bt, Ht, Wt, K = tok.shape
                    y = _mm(tok.view(-1, K), Wp.to(br).t()).view(Bt, Ht, Wt, -1)
                    del tok
                    x, h, gsum, _ = ops.embed_fwd(y, bp, ge, be, pos, g1, b1, ee, e1, br)
                    del y
            else:
                with (torch.autocast("cuda", dtype=torch.bfloat16) if amp else nullcontext()):
                    x = pe(img) if si == 0 else plan[si - 1]["merge"](x)
                x = (x + pos).contiguous()
                if grad:
                    h, gsum = EntryFn.apply(ops, b0.norm1.eps, br, x, b0.norm1.weight, b0.norm1.bias)
                else:
                    _, h, gsum, _ = ops.epi_fwd(x, None, None, None, None,
                                                b0.norm1.weight, b0.norm1.bias, b0.norm1.eps, br)
            # ---- blocks ------------------------------------------------------
            for bi, cfg in enumerate(blocks):
                P = _block_params(cfg)
                if cfg.has_next:
                    nb = blocks[bi + 1].block
                    P["gn"], P["bn"] = nb.norm1.weight, nb.norm1.bias
                r1 = _drop_scale(cfg, training, B, br, wd, dev)
                r2 = _drop_scale(cfg, training, B, br, wd, dev)
                if grad:
                    out = BlockFn.apply(ops, cfg, br, r1, r2, x, h, gsum, *_pack_block(P, cfg))
                    if cfg.has_next:
                        x, h, gsum = out
                    else:
                        x, h, gsum = out, None, None
                else:
                    (x, h, gsum), _ = block_fwd(ops, cfg, br, x, h, gsum, r1, r2, P, False)
            if si in want:
                taps[si] = x
            if st["merge"] is not None:
                H, W = H // 2, W // 2
        pooled = HeadFn.apply(ops, x) if grad else ops.head_fwd(x)
    pooled = model.head_norm(pooled)
    pooled = model.head_drop(pooled)
    pooled = model.head_proj(pooled)
    logits = model.head_fc(pooled)
    if taps:
        # plain PyTorch on the tapped stage outputs (fp32 inside): second-order pooling / multi-stage head
        logits = logits + model.extra_logits(taps).to(logits.dtype)
    return logits
