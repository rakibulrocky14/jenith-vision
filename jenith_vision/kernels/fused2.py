"""Round-2 fused execution path (same model, same forward kernels as round 1).

What changed against `fused.py` (which is kept as the round-1 path):

* Backward of the spatial half of every block. Round 1:
      ks_bwd_a  (LN2^T + stencil recompute + 14 parameter sums; out of registers)
      ks_bwd_b  (transposed stencil of a bf16 copy of the gradient)
  Round 2:
      ln_bwd    (LN2^T only: a streaming kernel)
      ks_bwd_c  (transposed stencil of the fp32 stream gradient; the stencil /
                 FiLM / LayerScale parameter sums fall out of the same window)
  See emu2.py for the identity that makes this possible.
* Protocol: the consumer returns d/dh1 WITHOUT the FiLM-mean path and returns
  that path as the gradient of `gsum` (B, C); the producer's backward kernel
  adds it in fp32 before its LayerNorm backward.
* DropPath scales for the whole network are derived with a handful of batched
  ops (the RNG calls themselves are unchanged: same order, same values as the
  reference).
* Optional frozen-weight inference: bf16 copies of the GEMM weights are cached
  and refreshed in place when a parameter's version counter moves.
"""

from contextlib import nullcontext

import torch
from torch.autograd import Function

from . import fused as _f
from .fused import (BLOCK_KEYS, HeadFn, _block_params, _cast, _film_bwd, _film_fwd,
                    _pack_block, _stage_pos, _stream_grad, _unpack_block)


def _mm(a, b):
    return _f._mm(a, b)                 # one hook for the profiler (bench_profile.py)


# ----------------------------------------------------------------------------
# bf16 copies of the GEMM weights
# ----------------------------------------------------------------------------

def cast_weight(w, br, transposed=False):
    """Branch-dtype copy of a GEMM weight; `transposed` gives a contiguous W^T
    (one dtype-converting copy either way)."""
    if not transposed:
        return w.detach().to(br)
    t = torch.empty((w.shape[1], w.shape[0]), dtype=br, device=w.device)
    t.copy_(w.detach().t())
    return t


class WeightCache:
    """bf16 shadows of fp32 weights for frozen-weight inference.

    A shadow is refreshed IN PLACE when the parameter's autograd version counter
    or storage changes, so its address stays valid inside a captured CUDA
    graph. In-place writes through `param.data` do not move the version
    counter: call `invalidate()` after such writes."""

    def __init__(self):
        self.entries = {}

    def get(self, w, br, transposed=False):
        if w.dtype == br and not transposed:
            return w
        key = (id(w), transposed)
        src = w.detach().t() if transposed else w.detach()
        e = self.entries.get(key)
        if e is not None and e[3].dtype == br and e[3].shape == src.shape and e[3].device == w.device:
            if e[1] != w._version or e[2] != w.data_ptr():
                e[3].copy_(src)
                e[1], e[2] = w._version, w.data_ptr()
            return e[3]
        t = cast_weight(w, br, transposed)
        self.entries[key] = [w, w._version, w.data_ptr(), t, transposed]
        return t

    def refresh(self):
        """Bring every shadow up to date; returns the number refreshed."""
        n = 0
        for e in self.entries.values():
            w = e[0]
            if e[1] != w._version or e[2] != w.data_ptr():
                e[3].copy_(w.detach().t() if e[4] else w.detach())
                e[1], e[2] = w._version, w.data_ptr()
                n += 1
        return n

    def invalidate(self):
        for e in self.entries.values():
            e[1] = -1

    def __deepcopy__(self, memo):          # an EMA deepcopy of the model starts with an empty cache
        return WeightCache()


# ----------------------------------------------------------------------------
# DropPath
# ----------------------------------------------------------------------------

def _bf16_grid(dev):
    """Every non-negative bf16 value up to 1.0 (everything torch.rand can return), ascending."""
    v = torch.arange(0, 1 << 15, dtype=torch.int32, device=dev).to(torch.int16).view(torch.bfloat16)
    return v[(v >= 0) & (v <= 1)]


def drop_plan(plan, dev, br, wd):
    """Per-(device, dtype) constants for the batched DropPath scales.

    The reference (and round 1) evaluate, per block,
        floor(rt + keep).to(wd) / keep        rt = torch.rand((B,1,1,1), dtype=br)
    with `keep` a Python scalar. Scalar arithmetic is not the same as tensor
    arithmetic bit for bit (CUDA multiplies by a reciprocal, and a scalar added
    to a bf16 tensor is not rounded to bf16 first), so nothing is re-derived
    here: the keep/drop decision and the scale are both read off the reference
    expression itself.
      * scale  = ones(()) / keep, the same scalar division;
      * bf16:  the decision floor(rt + keep) is evaluated once on every bf16
               value in [0, 1]; it is a step function, so a per-block threshold
               reproduces it exactly (checked, else the per-block path is used);
      * same dtype for rt and the stream: scalar and tensor addition coincide
               (checked on a sample)."""
    keeps = []
    for st in plan:
        for c in st["blocks"]:
            if c.drop_prob > 0.0:
                keeps += [1.0 - c.drop_prob] * 2
    if not keeps:
        return {"n": 0}
    one = torch.ones((), dtype=wd, device=dev)
    out = {"n": len(keeps), "ok": True,
           "scale": torch.stack([one / k for k in keeps]).view(-1, 1)}
    uniq = sorted(set(keeps))
    if br == wd:
        out["kf"] = torch.tensor(keeps, dtype=wd, device=dev).view(-1, 1)
        v = torch.rand(8192, dtype=br, generator=torch.Generator().manual_seed(0)).to(dev)   # private generator
        for k in uniq:
            kk = torch.tensor(k, dtype=wd, device=dev)
            out["ok"] = out["ok"] and bool(torch.equal(torch.floor(v + k).to(wd) / k,
                                                       torch.floor(v + kk) * (one / k)))
    else:
        v = _bf16_grid(dev)
        thr = {}
        for k in uniq:
            kept = torch.floor(v + k) >= 1                  # the reference decision on every possible draw
            n_drop = int((~kept).sum().item())
            step = bool(kept[n_drop:].all().item()) and not bool(kept[:n_drop].any().item())
            exact = bool(torch.equal(torch.floor(v + k).to(wd) / k, kept.to(wd) * (one / k)))
            out["ok"] = out["ok"] and step and exact and n_drop < v.numel()
            thr[k] = v[min(n_drop, v.numel() - 1)]
        out["thr"] = torch.stack([thr[k] for k in keeps]).view(-1, 1)
    return out


def drop_scales(dp, plan, training, B, br, wd, dev):
    """List of per-block (r1, r2) scale vectors (None = no DropPath).

    The reference draws `torch.rand((B,1,1,1), dtype=h.dtype)` twice per block,
    in block order, and nothing else consumes the generator in between, so all
    draws can be issued up front without changing a single random number."""
    out = []
    if not training or dp["n"] == 0:
        for st in plan:
            out += [(None, None)] * len(st["blocks"])
        return out
    if not dp["ok"]:
        for st in plan:
            for c in st["blocks"]:
                out.append((_f._drop_scale(c, True, B, br, wd, dev), _f._drop_scale(c, True, B, br, wd, dev)))
        return out
    rts = []
    for st in plan:
        for c in st["blocks"]:
            if c.drop_prob > 0.0:
                rts.append(torch.rand((B, 1, 1, 1), dtype=br, device=dev))
                rts.append(torch.rand((B, 1, 1, 1), dtype=br, device=dev))
    rt = torch.stack(rts).view(len(rts), B)
    if br != wd:
        R = (rt >= dp["thr"]).to(wd) * dp["scale"]
    else:
        R = torch.floor(rt + dp["kf"]) * dp["scale"]
    i = 0
    for st in plan:
        for c in st["blocks"]:
            if c.drop_prob > 0.0:
                out.append((R[i], R[i + 1]))
                i += 2
            else:
                out.append((None, None))
    return out


# ----------------------------------------------------------------------------
# block cores
# ----------------------------------------------------------------------------

def block_fwd(ops, cfg, br, x0, h1, gsum, r1, r2, P, keep, wb):
    """Forward of one block (same kernels and numerics as round 1).
    `wb(w)` returns the branch-dtype copy of a GEMM weight."""
    B, H, W, C = x0.shape
    N = B * H * W
    S = cfg.steps
    mod, film_saved = _film_fwd(gsum, P["Wg1"], P["bg1"], P["Wg2"], P["bg2"], 1.0 / (H * W))
    hin = h1
    mids = []
    for s in range(S - 1):
        t = ops.ks_mid_fwd(hin, P["stencil"][s], mod, cfg.dilations[s], br)
        if cfg.n_mix:
            Wmb = wb(P["Wmix"][s])
            u = _mm(t.view(N, C), Wmb.t()).view(B, H, W, C)
        else:                                   # V3.2b mix-less step: stencil -> SiLU -> stencil
            Wmb, u = None, t
        mids.append((hin, t, Wmb))
        hin = u
    x1, h2, st2 = ops.ks_fwd(hin, x0, P["stencil"][S - 1], mod, P["ls1"], r1,
                             P["g2"], P["b2"], cfg.dilations[S - 1], cfg.eps2, br)
    if ops.use_ffn1(C, br, h2, keep):           # fc1 GEMM with the bias + GLU in its epilogue
        W1t = wb(P["W1"], True)                 # W1^T, (C, 2M), contiguous
        v, z = ops.ffn1(h2.view(N, C), W1t, P["bf1"], keep, br)
        W1b = W1t.t()
    else:
        W1b = wb(P["W1"])
        z = _mm(h2.view(N, C), W1b.t())
        v = ops.glu_fwd(z, P["bf1"], br)
    W2b = wb(P["W2"])
    y = _mm(v, W2b.t()).view(B, H, W, C)
    x2, hn, gsum_n, stn = ops.epi_fwd(x1, y, P["bf2"], P["ls2"], r2,
                                      P.get("gn"), P.get("bn"), cfg.eps_next, br)
    saved = None
    if keep:
        saved = (mod, film_saved, mids, hin, x1, h2, st2, W1b, z, v, W2b, y, stn)
    return (x2, hn, gsum_n), saved


def block_bwd(ops, cfg, br, G2d, g_hn, g_gsn, x2, r1, r2, P, saved):
    """Returns (G wrt x0, g wrt h1 [stencil path only], g wrt gsum, parameter grads)."""
    mod, film_saved, mids, hin, x1, h2, st2, W1b, z, v, W2b, y, stn = saved
    B, H, W, C = x1.shape
    N = B * H * W
    S = cfg.steps
    g = {}
    G2, g_y, g["gn"], g["bn"], g["ls2"], g["bf2"] = ops.epi_bwd(
        G2d, g_hn, x2, stn, P.get("gn"), y, P["bf2"], P["ls2"], r2, br, gm=g_gsn)
    gy2 = g_y.view(N, C)
    g["W2"] = _mm(gy2.t(), v)
    if ops.use_gvglu(C, br, gy2):               # fc2^T GEMM with the GLU backward in its epilogue
        g_z, g["bf1"] = ops.gvglu(gy2, W2b, z, P["bf1"], br)
    else:
        g_v = _mm(gy2, W2b)
        g_z, g["bf1"] = ops.glu_bwd(g_v, z, P["bf1"], br)
    g["W1"] = _mm(g_z.t(), h2.view(N, C))
    g_h2 = _mm(g_z, W1b).view(B, H, W, C)
    G1, g["g2"], g["b2"] = ops.ln_bwd(G2, g_h2, x1, st2, P["g2"], br)
    g_w = [None] * S
    g_in, g_w[S - 1], g["ls1"], g_mod = ops.ks_bwd_c(
        G1, r1, hin, P["stencil"][S - 1], mod, P["ls1"], cfg.dilations[S - 1], br)
    g_mix = [None] * (S - 1)
    for s in range(S - 2, -1, -1):
        hin_s, t, Wmb = mids[s]
        if Wmb is not None:
            g_u = g_in.view(N, C)
            g_mix[s] = _mm(g_u.t(), t.view(N, C))
            g_t = _mm(g_u, Wmb).view(B, H, W, C)
        else:
            g_t = g_in
        gS, g_w[s], g_scale = ops.ks_mid_bwd_a(g_t, hin_s, P["stencil"][s], mod,
                                               cfg.dilations[s], br)
        g_mod[:, :C] += g_scale
        g_in = ops.ks_bwd_t(gS, P["stencil"][s], cfg.dilations[s], br)
    g_gsum, g["Wg1"], g["bg1"], g["Wg2"], g["bg2"] = _film_bwd(
        g_mod, film_saved, P["Wg1"], P["Wg2"], 1.0 / (H * W))
    g["stencil"] = torch.stack(g_w)
    g["Wmix"] = g_mix[:cfg.n_mix]
    return G1, g_in, g_gsum, g


# ----------------------------------------------------------------------------
# autograd Functions
# ----------------------------------------------------------------------------

class BlockFn2(Function):
    @staticmethod
    def forward(ctx, ops, cfg, br, r1, r2, wb, x0, h1, gsum, *flat):
        ctx.set_materialize_grads(False)
        P = _unpack_block(flat, cfg)
        outs, saved = block_fwd(ops, cfg, br, x0, h1, gsum, r1, r2, P, True, wb)
        ctx.zk = (ops, cfg, br, r1, r2, saved)
        ctx.save_for_backward(outs[0], *flat)
        return outs if cfg.has_next else outs[0]

    @staticmethod
    def backward(ctx, G2d, g_hn=None, g_gsn=None):
        ops, cfg, br, r1, r2, saved = _f._take(ctx)
        x2, *flat = ctx.saved_tensors
        P = _unpack_block(flat, cfg)
        G2d = _stream_grad(G2d, x2)
        if cfg.has_next and g_hn is None:
            g_hn = torch.zeros(x2.shape, dtype=br, device=x2.device)
        G1, g_h1, g_gsum, g = block_bwd(ops, cfg, br, G2d, g_hn, g_gsn, x2, r1, r2, P, saved)
        gflat = [g[k] for k in BLOCK_KEYS] + list(g["Wmix"])
        if cfg.has_next:
            gflat += [g["gn"], g["bn"]]
        gflat = [_cast(a, b) for a, b in zip(gflat, flat)]
        return (None, None, None, None, None, None, G1, g_h1, g_gsum, *gflat)


class StemFn2(Function):
    """patchify -> GEMM -> LN_embed + pos + LN1 (mode='merge': PatchMerge)."""

    @staticmethod
    def forward(ctx, ops, mode, p, eps_e, eps_1, br, wb, xin, ppos, Wp, bp, ge, be, pos, g1, b1):
        ctx.set_materialize_grads(False)
        if mode == "stem":
            tok = ops.patchify_fwd(xin, ppos.reshape(-1), p, br)
        else:
            from . import h100 as _H
            tok = _H.get("merge_fwd", ops.merge_fwd, xin, br)(xin, ppos.reshape(-1), br)
        Wb = wb(Wp)
        B, H, W, K = tok.shape
        N = B * H * W
        y = _mm(tok.view(N, K), Wb.t()).view(B, H, W, -1)
        x, h, gsum, st = ops.embed_fwd(y, bp, ge, be, pos, g1, b1, eps_e, eps_1, br)
        ctx.zk = (ops, mode, br, tok, Wb, y, st, xin.shape)
        ctx.save_for_backward(x, ppos, Wp, bp, ge, g1)
        return x, h, gsum

    @staticmethod
    def backward(ctx, Gd, gh, g_gs=None):
        ops, mode, br, tok, Wb, y, st, in_shape = _f._take(ctx)
        x, ppos, Wp, bp, ge, g1 = ctx.saved_tensors
        Gd = _stream_grad(Gd, x)
        if gh is None:
            gh = torch.zeros(x.shape, dtype=br, device=x.device)
        g_y, g_ysum, g_ge, g_be, g_pos, g_g1, g_b1 = ops.embed_bwd(
            Gd, gh, x, y, st, bp, ge, g1, br, gm=g_gs)
        B, H, W, K = tok.shape
        N = B * H * W
        gy2 = g_y.view(N, -1)
        g_W = _cast(_mm(gy2.t(), tok.view(N, K)), Wp)
        g_xin = None
        if mode == "stem":
            g_ppos = (g_ysum @ Wp).view(ppos.shape)
            if ctx.needs_input_grad[7]:
                raise NotImplementedError("fused stem does not propagate gradients to the image")
        else:
            g_tok = _mm(gy2, Wb).view(B, H, W, K)
            g_xin, g_mpos = ops.merge_bwd(g_tok, x.dtype)
            g_ppos = g_mpos.view(ppos.shape)
        return (None, None, None, None, None, None, None,
                g_xin, g_ppos, g_W, g_ysum, g_ge, g_be, g_pos, g_g1, g_b1)


class EntryFn2(Function):
    """Stage entry when transitions are NOT fused: h1 = LN1(x), gsum."""

    @staticmethod
    def forward(ctx, ops, eps, br, x, g1, b1):
        ctx.set_materialize_grads(False)
        _, h, gsum, st = ops.epi_fwd(x, None, None, None, None, g1, b1, eps, br)
        ctx.zk = (ops, br, st)
        ctx.save_for_backward(x, g1)
        return h, gsum

    @staticmethod
    def backward(ctx, gh, g_gs=None):
        ops, br, st = _f._take(ctx)
        x, g1 = ctx.saved_tensors
        if gh is None:
            if g_gs is None:
                return None, None, None, None, None, None
            gh = torch.zeros(x.shape, dtype=br, device=x.device)
        G, _, g_g1, g_b1, _, _ = ops.epi_bwd(None, gh, x, st, g1, None, None, None, None, br, gm=g_gs)
        return None, None, None, G, g_g1, g_b1


# ----------------------------------------------------------------------------
# runner
# ----------------------------------------------------------------------------

def fused_forward(model, plan, ops, img, fuse_transitions=True, state=None):
    """Round-2 replacement for JenithVisionNet.forward (logits only).
    Returns None when this call cannot use the fused path (caller falls back)."""
    dev = img.device
    amp = dev.type == "cuda" and torch.is_autocast_enabled("cuda")
    if amp and torch.get_autocast_dtype("cuda") != torch.bfloat16:
        return None
    wd = model.head_fc.weight.dtype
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
    wcache = state.get("wcache") if (state.get("freeze_weights") and not grad and not training) else None
    if wcache is not None:
        def wb(w, transposed=False):
            return wcache.get(w, br, transposed)
    else:
        def wb(w, transposed=False):
            return cast_weight(w, br, transposed)

    x = h = gsum = None
    want = model.tap_stages() if hasattr(model, "tap_stages") else ()
    taps = {}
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
            if fuse_transitions:
                if si == 0:
                    args = ("stem", p, pe.norm.eps, b0.norm1.eps, br, wb, img, pe.patch_pos,
                            pe.proj.weight, pe.proj.bias, pe.norm.weight, pe.norm.bias,
                            pos, b0.norm1.weight, b0.norm1.bias)
                else:
                    mg = plan[si - 1]["merge"]
                    args = ("merge", 2, mg.norm.eps, b0.norm1.eps, br, wb, x, mg.merge_pos,
                            mg.proj.weight, mg.proj.bias, mg.norm.weight, mg.norm.bias,
                            pos, b0.norm1.weight, b0.norm1.bias)
                if grad:
                    x, h, gsum = StemFn2.apply(ops, *args)
                else:
                    mode, pp, ee, e1, _, _, xin, ppos, Wp, bp, ge, be, _, g1, b1 = args
                    tok = (ops.patchify_fwd(xin, ppos.reshape(-1), pp, br) if mode == "stem"
                           else ops.merge_fwd(xin, ppos.reshape(-1), br))
                    Bt, Ht, Wt, K = tok.shape
                    y = _mm(tok.view(-1, K), wb(Wp).t()).view(Bt, Ht, Wt, -1)
                    del tok
                    x, h, gsum, _ = ops.embed_fwd(y, bp, ge, be, pos, g1, b1, ee, e1, br)
                    del y
            else:
                with (torch.autocast("cuda", dtype=torch.bfloat16) if amp else nullcontext()):
                    x = pe(img) if si == 0 else plan[si - 1]["merge"](x)
                x = (x + pos).contiguous()
                if grad:
                    h, gsum = EntryFn2.apply(ops, b0.norm1.eps, br, x, b0.norm1.weight, b0.norm1.bias)
                else:
                    _, h, gsum, _ = ops.epi_fwd(x, None, None, None, None,
                                                b0.norm1.weight, b0.norm1.bias, b0.norm1.eps, br)
            # ---- blocks ------------------------------------------------------
            for bi, cfg in enumerate(blocks):
                P = _block_params(cfg)
                if cfg.has_next:
                    nb = blocks[bi + 1].block
                    P["gn"], P["bn"] = nb.norm1.weight, nb.norm1.bias
                r1, r2 = scales[bidx] if scales is not None else (None, None)
                bidx += 1
                if grad:
                    out = BlockFn2.apply(ops, cfg, br, r1, r2, wb, x, h, gsum, *_pack_block(P, cfg))
                    if cfg.has_next:
                        x, h, gsum = out
                    else:
                        x, h, gsum = out, None, None
                else:
                    (x, h, gsum), _ = block_fwd(ops, cfg, br, x, h, gsum, r1, r2, P, False, wb)
            if si in want:
                taps[si] = x
            if st["merge"] is not None:
                H, W = H // 2, W // 2
        he = getattr(model, "head_expand", None)
        if he is not None:                      # V3.2b: per-token Linear + SiLU before pooling (7x7 grid:
            # a small GEMM, left to PyTorch/cuBLAS and autograd; same autocast state as the reference)
            with (torch.autocast("cuda", dtype=torch.bfloat16) if amp else nullcontext()):
                x = torch.nn.functional.silu(he(x)).to(wd).contiguous()
        pooled = HeadFn.apply(ops, x) if grad else ops.head_fwd(x)
    pooled = model.head_norm(pooled)
    pooled = model.head_drop(pooled)
    pooled = model.head_proj(pooled)
    logits = model.head_fc(pooled)
    if taps:
        # V3.2b head extensions (second-order pooling / multi-stage head): plain PyTorch on the tapped
        # stage outputs, fp32 inside (jenith_vision.model.JenithBaseNet.extra_logits), autograd for the backward
        logits = logits + model.extra_logits(taps).to(logits.dtype)
    return logits
