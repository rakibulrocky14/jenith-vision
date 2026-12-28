"""Fused execution path for Jenith Vision V3.3 (`jenith_vision.model.JenithVisionNet33`). `fused.py` / `fused2.py` are untouched and
every block or transition that V3.3 did not change runs through the round-2 Functions unchanged.

What V3.3 adds, and how it runs here:

* second-moment embed (`MomentPatchEmbed`). The stem stays the fused StemFn (patchify -> GEMM ->
  LN + pos + LN1); the moment term Q s_p is one more addend of the GEMM result before the LayerNorm
  kernel (`StemFn3`, input `extra`). The term itself is computed by `moment_term`:
      mode "torch"   plain PyTorch autograd on the module (reference numerics, bf16 under autocast)
      mode "kernel"  ops.m2_fwd / ops.m2_bwd (triton_ops3 / emu3): one kernel reads the 4 x d cell
                     responses of a patch and writes its d(d+1)/2 signed-root moments
* neighbourhood-gated GLU (`JenithVisionBlock`, gate_dilation > 0), `BlockFn3`:
      mode "sgate"   two GEMMs of half the size ([zg, zv] = W1 h2, gate rows and value rows) and ONE fused
                     kernel: ops.sg_fwd computes v = silu(stencil_d(zg + bg; s)) * (zv + bv) with a
                     sliding window over the gate map (triton_ops3.sg_fwd_k; specification emu3.sg_fwd).
                     Backward: ops.sg_bwd = one kernel (d/dzv, d/d(stencil output), all parameter sums)
                     + the round-2 transposed stencil.
      mode "auto"    any other channel mixer (`_ffn_core` of the block): the mixer runs as a small
                     autograd graph inside the Function (forward under enable_grad on a detached input,
                     backward through torch.autograd.grad). Slower than a kernel, exact by construction;
                     used for the mixer variants that were only screened (reglu / relu2 / grn / partial gates).
  The rest of the block (FiLM, stencil steps, LayerScale, DropPath, both LayerNorms, residuals) is the
  round-2 code.
"""

from contextlib import nullcontext

import torch
from torch.autograd import Function

from . import fused as _f
from . import fused2 as _f2
from .fused import (BLOCK_KEYS, HeadFn, _block_params, _cast, _film_bwd, _film_fwd, _pack_block, _stage_pos,
                    _stream_grad, _unpack_block)
from .fused2 import BlockFn2, EntryFn2, StemFn2, _mm, cast_weight, drop_plan, drop_scales


def block_mode(blk, prefer="kernel"):
    """How the channel mixer of a block runs: "glu" (round-2 kernels), "sgate" or "auto"."""
    kind = getattr(blk, "ffn_kind", "glu")
    gd = int(getattr(blk, "gate_dilation", 0))
    if kind == "glu" and not gd:
        return "glu"
    if (kind == "glu" and prefer != "auto" and gd in (1, 2)
            and blk.gate_units == blk.fc2.in_features and blk.fc1.bias is not None):
        return "sgate"
    return "auto"


def extra_params(blk, mode):
    """Parameters of the mixer beyond fc1 / fc2 (appended to the flat parameter list of the Function)."""
    if mode == "sgate":
        return [blk.gstencil]
    if mode == "auto":
        out = []
        for name in ("gstencil", "grn_g", "grn_b"):
            p = getattr(blk, name, None)
            if p is not None:
                out.append(p)
        return out
    return []


# ----------------------------------------------------------------------------
# block cores
# ----------------------------------------------------------------------------

def _spatial_fwd(ops, cfg, br, x0, h1, gsum, r1, P, wb):
    """FiLM + stencil steps + LayerScale + DropPath + residual + LN2 (fused2.block_fwd, first half)."""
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
        else:
            Wmb, u = None, t
        mids.append((hin, t, Wmb))
        hin = u
    x1, h2, st2 = ops.ks_fwd(hin, x0, P["stencil"][S - 1], mod, P["ls1"], r1,
                             P["g2"], P["b2"], cfg.dilations[S - 1], cfg.eps2, br)
    return x1, h2, st2, (mod, film_saved, mids, hin)


def _spatial_bwd(ops, cfg, br, G2, g_h2, x1, st2, r1, P, sp):
    """Backward of `_spatial_fwd` (fused2.block_bwd, second half). Fills g; returns (G1, g_h1, g_gsum)."""
    mod, film_saved, mids, hin = sp
    B, H, W, C = x1.shape
    N = B * H * W
    S = cfg.steps
    g = {}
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
        gS, g_w[s], g_scale = ops.ks_mid_bwd_a(g_t, hin_s, P["stencil"][s], mod, cfg.dilations[s], br)
        g_mod[:, :C] += g_scale
        g_in = ops.ks_bwd_t(gS, P["stencil"][s], cfg.dilations[s], br)
    g_gsum, g["Wg1"], g["bg1"], g["Wg2"], g["bg2"] = _film_bwd(g_mod, film_saved, P["Wg1"], P["Wg2"], 1.0 / (H * W))
    g["stencil"] = torch.stack(g_w)
    g["Wmix"] = g_mix[:cfg.n_mix]
    return G1, g_in, g_gsum, g


def _amp_ctx(br, like):
    if br == torch.bfloat16 and like.is_cuda:
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


def _sgate_fwd(ops, blk, br, h2, P, gs, wb):
    """Neighbourhood-gated GLU: two half-size GEMMs (gate rows, value rows of fc1) + one fused kernel
    (ops.sg_fwd: stencil of the gate map, SiLU, product with the value map, both biases).
    Returns y2d (N, C) and what backward needs."""
    B, H, W, C = h2.shape
    N = B * H * W
    W1b = wb(P["W1"])                               # (2M, C): rows [gate; value]
    M = W1b.shape[0] // 2
    h = h2.view(N, C)
    zg = _mm(h, W1b[:M].t()).view(B, H, W, M)
    zv = _mm(h, W1b[M:].t()).view(B, H, W, M)
    d = blk.gate_dilation
    v = ops.sg_fwd(zg, zv, gs, P["bf1"], d, br).view(N, M)
    W2b = wb(P["W2"])
    y = _mm(v, W2b.t())
    return y, (W1b, W2b, zg, zv, v, M, d)


def _sgate_bwd(ops, br, gy2, h2, P, gs, saved):
    """Returns (g_h2 2-D, g_W1, g_bf1, g_W2, g_gstencil (9, M))."""
    W1b, W2b, zg, zv, v, M, d = saved
    B, H, W, C = h2.shape
    N = B * H * W
    h = h2.view(N, C)
    g_W2 = _mm(gy2.t(), v)
    g_v = _mm(gy2, W2b).view(B, H, W, M)
    g_zg, g_zv, g_gs, g_b1 = ops.sg_bwd(g_v, zg, zv, gs, P["bf1"], d, br)
    g_zg, g_zv = g_zg.view(N, M), g_zv.view(N, M)
    g_W1 = torch.cat([_mm(g_zg.t(), h), _mm(g_zv.t(), h)], dim=0)
    g_h2 = torch.addmm(_mm(g_zg, W1b[:M]), g_zv, W1b[M:])
    return g_h2, g_W1, g_b1, g_W2, g_gs


def block_fwd3(ops, cfg, mode, br, x0, h1, gsum, r1, r2, P, extras, keep, wb):
    """Forward of a V3.3 block whose mixer is not the plain GLU. Returns ((x2, hn, gsum_n), saved)."""
    B, H, W, C = x0.shape
    blk = cfg.block
    x1, h2, st2, sp = _spatial_fwd(ops, cfg, br, x0, h1, gsum, r1, P, wb)
    if mode == "sgate":
        y2d, fs = _sgate_fwd(ops, blk, br, h2, P, extras[0][0], wb)
        y, bias = y2d.view(B, H, W, C), P["bf2"]
    else:                                           # "auto": the module's own mixer as a small autograd graph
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
        bias = torch.zeros_like(P["bf2"])           # (the module's fc2 already added its bias)
    x2, hn, gsum_n, stn = ops.epi_fwd(x1, y, bias, P["ls2"], r2, P.get("gn"), P.get("bn"), cfg.eps_next, br)
    saved = (sp, x1, h2, st2, fs, y, bias, stn) if keep else None
    return (x2, hn, gsum_n), saved


def block_bwd3(ops, cfg, mode, br, G2d, g_hn, g_gsn, x2, r1, r2, P, extras, saved):
    sp, x1, h2, st2, fs, y, bias, stn = saved
    B, H, W, C = x1.shape
    N = B * H * W
    blk = cfg.block
    G2, g_y, g_gn, g_bn, g_ls2, g_bf2 = ops.epi_bwd(G2d, g_hn, x2, stn, P.get("gn"), y, bias, P["ls2"], r2, br, gm=g_gsn)
    g_extra = []
    if mode == "sgate":
        g_h2, g_W1, g_bf1, g_W2, g_gs = _sgate_bwd(ops, br, g_y.view(N, C), h2, P, extras[0][0], fs)
        g_h2 = g_h2.view(B, H, W, C)
        g_extra = [g_gs.unsqueeze(0)]
    else:
        h2r, y_in = fs
        mods = extra_params(blk, "auto")            # the module's own tensors (the leaves of the mixer graph)
        plist = [blk.fc1.weight, blk.fc1.bias, blk.fc2.weight, blk.fc2.bias] + mods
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


class BlockFn3(Function):
    @staticmethod
    def forward(ctx, ops, cfg, mode, n_extra, br, r1, r2, wb, x0, h1, gsum, *flat):
        ctx.set_materialize_grads(False)
        extras = list(flat[len(flat) - n_extra:]) if n_extra else []
        base = flat[:len(flat) - n_extra] if n_extra else flat
        P = _unpack_block(base, cfg)
        outs, saved = block_fwd3(ops, cfg, mode, br, x0, h1, gsum, r1, r2, P, extras, True, wb)
        ctx.zk = (ops, cfg, mode, n_extra, br, r1, r2, saved)
        ctx.save_for_backward(outs[0], *flat)
        return outs if cfg.has_next else outs[0]

    @staticmethod
    def backward(ctx, G2d, g_hn=None, g_gsn=None):
        ops, cfg, mode, n_extra, br, r1, r2, saved = _f._take(ctx)
        x2, *flat = ctx.saved_tensors
        extras = list(flat[len(flat) - n_extra:]) if n_extra else []
        base = flat[:len(flat) - n_extra] if n_extra else flat
        P = _unpack_block(base, cfg)
        G2d = _stream_grad(G2d, x2)
        if cfg.has_next and g_hn is None:
            g_hn = torch.zeros(x2.shape, dtype=br, device=x2.device)
        G1, g_h1, g_gsum, g, g_extra = block_bwd3(ops, cfg, mode, br, G2d, g_hn, g_gsn, x2, r1, r2, P, extras, saved)
        gflat = [g[k] for k in BLOCK_KEYS] + list(g["Wmix"])
        if cfg.has_next:
            gflat += [g["gn"], g["bn"]]
        gflat += g_extra
        gflat = [_cast(a, b) for a, b in zip(gflat, flat)]
        return (None, None, None, None, None, None, None, None, G1, g_h1, g_gsum, *gflat)


# ----------------------------------------------------------------------------
# stem with the second-moment term
# ----------------------------------------------------------------------------

class StemFn3(Function):
    """fused2.StemFn2 (mode 'stem') with one more addend `extra` (B, H, W, C) on the GEMM result."""

    @staticmethod
    def forward(ctx, ops, p, eps_e, eps_1, br, wb, xin, ppos, Wp, bp, ge, be, pos, g1, b1, extra):
        ctx.set_materialize_grads(False)
        tok = ops.patchify_fwd(xin, ppos.reshape(-1), p, br)
        Wb = wb(Wp)
        B, H, W, K = tok.shape
        N = B * H * W
        y = _mm(tok.view(N, K), Wb.t()).view(B, H, W, -1)
        y += extra.to(br)
        x, h, gsum, st = ops.embed_fwd(y, bp, ge, be, pos, g1, b1, eps_e, eps_1, br)
        ctx.zk = (ops, br, tok, y, st, extra.dtype)
        ctx.save_for_backward(x, ppos, Wp, bp, ge, g1)
        return x, h, gsum

    @staticmethod
    def backward(ctx, Gd, gh, g_gs=None):
        ops, br, tok, y, st, edt = _f._take(ctx)
        x, ppos, Wp, bp, ge, g1 = ctx.saved_tensors
        Gd = _stream_grad(Gd, x)
        if gh is None:
            gh = torch.zeros(x.shape, dtype=br, device=x.device)
        g_y, g_ysum, g_ge, g_be, g_pos, g_g1, g_b1 = ops.embed_bwd(Gd, gh, x, y, st, bp, ge, g1, br, gm=g_gs)
        B, H, W, K = tok.shape
        N = B * H * W
        g_W = _cast(_mm(g_y.view(N, -1).t(), tok.view(N, K)), Wp)
        g_ppos = (g_ysum @ Wp).view(ppos.shape)
        if ctx.needs_input_grad[6]:
            raise NotImplementedError("fused stem does not propagate gradients to the image")
        return (None, None, None, None, None, None,
                None, g_ppos, g_W, g_ysum, g_ge, g_be, g_pos, g_g1, g_b1, g_y.to(edt))


class MomentFn(Function):
    """s = signed-root second moment of the four cell responses of every patch (kernel mode)."""

    @staticmethod
    def forward(ctx, ops, eps, br, a):
        s = ops.m2_fwd(a, eps, br)
        ctx.zk = (ops, eps, br)
        ctx.save_for_backward(a, s)
        return s

    @staticmethod
    def backward(ctx, g_s):
        ops, eps, br = ctx.zk
        a, s = ctx.saved_tensors
        return None, None, None, ops.m2_bwd(g_s.contiguous(), a, s, eps, br)


def moment_term(pe, ops, img, br, amp, grad, mode, wb):
    """Q s_p of `MomentPatchEmbed` for the fused stem: (B, h, w, C) in the branch dtype."""
    if mode != "kernel" or not hasattr(ops, "m2_fwd"):
        with (torch.autocast("cuda", dtype=torch.bfloat16) if amp else nullcontext()):
            return pe.moment_term(img)
    # kernel mode: cell tokens by the patchify kernel (zero position term), V by a GEMM, the moments by
    # one kernel, Q by a GEMM. GEMMs through autograd (F.linear) so that V and Q get their gradients.
    # The cell responses stay in float32 even under autocast: products of bf16-rounded responses followed by
    # the signed root (slope 1 / (2 sqrt(eps)) at zero) cost ~20% relative error on dL/dV, measured on the
    # reference forward as well; the fp32 GEMM is 48 -> d on 4 tokens per patch, i.e. free.
    c = pe.cell
    zero = torch.zeros(pe.m2_V.in_features, dtype=img.dtype, device=img.device)
    u = ops.patchify_fwd(img, zero, c, img.dtype)                           # (B, 2h, 2w, 48), no grad
    with torch.autocast("cuda", enabled=False):
        a = torch.nn.functional.linear(u, pe.m2_V.weight.to(u.dtype)).contiguous()
        s = MomentFn.apply(ops, pe.m2_eps, br, a) if grad else ops.m2_fwd(a, pe.m2_eps, br)
    with (torch.autocast("cuda", dtype=torch.bfloat16) if amp else nullcontext()):
        return torch.nn.functional.linear(s, pe.m2_Q.weight.to(s.dtype) if not amp else pe.m2_Q.weight)


# ----------------------------------------------------------------------------
# runner
# ----------------------------------------------------------------------------

def fused_forward(model, plan, ops, img, fuse_transitions=True, state=None):
    """V3.3 replacement for JenithVisionNet33.forward (logits only); None = caller falls back.
    A copy of fused2.fused_forward with the stem term and the block dispatch added."""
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
        dmax = max([dmax] + [int(getattr(c.block, "gate_dilation", 0)) for c in st["blocks"]])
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
            m2 = si == 0 and getattr(pe, "m2_dim", 0)
            extra = moment_term(pe, ops, img, br, amp, grad, state.get("m2_mode", "torch"), wb) if m2 else None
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
                if m2:
                    x, h, gsum = StemFn3.apply(ops, *args[1:], extra)
                else:
                    x, h, gsum = StemFn2.apply(ops, *args)
            else:
                mode, pp, ee, e1, _, _, xin, ppos, Wp, bp, ge, be, _, g1, b1 = args
                tok = (ops.patchify_fwd(xin, ppos.reshape(-1), pp, br) if mode == "stem"
                       else ops.merge_fwd(xin, ppos.reshape(-1), br))
                Bt, Ht, Wt, K = tok.shape
                y = _mm(tok.view(-1, K), wb(Wp).t()).view(Bt, Ht, Wt, -1)
                del tok
                if m2:
                    y += extra.to(br)
                x, h, gsum, _ = ops.embed_fwd(y, bp, ge, be, pos, g1, b1, ee, e1, br)
                del y
            # ---- blocks ------------------------------------------------------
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
        logits = logits + model.extra_logits(taps).to(logits.dtype)
    return logits
