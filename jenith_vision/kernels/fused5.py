"""Round 5 training path for Jenith Vision: one autograd Function per STAGE (jenith_vision.kernels/triton_ops5t.py).
NEW file; rounds 1-4 are untouched apart from a three-line hook in fused4.fused_forward (state["stage5"]).

Same function as the round-4 path (fused2.block_fwd / fused4.block_fwd_cas), rearranged so that fewer token-sized
tensors are written and read per block:

  * the block output is written by the fc2 product itself: x2 = x1 + v' W2'^T + r2 b2' (f2t), with LayerScale folded
    into the bf16 weights (W2' = diag(ls2) W2, b2' = ls2 b2) and the DropPath scale folded into v' = r2 v where v is
    produced (ffn1r / ffn2r). The fc2 output y is never stored.
  * the next block's LN1 output is never stored either: its statistics are computed once (rsx), the stencil
    normalises its nine taps on load (ksx forward, ks_bwd_cn backward) and FiLM's pooled input comes from the
    per-sample sums of the normalised values.
  * backward: G_x2 is read by the GEMMs directly (no g_y = r2 ls2 G_x2 tensor); the gradients of W2, b2 and ls2
    follow from dL/dW2' and dL/db2' by the chain rule on weight-sized tensors; LN1's backward of block i (lnb) also
    returns the per-sample sums of G that block i-1 needs for dL/db2'.

The first block of a stage reads the real LN1 output of the stem / merge entry (existing kernels ks_fwd / ks_bwd_c),
so the stage Function has the same inputs and gradient outputs as a chain of round-4 block Functions.
Covered: bf16 stream, one stencil step per block, plain GLU blocks and kernel-covered cascade blocks. Anything else:
the hook returns None and the stage runs through the round-4 Functions.
"""

import torch
from torch.autograd import Function

from . import fused as _f
from . import fused4 as _f4
from . import h100 as _H
from . import triton_ops5 as O5
from . import triton_ops5t as O5T
from .fused import BLOCK_KEYS, _block_params, _cast, _film_bwd, _film_fwd, _pack_block, _stream_grad, _unpack_block

BF = torch.bfloat16
STATS = {"stages": 0, "fallback": 0}
LEAN = [False]      # True: recompute the cascade's token maps (c1, a, b) in backward instead of storing them


def _mm(a, b):
    return _f4._mm(a, b)


def stage_ok(ops, st, blocks, br, x):
    if br != BF or x.dtype != BF or not x.is_cuda:
        return False
    for cfg, (mode, extras) in zip(blocks, st["modes"]):
        blk = cfg.block
        if mode not in ("glu", "cas4") or cfg.steps != 1 or cfg.n_mix or cfg.dilations[0] not in (1, 2):
            return False
        if blk.fc1.bias is None or blk.fc2.bias is None:
            return False
        if mode == "cas4" and not _f4.cas_kernel_ok(blk):
            return False
    return all(c.has_next for c in blocks[:-1]) and not blocks[-1].has_next


def _fl_ok(*ts):
    """Inputs of the fused FiLM kernel: fp32, contiguous (r1: fp32 (B,) or None)."""
    return all(t is None or (t.dtype == torch.float32 and t.is_contiguous()) for t in ts)


def _fold2(P):
    """bf16 W2' = diag(ls2) W2 as (C, M) and as its contiguous transpose (M, C); b2' = ls2 b2 (fp32)."""
    C, M = P["W2"].shape
    fn = _H.get("fold2", None, C, M)
    if fn is not None and P["W2"].is_cuda:
        return fn(P["ls2"], P["W2"], P["bf2"])
    W2f = (P["ls2"].detach().float()[:, None] * P["W2"].detach().float()).to(BF)
    W2t = torch.empty((W2f.shape[1], W2f.shape[0]), dtype=BF, device=W2f.device)
    W2t.copy_(W2f.t())
    return W2f, W2t, (P["ls2"].detach().float() * P["bf2"].detach().float()).contiguous()


def stage_fwd5(ops, cfgs, modes, br, scales, wb, x, h, gsum, Ps, EXs):
    B, H, W, C = x.shape
    HW, N = H * W, B * H * W
    saved = []
    st0 = sx = None
    for i, cfg in enumerate(cfgs):
        P, ex, mode = Ps[i], EXs[i], modes[i]
        r1, r2 = scales[i]
        blk = cfg.block
        d = cfg.dilations[0]
        w = P["stencil"][0]
        if i == 0:
            mod, film = _film_fwd(gsum, P["Wg1"], P["bg1"], P["Wg2"], P["bg2"], 1.0 / HW)
            x1, h2, st2 = _H.get("ks_fwd", ops.ks_fwd, C, x, d)(h, x, w, mod, P["ls1"], r1, P["g2"], P["b2"], d, cfg.eps2, br)
        else:
            g1, b1 = Ps[i - 1]["gn"].detach().float(), Ps[i - 1]["bn"].detach().float()
            wf = w.detach().float()
            ls1 = P["ls1"].detach().float()
            ft = _H.get("film_train", None, C, P["Wg1"].shape[0])   # h100: the FiLM arithmetic of the block in one launch
            if ft is not None and not (_fl_ok(sx, g1, b1, P["Wg1"], P["bg1"], P["Wg2"], P["bg2"], ls1, wf)
                                       and (r1 is None or (r1.is_contiguous() and r1.numel() == B))):
                ft = None
            if ft is not None:
                mod, film, av, bv = ft(sx, HW, g1, b1, P["Wg1"].detach(), P["bg1"].detach(), P["Wg2"].detach(),
                                       P["bg2"].detach(), ls1, wf, r1)
            else:
                gs = sx * g1 + HW * b1                              # token sums of LN1(x): FiLM's input
                mod, film = _film_fwd(gs, P["Wg1"], P["bg1"], P["Wg2"], P["bg2"], 1.0 / HW)
                fl = 1.0 + mod[:, :C]
                av = ls1 * fl
                bv = ls1 * (fl * (b1 * wf.sum(0)) + mod[:, C:])
                if r1 is not None:
                    rr = r1.float().view(B, 1)
                    av, bv = av * rr, bv * rr
            ks_t = _H.get("ksx_v2_train", None, C, x, d) or _H.get("ksx", O5.ksx, C, x)
            x1, st2, h2 = ks_t(x, st0, (wf * g1[None, :]).contiguous(), av.contiguous(),
                               bv.contiguous(), P["g2"], P["b2"], d, cfg.eps2, br, True)
        W1t = wb(P["W1"], True)                                    # (C, 2M) bf16
        if mode == "glu":
            M_ = W1t.shape[1] // 2
            v, z = _H.get("ffn1r", O5T.ffn1r, C, M_, N)(h2.view(N, C), W1t, P["bf1"], r2, HW)
            fs = (z,)
        else:
            d1, d2 = blk.cas_dils
            cs, al1, al2, be1, be2 = ex
            al1, al2, be1, be2 = _f4._cas_masked(blk, al1, al2, be1, be2)
            # h100: fused cascade forward (c1 stays on chip). c1 is stored only if the backward will not be fused.
            bwd_mega = _H.get("cas_bwd_mega", None, h2, d1, d2) is not None
            mega = (_H.get("cas_fwd_mega", None, h2, d1, d2, not bwd_mega and not LEAN[0])
                    if (h2.shape[1] * h2.shape[2] <= 256 or _H.CAS_TILED) else None)
            if mega is not None:
                a, b, c1 = mega(h2, cs, al1, al2, be1, be2, d1, d2, not bwd_mega and not LEAN[0])
            else:
                c1 = ops.st_fwd(h2, cs[0], d1, br)
                a, b = ops.cas_fwd(c1, h2, cs[1], al1, al2, be1, be2, d2, br)
            M_ = W1t.shape[1] // 2
            v, zg, zv = _H.get("ffn2r", O5T.ffn2r, C, M_, N)(a.view(N, C), b.view(N, C), W1t, P["bf1"], r2, HW)
            fs = (None, None, None, zg, zv) if LEAN[0] else (c1, a, b, zg, zv)
            del c1, a, b
        W2f, W2t, b2f = _fold2(P)
        f2t_f = _H.get("f2t_f", None, W2f.shape[1], C, N) if r2 is not None else None
        if f2t_f is not None:
            x2 = f2t_f(v, W2f, x1.view(N, C), b2f, r2, HW).view(B, H, W, C)
        else:
            x2 = _H.get("f2t", O5T.f2t, W2t.shape[0], C, N)(v, W2t, x1.view(N, C), b2f, r2, HW).view(B, H, W, C)
        stn = None
        if i + 1 < len(cfgs):
            stn, sx = _H.get("rsx", O5.rsx, C, x2)(x2, cfg.eps_next)
        saved.append((x, st0, mod, film, x1, st2, h2, v, fs, W2f, x2))
        x, st0 = x2, stn
    return x, saved


def _cas_bwd5(ops, cfg, br, G2, r2, HW, h2, P, ex, fs, W2f, W1b):
    """fused4._cas_bwd (round-2/3 kernels) with the fc2^T product reading G and the row scale r2."""
    blk = cfg.block
    c1, a, b, zg, zv = fs
    B, H, W, C = h2.shape
    N = B * H * W
    M = W1b.shape[0] // 2
    d1, d2 = blk.cas_dils
    cs, al1, al2, be1, be2 = ex
    al1, al2, be1, be2 = _f4._cas_masked(blk, al1, al2, be1, be2)
    mega = _H.get("cas_bwd_mega", None, h2, d1, d2)          # h100: fused cascade backward (recomputes c1 on chip)
    if a is None or (c1 is None and mega is None):           # lean mode: the cascade's token maps are recomputed from h2
        c1 = ops.st_fwd(h2, cs[0], d1, br)
        a, b = ops.cas_fwd(c1, h2, cs[1], al1, al2, be1, be2, d2, br)
    g_zg, g_zv, g_b1 = _H.get("gvglu2_r", O5T.gvglu2_r, C, M, N)(G2, W2f, zg, zv, P["bf1"], r2, HW)
    wg_into = _H.get("wg_into", None, M, C, N)
    if wg_into is not None and g_zg.dtype == BF and b.dtype == BF:
        g_W1 = torch.empty((2 * M, C), dtype=torch.float32, device=G2.device)
        wg_into(g_zg, b.view(N, C), g_W1[:M])
        wg_into(g_zv, a.view(N, C), g_W1[M:])
    else:
        g_W1 = torch.cat([_mm(g_zg.t(), b.view(N, C)), _mm(g_zv.t(), a.view(N, C))], dim=0)
    g_b = _mm(g_zg, W1b[:M]).view(B, H, W, C)
    g_a = _mm(g_zv, W1b[M:]).view(B, H, W, C)
    if mega is not None:
        g_h2, g_cs, g_al1, g_al2, g_be1, g_be2 = mega(g_a, g_b, h2, cs, al1, al2, be1, be2, d1, d2)
        g_al1, g_al2, g_be1, g_be2 = _f4._cas_masked(blk, g_al1, g_al2, g_be1, g_be2)
        return g_h2, g_W1, g_b1, [g_cs, g_al1, g_al2, g_be1, g_be2]
    dev = h2.device
    mod = torch.zeros((B, 2 * C), dtype=torch.float32, device=dev)
    one = torch.ones(C, dtype=torch.float32, device=dev)
    gS, g_c1, g_h2, g_w2, g_al1, g_al2, g_be1, g_be2 = ops.cas_bwd2(g_a, g_b, c1, cs[1], al1, al2, be1, be2, d2, br)
    g_c1 += ops.ks_bwd_t(gS, cs[1], d2, br)
    g_h1, g_w1, _, _ = ops.ks_bwd_c(g_c1, None, h2, cs[0], mod, one, d1, br)
    g_h2 += g_h1
    g_al1, g_al2, g_be1, g_be2 = _f4._cas_masked(blk, g_al1, g_al2, g_be1, g_be2)
    return g_h2, g_W1, g_b1, [torch.stack([g_w1, g_w2]), g_al1, g_al2, g_be1, g_be2]


def stage_bwd5(ops, cfgs, modes, br, scales, wb, G, h, Ps, EXs, saved):
    """G: gradient wrt the stage output. Returns (G wrt x [direct], g wrt h, g wrt gsum, per-block gradient dicts,
    per-block extra-gradient lists)."""
    n = len(cfgs)
    grads, gex = [None] * n, [None] * n
    sG = None
    nxt = None                                                      # (d/dgamma, d/dbeta) of LN1 of block i + 1
    for i in range(n - 1, -1, -1):
        cfg, P, ex, mode = cfgs[i], Ps[i], EXs[i], modes[i]
        r1, r2 = scales[i]
        x0, st0, mod, film, x1, st2, h2, v, fs, W2f, x2 = saved[i]
        saved[i] = None                                             # this block's stored tensors die with these names
        del x2
        B, H, W, C = x1.shape
        HW, N = H * W, B * H * W
        d = cfg.dilations[0]
        g = {}
        if nxt is not None:
            g["gn"], g["bn"] = nxt
        if sG is None:
            sG = torch.sum(G.view(B, HW, C), dim=1, dtype=torch.float32)
        G2 = G.view(N, C)
        gW2f = _mm(G2.t(), v)                                       # dL/dW2' (C, M)
        w2c = _H.get("w2_chain_bwd", None, C, W2f.shape[1])
        if w2c is not None and gW2f.is_cuda:
            g["W2"], g["ls2"], g["bf2"] = w2c(gW2f, P["W2"], P["ls2"], P["bf2"], sG, r2)
        else:
            gb = (sG * r2.float().view(B, 1)).sum(0) if r2 is not None else sG.sum(0)        # dL/db2'
            ls2, W2, bf2 = P["ls2"].detach().float(), P["W2"].detach().float(), P["bf2"].detach().float()
            g["W2"] = ls2[:, None] * gW2f
            g["ls2"] = (W2 * gW2f).sum(1) + bf2 * gb
            g["bf2"] = ls2 * gb
        W1b = wb(P["W1"])                                           # (2M, C) bf16
        if mode == "glu":
            g_z, g["bf1"] = _H.get("gvglu_r", O5T.gvglu_r, C, W2f.shape[1], N)(G2, W2f, fs[0], P["bf1"], r2, HW)
            g["W1"] = _mm(g_z.t(), h2.view(N, C))
            g_h2 = _mm(g_z, W1b).view(B, H, W, C)
            gex[i] = []
        else:
            g_h2, g["W1"], g["bf1"], gex[i] = _cas_bwd5(ops, cfg, br, G2, r2, HW, h2, P, ex, fs, W2f, W1b)
            if g_h2.dtype != br:
                g_h2 = g_h2.to(br)
            g_h2 = g_h2.contiguous()
        G1, g["g2"], g["b2"] = _H.get("ln_bwd", ops.ln_bwd, C, x1, G, g_h2)(G, g_h2, x1, st2, P["g2"], br)
        w = P["stencil"][0]
        if i == 0:
            g_in, g_w, g["ls1"], g_mod = _H.get("ks_bwd_c", ops.ks_bwd_c, C, h, d)(G1, r1, h, w, mod, P["ls1"], d, br)
        else:
            g1, b1 = Ps[i - 1]["gn"].detach().float(), Ps[i - 1]["bn"].detach().float()
            g_in, g_w, g["ls1"], g_mod = _H.get("ks_bwd_cn", O5T.ks_bwd_cn, C, x0, d)(G1, r1, x0, st0, g1, b1, w, mod, P["ls1"], d, br)
        g_gs, g["Wg1"], g["bg1"], g["Wg2"], g["bg2"] = _film_bwd(g_mod, film, P["Wg1"], P["Wg2"], 1.0 / HW)
        g["stencil"] = g_w[None]
        grads[i] = g
        if i == 0:
            return G1, g_in, g_gs, grads, gex
        G, gg, gbeta, sG = _H.get("lnb", O5T.lnb, C, x0, G1, g_in)(G1, g_in, x0, st0, g1, g_gs.contiguous())
        nxt = (gg, gbeta)
        del G1, g_in, g_h2, G2, x1, h2, v, fs, W2f, x0, gW2f


class StageFn5(Function):
    @staticmethod
    def forward(ctx, ops, cfgs, modes, n_ex, br, scales, wb, x, h, gsum, *flat):
        ctx.set_materialize_grads(False)
        Ps, EXs, pos = [], [], 0
        for cfg, ne in zip(cfgs, n_ex):
            nb = len(BLOCK_KEYS) + cfg.n_mix + (2 if cfg.has_next else 0)
            Ps.append(_unpack_block(flat[pos:pos + nb], cfg))
            EXs.append(list(flat[pos + nb:pos + nb + ne]))
            pos += nb + ne
        out, saved = stage_fwd5(ops, cfgs, modes, br, scales, wb, x, h, gsum, Ps, EXs)
        ctx.zk = (ops, cfgs, modes, n_ex, br, scales, wb, saved)
        ctx.save_for_backward(out, h, *flat)
        return out

    @staticmethod
    def backward(ctx, G):
        ops, cfgs, modes, n_ex, br, scales, wb, saved = _f._take(ctx)
        out, h, *flat = ctx.saved_tensors
        Ps, EXs, pos = [], [], 0
        for cfg, ne in zip(cfgs, n_ex):
            nb = len(BLOCK_KEYS) + cfg.n_mix + (2 if cfg.has_next else 0)
            Ps.append(_unpack_block(flat[pos:pos + nb], cfg))
            EXs.append(list(flat[pos + nb:pos + nb + ne]))
            pos += nb + ne
        G = _stream_grad(G, out)
        G1, g_h, g_gs, grads, gex = stage_bwd5(ops, cfgs, modes, br, scales, wb, G, h, Ps, EXs, saved)
        gflat = []
        for cfg, g, ge in zip(cfgs, grads, gex):
            gflat += [g[k] for k in BLOCK_KEYS]
            if cfg.has_next:
                gflat += [g["gn"], g["bn"]]
            gflat += list(ge)
        gflat = [_cast(a, b) for a, b in zip(gflat, flat)]
        return (None, None, None, None, None, None, None, G1, g_h, g_gs, *gflat)


def stage_hook(ops, st, blocks, br, scales, bidx, wb, x, h, gsum):
    """Called by fused4.fused_forward per stage when gradients are recorded; None = not covered."""
    if not stage_ok(ops, st, blocks, br, x):
        STATS["fallback"] += 1
        return None
    flat, n_ex, modes = [], [], []
    for bi, cfg in enumerate(blocks):
        P = _block_params(cfg)
        if cfg.has_next:
            nb = blocks[bi + 1].block
            P["gn"], P["bn"] = nb.norm1.weight, nb.norm1.bias
        mode, extras = st["modes"][bi]
        flat += _pack_block(P, cfg) + list(extras)
        n_ex.append(len(extras))
        modes.append(mode)
    sc = scales[bidx:bidx + len(blocks)] if scales is not None else [(None, None)] * len(blocks)
    STATS["stages"] += 1
    return StageFn5.apply(ops, list(blocks), modes, n_ex, br, sc, wb, x, h, gsum, *flat)


def patch_train5(model, on="auto"):
    """Enable (True), disable (False) or choose per GPU ("auto") the round-5 training path on a model already
    patched by patch_jenith34. "auto" reads the entry "train_path|<first-stage width>" (else "train_path|0") of the
    GPU's tuning table ({"round": 4 or 5}, written from a measurement of both paths on that GPU); without an entry
    round 5 is used."""
    model = getattr(model, "_orig_mod", model)
    st = model.__dict__["_zk"]
    if on == "auto":
        from . import hb_ext as _HB
        if _H.enabled() and _HB.is_hopper_or_newer():
            on = True
        else:
            from . import triton_ops as T
            c0 = int(st["plan"][0]["blocks"][0].block.norm1.weight.numel())       # first-stage width of this model
            ent = T.TUNED.get(("train_path", c0), T.TUNED.get(("train_path", 0), {}))
            on = int(ent.get("round", 5)) == 5
    st["stage5"] = stage_hook if on else None
    return model
