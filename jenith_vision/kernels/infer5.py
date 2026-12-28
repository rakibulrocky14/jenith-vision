"""Round 5: lean inference path for Jenith Vision (kernels: triton_ops5.py; why: its module docstring).

    from jenith_vision.kernels.infer5 import patch_infer5
    patch_infer5(model)            # after (or instead of) patch_jenith34; eval + no-grad + bf16 autocast calls use it

Everything else (training, fp32 inference, CPU, unsupported block types) keeps going through the round-4 path of
patch4. The folded parameters (LayerNorm gain / bias, LayerScale, FiLM constants in the weights) are rebuilt
automatically when a parameter changes (version counters) and can be rebuilt by hand with `refold(model)`.

Supported blocks: one stencil step (dilation 1 or 2) + plain GLU, and the two-level cascade read of
`CascadeBlock` (kernels of round 4 for the cascade itself). Residual stream in bf16.
"""

import types

import torch
import torch.nn.functional as F

from . import fused4 as _f4
from . import h100 as _H
from . import triton_ops4 as O4
from . import triton_ops5 as O5
from .fused import _stage_pos
from .patch4 import (
    _forward as _forward4,
    _forward_features as _forward_features4,
    _forward_intermediates as _forward_intermediates4,
    _normalize_intermediates_args,
    patch_jenith34,
)

BF = torch.bfloat16
OPT = {"ks": "ksx", "f2r": True}      # experiment switches (benchmarks)


def _sig(model):
    return sum(p._version for p in model.parameters())


def _t16(w):
    """Contiguous bf16 transpose of a 2-D fp32 weight."""
    t = torch.empty((w.shape[1], w.shape[0]), dtype=BF, device=w.device)
    t.copy_(w.t())
    return t


@torch.no_grad()
def fold(model, plan):
    """Per-block tensors of the lean path. Returns None if a block is not supported."""
    out = []
    for st in plan:
        blocks = []
        for cfg, (mode, extras) in zip(st["blocks"], st["modes"]):
            blk = cfg.block
            if mode not in ("glu", "cas4") or cfg.steps != 1 or cfg.n_mix or cfg.dilations[0] not in (1, 2):
                return None
            if blk.fc1.bias is None or blk.fc2.bias is None:
                return None
            f = {"mode": mode, "d": int(cfg.dilations[0]), "eps2": float(cfg.eps2), "has_next": cfg.has_next,
                 "eps_next": float(cfg.eps_next)}
            g1, b1 = blk.norm1.weight.float(), blk.norm1.bias.float()
            g2, b2 = blk.norm2.weight.float(), blk.norm2.bias.float()
            w = blk.stencil[0].float()                                   # (9, C)
            f["g1"], f["b1"] = g1.clone(), b1.clone()
            f["wt"] = (w * g1[None, :]).contiguous()
            f["cb"] = b1 * w.sum(0)
            f["ls1"] = blk.ls1.float().clone()
            gm = blk.global_mod
            f["film"] = (gm[0].weight.float(), gm[0].bias.float(), gm[2].weight.float(), gm[2].bias.float())
            W1, bf1 = blk.fc1.weight.float(), blk.fc1.bias.float()
            W2, bf2, ls2 = blk.fc2.weight.float(), blk.fc2.bias.float(), blk.ls2.float()
            f["W2t"] = _t16(ls2[:, None] * W2)                           # (M, C): (diag(ls2) W2)^T
            f["W2f"] = f["W2t"].t().contiguous()                         # (C, M) for CUTLASS/FlashFFN
            f["b2"] = (ls2 * bf2).contiguous()
            f["b2_bf16"] = f["b2"].to(BF).contiguous()
            if mode == "glu":
                W1t = _t16(W1 * g2[None, :])                             # (C, 2M): (W1 diag(g2))^T, bf16
                f["W1t"] = W1t
                f["W1t_raw"] = _t16(W1)                                  # (C, 2M) raw W1^T for h2+cuBLAS/EVT path
                f["bf1_raw"] = bf1.contiguous()
                f["g2"], f["b2n"] = g2.clone(), b2.clone()
                M_ = W1t.shape[1] // 2                                   # h100 "ffn12_infer": weights as (M, C) / (C, M)
                f["W1gt"] = W1t[:, :M_].contiguous()
                f["W1g"] = W1t[:, :M_].t().contiguous()
                f["W1v"] = W1t[:, M_:].t().contiguous()
                f["W1g_raw"] = f["W1t_raw"][:, :M_].t().contiguous()
                f["W1v_raw"] = f["W1t_raw"][:, M_:].t().contiguous()
                f["s1"] = W1t.float().sum(0).contiguous()               # row sums of the ROUNDED weights
                f["bf1"] = (bf1 + W1 @ b2).contiguous()
            else:
                cs, al1, al2, be1, be2 = extras
                al1, al2, be1, be2 = _f4._cas_masked(blk, al1.float(), al2.float(), be1.float(), be2.float())
                f["W1t"] = _t16(W1)
                f["W1b"] = W1.to(BF)
                M_ = f["W1b"].shape[0] // 2
                f["W1gt"] = f["W1t"][:, :M_].contiguous()
                f["W1v"] = f["W1b"][M_:].contiguous()
                f["bf1"] = bf1.contiguous()
                f["g2"], f["b2n"] = g2.clone(), b2.clone()
                f["cs"] = cs.float().contiguous()
                f["mix"] = tuple(t.contiguous().clone() for t in (al1, al2, be1, be2))
                f["dils"] = tuple(int(d) for d in blk.cas_dils)
            blocks.append(f)
        out.append(blocks)
    return out


def refold(model):
    st = model.__dict__["_zk"]
    st["i5"] = {"fold": fold(model, st["plan"]), "sig": _sig(model)}
    return st["i5"]["fold"] is not None


@torch.no_grad()
def infer_forward5(model, plan, ops, img, state, *, return_features=False, return_intermediates=None):
    """Logits, features, or stage intermediates; None when this call is not covered (falls back to round-4)."""
    i5 = state.get("i5")
    if i5 is None or i5["sig"] != _sig(model):
        refold(model)
        i5 = state["i5"]
    folded = i5["fold"]
    if folded is None or img.ndim != 4 or img.dtype != model.patch_embed.proj.weight.dtype:
        return None
    pe = model.patch_embed
    if getattr(pe, "m2_dim", 0) or getattr(pe, "fine", None) is not None:
        return None
    p = pe.patch_size
    B, _, Hi, Wi = img.shape
    if Hi % p or Wi % p:
        return None
    H, W = Hi // p, Wi // p
    for st, fb in zip(plan, folded):
        dmax = max([f["d"] for f in fb] + [max(f["dils"]) for f in fb if f["mode"] == "cas4"])
        if dmax >= min(H, W):
            return None
        mg = st["merge"]
        if mg is not None:
            if H % 2 or W % 2 or hasattr(mg, "lift") or hasattr(mg, "m2_V"):
                return None
            H, W = H // 2, W // 2
    H, W = Hi // p, Wi // p
    br = BF
    need_head = (not return_features) and (return_intermediates is None)
    is_identity_head = isinstance(model.head_fc, torch.nn.Identity)
    want = model.tap_stages() if (need_head and not is_identity_head and hasattr(model, "tap_stages")) else ()
    taps = {}
    intermediates = [] if return_intermediates is not None else None
    x = None
    with torch.autocast("cuda", enabled=False):
        for si, (st, fb) in enumerate(zip(plan, folded)):
            b0 = st["blocks"][0].block
            pos = _stage_pos(model.stage_pos[si], H, W)
            if si == 0:
                tok = ops.patchify_fwd(img, pe.patch_pos.reshape(-1), p, br)
                Wp, bp, nrm = pe.proj.weight, pe.proj.bias, pe.norm
            else:
                mg = plan[si - 1]["merge"]
                tok = _H.get("merge_fwd", ops.merge_fwd, x, br)(x, mg.merge_pos.reshape(-1), br)
                Wp, bp, nrm = mg.proj.weight, mg.proj.bias, mg.norm
            Bt, Ht, Wt, K = tok.shape
            y = _f4._mm(tok.view(-1, K), state["wcache"].get(Wp, br).t()).view(Bt, Ht, Wt, -1)
            del tok
            emb = _H.get("embed_fwd_infer", None, y)
            if emb is not None:
                x, sts, gsum = emb(y, bp, nrm.weight, nrm.bias, pos, b0.norm1.weight, b0.norm1.bias,
                                   nrm.eps, b0.norm1.eps)
            else:
                x, _, gsum, st4 = ops.embed_fwd(y, bp, nrm.weight, nrm.bias, pos, b0.norm1.weight, b0.norm1.bias,
                                                nrm.eps, b0.norm1.eps, br)
                sts = st4[2:]                               # (2, N): mean / rstd of LN1 of the first block
            del y
            C = x.shape[-1]
            N = B * H * W
            inv_hw = 1.0 / (H * W)
            gin = (gsum, None, None)                        # token sums of LN1(x) per sample [, gain, bias of that LN]
            for bi, f in enumerate(fb):
                Wg1, bg1, Wg2, bg2 = f["film"]
                film = _H.get("film_infer", None, C, Wg1.shape[0], B)     # h100: the FiLM arithmetic in one launch
                if film is not None:
                    av, bv = film(gin[0], inv_hw, gin[1], gin[2], Wg1, bg1, Wg2, bg2, f["ls1"], f["cb"])
                else:
                    gmean = gin[0] * inv_hw if gin[1] is None else gin[0] * (gin[1] * inv_hw) + gin[2]
                    mod = F.linear(F.silu(F.linear(gmean, Wg1, bg1)), Wg2, bg2)
                    fl = 1.0 + mod[:, :C]
                    av = (f["ls1"] * fl).contiguous()
                    bv = (f["ls1"] * (fl * f["cb"] + mod[:, C:])).contiguous()
                cas = f["mode"] == "cas4"
                kc_fn = None
                if cas and OPT["ks"] != "ksw":
                    d1, d2 = f["dils"]
                    kc_fn = _H.get("ksx_cas_infer", None, x, f["d"], d1, d2)
                if kc_fn is not None:
                    al1, al2, be1, be2 = f["mix"]
                    x1, a, b = kc_fn(x, sts, f["wt"], av, bv, f["g2"], f["b2n"], f["d"], f["eps2"],
                                     f["cs"], al1, al2, be1, be2)
                    ffn2_f = _H.get("ffn2_f", None, C, f["W1t"].shape[1] // 2, N)
                    if ffn2_f is not None:
                        v = ffn2_f(a.view(N, C), b.view(N, C), f["W1gt"], f["W1v"], f["bf1"])
                    else:
                        ffn2 = _H.get("ffn2", None, C, f["W1t"].shape[1] // 2, N)
                        if ffn2 is not None:
                            v, _, _ = ffn2(a.view(N, C), b.view(N, C), f["W1t"], f["bf1"], False)
                        elif ops.use_ffn2(C, br, a, False):
                            v, _, _ = ops.ffn2(a.view(N, C), b.view(N, C), f["W1t"], f["bf1"], False, br)
                        else:
                            M = f["W1b"].shape[0] // 2
                            zg = _f4._mm(b.view(N, C), f["W1b"][:M].t())
                            zv = _f4._mm(a.view(N, C), f["W1b"][M:].t())
                            v = ops.glu2_fwd(zg, zv, f["bf1"], br)
                            del zg, zv
                    del a, b
                else:
                    if OPT["ks"] == "ksw":
                        ks = O5.ksw
                    else:
                        ks = (_H.get("ksx_v2_infer", None, C, x, f["d"])
                              or _H.get("ksx_infer", None, C, x)
                              or _H.get("ksx", O5.ksx, C, x))
                    ffn12 = None if cas else _H.get("ffn12_infer", None, C, f["W1t"].shape[1] // 2, N)
                    ffn1_h2 = None if (cas or ffn12 is not None) else _H.get("ffn1_h2_infer", None, C, f["W1t"].shape[1] // 2, N)
                    need_h2 = cas or (ffn1_h2 is not None)
                    x1, st1, h2 = ks(x, sts, f["wt"], av, bv, f.get("g2"), f.get("b2n"), f["d"], f["eps2"], br, need_h2)
                    if cas:
                        d1, d2 = f["dils"]
                        al1, al2, be1, be2 = f["mix"]
                        mega = (_H.get("cas_fwd_mega", None, h2, d1, d2, False)
                                if (h2.shape[1] * h2.shape[2] <= 256 or _H.CAS_TILED) else None)
                        if mega is not None:
                            a, b, _ = mega(h2, f["cs"], al1, al2, be1, be2, d1, d2, False)
                        else:
                            c1 = ops.st_fwd(h2, f["cs"][0], d1, br)
                            a, b = ops.cas_fwd(c1, h2, f["cs"][1], al1, al2, be1, be2, d2, br)
                            del c1
                        del h2
                        ffn2_f = _H.get("ffn2_f", None, C, f["W1t"].shape[1] // 2, N)
                        if ffn2_f is not None:
                            v = ffn2_f(a.view(N, C), b.view(N, C), f["W1gt"], f["W1v"], f["bf1"])
                        else:
                            ffn2 = _H.get("ffn2", None, C, f["W1t"].shape[1] // 2, N)
                            if ffn2 is not None:
                                v, _, _ = ffn2(a.view(N, C), b.view(N, C), f["W1t"], f["bf1"], False)
                            elif ops.use_ffn2(C, br, a, False):
                                v, _, _ = ops.ffn2(a.view(N, C), b.view(N, C), f["W1t"], f["bf1"], False, br)
                            else:
                                M = f["W1b"].shape[0] // 2
                                zg = _f4._mm(b.view(N, C), f["W1b"][:M].t())
                                zv = _f4._mm(a.view(N, C), f["W1b"][M:].t())
                                v = ops.glu2_fwd(zg, zv, f["bf1"], br)
                                del zg, zv
                        del a, b
                    else:
                        if ffn12 is not None:
                            xo, s12, g12 = ffn12(x1.view(N, C), f["W1g"], f["W1v"], f["W2f"], f["s1"], f["bf1"], st1, f["b2"],
                                                 B, H * W, f["eps_next"] if f["has_next"] else None)
                            x1 = xo.view(B, H, W, C)
                            v = None
                        elif ffn1_h2 is not None:
                            v = ffn1_h2(h2.view(N, C), f["W1t_raw"], f["bf1_raw"])
                            del h2
                        else:
                            f1x_f = _H.get("f1x_f", None, C, f["W1t"].shape[1] // 2, N)
                            if f1x_f is not None:
                                v = f1x_f(x1.view(N, C), f["W1gt"], f["W1v"], f["s1"], f["bf1"], st1)
                            else:
                                v = _H.get("f1x", O5.f1x, C, f["W1t"].shape[1] // 2, N)(x1.view(N, C), f["W1t"], f["s1"], f["bf1"], st1)
                gh = None
                if v is None:
                    if f["has_next"] and g12 is not None:
                        sts, gh = s12, g12
                elif (f2x_f := _H.get("f2x_f", None, v.shape[1], C, N)) is not None:
                    f2x_f(v, f["W2f"], x1.view(N, C), f["b2"], inplace=True)
                elif f["has_next"] and OPT["f2r"] and O5.f2r_use(v.shape[1], C, H * W):
                    sts, gh = O5.f2r(v, f["W2t"], x1.view(N, C), f["b2"], B, H * W, f["eps_next"])
                else:
                    _H.get("f2x", O5.f2x, v.shape[1], C, N)(v, f["W2t"], x1.view(N, C), f["b2"])
                del v
                x = x1
                if f["has_next"]:
                    if gh is None:
                        sts, gh = _H.get("rsx", O5.rsx, C, x)(x, f["eps_next"])
                    nf = fb[bi + 1]
                    gin = (gh, nf["g1"], nf["b1"])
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
        pooled = ops.head_fwd(x)
    pooled = model.head_norm(pooled)
    pooled = model.head_drop(pooled)
    pooled = model.head_proj(pooled)
    if is_identity_head:
        return pooled
    logits = model.head_fc(pooled)
    if taps:
        logits = logits + model.extra_logits(taps).to(logits.dtype)
    return logits


_infer5 = torch._dynamo.disable(infer_forward5, recursive=True)


def _concat_chunked(outs):
    first = outs[0]
    if isinstance(first, torch.Tensor):
        return torch.cat(outs, dim=0)
    if isinstance(first, list):
        return [torch.cat([o[i] for o in outs], dim=0) for i in range(len(first))]
    if isinstance(first, tuple):
        return tuple(_concat_chunked([o[i] for o in outs]) for i in range(len(first)))
    return outs


def _chunked(st, x, fn):
    """fn(x) on the whole batch, or, when a kernel reports that a token map of this batch is too large for its
    32-bit indexing, on equal slices of it (the limit found is remembered per input size). Same logits."""
    key = tuple(x.shape[1:])
    lims = st.setdefault("i5_chunk", {})
    lim, B = lims.get(key), x.shape[0]
    if lim is None or B <= lim:
        try:
            return fn(x)
        except RuntimeError as e:
            if "int32 indexing" not in str(e) or B < 2:
                raise
            lim = lims[key] = (B + 1) // 2
    while True:
        try:
            outs = [fn(x[i:i + lim]) for i in range(0, B, lim)]
            return None if any(o is None for o in outs) else _concat_chunked(outs)
        except RuntimeError as e:
            if "int32 indexing" not in str(e) or lim < 2:
                raise
            lim = lims[key] = (lim + 1) // 2


def _forward5(self, x, return_aux=False):
    st = self.__dict__.get("_zk")
    if (st is not None and st["enabled"] and st.get("i5_on") and not return_aux and not self.training
            and x.is_cuda and not torch.is_grad_enabled() and torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") == BF):
        ag = st.get("autograph")                     # optional: one CUDA graph per input shape (no Python between kernels)
        if ag is not None and not torch.cuda.is_current_stream_capturing():
            i5 = st.get("i5")
            if i5 is None or i5["sig"] != _sig(self):  # weights changed: fold again, the graphs read the old folds
                refold(self)
                ag.clear()
            out = ag(self, x)
            if out is not None:
                return out
        out = _chunked(st, x, lambda xs: _infer5(self, st["plan"], O4, xs, st))
        if out is not None:
            return out
        st["i5_fallbacks"] = st.get("i5_fallbacks", 0) + 1
        if not return_aux:                           # models the lean path does not cover (V3.3): round-4 path, sliced too
            return _chunked(st, x, lambda xs: _forward4(self, xs))
    return _forward4(self, x, return_aux=return_aux)


def _forward_features5(self, x):
    st = self.__dict__.get("_zk")
    if (st is not None and st["enabled"] and st.get("i5_on") and not self.training
            and x.is_cuda and not torch.is_grad_enabled() and torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") == BF):
        out = _chunked(st, x, lambda xs: _infer5(self, st["plan"], O4, xs, st, return_features=True))
        if out is not None:
            return out
        st["i5_fallbacks"] = st.get("i5_fallbacks", 0) + 1
        return _chunked(st, x, lambda xs: _forward_features4(self, xs))
    return _forward_features4(self, x)


def _forward_intermediates5(self, x, indices=None, output_fmt="NCHW", intermediates_only=False):
    keep, fmt = _normalize_intermediates_args(self, indices, output_fmt)
    st = self.__dict__.get("_zk")
    if (st is not None and st["enabled"] and st.get("i5_on") and not self.training
            and x.is_cuda and not torch.is_grad_enabled() and torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") == BF):
        spec = (keep, fmt, bool(intermediates_only))
        out = _chunked(st, x, lambda xs: _infer5(self, st["plan"], O4, xs, st, return_intermediates=spec))
        if out is not None:
            return out
        st["i5_fallbacks"] = st.get("i5_fallbacks", 0) + 1
        return _chunked(
            st, x,
            lambda xs: _forward_intermediates4(
                self, xs, indices=indices, output_fmt=output_fmt, intermediates_only=intermediates_only,
            ),
        )
    return _forward_intermediates4(
        self, x, indices=indices, output_fmt=output_fmt, intermediates_only=intermediates_only,
    )


def patch_infer5(model, lean="auto", auto_graph=False, **kw):
    """patch_jenith34(model, **kw) + the lean inference path for eval / no-grad / bf16-autocast calls.
    lean: True, False (the round-4 path: cuBLAS products + epilogue kernels) or "auto": the entry
    "infer_path|<first-stage width>" (else "infer_path|0") of the GPU's tuning table ({"round": 4 or 5}, from a
    measurement of both on that GPU); without an entry the lean path. auto_graph: replay one CUDA graph per input
    shape (useful where the launches, not the kernels, set the pace)."""
    model = getattr(model, "_orig_mod", model)
    if model.__dict__.get("_zk") is None or model.__dict__["_zk"].get("version") != 4:
        patch_jenith34(model, **kw)
    O4.set_stream("bf16")
    st = model.__dict__["_zk"]
    if lean == "auto":
        from . import hb_ext as _HB
        if _H.enabled() and _HB.is_hopper_or_newer():
            lean = True
        else:
            from . import triton_ops as T
            c0 = int(st["plan"][0]["blocks"][0].block.norm1.weight.numel())
            ent = T.TUNED.get(("infer_path", c0), T.TUNED.get(("infer_path", 0), {}))
            lean = int(ent.get("round", 5)) == 5
    st["autograph"] = None
    if auto_graph:
        from .graph import AutoGraph
        st["autograph"] = AutoGraph()
    st["i5_on"] = bool(lean)
    st["i5"] = None
    object.__setattr__(model, "forward", types.MethodType(_forward5, model))     # i5_on decides inside
    object.__setattr__(model, "forward_features", types.MethodType(_forward_features5, model))
    object.__setattr__(model, "forward_intermediates", types.MethodType(_forward_intermediates5, model))
    return model
