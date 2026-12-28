"""Hopper (sm_90a) & Blackwell (sm_100a) exact-width CUDA token & glue ops plugin.
Generalized across ALL Jenith Vision widths (w96, w128, w176, w256).
"""
import torch
import torch.nn.functional as F

from . import hb_ext

BF = torch.bfloat16
VALID_C = frozenset((96, 128, 176, 192, 256, 320, 352, 384, 512, 640, 704, 768, 1024, 1280, 1408, 1536, 2048, 2560, 3072))
MERGE_C = frozenset((96, 128, 176, 192, 256, 320, 352, 384, 512, 640, 704, 768, 1024, 1280, 1536))


def _load_ext():
    return hb_ext.load_cuda("jenith_token_ops", "cuda/token_ops.cu")


def embed_fwd_infer(y, bias, ge, be, pos, g1, b1, eps_e, eps_1):
    ext = _load_ext()
    out = ext.embed_fwd_infer_cuda(
        y.contiguous(),
        bias.detach().float().contiguous(),
        ge.detach().float().contiguous(),
        be.detach().float().contiguous(),
        pos.detach().float().contiguous(),
        g1.detach().float().contiguous(),
        b1.detach().float().contiguous(),
        float(eps_e), float(eps_1),
    )
    return out[0], out[1], out[2]  # x, st1 (2, N), gsum (B, C)


def merge_fwd(x, mpos, br):
    ext = _load_ext()
    return ext.merge_fwd_cuda(x.contiguous(), mpos.detach().float().contiguous())


def rsx(x, eps):
    ext = _load_ext()
    out = ext.rsx_cuda(x.contiguous(), float(eps))
    return out[0], out[1]


def lnb(Gd, gh, x2, st, gamma, gm):
    ext = _load_ext()
    out = ext.lnb_cuda(
        Gd.contiguous(), gh.contiguous(), x2.contiguous(), st.contiguous(),
        gamma.detach().float().contiguous(),
        gm.detach().float().contiguous() if gm is not None else None,
        True,
    )
    return out[0], out[1], out[2], out[3]


def ln_bwd(Gd, gh, x1, st2, gamma, br):
    ext = _load_ext()
    out = ext.lnb_cuda(
        Gd.contiguous(), gh.contiguous(), x1.contiguous(), st2.contiguous(),
        gamma.detach().float().contiguous(),
        None,
        False,
    )
    return out[0], out[1], out[2]


def fold2(ls2, W2, bf2):
    ext = _load_ext()
    out = ext.fold2_cuda(
        W2.detach().float().contiguous(),
        ls2.detach().float().contiguous(),
        bf2.detach().float().contiguous(),
    )
    return out[0], out[1], out[2]


def w2_chain_bwd(gW2f, W2, ls2, bf2, sG, r2):
    ext = _load_ext()
    out = ext.w2_chain_bwd_cuda(
        gW2f.float().contiguous(),
        W2.detach().float().contiguous(),
        ls2.detach().float().contiguous(),
        bf2.detach().float().contiguous(),
        sG.float().contiguous(),
        r2.float().contiguous() if r2 is not None else None,
    )
    return out[0], out[1], out[2]


def film_infer(gsum, inv_hw, g1, b1, Wg1, bg1, Wg2, bg2, ls1, cb):
    ext = _load_ext()
    if gsum.shape[0] > 64:
        mode = 0 if g1 is None else 1
        gmean = ext.film_pre_cuda(
            gsum.float().contiguous(),
            g1.float().contiguous() if g1 is not None else None,
            b1.float().contiguous() if b1 is not None else None,
            float(inv_hw), 0.0, mode,
        )
        mod = F.linear(F.silu(F.linear(gmean, Wg1, bg1)), Wg2, bg2)
        out = ext.film_post_infer_cuda(mod.contiguous(), ls1.float().contiguous(), cb.float().contiguous())
        return out[0], out[1]
    out = ext.film_infer_cuda(
        gsum.float().contiguous(), float(inv_hw),
        g1.float().contiguous() if g1 is not None else None,
        b1.float().contiguous() if b1 is not None else None,
        Wg1.float().contiguous(), bg1.float().contiguous(),
        Wg2.float().contiguous(), bg2.float().contiguous(),
        ls1.float().contiguous(), cb.float().contiguous(),
    )
    return out[0], out[1]


def film_train(sx, HW, g1, b1, Wg1, bg1, Wg2, bg2, ls1, w, r1):
    ext = _load_ext()
    g = ext.film_pre_cuda(sx, g1, b1, 1.0 / float(HW), float(HW), 2)
    t = F.linear(g, Wg1, bg1)
    s = F.silu(t)
    mod = F.linear(s, Wg2, bg2)
    out = ext.film_post_train_cuda(
        mod.contiguous(), ls1, b1, w,
        r1.float().contiguous() if r1 is not None else None,
    )
    return mod, (g, t, s), out[0], out[1]


def register():
    from . import h100
    is_bw = hb_ext.is_blackwell()

    h100.register(
        "embed_fwd_infer", embed_fwd_infer,
        when=lambda y: (
            _load_ext() is not None and y.is_cuda and y.dtype == BF
            and y.shape[-1] in VALID_C
            and (is_bw or y.shape[-1] <= 256 or y.numel() >= 2_000_000)
        ),
        owner="r2_tok",
    )
    h100.register(
        "merge_fwd", merge_fwd,
        when=lambda x, br: _load_ext() is not None and x.is_cuda and x.dtype == BF and br == BF and x.shape[-1] in MERGE_C,
        owner="r2_tok",
    )
    h100.register(
        "rsx", rsx,
        when=lambda C, x: (
            _load_ext() is not None and x.is_cuda and x.dtype == BF and C in VALID_C
            and (
                is_bw
                or C >= 704
                or (C >= 352 and x.shape[0] >= 32)
                or (C <= 256 and x.shape[0] <= 16 and x.shape[1] * x.shape[2] <= 3136)
            )
        ),
        owner="r2_tok",
    )
    h100.register(
        "lnb", lnb,
        when=lambda C, x, Gd, gh: (
            _load_ext() is not None and x.is_cuda and C in VALID_C and C <= 2048
            and ((is_bw and C >= 128) or C >= 352)
            and x.dtype == BF and Gd.dtype == BF and gh.dtype == BF
        ),
        owner="r2_tok",
    )
    h100.register(
        "ln_bwd", ln_bwd,
        when=lambda C, x, Gd, gh: (
            _load_ext() is not None and x.is_cuda and C in VALID_C and C <= 2048
            and (is_bw or C >= 176)
            and x.dtype == BF and Gd.dtype == BF and gh.dtype == BF
        ),
        owner="r2_tok",
    )
    h100.register(
        "fold2", fold2,
        when=lambda C, M: _load_ext() is not None and C >= 32 and M >= 32,
        owner="r2_tok",
    )
    h100.register(
        "w2_chain_bwd", w2_chain_bwd,
        when=lambda C, M: _load_ext() is not None and C >= 32 and M >= 32,
        owner="r2_tok",
    )
    h100.register(
        "film_infer", film_infer,
        when=lambda C, R, B: (
            _load_ext() is not None and R <= 512
            and (B > 64 or (B <= 32 and C <= 128))
        ),
        owner="r2_tok",
    )
    h100.register(
        "film_train", film_train,
        when=lambda C, R: _load_ext() is not None and R <= 512,
        owner="r2_tok",
    )


register()
