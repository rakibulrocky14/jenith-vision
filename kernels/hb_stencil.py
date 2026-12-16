"""Hopper (sm_90a) & Blackwell (sm_100a) High-Bandwidth Rolling-Ring & High-Occupancy Stencil Plugin.

Registers into `jenith_vision.kernels/h100.py` (appended after Round-2 plugins, winning where matched):
  * "ksx_v2_infer" / "ksx_v2_train":
      - `ksx_ring_cuda` (1.0x-HBM-read rolling SMEM ring + single-pass LN2):
          * 2.2-3.2x faster than Triton on wide/high-C stages (C=1408, 2048, 320, 640, 1280, 1536)
          * 1.26x faster on S3 (C=768, H=7) and 1.13-1.25x on w256 S1 (C=512, H=28) on BOTH GPUs!
      - `ksx_v3_cuda` (high-occupancy 60-64 warps/SM L1-cached + register-cached wk[9]):
          * 1.15-1.19x faster on H100 C=384 d=1 (w96 S2 train, w384 S0) and B200 C=128 d=1 (w128 S0)!
  * "ks_bwd_cn" / "ks_bwd_c":
      - `ks_bwd_fast_cuda` (exact-width 0%-dead-lane register-cached wk[9] + 2D parallel finalize):
          * 1.21-1.23x faster than O5T on H100 d=2 (and tested across d=1 in iter4)!
"""
import os
import torch

from . import hb_ext

BF = torch.bfloat16
RING_C = frozenset((96, 128, 176, 192, 256, 320, 352, 384, 512, 640, 704, 768, 1024, 1280, 1408, 1536, 2048))
WIDE_RING_C = frozenset((320, 640, 1280, 1408, 1536, 2048))


def _load_ring():
    return hb_ext.load_cuda("jenith_stencil_ring", "cuda/hb_stencil_ring.cu", extra_cflags=["-prec-div=false"])


def ksx_ring(x0, st0, w, av, bv, gamma, beta, d, eps, br, want_h2, write_st1=True):
    ext = _load_ring()
    wf = w.detach().float().contiguous()
    gm = gamma.detach().float().contiguous() if (want_h2 and gamma is not None) else None
    bt = beta.detach().float().contiguous() if (want_h2 and beta is not None) else None
    out = ext.ksx_ring_cuda(
        x0.contiguous(), st0.contiguous(), wf,
        av.detach().float().contiguous(), bv.detach().float().contiguous(),
        gm, bt, int(d), float(eps), bool(want_h2), bool(write_st1),
    )
    return out[0], (out[1] if write_st1 else None), (out[2] if want_h2 else None)


def ksx_ring_infer(x0, st0, w, av, bv, gamma, beta, d, eps, br, want_h2):
    return ksx_ring(x0, st0, w, av, bv, gamma, beta, d, eps, br, want_h2, write_st1=(not want_h2))


def ksx_v3(x0, st0, w, av, bv, gamma, beta, d, eps, br, want_h2, write_st1=True):
    ext = _load_ring()
    wf = w.detach().float().contiguous()
    gm = gamma.detach().float().contiguous() if (want_h2 and gamma is not None) else None
    bt = beta.detach().float().contiguous() if (want_h2 and beta is not None) else None
    out = ext.ksx_v3_cuda(
        x0.contiguous(), st0.contiguous(), wf,
        av.detach().float().contiguous(), bv.detach().float().contiguous(),
        gm, bt, int(d), float(eps), bool(want_h2), bool(write_st1),
    )
    return out[0], (out[1] if write_st1 else None), (out[2] if want_h2 else None)


def ksx_v3_infer(x0, st0, w, av, bv, gamma, beta, d, eps, br, want_h2):
    return ksx_v3(x0, st0, w, av, bv, gamma, beta, d, eps, br, want_h2, write_st1=(not want_h2))


def ks_bwd_fast_cn(Gst, r, x0, st0, gamma, beta, w, mod, ls, d, br):
    ext = _load_ring()
    out = ext.ks_bwd_fast_cuda(
        Gst.contiguous(),
        r.detach().float().contiguous() if r is not None else None,
        x0.contiguous(), st0.contiguous(),
        gamma.detach().float().contiguous(), beta.detach().float().contiguous(),
        w.detach().float().contiguous(), mod.detach().float().contiguous(), ls.detach().float().contiguous(),
        int(d),
    )
    return out[0], out[1], out[2], out[3]


def ks_bwd_fast_c(Gst, r, h, w, mod, ls, d, br):
    ext = _load_ring()
    out = ext.ks_bwd_fast_cuda(
        Gst.contiguous(),
        r.detach().float().contiguous() if r is not None else None,
        h.contiguous(), None, None, None,
        w.detach().float().contiguous(), mod.detach().float().contiguous(), ls.detach().float().contiguous(),
        int(d),
    )
    return out[0], out[1], out[2], out[3]


def _ok_ring(C, x, d=1):
    return (
        _load_ring() is not None and x.is_cuda and x.dtype == BF and x.ndim == 4
        and C in RING_C and d in (1, 2) and d < min(x.shape[1], x.shape[2])
    )


def _use_ksx_ring(C, x, d, is_bw):
    if not _ok_ring(C, x, d):
        return False
    H = x.shape[1]
    if C in WIDE_RING_C:
        return True
    if C == 768 and H == 7:
        return True
    if C == 512 and H == 28 and d == 1:
        return True
    if not is_bw and C == 192 and H == 28 and d == 1 and x.numel() >= 12_000_000:
        return True
    return False


def _use_ksx_v3(C, x, d, is_bw, is_train):
    if not _ok_ring(C, x, d) or d != 1:
        return False
    if is_bw:
        return C in (128, 256)
    if is_train:
        return (C == 384 and x.numel() >= 12_000_000) or (C == 96 and x.shape[1] >= 56 and x.numel() >= 12_000_000)
    return C == 384 and x.numel() >= 12_000_000


def register():
    if os.environ.get("JENITH_STENCIL_RING", os.environ.get("ZK_STENCIL_RING", "1")) != "1":
        return
    from . import h100
    is_bw = hb_ext.is_blackwell()

    # 1. Rolling-SMEM ksx_ring_cuda on proven winners (wide C, S3 C=768, w256 S1 C=512, H100 S1 C=192)
    h100.register("ksx_v2_infer", ksx_ring_infer, when=lambda C, x, d: _use_ksx_ring(C, x, d, is_bw), owner="hb_ksx_ring")
    h100.register("ksx_v2_train", ksx_ring,       when=lambda C, x, d: _use_ksx_ring(C, x, d, is_bw), owner="hb_ksx_ring")

    # 2. High-occupancy L1-cached ksx_v3_cuda on proven d=1 winners (keep ksx_march for H100 C=96 infer)
    h100.register("ksx_v2_infer", ksx_v3_infer, when=lambda C, x, d: _use_ksx_v3(C, x, d, is_bw, False), owner="hb_ksx_v3")
    h100.register("ksx_v2_train", ksx_v3,       when=lambda C, x, d: _use_ksx_v3(C, x, d, is_bw, True),  owner="hb_ksx_v3")

    # 3. Exact-width register-cached ks_bwd_fast_cuda on proven H100 d=2 winners (1.21-1.23x faster than O5T!)
    if not is_bw and os.environ.get("JENITH_KSBWD_FAST", os.environ.get("ZK_KSBWD_FAST", "1")) != "0":
        h100.register(
            "ks_bwd_cn", ks_bwd_fast_cn,
            when=lambda C, x, d: (
                _load_ring() is not None and x.is_cuda and x.dtype == BF
                and d == 2 and C <= 512 and C % 32 == 0 and d < min(x.shape[1], x.shape[2])
            ),
            owner="hb_ksbwd_fast",
        )


register()
