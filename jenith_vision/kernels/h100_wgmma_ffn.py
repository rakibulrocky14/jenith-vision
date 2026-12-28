"""Hopper (sm_90a) Native WGMMA & Blackwell (sm_100a) Tensor-Core FlashFFN plugin for Stage 0 inference.

Registers into `h100.py` under:
  * "ffn12_infer": (x1, W1g, W1v, W2f, s1, bf1, st1, b2, B, HW, eps_next) -> (out, st_next_or_None, gh_or_None)

Fuses f1x (folded LN2 + fc1 gate/val + SwiGLU) + f2x (fc2 + residual + bias) [+ optional rsx]
with all 3 Stage 0 weights pinned in SMEM once per CTA and direct register-to-register MMA:
  * H100 (sm_90a): wgmma_flash_ffn.cu for w96 (C=96, M=144, zero-tail n48 for rsx / n32 for norsx)
                   and w128 (C=128, M=192, 6x m64n32k16_ss + m64n128k16_rs).
  * B200 (sm_100a): flash_ffn.cu (spill-free 2 CTAs/SM + 16-lane bfloat162 RSX) for w96 (C=96, M=144).
"""
import os

import torch

from . import hb_ext


def _load_wgmma():
    if not hb_ext.is_hopper():
        return None
    return hb_ext.load_cuda("jenith_wgmma_ffn", "cuda/wgmma_flash_ffn.cu", extra_cflags=["-prec-div=false"])


def _load_mma():
    if not hb_ext.is_hopper_or_newer():
        return None
    return hb_ext.load_cuda("jenith_flash_ffn", "cuda/flash_ffn.cu", extra_cflags=["-prec-div=false"])


def ffn12_wgmma_infer(x1, W1g, W1v, W2f, s1, bf1, st1, b2, B, HW, eps_next):
    ext = _load_wgmma()
    if ext is None:
        raise RuntimeError(f"wgmma_flash_ffn unavailable: {hb_ext.error_of('jenith_wgmma_ffn')}")
    fuse_rsx = eps_next is not None
    C = int(x1.shape[1])
    variant = 1 if (C == 96 and fuse_rsx) else 0
    out = x1  # in-place residual update is safe: each CTA reads/writes disjoint token ranges
    res = ext.wgmma_flash_ffn_infer(
        x1.contiguous(), W1g, W1v, W2f, s1, bf1, st1, b2,
        out, int(B), int(HW), float(eps_next) if fuse_rsx else 0.0, bool(fuse_rsx), variant,
    )
    if fuse_rsx:
        return res[0], res[1], res[2]
    return res[0], None, None


def ffn12_mma_infer(x1, W1g, W1v, W2f, s1, bf1, st1, b2, B, HW, eps_next):
    ext = _load_mma()
    if ext is None:
        raise RuntimeError(f"flash_ffn unavailable: {hb_ext.error_of('jenith_flash_ffn')}")
    # On Blackwell C=96, fuse_rsx=False (1.188ms) + standalone rsx_cuda (0.21ms) = 1.398ms beats fused 1.496ms!
    # On Hopper C=128, fused RSX (1.549ms) beats unfused (1.992ms) AND 1.258 + 0.29 = 1.548ms (1 fewer launch).
    fuse_rsx = (eps_next is not None) and (not hb_ext.is_blackwell())
    out = x1
    res = ext.flash_ffn_infer(
        x1.contiguous(), W1g, W1v, W2f, s1, bf1, st1, b2,
        out, int(B), int(HW), float(eps_next) if fuse_rsx else 0.0, bool(fuse_rsx),
    )
    if fuse_rsx:
        return res[0], res[1], res[2]
    return res[0], None, None


def register():
    if os.environ.get("JENITH_FLASH_FFN", os.environ.get("ZK_FLASH_FFN", "1")) == "0":
        return
    from . import h100
    if hb_ext.is_hopper():
        h100.register(
            "ffn12_infer",
            ffn12_wgmma_infer,
            when=lambda C, M, N: C == 96 and M == 144 and N >= 65536 and _load_wgmma() is not None,
            owner="r2_wgmma",
        )
        if os.environ.get("JENITH_FLASH_W128", os.environ.get("ZK_FLASH_W128", "1")) != "0":
            h100.register(
                "ffn12_infer",
                ffn12_mma_infer,
                when=lambda C, M, N: C == 128 and M == 192 and N >= 65536 and _load_mma() is not None,
                owner="h100_flash_w128",
            )
    elif hb_ext.is_blackwell():
        h100.register(
            "ffn12_infer",
            ffn12_mma_infer,
            when=lambda C, M, N: C == 96 and M == 144 and N >= 65536 and _load_mma() is not None,
            owner="bw_flash_ffn",
        )


register()
