"""Dual-arch (Hopper sm_90a WGMMA+TMA & Blackwell sm_100a 2-SM tcgen05+TMEM+TMA) CUTLASS 4.x Fused EVT plugin.

Registers:
  * "f2t_f" : (v, W2f, x, b2, r2, HW)         -> x + v @ W2f^T + [r2*] b2 (exact fp32 bias, fused DropPath!)
  * "ffn2_f": (a, b, W1gt, W1v, b1)           -> silu(b @ W1gt + bA) * (a @ W1v^T + bB) (pure TMA C/D EVT!)
  * "f1x_f" : (x1, W1gt, W1v, s1, bf1, st1)   -> folded-LN2 SwiGLU via pure TMA C/D EVT (H100 wide widths!)
"""
import os
import torch

from . import hb_ext


def _load_ext():
    if not hb_ext.is_hopper_or_newer():
        return None
    return hb_ext.load_cuda(
        "jenith_hb_cutlass_evt", "cuda/hb_cutlass_evt.cu",
        extra_cflags=["-prec-div=false"], use_cutlass=True,
    )


def available():
    return _load_ext() is not None


def f2x_f_cutlass(v, W2f, x, b2, inplace=True):
    """Fused infer out = bf16(x + v @ W2f^T + b2) with exact fp32 bias."""
    ext = _load_ext()
    if ext is None:
        raise RuntimeError(f"hb_cutlass_evt unavailable: {hb_ext.error_of('jenith_hb_cutlass_evt')}")
    return ext.cutlass_f2t_drop(
        v.contiguous(), W2f.contiguous(), x.contiguous(),
        b2.float().contiguous(), None, 1, bool(inplace), -1,
    )


def f2t_f_cutlass(v, W2f, x, b2, r2, HW):
    """Fused train out = bf16(x + v @ W2f^T + [r2*] b2) with exact fp32 bias & fused DropPath."""
    ext = _load_ext()
    if ext is None:
        raise RuntimeError(f"hb_cutlass_evt unavailable: {hb_ext.error_of('jenith_hb_cutlass_evt')}")
    return ext.cutlass_f2t_drop(
        v.contiguous(), W2f.contiguous(), x.contiguous(),
        b2.float().contiguous(),
        r2.float().contiguous() if r2 is not None else None,
        int(HW), False, -1,
    )


def ffn2_f_cutlass(a, b, W1gt, W1v, b1):
    """Fused cascade infer FFN: zg = b @ W1gt, out = silu(zg + bA) * (a @ W1v^T + bB) via CUTLASS EVT."""
    ext = _load_ext()
    if ext is None:
        raise RuntimeError(f"hb_cutlass_evt unavailable: {hb_ext.error_of('jenith_hb_cutlass_evt')}")
    zg = torch.mm(b.contiguous(), W1gt)
    return ext.cutlass_ffn2_half_infer(
        a.contiguous(), W1v, zg, b1.float().contiguous(), -1,
    )


def f1x_f_cutlass(x1, W1gt, W1v, s1, bf1, st1):
    """Fused non-cascade folded-LN2 F1x SwiGLU via CUTLASS EVT."""
    ext = _load_ext()
    if ext is None:
        raise RuntimeError(f"hb_cutlass_evt unavailable: {hb_ext.error_of('jenith_hb_cutlass_evt')}")
    x1c = x1.contiguous()
    zg = torch.mm(x1c, W1gt)
    return ext.cutlass_f1x_folded_infer(
        x1c, W1v, zg, s1.float().contiguous(), bf1.float().contiguous(), st1.contiguous(), -1,
    )


# Alias for standalone tests
def f2t_drop_cutlass(v, W2f, x, b2, r2=None, HW=1, inplace=False):
    ext = _load_ext()
    if ext is None:
        raise RuntimeError(f"hb_cutlass_evt unavailable: {hb_ext.error_of('jenith_hb_cutlass_evt')}")
    return ext.cutlass_f2t_drop(
        v.contiguous(), W2f.contiguous(), x.contiguous(),
        b2.float().contiguous(),
        r2.float().contiguous() if r2 is not None else None,
        int(HW), bool(inplace), -1,
    )


def register():
    if os.environ.get("JENITH_CUTLASS_F2", os.environ.get("ZK_CUTLASS_F2", "1")) == "0":
        return
    if not hb_ext.is_hopper_or_newer():
        return
    from . import h100 as _H
    is_bw = hb_ext.is_blackwell()

    # 1. f2t_f (training with DropPath r2 != None): beats cuBLASLt + add_drop_bias by 1.17-1.54x!
    #    On H100 w96 S3 (M=768, N<20000), cuBLASLt wins by 10% so gate it out there.
    _H.register(
        "f2t_f", f2t_f_cutlass,
        when=lambda K, M, N: (
            available() and (K % 8 == 0) and (M % 8 == 0)
            and (is_bw or not (M == 768 and N < 20000))
        ),
        owner="hb_cutlass_f2t",
    )

    # 2. ffn2_f (cascade inference FFN): eliminates zv alloc + beats ffn2_lt/Triton!
    #    On H100: beats Triton & ffn2_lt across ALL cascade shapes (-0.79ms on w96!).
    #    On B200: wins 1.04-1.33x for K >= 704 (w96 S3, w176/w256/w384); for K=384/512 ffn2_lt wins by 0.05ms/blk.
    if os.environ.get("JENITH_CUTLASS_FFN2", os.environ.get("ZK_CUTLASS_FFN2", "1")) != "0":
        _H.register(
            "ffn2_f", ffn2_f_cutlass,
            when=lambda K, M, N: (
                available() and (K % 8 == 0) and (M % 8 == 0) and N >= 4096
                and (not is_bw or K >= 704)
            ),
            owner="hb_cutlass_ffn2",
        )

    # 3. f1x_f (non-cascade folded-LN2 F1x on H100 wide widths where M%64==0: +14-20% over f1x_lt!)
    if not is_bw and os.environ.get("JENITH_CUTLASS_F1X", os.environ.get("ZK_CUTLASS_F1X", "1")) != "0":
        _H.register(
            "f1x_f", f1x_f_cutlass,
            when=lambda K, M, N: (
                available() and K >= 128 and (K % 8 == 0) and (M % 64 == 0) and N >= 16384
            ),
            owner="hb_cutlass_f1x",
        )


register()
