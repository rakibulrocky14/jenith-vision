"""Forward stencil of the Jenith Vision block as a row-marching CUDA kernel.

    "ksx_infer"  key (C, x)  ->  ksx_infer(x0, st0, w, av, bv, gamma, beta, d, eps, br, want_h2) -> (x1, st1 (2, N), h2 or None)
                 (the stencil of the lean inference forward; the training step keeps ksx3, see the note at the end)

Same mathematics as triton_ops5.ksx / h100_tok.ksx3 (see cuda/ksx_march.cu); the Triton kernels normalise each of the
nine taps on load, this one holds a three-column window of normalised values in registers and loads one new column
per step. Needs nvcc (CUDA toolkit); without it the extension does not build, `when` says no
and the model runs on ksx3 / ksx as before.

Switches: JENITH_KSXC=0 off; JENITH_KSXC_MINB=<batch> smallest batch it is used for; JENITH_KSXC_R / JENITH_KSXC_XS force the tile.
"""
import hashlib
import os

import torch

from . import h100
from . import triton_ops5 as O5

_EXT = [None]
_EXT_ERR = [None]
CFG = {}                      # C -> dict(R=, XS=): rows x columns of one CTA (microbench sweeps)
TILE_BYTES = 44 * 1024        # shared memory of one CTA (bf16 copy of the tile's output)
# inference tiles: 22 KB = the 2 x 56 tile of the 56 x 56 stage. Larger tiles lower the occupancy (hr1: with 37-65 KB
# tiles at 384-2048 px the forward was slower than BEFORE); wide rows are cut into segments of this size instead.
INFER_TILE_BYTES = int(os.environ.get("JENITH_KSXC_TILE", os.environ.get("ZK_KSXC_TILE", str(22 * 1024))))
THREADS = 384
THREADS2 = 128              # v2 (four channels per thread)
TILE_BYTES2 = 22 * 1024
VER = int(os.environ.get("JENITH_KSXC_VER", os.environ.get("ZK_KSXC_VER", "1")))
MINB = int(os.environ.get("JENITH_KSXC_MINB", os.environ.get("ZK_KSXC_MINB", "16")))
SMALL_B = int(os.environ.get("JENITH_KSXC_SMALLB", os.environ.get("ZK_KSXC_SMALLB", "12")))     # below this batch: small CTAs
# smallest call (elements = B * H * W * C) the kernel is used for: 24 M = the 28 x 28 stage at batch 160 at 224 px;
# by elements, not by batch, so that high resolutions at small batches get it too
MIN_ELEMS = int(float(os.environ.get("JENITH_KSXC_MIN_ELEMS", os.environ.get("ZK_KSXC_MIN_ELEMS", "24e6"))))


from . import hb_ext


def _load_ext():
    return hb_ext.load_cuda("jenith_ksx_march", "cuda/ksx_march.cu")


def plan(B, H, W, C, ver=2):
    """(R, XS): rows and columns of one CTA."""
    c = CFG.get((ver, C)) or CFG.get(C)
    if c:
        return int(c["R"]), int(c["XS"])
    if "JENITH_KSXC_R" in os.environ or "ZK_KSXC_R" in os.environ:
        r_val = os.environ.get("JENITH_KSXC_R", os.environ.get("ZK_KSXC_R"))
        return int(r_val), int(os.environ.get("JENITH_KSXC_XS", os.environ.get("ZK_KSXC_XS", W)))
    per_row = C // 2 if ver == 1 else C // 4            # threads per image row
    unit = 4 if ver == 1 else 8                         # bytes of shared memory per thread and column
    R = max(1, min(H, (THREADS if ver == 1 else THREADS2) // per_row))
    XS = W
    while R * XS * per_row * unit > (TILE_BYTES if ver == 1 else TILE_BYTES2):
        if R > 1 and (ver == 1 or XS <= 14):
            R = (R + 1) // 2
        elif XS > 7:
            XS = (XS + 1) // 2
        else:
            break
    return R, XS


def ksx_c(x0, st0, w, av, bv, gamma, beta, d, eps, br, want_h2, R=None, XS=None, ver=None, var=0):
    B, H, W, C = x0.shape
    ext = _load_ext()
    if ext is None or d >= min(H, W) or br != torch.bfloat16 or C > 2048:
        return O5.ksx(x0, st0, w, av, bv, gamma, beta, d, eps, br, want_h2)
    ver = VER if ver is None else ver
    wf = w if w.dtype == torch.float32 else w.float()
    gm = gamma.detach().float() if want_h2 else wf
    bt = beta.detach().float() if want_h2 else wf
    if ver == 2:
        r2, xs2 = plan(B, H, W, C, 2) if R is None else (R, XS)
        out = ext.ksx_march4(x0, st0, wf, av, bv, gm, bt, int(d), float(eps), bool(want_h2), int(r2), int(xs2), int(var))
        if out:
            return out[0], out[1], (out[2] if want_h2 else None)
    if R is None or ver == 2:
        R, XS = plan(B, H, W, C, 1)
    out = ext.ksx_march(x0.contiguous(), st0.contiguous(), wf.contiguous(), av.contiguous(), bv.contiguous(),
                        gm.contiguous(), bt.contiguous(), int(d), float(eps), bool(want_h2), int(R), int(XS))
    return out[0], out[1], (out[2] if want_h2 else None)


def plan_infer(B, H, W, C):
    """Tile of the v1 kernel for the inference forward (kb2a sweep on the H100): large batches want full-width
    bands of 1-2 rows (2 x 56 at 56 x 56, 1 x W elsewhere), small batches many small CTAs (1 x 7)."""
    c = CFG.get(("infer", C))
    if c:
        return int(c["R"]), int(c["XS"])
    C2 = C // 2
    if B * H * W * C < 4e6:
        return 1, 7
    R = 2 if C2 <= 48 else 1
    return R, max(7, min(W, INFER_TILE_BYTES // (R * C2 * 4)))


def ksx_infer(x0, st0, w, av, bv, gamma, beta, d, eps, br, want_h2):
    B, H, W, C = x0.shape
    R, XS = plan_infer(B, H, W, C)
    return ksx_c(x0, st0, w, av, bv, gamma, beta, d, eps, br, want_h2, R=R, XS=XS, ver=1)


def _ok_infer(C, x):
    # after4 (model, CUDA graph): +2.3% at batch 1024, but 3-5% SLOWER than ksx3 at batch 1-8 (the per-call gain of
    # the microbench at small batches was launch overhead on the CPU, which a CUDA graph does not pay) -> large batches
    return (x.is_cuda and x.dtype == torch.bfloat16 and x.ndim == 4 and C % 2 == 0 and C // 2 <= 512
            and x.numel() >= MIN_ELEMS and _load_ext() is not None)


def _ok(C, x):
    return _ok_infer(C, x) and x.shape[0] >= MINB


# Measured (kb2a / kb2b, H100): against ksx3 the v1 kernel is 1.2x faster at 56 x 56 without h2 (batch 1024), 4-8%
# faster at 28 x 28 / 14 x 14 with full-width one-row bands, and about 2x faster per call at batch 1-4; with h2 at
# batch 256 (every block of the training step) it is equal or slower, and v2 (four channels per thread) is slower
# than v1. So it serves the inference forward only; JENITH_KSXC_TRAIN=1 also registers it for the training step.
if os.environ.get("JENITH_KSXC", os.environ.get("ZK_KSXC", "1")) == "1":
    h100.register("ksx_infer", ksx_infer, when=_ok_infer, owner="h100_ksx")
    if os.environ.get("JENITH_KSXC_TRAIN", os.environ.get("ZK_KSXC_TRAIN", "0")) == "1":
        h100.register("ksx", ksx_c, when=_ok, owner="h100_ksx")
