"""Jenith Vision Triton kernels (same API as `emu4.py`): the V3.3 ops re-exported unchanged, plus the three kernels of
the two-level stencil-cascade read (`CascadeBlock`):

st_fwd_k    c1 = S_d(h): the plain per-channel 9-tap stencil (reflect padding), nothing fused to it.
cas_fwd_k   one pass over c1 with the sliding window: c2 = S_d(c1) stays in registers; reads h; writes
            a = h + al1 c1 + al2 c2 and b = h + be1 c1 + be2 c2. c2 is never stored.
cas_bwd_k   the adjoint up to the transposed stencil: reads ga, gb and the window of c1 (c2 rebuilt in registers);
            writes gS = al2 ga + be2 gb and gC = al1 ga + be1 gb; per-program partial sums for the nine taps and
            the four mixing vectors.

The sliding-window code (3 x (2D+1) neighbourhood in registers, D = 1 or 2) is that of triton_ops3.sg_fwd_k /
sg_bwd_k, unchanged; only the lines after `pre = ...` differ. Row kernels without reductions across programs in
the forward direction (bit-deterministic); the backward sums its partial rows on the host side as sg_bwd does.
"""

import torch
import triton.language as tl

from . import emu4 as _emu4
from . import triton_ops as T
from .triton_ops3 import *  # noqa: F401,F403  (rounds 1-3, unchanged)
from .triton_ops3 import (embed_bwd, epi_bwd, ffn1, gvglu, ks_bwd_c, ks_bwd_t, ln_bwd, m2_bwd, m2_fwd, sg_bwd,  # noqa: F401
                          sg_fwd, use_ffn1, use_gvglu)
from .triton_ops import _kernel, _ld, _ldv, _refl  # noqa: F401  (Triton helpers are resolved from this module's globals)


def __getattr__(name):                 # CPU_OK flips when compile-only mode is enabled
    if name == "CPU_OK":
        return T.CPU_OK
    raise AttributeError(name)


@_kernel
def st_fwd_k(h_ptr, w_sp, o_ptr,
             H, W, RPP, RCH, NCT,
             C: tl.constexpr, BC: tl.constexpr, D: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // RCH
    y0 = (pid % RCH) * RPP
    nrow = tl.minimum(RPP, H - y0)
    base = b * H * W
    for j in range(NCT):
        c = j * BC + tl.arange(0, BC)
        cm = c < C
        w0 = tl.load(w_sp + c, mask=cm, other=0.0)
        w1 = tl.load(w_sp + 1 * C + c, mask=cm, other=0.0)
        w2 = tl.load(w_sp + 2 * C + c, mask=cm, other=0.0)
        w3 = tl.load(w_sp + 3 * C + c, mask=cm, other=0.0)
        w4 = tl.load(w_sp + 4 * C + c, mask=cm, other=0.0)
        w5 = tl.load(w_sp + 5 * C + c, mask=cm, other=0.0)
        w6 = tl.load(w_sp + 6 * C + c, mask=cm, other=0.0)
        w7 = tl.load(w_sp + 7 * C + c, mask=cm, other=0.0)
        w8 = tl.load(w_sp + 8 * C + c, mask=cm, other=0.0)
        for ri in range(nrow):
            ty = y0 + ri
            bu = base + _refl(ty - D, H) * W
            bm = base + ty * W
            bd = base + _refl(ty + D, H) * W
            if D == 1:
                hu1 = _ldv(h_ptr, bu + 1, C, c, cm)
                hu2 = _ldv(h_ptr, bu, C, c, cm)
                hm1 = _ldv(h_ptr, bm + 1, C, c, cm)
                hm2 = _ldv(h_ptr, bm, C, c, cm)
                hd1 = _ldv(h_ptr, bd + 1, C, c, cm)
                hd2 = _ldv(h_ptr, bd, C, c, cm)
            else:
                hu1 = _ldv(h_ptr, bu + 2, C, c, cm)
                hu2 = _ldv(h_ptr, bu + 1, C, c, cm)
                hu3 = _ldv(h_ptr, bu, C, c, cm)
                hu4 = hu2
                hm1 = _ldv(h_ptr, bm + 2, C, c, cm)
                hm2 = _ldv(h_ptr, bm + 1, C, c, cm)
                hm3 = _ldv(h_ptr, bm, C, c, cm)
                hm4 = hm2
                hd1 = _ldv(h_ptr, bd + 2, C, c, cm)
                hd2 = _ldv(h_ptr, bd + 1, C, c, cm)
                hd3 = _ldv(h_ptr, bd, C, c, cm)
                hd4 = hd2
            for tx in range(W):
                xn = _refl(tx + D, W)
                huR = _ldv(h_ptr, bu + xn, C, c, cm)
                hmR = _ldv(h_ptr, bm + xn, C, c, cm)
                hdR = _ldv(h_ptr, bd + xn, C, c, cm)
                if D == 1:
                    huL = hu1
                    hu1 = hu2
                    hu2 = huR
                    huC = hu1
                    hmL = hm1
                    hm1 = hm2
                    hm2 = hmR
                    hmC = hm1
                    hdL = hd1
                    hd1 = hd2
                    hd2 = hdR
                    hdC = hd1
                else:
                    huL = hu1
                    hu1 = hu2
                    hu2 = hu3
                    hu3 = hu4
                    hu4 = huR
                    huC = hu2
                    hmL = hm1
                    hm1 = hm2
                    hm2 = hm3
                    hm3 = hm4
                    hm4 = hmR
                    hmC = hm2
                    hdL = hd1
                    hd1 = hd2
                    hd2 = hd3
                    hd3 = hd4
                    hd4 = hdR
                    hdC = hd2
                pre = (w0 * hmC + w1 * huC + w2 * hdC
                       + w3 * hmL + w4 * hmR + w5 * huL
                       + w6 * huR + w7 * hdL + w8 * hdR)
                offs = (bm + tx) * C + c
                tl.store(o_ptr + offs, pre, mask=cm)


@_kernel
def cas_fwd_k(c1_ptr, h_ptr, w_sp, al1_sp, al2_sp, be1_sp, be2_sp, a_ptr, b_ptr,
              H, W, RPP, RCH, NCT,
              C: tl.constexpr, BC: tl.constexpr, D: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // RCH
    y0 = (pid % RCH) * RPP
    nrow = tl.minimum(RPP, H - y0)
    base = b * H * W
    for j in range(NCT):
        c = j * BC + tl.arange(0, BC)
        cm = c < C
        w0 = tl.load(w_sp + c, mask=cm, other=0.0)
        w1 = tl.load(w_sp + 1 * C + c, mask=cm, other=0.0)
        w2 = tl.load(w_sp + 2 * C + c, mask=cm, other=0.0)
        w3 = tl.load(w_sp + 3 * C + c, mask=cm, other=0.0)
        w4 = tl.load(w_sp + 4 * C + c, mask=cm, other=0.0)
        w5 = tl.load(w_sp + 5 * C + c, mask=cm, other=0.0)
        w6 = tl.load(w_sp + 6 * C + c, mask=cm, other=0.0)
        w7 = tl.load(w_sp + 7 * C + c, mask=cm, other=0.0)
        w8 = tl.load(w_sp + 8 * C + c, mask=cm, other=0.0)
        al1 = tl.load(al1_sp + c, mask=cm, other=0.0)
        al2 = tl.load(al2_sp + c, mask=cm, other=0.0)
        be1 = tl.load(be1_sp + c, mask=cm, other=0.0)
        be2 = tl.load(be2_sp + c, mask=cm, other=0.0)
        for ri in range(nrow):
            ty = y0 + ri
            bu = base + _refl(ty - D, H) * W
            bm = base + ty * W
            bd = base + _refl(ty + D, H) * W
            if D == 1:
                hu1 = _ldv(c1_ptr, bu + 1, C, c, cm)
                hu2 = _ldv(c1_ptr, bu, C, c, cm)
                hm1 = _ldv(c1_ptr, bm + 1, C, c, cm)
                hm2 = _ldv(c1_ptr, bm, C, c, cm)
                hd1 = _ldv(c1_ptr, bd + 1, C, c, cm)
                hd2 = _ldv(c1_ptr, bd, C, c, cm)
            else:
                hu1 = _ldv(c1_ptr, bu + 2, C, c, cm)
                hu2 = _ldv(c1_ptr, bu + 1, C, c, cm)
                hu3 = _ldv(c1_ptr, bu, C, c, cm)
                hu4 = hu2
                hm1 = _ldv(c1_ptr, bm + 2, C, c, cm)
                hm2 = _ldv(c1_ptr, bm + 1, C, c, cm)
                hm3 = _ldv(c1_ptr, bm, C, c, cm)
                hm4 = hm2
                hd1 = _ldv(c1_ptr, bd + 2, C, c, cm)
                hd2 = _ldv(c1_ptr, bd + 1, C, c, cm)
                hd3 = _ldv(c1_ptr, bd, C, c, cm)
                hd4 = hd2
            for tx in range(W):
                xn = _refl(tx + D, W)
                huR = _ldv(c1_ptr, bu + xn, C, c, cm)
                hmR = _ldv(c1_ptr, bm + xn, C, c, cm)
                hdR = _ldv(c1_ptr, bd + xn, C, c, cm)
                if D == 1:
                    huL = hu1
                    hu1 = hu2
                    hu2 = huR
                    huC = hu1
                    hmL = hm1
                    hm1 = hm2
                    hm2 = hmR
                    hmC = hm1
                    hdL = hd1
                    hd1 = hd2
                    hd2 = hdR
                    hdC = hd1
                else:
                    huL = hu1
                    hu1 = hu2
                    hu2 = hu3
                    hu3 = hu4
                    hu4 = huR
                    huC = hu2
                    hmL = hm1
                    hm1 = hm2
                    hm2 = hm3
                    hm3 = hm4
                    hm4 = hmR
                    hmC = hm2
                    hdL = hd1
                    hd1 = hd2
                    hd2 = hd3
                    hd3 = hd4
                    hd4 = hdR
                    hdC = hd2
                pre = (w0 * hmC + w1 * huC + w2 * hdC
                       + w3 * hmL + w4 * hmR + w5 * huL
                       + w6 * huR + w7 * hdL + w8 * hdR)
                offs = (bm + tx) * C + c
                hc = tl.load(h_ptr + offs, mask=cm, other=0.0).to(tl.float32)
                tl.store(a_ptr + offs, hc + al1 * hmC + al2 * pre, mask=cm)
                tl.store(b_ptr + offs, hc + be1 * hmC + be2 * pre, mask=cm)


@_kernel
def cas_bwd_k(ga_ptr, gb_ptr, c1_ptr, w_sp, al1_sp, al2_sp, be1_sp, be2_sp, gs_ptr, gc_ptr, gh_ptr, part_ptr,
              H, W, RPP, RCH, NCT,
              C: tl.constexpr, BC: tl.constexpr, D: tl.constexpr, HAS_GH: tl.constexpr):
    """Partial rows: 0..8 sum gS * tap_k(c1), 9 sum ga * c1, 10 sum ga * c2, 11 sum gb * c1, 12 sum gb * c2."""
    pid = tl.program_id(0)
    b = pid // RCH
    y0 = (pid % RCH) * RPP
    nrow = tl.minimum(RPP, H - y0)
    base = b * H * W
    for j in range(NCT):
        c = j * BC + tl.arange(0, BC)
        cm = c < C
        w0 = tl.load(w_sp + c, mask=cm, other=0.0)
        w1 = tl.load(w_sp + 1 * C + c, mask=cm, other=0.0)
        w2 = tl.load(w_sp + 2 * C + c, mask=cm, other=0.0)
        w3 = tl.load(w_sp + 3 * C + c, mask=cm, other=0.0)
        w4 = tl.load(w_sp + 4 * C + c, mask=cm, other=0.0)
        w5 = tl.load(w_sp + 5 * C + c, mask=cm, other=0.0)
        w6 = tl.load(w_sp + 6 * C + c, mask=cm, other=0.0)
        w7 = tl.load(w_sp + 7 * C + c, mask=cm, other=0.0)
        w8 = tl.load(w_sp + 8 * C + c, mask=cm, other=0.0)
        al1 = tl.load(al1_sp + c, mask=cm, other=0.0)
        al2 = tl.load(al2_sp + c, mask=cm, other=0.0)
        be1 = tl.load(be1_sp + c, mask=cm, other=0.0)
        be2 = tl.load(be2_sp + c, mask=cm, other=0.0)
        s_a1 = tl.zeros([BC], dtype=tl.float32)
        s_a2 = tl.zeros([BC], dtype=tl.float32)
        s_b1 = tl.zeros([BC], dtype=tl.float32)
        s_b2 = tl.zeros([BC], dtype=tl.float32)
        a_w0 = tl.zeros([BC], dtype=tl.float32)
        a_w1 = tl.zeros([BC], dtype=tl.float32)
        a_w2 = tl.zeros([BC], dtype=tl.float32)
        a_w3 = tl.zeros([BC], dtype=tl.float32)
        a_w4 = tl.zeros([BC], dtype=tl.float32)
        a_w5 = tl.zeros([BC], dtype=tl.float32)
        a_w6 = tl.zeros([BC], dtype=tl.float32)
        a_w7 = tl.zeros([BC], dtype=tl.float32)
        a_w8 = tl.zeros([BC], dtype=tl.float32)
        for ri in range(nrow):
            ty = y0 + ri
            bu = base + _refl(ty - D, H) * W
            bm = base + ty * W
            bd = base + _refl(ty + D, H) * W
            if D == 1:
                hu1 = _ldv(c1_ptr, bu + 1, C, c, cm)
                hu2 = _ldv(c1_ptr, bu, C, c, cm)
                hm1 = _ldv(c1_ptr, bm + 1, C, c, cm)
                hm2 = _ldv(c1_ptr, bm, C, c, cm)
                hd1 = _ldv(c1_ptr, bd + 1, C, c, cm)
                hd2 = _ldv(c1_ptr, bd, C, c, cm)
            else:
                hu1 = _ldv(c1_ptr, bu + 2, C, c, cm)
                hu2 = _ldv(c1_ptr, bu + 1, C, c, cm)
                hu3 = _ldv(c1_ptr, bu, C, c, cm)
                hu4 = hu2
                hm1 = _ldv(c1_ptr, bm + 2, C, c, cm)
                hm2 = _ldv(c1_ptr, bm + 1, C, c, cm)
                hm3 = _ldv(c1_ptr, bm, C, c, cm)
                hm4 = hm2
                hd1 = _ldv(c1_ptr, bd + 2, C, c, cm)
                hd2 = _ldv(c1_ptr, bd + 1, C, c, cm)
                hd3 = _ldv(c1_ptr, bd, C, c, cm)
                hd4 = hd2
            for tx in range(W):
                xn = _refl(tx + D, W)
                huR = _ldv(c1_ptr, bu + xn, C, c, cm)
                hmR = _ldv(c1_ptr, bm + xn, C, c, cm)
                hdR = _ldv(c1_ptr, bd + xn, C, c, cm)
                if D == 1:
                    huL = hu1
                    hu1 = hu2
                    hu2 = huR
                    huC = hu1
                    hmL = hm1
                    hm1 = hm2
                    hm2 = hmR
                    hmC = hm1
                    hdL = hd1
                    hd1 = hd2
                    hd2 = hdR
                    hdC = hd1
                else:
                    huL = hu1
                    hu1 = hu2
                    hu2 = hu3
                    hu3 = hu4
                    hu4 = huR
                    huC = hu2
                    hmL = hm1
                    hm1 = hm2
                    hm2 = hm3
                    hm3 = hm4
                    hm4 = hmR
                    hmC = hm2
                    hdL = hd1
                    hd1 = hd2
                    hd2 = hd3
                    hd3 = hd4
                    hd4 = hdR
                    hdC = hd2
                pre = (w0 * hmC + w1 * huC + w2 * hdC
                       + w3 * hmL + w4 * hmR + w5 * huL
                       + w6 * huR + w7 * hdL + w8 * hdR)
                offs = (bm + tx) * C + c
                ga = tl.load(ga_ptr + offs, mask=cm, other=0.0).to(tl.float32)
                gb = tl.load(gb_ptr + offs, mask=cm, other=0.0).to(tl.float32)
                gS = al2 * ga + be2 * gb
                tl.store(gs_ptr + offs, gS, mask=cm)
                tl.store(gc_ptr + offs, al1 * ga + be1 * gb, mask=cm)
                if HAS_GH:                                   # round 2: dL/dh's direct part in the same pass
                    tl.store(gh_ptr + offs, ga + gb, mask=cm)
                s_a1 += ga * hmC
                s_a2 += ga * pre
                s_b1 += gb * hmC
                s_b2 += gb * pre
                a_w0 += gS * hmC
                a_w1 += gS * huC
                a_w2 += gS * hdC
                a_w3 += gS * hmL
                a_w4 += gS * hmR
                a_w5 += gS * huL
                a_w6 += gS * huR
                a_w7 += gS * hdL
                a_w8 += gS * hdR
        pp = part_ptr + pid * 13 * C + c
        tl.store(pp, a_w0, mask=cm)
        tl.store(pp + 1 * C, a_w1, mask=cm)
        tl.store(pp + 2 * C, a_w2, mask=cm)
        tl.store(pp + 3 * C, a_w3, mask=cm)
        tl.store(pp + 4 * C, a_w4, mask=cm)
        tl.store(pp + 5 * C, a_w5, mask=cm)
        tl.store(pp + 6 * C, a_w6, mask=cm)
        tl.store(pp + 7 * C, a_w7, mask=cm)
        tl.store(pp + 8 * C, a_w8, mask=cm)
        tl.store(pp + 9 * C, s_a1, mask=cm)
        tl.store(pp + 10 * C, s_a2, mask=cm)
        tl.store(pp + 11 * C, s_b1, mask=cm)
        tl.store(pp + 12 * C, s_b2, mask=cm)


def _ok(t, d):
    return d in (1, 2) and (t.is_cuda or T.CPU_OK)


def st_fwd(h, w, d, br):
    """h (B, H, W, C) branch dtype, w (9, C) fp32 -> S_d(h; w) (B, H, W, C) branch dtype."""
    if not _ok(h, d):
        return _emu4.st_fwd(h, w, d, br)
    B, H, W, C = h.shape
    T._f32(w)
    T._chk(h)
    BC, NCT, warps, mt, tgt = T._sct_cfg(_tk("st_fwd", "ks_mid_fwd", C), C)
    RCH, RPP = T._srow_grid(B, H, W, mt, tgt)
    o = torch.empty((B, H, W, C), dtype=br, device=h.device)
    st_fwd_k(B * RCH, warps, h, w, o, H, W, RPP, RCH, NCT, C, BC, int(d))
    return o


def cas_fwd(c1, h, w, al1, al2, be1, be2, d, br):
    """-> (a, b) = (h + al1 c1 + al2 S_d(c1), h + be1 c1 + be2 S_d(c1)), branch dtype."""
    if not _ok(h, d):
        return _emu4.cas_fwd(c1, h, w, al1, al2, be1, be2, d, br)
    B, H, W, C = h.shape
    T._f32(w, al1, al2, be1, be2)
    T._chk(h)
    BC, NCT, warps, mt, tgt = T._sct_cfg(_tk("cas_fwd", "ks_mid_fwd", C), C)
    RCH, RPP = T._srow_grid(B, H, W, mt, tgt)
    a = torch.empty((B, H, W, C), dtype=br, device=h.device)
    b = torch.empty((B, H, W, C), dtype=br, device=h.device)
    cas_fwd_k(B * RCH, warps, c1, h, w, al1, al2, be1, be2, a, b, H, W, RPP, RCH, NCT, C, BC, int(d))
    return a, b


def cas_bwd(ga, gb, c1, w, al1, al2, be1, be2, d, br):
    """-> (gS, gC (B, H, W, C) branch dtype, dL/dw (9, C), dL/dal1, dL/dal2, dL/dbe1, dL/dbe2 (C,))."""
    if not _ok(c1, d):
        return _emu4.cas_bwd(ga, gb, c1, w, al1, al2, be1, be2, d, br)
    B, H, W, C = c1.shape
    BC, NCT, warps, mt, tgt = T._sct_cfg("ks_mid_bwd_a", C, True)
    RCH, RPP = T._srow_grid(B, H, W, mt, tgt, True)
    dev = c1.device
    gS = torch.empty((B, H, W, C), dtype=br, device=dev)
    gC = torch.empty((B, H, W, C), dtype=br, device=dev)
    part = torch.empty((B * RCH, 13, C), dtype=torch.float32, device=dev)
    cas_bwd_k(B * RCH, warps, ga, gb, c1, w, al1, al2, be1, be2, gS, gC, None, part, H, W, RPP, RCH, NCT, C, BC,
              int(d), False)
    p = part.sum(0)                                        # (13, C)
    return gS, gC, p[:9], p[9], p[10], p[11], p[12]


def cas_bwd2(ga, gb, c1, w, al1, al2, be1, be2, d, br):
    """Round 2 of cas_bwd: gC comes back in fp32 (what the level-1 backward kernel reads) and gH = ga + gb is
    written in the same pass. -> (gS (br), gC (fp32), gH (br), dL/dw (9, C), dL/dal1, dL/dal2, dL/dbe1, dL/dbe2)."""
    if not _ok(c1, d):
        return _emu4.cas_bwd2(ga, gb, c1, w, al1, al2, be1, be2, d, br)
    B, H, W, C = c1.shape
    BC, NCT, warps, mt, tgt = T._sct_cfg(_tk("cas_bwd2", "ks_mid_bwd_a", C), C, True)
    RCH, RPP = T._srow_grid(B, H, W, mt, tgt, True)
    dev = c1.device
    gS = torch.empty((B, H, W, C), dtype=br, device=dev)
    gC = torch.empty((B, H, W, C), dtype=(br if STREAM[0] is not None else torch.float32), device=dev)   # round 4
    gH = torch.empty((B, H, W, C), dtype=br, device=dev)
    part = torch.empty((B * RCH, 13, C), dtype=torch.float32, device=dev)
    cas_bwd_k(B * RCH, warps, ga, gb, c1, w, al1, al2, be1, be2, gS, gC, gH, part, H, W, RPP, RCH, NCT, C, BC,
              int(d), True)
    p = part.sum(0)
    return gS, gC, gH, p[:9], p[9], p[10], p[11], p[12]


# ---- two-input GLU (round 2 of the cascade block): v = silu(zg + bg) * (zv + bv), gate and value pre-activations in
# separate (N, M) tensors (they come from two GEMMs with different inputs). Same arithmetic as triton_ops.glu_*.
@_kernel
def glu2_fwd_k(zg_ptr, zv_ptr, b_sp, v_ptr,
               NROWS, RPP, NT, NCT,
               M: tl.constexpr, BT: tl.constexpr, BC: tl.constexpr):
    pid = tl.program_id(0)
    r0 = pid * RPP
    r1 = tl.minimum(r0 + RPP, NROWS)
    for i in range(NT):
        row = r0 + i * BT + tl.arange(0, BT)
        rmask = row < r1
        for j in range(NCT):
            c = j * BC + tl.arange(0, BC)
            cmask = c < M
            m = rmask[:, None] & cmask[None, :]
            zo = (row * M)[:, None] + c[None, :]
            za = tl.load(zg_ptr + zo, mask=m, other=0.0).to(tl.float32) \
                + tl.load(b_sp + c, mask=cmask, other=0.0)[None, :]
            zb = tl.load(zv_ptr + zo, mask=m, other=0.0).to(tl.float32) \
                + tl.load(b_sp + M + c, mask=cmask, other=0.0)[None, :]
            tl.store(v_ptr + zo, za * tl.sigmoid(za) * zb, mask=m)


@_kernel
def glu2_bwd_k(gv_ptr, zg_ptr, zv_ptr, b_sp, gzg_ptr, gzv_ptr, part_ptr,
               NROWS, RPP, NT, NCT,
               M: tl.constexpr, BT: tl.constexpr, BC: tl.constexpr):
    pid = tl.program_id(0)
    r0 = pid * RPP
    r1 = tl.minimum(r0 + RPP, NROWS)
    for j in range(NCT):
        c = j * BC + tl.arange(0, BC)
        cmask = c < M
        ba = tl.load(b_sp + c, mask=cmask, other=0.0)
        bb = tl.load(b_sp + M + c, mask=cmask, other=0.0)
        acc_a = tl.zeros([BC], dtype=tl.float32)
        acc_b = tl.zeros([BC], dtype=tl.float32)
        for i in range(NT):
            row = r0 + i * BT + tl.arange(0, BT)
            rmask = row < r1
            m = rmask[:, None] & cmask[None, :]
            zo = (row * M)[:, None] + c[None, :]
            za = tl.load(zg_ptr + zo, mask=m, other=0.0).to(tl.float32) + ba[None, :]
            zb = tl.load(zv_ptr + zo, mask=m, other=0.0).to(tl.float32) + bb[None, :]
            g = tl.load(gv_ptr + zo, mask=m, other=0.0).to(tl.float32)
            sg = tl.sigmoid(za)
            gza = g * zb * (sg * (1.0 + za * (1.0 - sg)))
            gzb = g * (za * sg)
            tl.store(gzg_ptr + zo, gza, mask=m)
            tl.store(gzv_ptr + zo, gzb, mask=m)
            acc_a += tl.sum(gza, axis=0)
            acc_b += tl.sum(gzb, axis=0)
        pp = part_ptr + pid * 2 * M + c
        tl.store(pp, acc_a, mask=cmask)
        tl.store(pp + M, acc_b, mask=cmask)


def glu2_fwd(zg, zv, b1, br):
    """zg, zv (N, M) branch dtype, b1 (2M,) fp32 [gate; value] -> v (N, M)."""
    if not zg.is_cuda and not T.CPU_OK:
        return _emu4.glu2_fwd(zg, zv, b1, br)
    N, M = zg.shape
    T._f32(b1)
    T._chk(zg)
    BT, BC, NCT, warps, mt, tgt = T._ct_cfg(_tk("glu2_fwd", "glu_fwd", M), M)
    P, RPP, NT = T._rows_grid(N, BT, mt, tgt)
    v = torch.empty((N, M), dtype=br, device=zg.device)
    glu2_fwd_k(P, warps, zg, zv, b1, v, N, RPP, NT, NCT, M, BT, BC)
    return v


def glu2_bwd(gv, zg, zv, b1, br):
    """-> (dL/dzg, dL/dzv (N, M) branch dtype, dL/db1 (2M,) fp32)."""
    if not zg.is_cuda and not T.CPU_OK:
        return _emu4.glu2_bwd(gv, zg, zv, b1, br)
    N, M = zg.shape
    BT, BC, NCT, warps, mt, tgt = T._ct_cfg(_tk("glu2_bwd", "glu_bwd", M), M, True)
    P, RPP, NT = T._rows_grid(N, BT, mt, tgt)
    gzg = torch.empty((N, M), dtype=br, device=zg.device)
    gzv = torch.empty((N, M), dtype=br, device=zg.device)
    part = torch.empty((P, 2 * M), dtype=torch.float32, device=zg.device)
    glu2_bwd_k(P, warps, gv, zg, zv, b1, gzg, gzv, part, N, RPP, NT, NCT, M, BT, BC)
    return gzg, gzv, part.sum(0)


# ---- round 3 ------------------------------------------------------------------------------------------------------
# (appended below every kernel of this file: Triton hashes a kernel's source together with its line number)

def _tk(own, shared, C):
    """Tuning key of a Jenith Vision kernel: its own entry ("cas_fwd|384") if the tuned file or a benchmark override has one,
    else the entry of the round-1/2 kernel whose tile layout it shares."""
    return own if ((own, C) in T.TUNED or (own, C) in T.TUNE) else shared


from . import triton_gemm4 as _G4  # noqa: E402


def use_ffn2(K, br, like, training):
    return _G4.use("ffn2z" if training else "ffn2", K, br, like)


def use_gvglu2(K, br, like):
    return _G4.use("gvglu2", K, br, like)


def ffn2(a, b, Wt, b1, save_z, br):
    return _G4.ffn2(a, b, Wt, b1, save_z)


def gvglu2(gy, W2b, zg, zv, b1, br):
    return _G4.gvglu2(gy, W2b, zg, zv, b1)


# ---- round 4: residual stream (and its gradient) in bf16 --------------------------------------------------------
# The reference keeps the residual stream x in fp32 under autocast (LayerNorm returns fp32) and so did the fused
# path: every stream tensor and every stream gradient costs twice the memory traffic of a branch tensor. All
# kernels widen what they load to fp32 before computing and round only at the store, so the stream's dtype is
# decided by ONE allocation, the stage entry (embed_fwd): everything downstream is allocated "like x".
# STREAM[0] = torch.bfloat16 stores x and dL/dx in bf16 (what autocast does for ConvNeXt / ResNet / ViT streams);
# None = fp32, the reference arithmetic. Set by JENITH_STREAM=bf16 or patch-time code; an accuracy check belongs with it.
import os as _os  # noqa: E402

STREAM = [torch.bfloat16 if _os.environ.get("JENITH_STREAM", _os.environ.get("ZK_STREAM", "")) == "bf16" else None]


def embed_fwd(y, bias, ge, be, pos, g1, b1, eps_e, eps_1, br):   # noqa: F811  (overrides the round-1 wrapper)
    if STREAM[0] is None or not y.is_cuda or br != torch.bfloat16:
        return T.embed_fwd(y, bias, ge, be, pos, g1, b1, eps_e, eps_1, br)
    B, H, W, C = y.shape
    T._f32(bias, pos)
    T._chk(y)
    HW, N = H * W, B * H * W
    BT, BC, warps, mt, tgt = T._row_cfg("embed_fwd", C)
    CH, TPC, NT = T._grid(B, HW, BT, mt, tgt)
    dev = y.device
    x = torch.empty((B, H, W, C), dtype=STREAM[0], device=dev)
    h = torch.empty((B, H, W, C), dtype=br, device=dev)
    st = torch.empty((4, N), dtype=torch.float32, device=dev)
    part = torch.empty((B, CH, C), dtype=torch.float32, device=dev)
    T.embed_fwd_k(B * CH, warps, y, bias, ge, be, pos.contiguous(), g1, b1, x, h, st, part,
                  HW, N, TPC, CH, NT, float(eps_e), float(eps_1), C, BT, BC)
    return x, h, part.sum(1), st


_f32_strict = T._f32


def _f32_stream(*ts):
    """The round-1 guard with the residual stream (4-D activations) also allowed in bf16; parameters stay fp32."""
    for t in ts:
        if t is not None and t.dtype != torch.float32 and not (t.ndim == 4 and t.dtype == torch.bfloat16):
            raise TypeError("jenith_vision.kernels Triton path needs a float32 / bf16 residual stream and float32 parameters")


def set_stream(dtype):
    """dtype = torch.bfloat16 (or "bf16"): residual stream in bf16; None: fp32 (the reference arithmetic)."""
    dtype = torch.bfloat16 if dtype in ("bf16", torch.bfloat16) else None
    STREAM[0] = dtype
    T._f32 = _f32_stream if dtype is not None else _f32_strict


if STREAM[0] is not None:
    set_stream(STREAM[0])
