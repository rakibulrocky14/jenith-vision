"""Exact-width 3-subtile parallel Triton ks_bwd_cn / ks_bwd_c + 1-launch CUDA finalize,
plus selective ksx_v2 CUDA stencil where it beats R1 (S1 d=2 and S3) (Round 2).

Registers into `jenith_vision.kernels.h100`:
  * "ks_bwd_cn": exact-width BC = C // 3 (32/64/128/256, 0 dead lanes), channel tiles parallelized
                 across grid so RCH=1 at B>=132 -> zero part.sum(1) + 1-launch CUDA finalize!
  * "ks_bwd_c" : same for stage-entry block 0 (reads h directly).
  * "ksx_v2"   : CUDA ksx_v2_cuda for S1 d=2 (1.14x infer, 1.07x train) and S3 (1.04-1.08x).
"""
import hashlib
import os

import torch
import triton
import triton.language as tl

from . import hb_ext
from . import triton_ops as T
from .triton_ops import _kernel

BF = torch.bfloat16


def _load_ext():
    return hb_ext.load_cuda("jenith_ks_bwd", "cuda/ks_bwd_cuda.cu")


def _thirds_ok(C):
    c3 = C // 3
    return C % 3 == 0 and c3 >= 16 and (c3 & (c3 - 1)) == 0


@triton.jit
def _ldv_exact(ptr, tok, C, c, mask):
    return tl.load(ptr + tok * C + c, mask=mask, other=0.0).to(tl.float32)


@_kernel
def ks_bwd3_k(
    g_ptr, x_ptr, st_sp, gamma_sp, beta_sp, w_sp, mod_sp, ls_sp, r_sp, out_ptr, part_ptr,
    H, W, NTOK, RPP, RCH,
    C: tl.constexpr, BC: tl.constexpr, NCT: tl.constexpr, D: tl.constexpr,
    HAS_R: tl.constexpr, REBUILD_H: tl.constexpr,
):
    """Exact-width BC = C // NCT (0 masked channels!), NCT parallelized across grid!
    Grid = B * RCH * NCT. Writes part[(b * RCH + rc), 12, c] directly."""
    pid_full = tl.program_id(0)
    j = pid_full % NCT
    pid = pid_full // NCT
    b = pid // RCH
    y0 = (pid % RCH) * RPP
    nrow = tl.minimum(RPP, H - y0)
    base = b * H * W

    c = j * BC + tl.arange(0, BC)
    w0 = tl.load(w_sp + c)
    w1 = tl.load(w_sp + 1 * C + c)
    w2 = tl.load(w_sp + 2 * C + c)
    w3 = tl.load(w_sp + 3 * C + c)
    w4 = tl.load(w_sp + 4 * C + c)
    w5 = tl.load(w_sp + 5 * C + c)
    w6 = tl.load(w_sp + 6 * C + c)
    w7 = tl.load(w_sp + 7 * C + c)
    w8 = tl.load(w_sp + 8 * C + c)
    if REBUILD_H:
        gam = tl.load(gamma_sp + c)
        bet = tl.load(beta_sp + c)
    rls = tl.load(ls_sp + c)
    if HAS_R:
        rls = rls * tl.load(r_sp + b)
    fl = 1.0 + tl.load(mod_sp + b * 2 * C + c).to(tl.float32)
    mult = rls * fl

    a0 = tl.zeros([BC], dtype=tl.float32)
    a1 = tl.zeros([BC], dtype=tl.float32)
    a2 = tl.zeros([BC], dtype=tl.float32)
    a3 = tl.zeros([BC], dtype=tl.float32)
    a4 = tl.zeros([BC], dtype=tl.float32)
    a5 = tl.zeros([BC], dtype=tl.float32)
    a6 = tl.zeros([BC], dtype=tl.float32)
    a7 = tl.zeros([BC], dtype=tl.float32)
    a8 = tl.zeros([BC], dtype=tl.float32)
    a_g = tl.zeros([BC], dtype=tl.float32)

    for ri in range(nrow):
        ty = y0 + ri
        va = (ty + D < H)
        vb = (ty >= D)
        ba = base + (ty + D) * W
        bm = base + ty * W
        bb = base + (ty - D) * W
        ya_b = (ty == D).to(tl.float32)
        yb_a = (ty == H - 1 - D).to(tl.float32)
        if D == 2:
            ya_e = (ty == 1).to(tl.float32)
            yb_e = (ty == H - 2).to(tl.float32)
        for par in range(D):
            ra0 = _ldv_exact(g_ptr, ba + par, C, c, va)
            re0 = tl.load(g_ptr + (bm + par) * C + c).to(tl.float32)
            rb0 = _ldv_exact(g_ptr, bb + par, C, c, vb)
            if D == 2:
                sCa = ra0 + ya_b * rb0 + ya_e * re0
                sCb = rb0 + yb_a * ra0 + yb_e * re0
            else:
                sCa = ra0 + ya_b * rb0
                sCb = rb0 + yb_a * ra0
            sCe = re0
            sLa = tl.zeros([BC], dtype=tl.float32)
            sLe = tl.zeros([BC], dtype=tl.float32)
            sLb = tl.zeros([BC], dtype=tl.float32)
            nstep = (W - par + D - 1) // D
            for i in range(nstep):
                tx = par + i * D
                xn = tx + D
                vn = xn < W
                ra = _ldv_exact(g_ptr, ba + xn, C, c, va & vn)
                re = _ldv_exact(g_ptr, bm + xn, C, c, vn)
                rb = _ldv_exact(g_ptr, bb + xn, C, c, vb & vn)
                if D == 2:
                    aR = ra + ya_b * rb + ya_e * re
                    bR = rb + yb_a * ra + yb_e * re
                else:
                    aR = ra + ya_b * rb
                    bR = rb + yb_a * ra
                eR = re
                aL = sLa
                aC = sCa
                sLa = aC
                sCa = aR
                eL = sLe
                eC = sCe
                sLe = eC
                sCe = eR
                bL = sLb
                bC = sCb
                sLb = bC
                sCb = bR
                xa_l = (tx == D).to(tl.float32)
                xb_r = (tx == W - 1 - D).to(tl.float32)
                if D == 2:
                    xa_c = (tx == 1).to(tl.float32)
                    xb_c = (tx == W - 2).to(tl.float32)
                    t3 = eR + xa_l * eL + xa_c * eC
                    t4 = eL + xb_r * eR + xb_c * eC
                    t5 = aR + xa_l * aL + xa_c * aC
                    t6 = aL + xb_r * aR + xb_c * aC
                    t7 = bR + xa_l * bL + xa_c * bC
                    t8 = bL + xb_r * bR + xb_c * bC
                else:
                    t3 = eR + xa_l * eL
                    t4 = eL + xb_r * eR
                    t5 = aR + xa_l * aL
                    t6 = aL + xb_r * aR
                    t7 = bR + xa_l * bL
                    t8 = bL + xb_r * bR
                acc = (w0 * eC + w1 * aC + w2 * bC + w3 * t3 + w4 * t4
                       + w5 * t5 + w6 * t6 + w7 * t7 + w8 * t8)
                tok = bm + tx
                offs = tok * C + c
                if REBUILD_H:
                    xc = tl.load(x_ptr + offs).to(tl.float32)
                    hc = gam * ((xc - tl.load(st_sp + tok)) * tl.load(st_sp + NTOK + tok)) + bet
                else:
                    hc = tl.load(x_ptr + offs).to(tl.float32)
                a0 += eC * hc
                a1 += aC * hc
                a2 += bC * hc
                a3 += t3 * hc
                a4 += t4 * hc
                a5 += t5 * hc
                a6 += t6 * hc
                a7 += t7 * hc
                a8 += t8 * hc
                a_g += eC
                tl.store(out_ptr + offs, acc * mult)

    shift = tl.load(mod_sp + b * 2 * C + C + c).to(tl.float32)
    sw = (w0 * a0 + w1 * a1 + w2 * a2 + w3 * a3 + w4 * a4
          + w5 * a5 + w6 * a6 + w7 * a7 + w8 * a8)
    q = fl * sw + shift * a_g
    if HAS_R:
        q = q * tl.load(r_sp + b)
    pp = part_ptr + pid * 12 * C + c
    tl.store(pp, mult * a0)
    tl.store(pp + 1 * C, mult * a1)
    tl.store(pp + 2 * C, mult * a2)
    tl.store(pp + 3 * C, mult * a3)
    tl.store(pp + 4 * C, mult * a4)
    tl.store(pp + 5 * C, mult * a5)
    tl.store(pp + 6 * C, mult * a6)
    tl.store(pp + 7 * C, mult * a7)
    tl.store(pp + 8 * C, mult * a8)
    tl.store(pp + 9 * C, rls * sw)
    tl.store(pp + 10 * C, rls * a_g)
    tl.store(pp + 11 * C, q)


def _ks_bwd3_common(Gst, r, x_or_h, st0, gamma, beta, w, mod, ls, d, br, rebuild_h):
    B, H, W, C = Gst.shape
    N = B * H * W
    if C == 96:
        BC, NCT, warps = 32, 3, 2
    elif C == 128:
        BC, NCT, warps = 64, 2, 2
    elif C == 192:
        BC, NCT, warps = 64, 3, 2
    elif C == 256:
        BC, NCT, warps = 64, 4, 2
    elif C == 384:
        BC, NCT, warps = 64, 6, 2
    elif C == 512:
        BC, NCT, warps = 128, 4, 4
    elif C % 128 == 0:
        BC, NCT, warps = 128, C // 128, 4
    elif C % 64 == 0:
        BC, NCT, warps = 64, C // 64, 2
    elif C % 32 == 0:
        BC, NCT, warps = 32, C // 32, 2
    else:
        BC, NCT, warps = 16, C // 16, 1

    # Target ~8 waves on GPU SMs; with NCT>=2, RCH stays tiny (1..4)!
    target_ctas = hb_ext.num_sms() * 8
    target_rc = max(1, (target_ctas + B * NCT - 1) // (B * NCT))
    RCH = min(H, target_rc)
    RPP = (H + RCH - 1) // RCH
    RCH = (H + RPP - 1) // RPP

    dev = Gst.device
    out = torch.empty((B, H, W, C), dtype=br, device=dev)
    part = torch.empty((B, RCH, 12, C), dtype=torch.float32, device=dev)
    ks_bwd3_k(
        B * RCH * NCT, warps,
        Gst, x_or_h, st0 if rebuild_h else w, gamma if rebuild_h else w, beta if rebuild_h else w,
        w, mod, ls, r, out, part,
        H, W, N, RPP, RCH,
        C, BC, NCT, int(d), r is not None, bool(rebuild_h),
    )
    ext = _load_ext()
    if ext is not None:
        g_w, g_ls1, g_mod = ext.ks_bwd_finalize_cuda(part)
        return out, g_w, g_ls1, g_mod
    if RCH == 1:
        p0 = part.select(1, 0)  # (B, 12, C)
        g_mod = p0[:, 9:11].reshape(B, 2 * C).contiguous()
        pc = p0.sum(0)
        return out, pc[:9], pc[11], g_mod
    ps = part.sum(1)
    pc = ps.sum(0)
    return out, pc[:9], pc[11], ps[:, 9:11].reshape(B, 2 * C)


def ks_bwd3_cn(Gst, r, x0, st0, gamma, beta, w, mod, ls, d, br):
    return _ks_bwd3_common(Gst, r, x0, st0, gamma, beta, w, mod, ls, d, br, True)


def ks_bwd3_c(Gst, r, h, w, mod, ls, d, br):
    return _ks_bwd3_common(Gst, r, h, None, None, None, w, mod, ls, d, br, False)


def ks_bwd2n_fastfin(Gst, r, x0, st0, gamma, beta, w, mod, ls, d, br):
    """Exact O5T.ks_bwd2n_k + 1-launch CUDA ks_bwd_finalize_cuda (eliminates 2 PyTorch reduce_kernels/block!)."""
    from . import triton_ops5t as O5T
    B, H, W, C = Gst.shape
    N = B * H * W
    nm = f"ks_bwd_c{d}"
    own = f"ks_bwd_cn{d}"
    BC, NCT, warps, mt, tgt = T._sct_cfg(own if ((own, C) in T.TUNED or (own, C) in T.TUNE) else nm, C, True)
    RCH, RPP = T._srow_grid(B, H, W, mt, tgt, True)
    dev = Gst.device
    out = torch.empty((B, H, W, C), dtype=br, device=dev)
    part = torch.empty((B, RCH, 12, C), dtype=torch.float32, device=dev)
    O5T.ks_bwd2n_k(B * RCH, warps, Gst, x0, st0, gamma, beta, w, mod, ls, r, out, part,
                   H, W, N, RPP, RCH, NCT, C, BC, int(d), r is not None)
    ext = _load_ext()
    if ext is not None:
        g_w, g_ls1, g_mod = ext.ks_bwd_finalize_cuda(part)
        return out, g_w, g_ls1, g_mod
    ps = part.sum(1)
    pc = ps.sum(0)
    return out, pc[:9], pc[11], ps[:, 9:11].reshape(B, 2 * C)


def ks_bwd2_fastfin(G, r, hin, w, mod, ls, d, br):
    """Exact O2.ks_bwd2_k + 1-launch CUDA ks_bwd_finalize_cuda."""
    from . import triton_ops2 as O2
    B, H, W, C = G.shape
    T._f32(G, w, mod, ls)
    BC, NCT, warps, mt, tgt = O2._bwd2_cfg(f"ks_bwd_c{d}", C)
    RCH, RPP = T._srow_grid(B, H, W, mt, tgt, True)
    dev = G.device
    out = torch.empty((B, H, W, C), dtype=br, device=dev)
    part = torch.empty((B, RCH, 12, C), dtype=torch.float32, device=dev)
    O2.ks_bwd2_k(B * RCH, warps, G, hin, w, mod, ls, r, out, part,
                 H, W, RPP, RCH, NCT, C, BC, int(d), True, r is not None)
    ext = _load_ext()
    if ext is not None:
        g_w, g_ls1, g_mod = ext.ks_bwd_finalize_cuda(part)
        return out, g_w, g_ls1, g_mod
    ps = part.sum(1)
    pc = ps.sum(0)
    return out, pc[:9], pc[11], ps[:, 9:11].reshape(B, 2 * C)


def ksx_v2(x0, st0, w, av, bv, gamma, beta, d, eps, br, want_h2, write_st1=True):
    ext = _load_ext()
    wf = w.detach().float().contiguous()
    gm = gamma.detach().float().contiguous() if (want_h2 and gamma is not None) else wf
    bt = beta.detach().float().contiguous() if (want_h2 and beta is not None) else wf
    out = ext.ksx_v2_cuda(
        x0.contiguous(), st0.contiguous(), wf,
        av.detach().float().contiguous(), bv.detach().float().contiguous(),
        gm, bt, int(d), float(eps), bool(want_h2), bool(write_st1),
    )
    return out[0], (out[1] if write_st1 else None), (out[2] if want_h2 else None)


def ksx_v2_infer_fn(x0, st0, w, av, bv, gamma, beta, d, eps, br, want_h2):
    # In infer5, st1 is NEVER read when want_h2=True (cas4 or ffn1_h2 path): skip dead st1 alloc & writes!
    return ksx_v2(x0, st0, w, av, bv, gamma, beta, d, eps, br, want_h2, write_st1=(not want_h2))


def ks_fwd_v2(h, x, w, mod, ls1, r1, gamma2, beta2, d, eps2, br):
    ext = _load_ext()
    out = ext.ks_fwd_cuda(
        h.contiguous(), x.contiguous(),
        w.detach().float().contiguous(),
        mod.detach().float().contiguous(),
        ls1.detach().float().contiguous(),
        r1.detach().float().contiguous() if r1 is not None else None,
        gamma2.detach().float().contiguous(),
        beta2.detach().float().contiguous(),
        int(d), float(eps2),
    )
    return out[0], out[1], out[2]  # x1, h2, st2


_KSX_V2_C = frozenset((96, 128, 176, 192, 256, 352, 384, 512, 704, 768, 1024))
_KSBWD3_C = frozenset((96, 128, 176, 192, 256, 352, 384, 512, 704, 768, 1024, 1408, 2048))


def register():
    from . import h100
    is_bw = hb_ext.is_blackwell()
    bwd3_all = os.environ.get("JENITH_KSBWD3_ALL", os.environ.get("ZK_KSBWD3_ALL", "0")) == "1"

    # Keep O5T.ks_bwd_cn / O2.ks_bwd_c for C < 768 (parallel part.sum(1).sum(0) beats single-stage finalize
    # when RCH > 1); use ks_bwd3_cn / ks_bwd3_c + 1-launch finalize for C >= 768 (where RCH == 1!).
    h100.register(
        "ks_bwd_cn", ks_bwd3_cn,
        when=lambda C, x, d: (
            x.is_cuda and x.dtype == BF and d in (1, 2)
            and (C in _KSBWD3_C if bwd3_all else (C >= 768 and C % 128 == 0))
        ),
        owner="r2_ksbwd3",
    )
    h100.register(
        "ks_bwd_c", ks_bwd3_c,
        when=lambda C, x, d: (
            x.is_cuda and x.dtype == BF and d in (1, 2)
            and (C in _KSBWD3_C if bwd3_all else (C >= 768 and C % 128 == 0))
        ),
        owner="r2_ksbwd3",
    )
    # On Blackwell (sm_100), ksx_v2 wins 1.32-1.62x over ksx_march & ksx3 across ALL stages!
    # On Hopper (sm_90), ksx_v2 wins on S0 d=2, S1 d=2 (1.33x over ksx_march!), and S2 (C=384).
    h100.register(
        "ksx_v2_infer", ksx_v2_infer_fn,
        when=lambda C, x, d: (
            _load_ext() is not None and x.is_cuda and x.dtype == BF
            and C in _KSX_V2_C and d in (1, 2) and d < min(x.shape[1], x.shape[2])
            and (
                (is_bw and C <= 1024)
                or (not is_bw and x.shape[2] <= 56 and x.numel() >= 24_000_000
                    and ((C in (96, 192) and d == 2) or (C == 384 and d in (1, 2))))
            )
        ),
        owner="r2_ksxv2",
    )
    h100.register(
        "ksx_v2_train", ksx_v2,
        when=lambda C, x, d: (
            _load_ext() is not None and x.is_cuda and x.dtype == BF
            and C in _KSX_V2_C and d in (1, 2) and d < min(x.shape[1], x.shape[2])
            and (
                (is_bw and C <= 1024)
                or (not is_bw and x.shape[2] <= 56 and x.numel() >= 12_000_000
                    and ((C in (96, 192) and d == 2) or (C == 384 and d in (1, 2))))
            )
        ),
        owner="r2_ksxv2",
    )
    if is_bw:
        h100.register(
            "ks_fwd", ks_fwd_v2,
            when=lambda C, x, d: _load_ext() is not None and x.is_cuda and x.dtype == BF and C in _KSX_V2_C and d in (1, 2) and d < min(x.shape[1], x.shape[2]),
            owner="r2_ksfwd",
        )


register()
