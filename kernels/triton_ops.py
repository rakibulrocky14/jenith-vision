"""Triton implementation of the fused Jenith ops (same API as `emu.py`).

Design rules
------------
* One program handles a contiguous run of tokens of ONE sample and loops over
  token tiles, so per-channel / per-sample reductions (LayerNorm parameter
  grads, LayerScale grads, stencil-weight grads, FiLM grads, bias grads, the
  FiLM global mean) are accumulated in registers and written once per program
  into a small partial buffer that is then reduced by one tiny `sum`. No
  atomics anywhere: every result is bit-deterministic run to run.
* LayerNorm kernels hold a full token row in one (power-of-two padded) tile so
  the row statistics need a single pass; the other kernels use column tiles.
* Tile shape rule: 4 contiguous elements per thread per row for bf16 AND fp32
  tensors (BC = 128 * num_warps). Triton then uses one layout for the whole
  kernel, so there are no shared-memory layout conversions and per-channel
  accumulations are thread-local.
* Stencil kernels keep the 3 x (2D+1) neighbourhood in registers as a sliding
  window and load 3 new row-vectors per token instead of 9 taps.
* Everything is computed in fp32 registers; bf16 exists only in memory.
* Portable Triton only (no TMA / tensor descriptors / inline asm), so the same
  source runs on sm_90 (H100) and sm_120 (RTX 50xx).
"""

import inspect
import os
import time

import torch
import triton
import triton.language as tl

from . import emu as _emu           # reference implementation, used for dilations > 2

FAST_LAUNCH = True          # bypass JITFunction.run bookkeeping after first call
TARGET_PROGRAMS = 2048      # desired grid size (programs) per launch
MIN_PROGRAMS = 1024         # forward kernels: lower bound on programs for small batches
TUNE = {}                   # (kernel_name, width) -> dict(BT=, BC=, warps=, min_tok=, target=)
FORCE_BT = None             # tests: force a token-tile height everywhere
FORCE_MIN_TOK = None        # tests: force tiny chunks (many programs per sample)

# The Triton interpreter (TRITON_INTERPRET=1) can run these kernels on CPU tensors.
CPU_OK = os.environ.get("TRITON_INTERPRET", "0") == "1"


# ----------------------------------------------------------------------------
# launch plumbing
# ----------------------------------------------------------------------------

_cur_device = getattr(torch._C, "_cuda_getDevice", None) or torch.cuda.current_device
_raw_stream = getattr(torch._C, "_cuda_getCurrentRawStream", None) or (
    lambda dev: torch.cuda.current_stream(dev).cuda_stream)


def _stream(dev=None):
    """Raw handle of the CURRENT CUDA stream of this thread (never cached: the
    stream changes inside `torch.cuda.stream(...)`, during CUDA-graph capture
    and on autograd's device threads)."""
    return _raw_stream(_cur_device() if dev is None else dev)


STATS = {"first_calls": 0, "first_call_s": 0.0}


class K:
    """A jitted kernel + a cache of compiled binaries for low-overhead launch.

    Triton's `fn[grid](...)` spends ~20-40us per call re-deriving the
    specialization key. Scalars are declared `do_not_specialize`, so a binary
    is fully identified by (device, constexprs, pointer dtypes, num_warps) and
    can be launched directly through its C launcher (~3us) on the current
    stream of the tensors' device.
    """

    def __init__(self, fn):
        params = list(inspect.signature(fn).parameters.items())
        self.name = fn.__name__
        self.cidx = [i for i, (_, p) in enumerate(params) if p.annotation is tl.constexpr]
        self.pidx = [i for i, (n, _) in enumerate(params) if n.endswith(("_ptr", "_sp"))]
        dns = [n for n, p in params if p.annotation is not tl.constexpr and not n.endswith("_ptr")]
        self.fn = triton.jit(fn, do_not_specialize=dns)
        self.cache = {}

    def __call__(self, grid, num_warps, *args):
        dev = -1
        for i in self.pidx:                       # device of the first tensor argument
            a = args[i]
            if a is not None:
                dev = a.device.index
                break
        key = (dev, num_warps,
               *[args[i] for i in self.cidx],
               *[None if args[i] is None else args[i].dtype for i in self.pidx])
        ck = self.cache.get(key)
        cur = _cur_device() if dev is not None and dev >= 0 else dev
        if ck is not None:
            if dev == cur:
                ck.run(grid, 1, 1, _raw_stream(dev), ck.function, ck.packed_metadata, None, None, None, *args)
            else:                                 # tensors live on a non-current GPU
                with torch.cuda.device(dev):
                    ck.run(grid, 1, 1, _raw_stream(dev), ck.function, ck.packed_metadata, None, None, None, *args)
            return
        t0 = time.perf_counter()
        if dev == cur or dev is None or dev < 0:
            ck = self.fn[(grid,)](*args, num_warps=num_warps)
        else:
            with torch.cuda.device(dev):
                ck = self.fn[(grid,)](*args, num_warps=num_warps)
        STATS["first_calls"] += 1                       # compile, or load from TRITON_CACHE_DIR
        STATS["first_call_s"] += time.perf_counter() - t0
        if FAST_LAUNCH and ck is not None and hasattr(ck, "packed_metadata"):
            self.cache[key] = ck


def _kernel(fn):
    return K(fn)


def enable_compile_only(arch=90, report=None):
    """GPU-less mode: every kernel call only *compiles* its variant for
    `arch` (ptxas ships with Triton) instead of launching it. Used on cheap
    CPU containers to catch compile errors and to pre-populate
    TRITON_CACHE_DIR so no H100 time is spent in the compiler."""
    import time

    from triton.backends.compiler import GPUTarget
    from triton.runtime import driver

    class _FakeDriver:
        def get_current_device(self):
            return 0

        def get_current_stream(self, device):
            return 0

        def get_current_target(self):
            return GPUTarget("cuda", arch, 32)

    driver.set_active(_FakeDriver())
    seen = set()

    def compile_only(self, grid, num_warps, *a):
        key = (self.name, num_warps, *[a[i] for i in self.cidx],
               *[None if a[i] is None else str(a[i].dtype) for i in self.pidx])
        if key in seen:
            return
        seen.add(key)
        margs = [x.dtype if isinstance(x, torch.Tensor) else x for x in a]
        t0 = time.time()
        ck = self.fn.warmup(*margs, grid=(grid,), num_warps=num_warps)
        if report is not None:
            ptx = ck.asm["ptx"]
            report.append(dict(
                kernel=self.name, key=[str(k) for k in key[1:]], seconds=round(time.time() - t0, 2),
                ptx_lines=ptx.count("\n"), loads=ptx.count("ld.global"), vec_loads=ptx.count("ld.global.v"),
                stores=ptx.count("st.global"), vec_stores=ptx.count("st.global.v"),
                shared=ck.metadata.shared))

    K.__call__ = compile_only
    global CPU_OK
    CPU_OK = True


def _pow2(n):
    return 1 << (int(n) - 1).bit_length()


def tuned_path(device_name=None):
    """Where the tile/grid settings for a GPU live: $JENITH_TUNED, else
    jenith_vision/kernels/tuned/<gpu name slug>.json. Settings are per GPU
    model: on a card without a file the architecture family or defaults are used."""
    env = os.environ.get("JENITH_TUNED") or os.environ.get("ZK_TUNED")
    if env:
        return env
    if device_name is None:
        try:
            device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else ""
        except Exception:
            device_name = ""
    if not device_name:
        return ""
    slug = "".join(ch.lower() if ch.isalnum() else "_" for ch in device_name).strip("_")
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "tuned", slug + ".json")


# Architecture dispatch for the tuning tables. A GPU with its own table (jenith_vision/kernels/tuned/<gpu>.json) uses it.
# A GPU without one starts from the table of the reference card of its architecture family (same instruction set,
# similar SM / memory design), and a GPU of an unknown family runs on the built-in defaults: every kernel is
# correct with any tile setting, the tables only decide speed. Use `optimize(model, calibrate=True)` to measure
# inference paths for a new GPU. $JENITH_TUNED_FALLBACK=0 switches the family fallback off.
FAMILY_TABLE = {
    9: "nvidia_h100_80gb_hbm3",          # Hopper (sm_90)
    10: "nvidia_b200",                   # data-centre Blackwell (sm_100)
    12: "nvidia_geforce_rtx_5070",       # consumer Blackwell (sm_120)
}
TUNED_SOURCE = "defaults"


def _load_tuned():
    import json
    global TUNED_SOURCE
    path = tuned_path()
    if not path:
        return {}
    if not os.path.exists(path):
        fam = None
        if os.environ.get("JENITH_TUNED_FALLBACK", os.environ.get("ZK_TUNED_FALLBACK", "1")) == "1" and not (os.environ.get("JENITH_TUNED") or os.environ.get("ZK_TUNED")):
            try:
                fam = FAMILY_TABLE.get(torch.cuda.get_device_capability(0)[0])
            except Exception:
                fam = None
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tuned", f"{fam}.json") if fam else ""
        if not path or not os.path.exists(path):
            return {}
        TUNED_SOURCE = "family:" + os.path.basename(path)
    else:
        TUNED_SOURCE = "gpu:" + os.path.basename(path)
    out = {}
    for k, v in json.load(open(path)).items():
        name, width = k.split("|")
        out[(name, int(width))] = v
    return out


TUNED = _load_tuned()


_CFG_MEMO = {}


def _memo(fn):
    """Config lookups are on the per-launch hot path: memoise them unless a
    benchmark/test override (TUNE) is active."""
    def wrapped(name, C, bwd=False):
        if TUNE:
            return fn(name, C, bwd)
        key = (fn, name, C, bwd, FORCE_BT, FORCE_MIN_TOK, TARGET_PROGRAMS)
        r = _CFG_MEMO.get(key)
        if r is None:
            r = _CFG_MEMO[key] = fn(name, C, bwd)
        return r
    return wrapped


@_memo
def _row_cfg(name, C, bwd=False):
    """LayerNorm kernels: one padded full-row tile [BT, BC].

    Default BT=1 with BC = 128 * num_warps gives every thread exactly four
    contiguous elements of each row for BOTH bf16 and fp32 tensors, so Triton
    keeps one layout for the whole kernel (no shared-memory layout
    conversions) and per-channel accumulations stay thread-local."""
    BC = _pow2(C)
    cfg = dict(BT=1, warps=max(1, BC // 128), min_tok=32 if bwd else 16, target=TARGET_PROGRAMS)
    cfg.update(TUNED.get((name, C), {}))
    cfg.update(TUNE.get((name, C), {}))
    return FORCE_BT or cfg["BT"], BC, cfg["warps"], FORCE_MIN_TOK or cfg["min_tok"], cfg["target"]


@_memo
def _ct_cfg(name, C, bwd=False):
    """Column-tiled kernels (no row reductions): tiles of BC columns, masked tail."""
    BC = min(_pow2(C), 512)
    cfg = dict(BC=BC, BT=1, min_tok=32 if bwd else 16, target=TARGET_PROGRAMS)
    cfg.update(TUNED.get((name, C), {}))
    cfg.update(TUNE.get((name, C), {}))
    BC = cfg["BC"]
    warps = cfg.get("warps", max(1, BC // 128))
    return FORCE_BT or cfg["BT"], BC, -(-C // BC), warps, FORCE_MIN_TOK or cfg["min_tok"], cfg["target"]


def _grid(B, HW, BT, min_tok, target, bwd=False):
    """Split each sample's HW tokens into CH chunks of TPC tokens (TPC a
    multiple of BT, at least ~min_tok). Returns (CH, TPC, NT tiles per chunk).

    Forward kernels keep at least MIN_PROGRAMS programs when the batch is
    small, so a launch never degenerates into a few long sequential programs
    (latency). Backward kernels write per-program partial sums, so their chunk
    size is left to (min_tok, target) alone."""
    ch = max(1, min(HW // max(min_tok, BT), -(-target // B)))
    if not bwd and B * ch < MIN_PROGRAMS:
        ch = max(ch, min(max(1, HW // BT), -(-MIN_PROGRAMS // B)))
    tpc = BT * (-(-HW // (ch * BT)))
    ch = -(-HW // tpc)
    return ch, tpc, tpc // BT


def _srow_grid(B, H, W, min_tok, target, bwd=False):
    """Sliding-window stencil kernels: a program owns RPP whole image rows.
    Returns (RCH row-chunks per sample, RPP)."""
    goal = max(min_tok, -(-B * H * W // target))          # tokens per program
    rpp = min(H, max(1, -(-goal // W)))
    rch = -(-H // rpp)
    if not bwd and B * rch < MIN_PROGRAMS:
        rch = max(rch, min(H, -(-MIN_PROGRAMS // B)))
        rpp = -(-H // rch)
        rch = -(-H // rpp)
    return rch, rpp


@_memo
def _sct_cfg(name, C, bwd=False):
    """Column-tiled stencil kernels (no LayerNorm)."""
    cfg = dict(BC=min(_pow2(C), 512), min_tok=32 if bwd else 16, target=TARGET_PROGRAMS)
    cfg.update(TUNED.get((name, C), {}))
    cfg.update(TUNE.get((name, C), {}))
    BC = cfg["BC"]
    return BC, -(-C // BC), cfg.get("warps", max(1, BC // 128)), FORCE_MIN_TOK or cfg["min_tok"], cfg["target"]


def _chk(*tensors):
    for t in tensors:
        if t is not None and t.numel() >= 2 ** 31:
            raise RuntimeError("jenith_vision.kernels: tensor too large for int32 indexing; reduce the batch size")


# ----------------------------------------------------------------------------
# kernels
# ----------------------------------------------------------------------------

@triton.jit
def _refl(i, n):
    i = tl.where(i < 0, -i, i)
    return tl.where(i > n - 1, 2 * (n - 1) - i, i)


@_kernel
def epi_fwd_k(xprev_ptr, y_ptr, bias_sp, ls_sp, r_sp, gamma_sp, beta_sp,
              x2_ptr, h_ptr, st_ptr, part_ptr,
              HW, NTOK, TPC, CH, NT, eps,
              C: tl.constexpr, BT: tl.constexpr, BC: tl.constexpr,
              HAS_RES: tl.constexpr, HAS_LN: tl.constexpr, HAS_R: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // CH
    t0 = (pid % CH) * TPC
    t1 = tl.minimum(t0 + TPC, HW)
    c = tl.arange(0, BC)
    cmask = c < C
    if HAS_RES:
        bias = tl.load(bias_sp + c, mask=cmask, other=0.0)
        s = tl.load(ls_sp + c, mask=cmask, other=0.0)
        if HAS_R:
            s = s * tl.load(r_sp + b)
    if HAS_LN:
        gamma = tl.load(gamma_sp + c, mask=cmask, other=0.0)
        beta = tl.load(beta_sp + c, mask=cmask, other=0.0)
        acc = tl.zeros([BC], dtype=tl.float32)
    for i in range(NT):
        tok = t0 + i * BT + tl.arange(0, BT)
        tmask = tok < t1
        n = b * HW + tok
        offs = (n * C)[:, None] + c[None, :]
        m = tmask[:, None] & cmask[None, :]
        x = tl.load(xprev_ptr + offs, mask=m, other=0.0).to(tl.float32)
        if HAS_RES:
            y = tl.load(y_ptr + offs, mask=m, other=0.0).to(tl.float32)
            x = x + s[None, :] * (y + bias[None, :])
            tl.store(x2_ptr + offs, x, mask=m)
        if HAS_LN:
            mean = tl.sum(x, axis=1) * (1.0 / C)
            dlt = tl.where(m, x - mean[:, None], 0.0)
            rstd = 1.0 / tl.sqrt(tl.sum(dlt * dlt, axis=1) * (1.0 / C) + eps)
            hv = tl.where(m, dlt * rstd[:, None] * gamma[None, :] + beta[None, :], 0.0)
            tl.store(h_ptr + offs, hv, mask=m)
            tl.store(st_ptr + n, mean, mask=tmask)
            tl.store(st_ptr + NTOK + n, rstd, mask=tmask)
            acc += tl.sum(hv, axis=0)
    if HAS_LN:
        tl.store(part_ptr + pid * C + c, acc, mask=cmask)


@_kernel
def epi_bwd_k(gd_ptr, gh_ptr, x2_ptr, st_ptr, gamma_sp, y_ptr, bias_sp, ls_sp, r_sp,
              g_ptr, gy_ptr, part_ptr,
              HW, NTOK, TPC, CH, NT,
              C: tl.constexpr, BT: tl.constexpr, BC: tl.constexpr,
              HAS_GD: tl.constexpr, HAS_RES: tl.constexpr, HAS_LN: tl.constexpr,
              HAS_R: tl.constexpr):
    # partial rows: 0 d/dgamma, 1 d/dbeta, 2 d/dls, 3 d/dbias
    pid = tl.program_id(0)
    b = pid // CH
    t0 = (pid % CH) * TPC
    t1 = tl.minimum(t0 + TPC, HW)
    c = tl.arange(0, BC)
    cmask = c < C
    a_gam = tl.zeros([BC], dtype=tl.float32)
    a_bet = tl.zeros([BC], dtype=tl.float32)
    a_ls = tl.zeros([BC], dtype=tl.float32)
    a_bias = tl.zeros([BC], dtype=tl.float32)
    if HAS_LN:
        gamma = tl.load(gamma_sp + c, mask=cmask, other=0.0)
    if HAS_RES:
        bias = tl.load(bias_sp + c, mask=cmask, other=0.0)
        ls = tl.load(ls_sp + c, mask=cmask, other=0.0)
        if HAS_R:
            ls_r = tl.load(r_sp + b)
    for i in range(NT):
        tok = t0 + i * BT + tl.arange(0, BT)
        tmask = tok < t1
        n = b * HW + tok
        offs = (n * C)[:, None] + c[None, :]
        m = tmask[:, None] & cmask[None, :]
        if HAS_GD:
            G = tl.load(gd_ptr + offs, mask=m, other=0.0).to(tl.float32)
        else:
            G = tl.zeros([BT, BC], dtype=tl.float32)
        if HAS_LN:
            x = tl.load(x2_ptr + offs, mask=m, other=0.0).to(tl.float32)
            mean = tl.load(st_ptr + n, mask=tmask, other=0.0)
            rstd = tl.load(st_ptr + NTOK + n, mask=tmask, other=0.0)
            xhat = tl.where(m, (x - mean[:, None]) * rstd[:, None], 0.0)
            gh = tl.load(gh_ptr + offs, mask=m, other=0.0).to(tl.float32)
            a_gam += tl.sum(gh * xhat, axis=0)
            a_bet += tl.sum(gh, axis=0)
            a = gh * gamma[None, :]
            m1 = tl.sum(a, axis=1) * (1.0 / C)
            m2 = tl.sum(a * xhat, axis=1) * (1.0 / C)
            G = G + rstd[:, None] * (a - m1[:, None] - xhat * m2[:, None])
            G = tl.where(m, G, 0.0)
            tl.store(g_ptr + offs, G, mask=m)
        if HAS_RES:
            y = tl.load(y_ptr + offs, mask=m, other=0.0).to(tl.float32)
            e = G
            if HAS_R:
                e = G * ls_r
            a_ls += tl.sum(e * (y + bias[None, :]), axis=0)
            gy = e * ls[None, :]
            a_bias += tl.sum(gy, axis=0)
            tl.store(gy_ptr + offs, gy, mask=m)
    pp = part_ptr + pid * 4 * C + c
    tl.store(pp, a_gam, mask=cmask)
    tl.store(pp + C, a_bet, mask=cmask)
    tl.store(pp + 2 * C, a_ls, mask=cmask)
    tl.store(pp + 3 * C, a_bias, mask=cmask)


@triton.jit
def _ld(ptr, base, y, x, v, W, C, c, m):
    off = (base + y * W + x) * C
    return tl.load(ptr + off[:, None] + c[None, :], mask=m & v[:, None], other=0.0).to(tl.float32)


# ---- stencil kernels with a fused LayerNorm (gather form) ----------------------
# ks_fwd / ks_bwd_a load the nine taps of every token directly (2-D [BT, BC]
# tiles, runtime dilation). The sliding-window form used by the other stencil
# kernels below was measured slower here (H100: ks_fwd 141/87/30 us vs
# 127/73/22 us per stage, ks_bwd_a 298/200/73 vs 293/166/66): the LayerNorm
# reductions plus 14 partial-sum accumulators leave too few registers for a
# 3 x 5 window.

@_kernel
def ks_fwd_k(h_ptr, x_ptr, w_sp, mod_sp, ls_sp, r_sp, gamma_sp, beta_sp,
             x1_ptr, h2_ptr, st_ptr,
             H, W, NTOK, TPC, CH, NT, D, eps,
             C: tl.constexpr, BT: tl.constexpr, BC: tl.constexpr, HAS_R: tl.constexpr):
    pid = tl.program_id(0)
    HW = H * W
    b = pid // CH
    t0 = (pid % CH) * TPC
    t1 = tl.minimum(t0 + TPC, HW)
    base = b * HW
    c = tl.arange(0, BC)
    cmask = c < C
    w0 = tl.load(w_sp + c, mask=cmask, other=0.0)
    w1 = tl.load(w_sp + C + c, mask=cmask, other=0.0)
    w2 = tl.load(w_sp + 2 * C + c, mask=cmask, other=0.0)
    w3 = tl.load(w_sp + 3 * C + c, mask=cmask, other=0.0)
    w4 = tl.load(w_sp + 4 * C + c, mask=cmask, other=0.0)
    w5 = tl.load(w_sp + 5 * C + c, mask=cmask, other=0.0)
    w6 = tl.load(w_sp + 6 * C + c, mask=cmask, other=0.0)
    w7 = tl.load(w_sp + 7 * C + c, mask=cmask, other=0.0)
    w8 = tl.load(w_sp + 8 * C + c, mask=cmask, other=0.0)
    fl = 1.0 + tl.load(mod_sp + b * 2 * C + c, mask=cmask, other=0.0).to(tl.float32)
    shift = tl.load(mod_sp + b * 2 * C + C + c, mask=cmask, other=0.0).to(tl.float32)
    s = tl.load(ls_sp + c, mask=cmask, other=0.0)
    if HAS_R:
        s = s * tl.load(r_sp + b)
    gamma = tl.load(gamma_sp + c, mask=cmask, other=0.0)
    beta = tl.load(beta_sp + c, mask=cmask, other=0.0)
    for i in range(NT):
        tok = t0 + i * BT + tl.arange(0, BT)
        tmask = tok < t1
        ty = tok // W
        tx = tok % W
        yu = _refl(ty - D, H)
        yd = _refl(ty + D, H)
        xl = _refl(tx - D, W)
        xr = _refl(tx + D, W)
        m = tmask[:, None] & cmask[None, :]
        acc = w0[None, :] * _ld(h_ptr, base, ty, tx, tmask, W, C, c, m)
        acc += w1[None, :] * _ld(h_ptr, base, yu, tx, tmask, W, C, c, m)
        acc += w2[None, :] * _ld(h_ptr, base, yd, tx, tmask, W, C, c, m)
        acc += w3[None, :] * _ld(h_ptr, base, ty, xl, tmask, W, C, c, m)
        acc += w4[None, :] * _ld(h_ptr, base, ty, xr, tmask, W, C, c, m)
        acc += w5[None, :] * _ld(h_ptr, base, yu, xl, tmask, W, C, c, m)
        acc += w6[None, :] * _ld(h_ptr, base, yu, xr, tmask, W, C, c, m)
        acc += w7[None, :] * _ld(h_ptr, base, yd, xl, tmask, W, C, c, m)
        acc += w8[None, :] * _ld(h_ptr, base, yd, xr, tmask, W, C, c, m)
        n = base + tok
        offs = (n * C)[:, None] + c[None, :]
        x = tl.load(x_ptr + offs, mask=m, other=0.0).to(tl.float32)
        x = tl.where(m, x + s[None, :] * (fl[None, :] * acc + shift[None, :]), 0.0)
        tl.store(x1_ptr + offs, x, mask=m)
        mean = tl.sum(x, axis=1) * (1.0 / C)
        dlt = tl.where(m, x - mean[:, None], 0.0)
        rstd = 1.0 / tl.sqrt(tl.sum(dlt * dlt, axis=1) * (1.0 / C) + eps)
        tl.store(h2_ptr + offs, dlt * rstd[:, None] * gamma[None, :] + beta[None, :], mask=m)
        tl.store(st_ptr + n, mean, mask=tmask)
        tl.store(st_ptr + NTOK + n, rstd, mask=tmask)


@_kernel
def ks_bwd_a_k(gd_ptr, gh2_ptr, x1_ptr, st_ptr, gamma_sp, h_ptr, w_sp, mod_sp, ls_sp, r_sp,
               g1_ptr, gs_ptr, part_ptr,
               H, W, NTOK, TPC, CH, NT, D,
               C: tl.constexpr, BT: tl.constexpr, BC: tl.constexpr, HAS_R: tl.constexpr):
    # partial rows: 0 gamma, 1 beta, 2 ls, 3 d/dscale, 4 d/dshift, 5..13 stencil taps
    pid = tl.program_id(0)
    HW = H * W
    b = pid // CH
    t0 = (pid % CH) * TPC
    t1 = tl.minimum(t0 + TPC, HW)
    base = b * HW
    c = tl.arange(0, BC)
    cmask = c < C
    w0 = tl.load(w_sp + c, mask=cmask, other=0.0)
    w1 = tl.load(w_sp + C + c, mask=cmask, other=0.0)
    w2 = tl.load(w_sp + 2 * C + c, mask=cmask, other=0.0)
    w3 = tl.load(w_sp + 3 * C + c, mask=cmask, other=0.0)
    w4 = tl.load(w_sp + 4 * C + c, mask=cmask, other=0.0)
    w5 = tl.load(w_sp + 5 * C + c, mask=cmask, other=0.0)
    w6 = tl.load(w_sp + 6 * C + c, mask=cmask, other=0.0)
    w7 = tl.load(w_sp + 7 * C + c, mask=cmask, other=0.0)
    w8 = tl.load(w_sp + 8 * C + c, mask=cmask, other=0.0)
    fl = 1.0 + tl.load(mod_sp + b * 2 * C + c, mask=cmask, other=0.0).to(tl.float32)
    shift = tl.load(mod_sp + b * 2 * C + C + c, mask=cmask, other=0.0).to(tl.float32)
    ls = tl.load(ls_sp + c, mask=cmask, other=0.0)
    gamma = tl.load(gamma_sp + c, mask=cmask, other=0.0)
    if HAS_R:
        rb = tl.load(r_sp + b)
    a_gam = tl.zeros([BC], dtype=tl.float32)
    a_bet = tl.zeros([BC], dtype=tl.float32)
    a_ls = tl.zeros([BC], dtype=tl.float32)
    a_sc = tl.zeros([BC], dtype=tl.float32)
    a_sh = tl.zeros([BC], dtype=tl.float32)
    a_w0 = tl.zeros([BC], dtype=tl.float32)
    a_w1 = tl.zeros([BC], dtype=tl.float32)
    a_w2 = tl.zeros([BC], dtype=tl.float32)
    a_w3 = tl.zeros([BC], dtype=tl.float32)
    a_w4 = tl.zeros([BC], dtype=tl.float32)
    a_w5 = tl.zeros([BC], dtype=tl.float32)
    a_w6 = tl.zeros([BC], dtype=tl.float32)
    a_w7 = tl.zeros([BC], dtype=tl.float32)
    a_w8 = tl.zeros([BC], dtype=tl.float32)
    for i in range(NT):
        tok = t0 + i * BT + tl.arange(0, BT)
        tmask = tok < t1
        n = base + tok
        offs = (n * C)[:, None] + c[None, :]
        m = tmask[:, None] & cmask[None, :]
        # ---- LN2 backward + residual accumulate -------------------------------
        x = tl.load(x1_ptr + offs, mask=m, other=0.0).to(tl.float32)
        mean = tl.load(st_ptr + n, mask=tmask, other=0.0)
        rstd = tl.load(st_ptr + NTOK + n, mask=tmask, other=0.0)
        xhat = tl.where(m, (x - mean[:, None]) * rstd[:, None], 0.0)
        gh = tl.load(gh2_ptr + offs, mask=m, other=0.0).to(tl.float32)
        a_gam += tl.sum(gh * xhat, axis=0)
        a_bet += tl.sum(gh, axis=0)
        a = gh * gamma[None, :]
        m1 = tl.sum(a, axis=1) * (1.0 / C)
        m2 = tl.sum(a * xhat, axis=1) * (1.0 / C)
        G = tl.load(gd_ptr + offs, mask=m, other=0.0).to(tl.float32)
        G = tl.where(m, G + rstd[:, None] * (a - m1[:, None] - xhat * m2[:, None]), 0.0)
        tl.store(g1_ptr + offs, G, mask=m)
        # ---- stencil recompute (taps are needed for d/dw anyway) --------------
        ty = tok // W
        tx = tok % W
        yu = _refl(ty - D, H)
        yd = _refl(ty + D, H)
        xl = _refl(tx - D, W)
        xr = _refl(tx + D, W)
        h0 = _ld(h_ptr, base, ty, tx, tmask, W, C, c, m)
        h1 = _ld(h_ptr, base, yu, tx, tmask, W, C, c, m)
        h2 = _ld(h_ptr, base, yd, tx, tmask, W, C, c, m)
        h3 = _ld(h_ptr, base, ty, xl, tmask, W, C, c, m)
        h4 = _ld(h_ptr, base, ty, xr, tmask, W, C, c, m)
        h5 = _ld(h_ptr, base, yu, xl, tmask, W, C, c, m)
        h6 = _ld(h_ptr, base, yu, xr, tmask, W, C, c, m)
        h7 = _ld(h_ptr, base, yd, xl, tmask, W, C, c, m)
        h8 = _ld(h_ptr, base, yd, xr, tmask, W, C, c, m)
        S = (w0[None, :] * h0 + w1[None, :] * h1 + w2[None, :] * h2 + w3[None, :] * h3
             + w4[None, :] * h4 + w5[None, :] * h5 + w6[None, :] * h6 + w7[None, :] * h7
             + w8[None, :] * h8)
        q = fl[None, :] * S + shift[None, :]
        e = G
        if HAS_R:
            e = G * rb
        a_ls += tl.sum(e * q, axis=0)
        gq = e * ls[None, :]
        a_sh += tl.sum(gq, axis=0)
        a_sc += tl.sum(gq * S, axis=0)
        gS = gq * fl[None, :]
        tl.store(gs_ptr + offs, gS, mask=m)
        a_w0 += tl.sum(gS * h0, axis=0)
        a_w1 += tl.sum(gS * h1, axis=0)
        a_w2 += tl.sum(gS * h2, axis=0)
        a_w3 += tl.sum(gS * h3, axis=0)
        a_w4 += tl.sum(gS * h4, axis=0)
        a_w5 += tl.sum(gS * h5, axis=0)
        a_w6 += tl.sum(gS * h6, axis=0)
        a_w7 += tl.sum(gS * h7, axis=0)
        a_w8 += tl.sum(gS * h8, axis=0)
    pp = part_ptr + pid * 14 * C + c
    tl.store(pp, a_gam, mask=cmask)
    tl.store(pp + C, a_bet, mask=cmask)
    tl.store(pp + 2 * C, a_ls, mask=cmask)
    tl.store(pp + 3 * C, a_sc, mask=cmask)
    tl.store(pp + 4 * C, a_sh, mask=cmask)
    tl.store(pp + 5 * C, a_w0, mask=cmask)
    tl.store(pp + 6 * C, a_w1, mask=cmask)
    tl.store(pp + 7 * C, a_w2, mask=cmask)
    tl.store(pp + 8 * C, a_w3, mask=cmask)
    tl.store(pp + 9 * C, a_w4, mask=cmask)
    tl.store(pp + 10 * C, a_w5, mask=cmask)
    tl.store(pp + 11 * C, a_w6, mask=cmask)
    tl.store(pp + 12 * C, a_w7, mask=cmask)
    tl.store(pp + 13 * C, a_w8, mask=cmask)


@triton.jit
def _ldv(ptr, tok, C, c, cm):
    """One token row: C contiguous channels starting at token index `tok`."""
    return tl.load(ptr + tok * C + c, mask=cm, other=0.0).to(tl.float32)


# ---- stencil kernels without LayerNorm (sliding window) ---------------------------------------------------------
# A program walks whole image rows left to right, one token (= one row of C
# channels, 4 contiguous elements per thread) per iteration, and keeps the
# 3 x (2D+1) neighbourhood in registers as a sliding window: each step loads
# only the 3 new right-hand columns instead of 9 taps. Window entry `o` holds
# column reflect(x + o), which stays correct under the shift x -> x+1, so
# reflect padding costs nothing. D (dilation) is 1 or 2.

@_kernel
def ks_mid_fwd_k(h_ptr, w_sp, mod_sp, t_ptr,
                 H, W, RPP, RCH, NCT,
                 C: tl.constexpr, BC: tl.constexpr, D: tl.constexpr):
    """Non-final stencil step: t = silu((1+scale) * stencil(h))."""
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
        fl = 1.0 + tl.load(mod_sp + b * 2 * C + c, mask=cm, other=0.0).to(tl.float32)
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
                acc = (w0 * hmC + w1 * huC + w2 * hdC
                     + w3 * hmL + w4 * hmR + w5 * huL
                     + w6 * huR + w7 * hdL + w8 * hdR)
                pre = fl * acc
                tl.store(t_ptr + (bm + tx) * C + c, pre * tl.sigmoid(pre), mask=cm)


@_kernel
def ks_mid_bwd_a_k(gt_ptr, h_ptr, w_sp, mod_sp, gs_ptr, part_ptr,
                   H, W, RPP, RCH, NCT,
                   C: tl.constexpr, BC: tl.constexpr, D: tl.constexpr):
    """Backward of ks_mid_fwd up to the transposed stencil.
    Partial rows: 0..8 the nine stencil taps, 9 d/dscale."""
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
        fl = 1.0 + tl.load(mod_sp + b * 2 * C + c, mask=cm, other=0.0).to(tl.float32)
        a_sc = tl.zeros([BC], dtype=tl.float32)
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
                S = (w0 * hmC + w1 * huC + w2 * hdC
                     + w3 * hmL + w4 * hmR + w5 * huL
                     + w6 * huR + w7 * hdL + w8 * hdR)
                pre = fl * S
                sg = tl.sigmoid(pre)
                offs = (bm + tx) * C + c
                gpre = tl.load(gt_ptr + offs, mask=cm, other=0.0).to(tl.float32) * (sg * (1.0 + pre * (1.0 - sg)))
                a_sc += gpre * S
                gS = gpre * fl
                tl.store(gs_ptr + offs, gS, mask=cm)
                a_w0 += gS * hmC
                a_w1 += gS * huC
                a_w2 += gS * hdC
                a_w3 += gS * hmL
                a_w4 += gS * hmR
                a_w5 += gS * huL
                a_w6 += gS * huR
                a_w7 += gS * hdL
                a_w8 += gS * hdR
        pp = part_ptr + pid * 10 * C + c
        tl.store(pp, a_w0, mask=cm)
        tl.store(pp + 1 * C, a_w1, mask=cm)
        tl.store(pp + 2 * C, a_w2, mask=cm)
        tl.store(pp + 3 * C, a_w3, mask=cm)
        tl.store(pp + 4 * C, a_w4, mask=cm)
        tl.store(pp + 5 * C, a_w5, mask=cm)
        tl.store(pp + 6 * C, a_w6, mask=cm)
        tl.store(pp + 7 * C, a_w7, mask=cm)
        tl.store(pp + 8 * C, a_w8, mask=cm)
        tl.store(pp + 9 * C, a_sc, mask=cm)


@_kernel
def ks_bwd_b_k(gs_ptr, w_sp, gm_sp, out_ptr,
               H, W, RPP, RCH, NCT,
               C: tl.constexpr, BC: tl.constexpr, D: tl.constexpr, HAS_GM: tl.constexpr):
    """Exact adjoint of the reflect-padded dilated 9-tap stencil (gather form).

    Along one axis, target p receives tap(-D) from source n = p + D (direct)
    and n = D - p (reflected off the low border, 1 <= p <= D); tap(+D) from
    n = p - D (direct) and n = 2(L-1) - D - p (reflected off the high border,
    L-1-D <= p <= L-2). Rows: the direct and reflected source rows of a tap
    are summed while loading (ga = rows for tap dy=-1, ge = centre row,
    gb = rows for tap dy=+1), so a zero-padded sliding window over columns
    needs at most 5 row loads per token. Columns: the reflected source column
    always lies inside the window, so it is picked out of registers.
    """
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
        if HAS_GM:
            gm = tl.load(gm_sp + b * C + c, mask=cm, other=0.0).to(tl.float32)
        zero = tl.zeros([BC], dtype=tl.float32)
        for ri in range(nrow):
            ty = y0 + ri
            ma = cm & (ty + D < H)                          # tap dy=-1, direct row ty+D
            mam = cm & (ty >= 1) & (ty <= D)                # tap dy=-1, reflected row D-ty
            mb = cm & (ty >= D)                             # tap dy=+1, direct row ty-D
            mbm = cm & (ty >= H - 1 - D) & (ty <= H - 2)    # tap dy=+1, reflected row
            ba = base + (ty + D) * W
            bam = base + (D - ty) * W
            bm = base + ty * W
            bb = base + (ty - D) * W
            bbm = base + (2 * (H - 1) - D - ty) * W
            if D == 1:
                ga1 = zero
                ga2 = _ldv(gs_ptr, ba, C, c, ma) + _ldv(gs_ptr, bam, C, c, mam)
                ge1 = zero
                ge2 = _ldv(gs_ptr, bm, C, c, cm)
                gb1 = zero
                gb2 = _ldv(gs_ptr, bb, C, c, mb) + _ldv(gs_ptr, bbm, C, c, mbm)
            else:
                # NOTE: every window slot needs its OWN zeros op. Triton 3.6
                # finds loop-carried variables by object identity in a dry run
                # of the body, so with `ga1 = ga2 = zero` the shift
                # `ga1 = ga2` looks like a no-op and the slot is silently
                # frozen at zero (wrong results on the GPU only; the CPU
                # interpreter is unaffected). tests/test_ops.py guards this.
                ga1 = tl.zeros([BC], dtype=tl.float32)
                ga2 = tl.zeros([BC], dtype=tl.float32)
                ga3 = _ldv(gs_ptr, ba, C, c, ma) + _ldv(gs_ptr, bam, C, c, mam)
                ga4 = _ldv(gs_ptr, ba + 1, C, c, ma) + _ldv(gs_ptr, bam + 1, C, c, mam)
                ge1 = tl.zeros([BC], dtype=tl.float32)
                ge2 = tl.zeros([BC], dtype=tl.float32)
                ge3 = _ldv(gs_ptr, bm, C, c, cm)
                ge4 = _ldv(gs_ptr, bm + 1, C, c, cm)
                gb1 = tl.zeros([BC], dtype=tl.float32)
                gb2 = tl.zeros([BC], dtype=tl.float32)
                gb3 = _ldv(gs_ptr, bb, C, c, mb) + _ldv(gs_ptr, bbm, C, c, mbm)
                gb4 = _ldv(gs_ptr, bb + 1, C, c, mb) + _ldv(gs_ptr, bbm + 1, C, c, mbm)
            for tx in range(W):
                xn = tx + D
                vn = xn < W
                gaR = _ldv(gs_ptr, ba + xn, C, c, ma & vn) + _ldv(gs_ptr, bam + xn, C, c, mam & vn)
                geR = _ldv(gs_ptr, bm + xn, C, c, cm & vn)
                gbR = _ldv(gs_ptr, bb + xn, C, c, mb & vn) + _ldv(gs_ptr, bbm + xn, C, c, mbm & vn)
                if D == 1:
                    gaL = ga1
                    ga1 = ga2
                    ga2 = gaR
                    gaC = ga1
                    gaMm = tl.where(tx == 1, gaL, 0.0)
                    gaMp = tl.where(tx == W - 2, gaR, 0.0)
                    geL = ge1
                    ge1 = ge2
                    ge2 = geR
                    geC = ge1
                    geMm = tl.where(tx == 1, geL, 0.0)
                    geMp = tl.where(tx == W - 2, geR, 0.0)
                    gbL = gb1
                    gb1 = gb2
                    gb2 = gbR
                    gbC = gb1
                    gbMm = tl.where(tx == 1, gbL, 0.0)
                    gbMp = tl.where(tx == W - 2, gbR, 0.0)
                else:
                    gaL = ga1
                    ga1 = ga2
                    ga2 = ga3
                    ga3 = ga4
                    ga4 = gaR
                    gaC = ga2
                    gaMm = tl.where(tx == 1, gaC, 0.0) + tl.where(tx == 2, gaL, 0.0)
                    gaMp = tl.where(tx == W - 2, gaC, 0.0) + tl.where(tx == W - 3, gaR, 0.0)
                    geL = ge1
                    ge1 = ge2
                    ge2 = ge3
                    ge3 = ge4
                    ge4 = geR
                    geC = ge2
                    geMm = tl.where(tx == 1, geC, 0.0) + tl.where(tx == 2, geL, 0.0)
                    geMp = tl.where(tx == W - 2, geC, 0.0) + tl.where(tx == W - 3, geR, 0.0)
                    gbL = gb1
                    gb1 = gb2
                    gb2 = gb3
                    gb3 = gb4
                    gb4 = gbR
                    gbC = gb2
                    gbMm = tl.where(tx == 1, gbC, 0.0) + tl.where(tx == 2, gbL, 0.0)
                    gbMp = tl.where(tx == W - 2, gbC, 0.0) + tl.where(tx == W - 3, gbR, 0.0)
                acc = (w0 * geC + w1 * gaC + w2 * gbC
                       + w3 * (geR + geMm) + w4 * (geL + geMp)
                       + w5 * (gaR + gaMm) + w6 * (gaL + gaMp)
                       + w7 * (gbR + gbMm) + w8 * (gbL + gbMp))
                if HAS_GM:
                    acc += gm
                tl.store(out_ptr + (bm + tx) * C + c, acc, mask=cm)


@_kernel
def glu_fwd_k(z_ptr, b_sp, v_ptr,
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
            zo = (row * (2 * M))[:, None] + c[None, :]
            za = tl.load(z_ptr + zo, mask=m, other=0.0).to(tl.float32) \
                + tl.load(b_sp + c, mask=cmask, other=0.0)[None, :]
            zb = tl.load(z_ptr + zo + M, mask=m, other=0.0).to(tl.float32) \
                + tl.load(b_sp + M + c, mask=cmask, other=0.0)[None, :]
            tl.store(v_ptr + (row * M)[:, None] + c[None, :], za * tl.sigmoid(za) * zb, mask=m)


@_kernel
def glu_bwd_k(gv_ptr, z_ptr, b_sp, gz_ptr, part_ptr,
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
            zo = (row * (2 * M))[:, None] + c[None, :]
            za = tl.load(z_ptr + zo, mask=m, other=0.0).to(tl.float32) + ba[None, :]
            zb = tl.load(z_ptr + zo + M, mask=m, other=0.0).to(tl.float32) + bb[None, :]
            g = tl.load(gv_ptr + (row * M)[:, None] + c[None, :], mask=m, other=0.0).to(tl.float32)
            sg = tl.sigmoid(za)
            gza = g * zb * (sg * (1.0 + za * (1.0 - sg)))
            gzb = g * (za * sg)
            tl.store(gz_ptr + zo, gza, mask=m)
            tl.store(gz_ptr + zo + M, gzb, mask=m)
            acc_a += tl.sum(gza, axis=0)
            acc_b += tl.sum(gzb, axis=0)
        pp = part_ptr + pid * 2 * M + c
        tl.store(pp, acc_a, mask=cmask)
        tl.store(pp + M, acc_b, mask=cmask)


@_kernel
def head_fwd_k(x_ptr, out_sp, HW, NT, NCT,
               C: tl.constexpr, BT: tl.constexpr, BC: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // NCT
    c = (pid % NCT) * BC + tl.arange(0, BC)
    cmask = c < C
    s = tl.zeros([BC], dtype=tl.float32)
    mx = tl.full([BC], -3.0e38, dtype=tl.float32)
    for i in range(NT):
        tok = i * BT + tl.arange(0, BT)
        m = (tok < HW)[:, None] & cmask[None, :]
        x = tl.load(x_ptr + ((b * HW + tok) * C)[:, None] + c[None, :], mask=m, other=0.0).to(tl.float32)
        s += tl.sum(x, axis=0)
        mx = tl.maximum(mx, tl.max(tl.where(m, x, -3.0e38), axis=0))
    tl.store(out_sp + b * 2 * C + c, s / HW, mask=cmask)
    tl.store(out_sp + b * 2 * C + C + c, mx, mask=cmask)


@_kernel
def head_bwd_k(gp_sp, x_ptr, pooled_sp, g_ptr, HW, NT, NCT,
               C: tl.constexpr, BT: tl.constexpr, BC: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // NCT
    c = (pid % NCT) * BC + tl.arange(0, BC)
    cmask = c < C
    mx = tl.load(pooled_sp + b * 2 * C + C + c, mask=cmask, other=0.0)
    gmean = tl.load(gp_sp + b * 2 * C + c, mask=cmask, other=0.0) / HW
    gmax = tl.load(gp_sp + b * 2 * C + C + c, mask=cmask, other=0.0)
    cnt = tl.zeros([BC], dtype=tl.float32)
    for i in range(NT):
        tok = i * BT + tl.arange(0, BT)
        m = (tok < HW)[:, None] & cmask[None, :]
        x = tl.load(x_ptr + ((b * HW + tok) * C)[:, None] + c[None, :], mask=m, other=0.0).to(tl.float32)
        cnt += tl.sum(tl.where(m & (x == mx[None, :]), 1.0, 0.0), axis=0)
    gmax = tl.where(cnt > 0.0, gmax / cnt, 0.0)
    for i in range(NT):
        tok = i * BT + tl.arange(0, BT)
        m = (tok < HW)[:, None] & cmask[None, :]
        offs = ((b * HW + tok) * C)[:, None] + c[None, :]
        x = tl.load(x_ptr + offs, mask=m, other=0.0).to(tl.float32)
        tl.store(g_ptr + offs, gmean[None, :] + tl.where(x == mx[None, :], gmax[None, :], 0.0), mask=m)


@_kernel
def patchify_k(img_sp, ppos_sp, out_ptr,
               HT, WT, HI, WI, TPC, CH, NT,
               CIN: tl.constexpr, P: tl.constexpr, BT: tl.constexpr, BC: tl.constexpr):
    # BC == P*P: one column tile per input channel
    pid = tl.program_id(0)
    HW = HT * WT
    b = pid // CH
    t0 = (pid % CH) * TPC
    t1 = tl.minimum(t0 + TPC, HW)
    k = tl.arange(0, BC)
    dy = k // P
    dx = k % P
    for i in range(NT):
        tok = t0 + i * BT + tl.arange(0, BT)
        tmask = tok < t1
        ty = tok // WT
        tx = tok % WT
        m = tmask[:, None] & (k < BC)[None, :]
        for j in range(CIN):
            src = ((b * CIN + j) * HI + ty[:, None] * P + dy[None, :]) * WI + tx[:, None] * P + dx[None, :]
            v = tl.load(img_sp + src, mask=m, other=0.0).to(tl.float32) + tl.load(ppos_sp + j * BC + k)[None, :]
            tl.store(out_ptr + ((b * HW + tok) * (CIN * BC))[:, None] + j * BC + k[None, :], v, mask=m)


@_kernel
def merge_fwd_k(x_ptr, mpos_sp, out_ptr,
                H2, W2, TPC, CH, NT, NCT,
                C: tl.constexpr, BT: tl.constexpr, BC: tl.constexpr):
    pid = tl.program_id(0)
    HW2 = H2 * W2
    b = pid // CH
    t0 = (pid % CH) * TPC
    t1 = tl.minimum(t0 + TPC, HW2)
    for i in range(NT):
        tok = t0 + i * BT + tl.arange(0, BT)
        tmask = tok < t1
        ti = tok // W2
        tj = tok % W2
        for j in range(NCT):
            ci = j * BC + tl.arange(0, BC)
            cmask = ci < 4 * C
            m = tmask[:, None] & cmask[None, :]
            cc = ci // 4
            kk = ci % 4
            src_tok = (2 * ti[:, None] + (kk // 2)[None, :]) * (2 * W2) + 2 * tj[:, None] + (kk % 2)[None, :]
            v = tl.load(x_ptr + (b * 4 * HW2 + src_tok) * C + cc[None, :], mask=m, other=0.0).to(tl.float32) \
                + tl.load(mpos_sp + ci // C, mask=cmask, other=0.0)[None, :]
            tl.store(out_ptr + ((b * HW2 + tok) * (4 * C))[:, None] + ci[None, :], v, mask=m)


@_kernel
def merge_bwd_k(gt_ptr, g_ptr,
                H, W, TPC, CH, NT, NCT,
                C: tl.constexpr, BT: tl.constexpr, BC: tl.constexpr):
    pid = tl.program_id(0)
    HW = H * W
    W2 = W // 2
    b = pid // CH
    t0 = (pid % CH) * TPC
    t1 = tl.minimum(t0 + TPC, HW)
    for i in range(NT):
        tok = t0 + i * BT + tl.arange(0, BT)
        tmask = tok < t1
        ty = tok // W
        tx = tok % W
        src0 = (b * (HW // 4) + (ty // 2) * W2 + tx // 2) * (4 * C) + (ty % 2) * 2 + tx % 2
        for j in range(NCT):
            c = j * BC + tl.arange(0, BC)
            m = tmask[:, None] & (c < C)[None, :]
            v = tl.load(gt_ptr + src0[:, None] + (c * 4)[None, :], mask=m, other=0.0).to(tl.float32)
            tl.store(g_ptr + ((b * HW + tok) * C)[:, None] + c[None, :], v, mask=m)


@_kernel
def embed_fwd_k(y_ptr, bias_sp, ge_sp, be_sp, pos_sp, g1_sp, b1_sp,
                x_ptr, h_ptr, st_ptr, part_ptr,
                HW, NTOK, TPC, CH, NT, eps_e, eps_1,
                C: tl.constexpr, BT: tl.constexpr, BC: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // CH
    t0 = (pid % CH) * TPC
    t1 = tl.minimum(t0 + TPC, HW)
    c = tl.arange(0, BC)
    cmask = c < C
    bias = tl.load(bias_sp + c, mask=cmask, other=0.0)
    ge = tl.load(ge_sp + c, mask=cmask, other=0.0)
    be = tl.load(be_sp + c, mask=cmask, other=0.0)
    g1 = tl.load(g1_sp + c, mask=cmask, other=0.0)
    b1 = tl.load(b1_sp + c, mask=cmask, other=0.0)
    acc = tl.zeros([BC], dtype=tl.float32)
    for i in range(NT):
        tok = t0 + i * BT + tl.arange(0, BT)
        tmask = tok < t1
        n = b * HW + tok
        offs = (n * C)[:, None] + c[None, :]
        m = tmask[:, None] & cmask[None, :]
        yv = tl.where(m, tl.load(y_ptr + offs, mask=m, other=0.0).to(tl.float32) + bias[None, :], 0.0)
        m1 = tl.sum(yv, axis=1) * (1.0 / C)
        d1 = tl.where(m, yv - m1[:, None], 0.0)
        r1 = 1.0 / tl.sqrt(tl.sum(d1 * d1, axis=1) * (1.0 / C) + eps_e)
        pos = tl.load(pos_sp + (tok * C)[:, None] + c[None, :], mask=m, other=0.0)
        x = tl.where(m, d1 * r1[:, None] * ge[None, :] + be[None, :] + pos, 0.0)
        tl.store(x_ptr + offs, x, mask=m)
        m2 = tl.sum(x, axis=1) * (1.0 / C)
        d2 = tl.where(m, x - m2[:, None], 0.0)
        r2 = 1.0 / tl.sqrt(tl.sum(d2 * d2, axis=1) * (1.0 / C) + eps_1)
        hv = tl.where(m, d2 * r2[:, None] * g1[None, :] + b1[None, :], 0.0)
        tl.store(h_ptr + offs, hv, mask=m)
        acc += tl.sum(hv, axis=0)
        tl.store(st_ptr + n, m1, mask=tmask)
        tl.store(st_ptr + NTOK + n, r1, mask=tmask)
        tl.store(st_ptr + 2 * NTOK + n, m2, mask=tmask)
        tl.store(st_ptr + 3 * NTOK + n, r2, mask=tmask)
    tl.store(part_ptr + pid * C + c, acc, mask=cmask)


@_kernel
def embed_bwd_k(gd_ptr, gh_ptr, x_ptr, y_ptr, st_ptr, bias_sp, ge_sp, g1_sp,
                gy_ptr, gpos_sp, part_ptr,
                B, HW, NTOK, NPOS, BPC, NBC,
                C: tl.constexpr, BT: tl.constexpr, BC: tl.constexpr):
    # One program = one tile of token POSITIONS x one chunk of the batch, so
    # the position-embedding gradient (a reduction over the batch only) is
    # accumulated in registers. Partials: gpos (NBC, HW, C) and
    # rows 0 d/dg1, 1 d/db1, 2 d/dge, 3 d/dbe, 4 sum(d/dy).
    pid = tl.program_id(0)
    pc = pid // NBC
    bc = pid % NBC
    b0 = bc * BPC
    b1 = tl.minimum(b0 + BPC, B)
    tok = pc * BT + tl.arange(0, BT)
    tmask = tok < HW
    c = tl.arange(0, BC)
    cmask = c < C
    m = tmask[:, None] & cmask[None, :]
    bias = tl.load(bias_sp + c, mask=cmask, other=0.0)
    ge = tl.load(ge_sp + c, mask=cmask, other=0.0)
    g1 = tl.load(g1_sp + c, mask=cmask, other=0.0)
    a_pos = tl.zeros([BT, BC], dtype=tl.float32)
    a_g1 = tl.zeros([BC], dtype=tl.float32)
    a_b1 = tl.zeros([BC], dtype=tl.float32)
    a_ge = tl.zeros([BC], dtype=tl.float32)
    a_be = tl.zeros([BC], dtype=tl.float32)
    a_ys = tl.zeros([BC], dtype=tl.float32)
    for b in range(b0, b1):
        n = b * HW + tok
        offs = (n * C)[:, None] + c[None, :]
        x = tl.load(x_ptr + offs, mask=m, other=0.0).to(tl.float32)
        m2 = tl.load(st_ptr + 2 * NTOK + n, mask=tmask, other=0.0)
        r2 = tl.load(st_ptr + 3 * NTOK + n, mask=tmask, other=0.0)
        xhat = tl.where(m, (x - m2[:, None]) * r2[:, None], 0.0)
        gh = tl.load(gh_ptr + offs, mask=m, other=0.0).to(tl.float32)
        a_g1 += tl.sum(gh * xhat, axis=0)
        a_b1 += tl.sum(gh, axis=0)
        a = gh * g1[None, :]
        s1 = tl.sum(a, axis=1) * (1.0 / C)
        s2 = tl.sum(a * xhat, axis=1) * (1.0 / C)
        G = tl.load(gd_ptr + offs, mask=m, other=0.0).to(tl.float32)
        G = tl.where(m, G + r2[:, None] * (a - s1[:, None] - xhat * s2[:, None]), 0.0)
        a_pos += G
        a_be += tl.sum(G, axis=0)
        yv = tl.load(y_ptr + offs, mask=m, other=0.0).to(tl.float32) + bias[None, :]
        m1 = tl.load(st_ptr + n, mask=tmask, other=0.0)
        r1 = tl.load(st_ptr + NTOK + n, mask=tmask, other=0.0)
        yhat = tl.where(m, (yv - m1[:, None]) * r1[:, None], 0.0)
        a_ge += tl.sum(G * yhat, axis=0)
        a2 = G * ge[None, :]
        s3 = tl.sum(a2, axis=1) * (1.0 / C)
        s4 = tl.sum(a2 * yhat, axis=1) * (1.0 / C)
        gy = tl.where(m, r1[:, None] * (a2 - s3[:, None] - yhat * s4[:, None]), 0.0)
        tl.store(gy_ptr + offs, gy, mask=m)
        a_ys += tl.sum(gy, axis=0)
    tl.store(gpos_sp + ((bc * HW + tok) * C)[:, None] + c[None, :], a_pos, mask=m)
    pp = part_ptr + pid * 5 * C + c
    tl.store(pp, a_g1, mask=cmask)
    tl.store(pp + C, a_b1, mask=cmask)
    tl.store(pp + 2 * C, a_ge, mask=cmask)
    tl.store(pp + 3 * C, a_be, mask=cmask)
    tl.store(pp + 4 * C, a_ys, mask=cmask)


# ----------------------------------------------------------------------------
# public ops (same signatures as emu.py)
# ----------------------------------------------------------------------------

def _f32(*ts):
    for t in ts:
        if t is not None and t.dtype != torch.float32:
            raise TypeError("jenith_vision.kernels Triton path needs a float32 residual stream / parameters")


def epi_fwd(xprev, y, bias, ls, r, gamma, beta, eps, br):
    B, H, W, C = xprev.shape
    _f32(xprev)
    _chk(xprev)
    has_res, has_ln = y is not None, gamma is not None
    if not (has_res or has_ln):
        return xprev, None, None, None
    HW, N = H * W, B * H * W
    BT, BC, warps, mt, tgt = _row_cfg("epi_fwd", C)
    CH, TPC, NT = _grid(B, HW, BT, mt, tgt)
    dev = xprev.device
    x2 = torch.empty_like(xprev) if has_res else xprev
    h = st = part = None
    if has_ln:
        h = torch.empty((B, H, W, C), dtype=br, device=dev)
        st = torch.empty((2, N), dtype=torch.float32, device=dev)
        part = torch.empty((B, CH, C), dtype=torch.float32, device=dev)
    epi_fwd_k(B * CH, warps, xprev, y, bias, ls, r, gamma, beta, x2 if has_res else None, h, st, part,
              HW, N, TPC, CH, NT, float(eps), C, BT, BC, has_res, has_ln, r is not None)
    return x2, h, (part.sum(1) if has_ln else None), st


def epi_bwd(Gd, gh, x2, st, gamma, y, bias, ls, r, br):
    B, H, W, C = x2.shape
    has_res, has_ln = y is not None, gamma is not None
    HW, N = H * W, B * H * W
    BT, BC, warps, mt, tgt = _row_cfg("epi_bwd", C, True)
    CH, TPC, NT = _grid(B, HW, BT, mt, tgt, True)
    dev = x2.device
    G = torch.empty_like(x2) if has_ln else Gd
    gy = torch.empty((B, H, W, C), dtype=br, device=dev) if has_res else None
    part = torch.empty((B * CH, 4, C), dtype=torch.float32, device=dev)
    epi_bwd_k(B * CH, warps, Gd, gh, x2 if has_ln else None, st, gamma, y, bias, ls, r,
              G if has_ln else None, gy, part,
              HW, N, TPC, CH, NT, C, BT, BC, Gd is not None, has_res, has_ln, r is not None)
    p = part.sum(0)
    return (G, gy, p[0] if has_ln else None, p[1] if has_ln else None,
            p[2] if has_res else None, p[3] if has_res else None)


def ks_fwd(hin, x0, w, mod, ls, r, gamma, beta, d, eps, br):
    B, H, W, C = x0.shape
    _f32(x0, w, mod)
    _chk(x0)
    N = B * H * W
    BT, BC, warps, mt, tgt = _row_cfg("ks_fwd", C)
    CH, TPC, NT = _grid(B, H * W, BT, mt, tgt)
    dev = x0.device
    x1 = torch.empty_like(x0)
    h2 = torch.empty((B, H, W, C), dtype=br, device=dev)
    st = torch.empty((2, N), dtype=torch.float32, device=dev)
    ks_fwd_k(B * CH, warps, hin, x0, w, mod, ls, r, gamma, beta, x1, h2, st,
             H, W, N, TPC, CH, NT, int(d), float(eps), C, BT, BC, r is not None)
    return x1, h2, st


def ks_mid_fwd(hin, w, mod, d, br):
    if d not in (1, 2):
        return _emu.ks_mid_fwd(hin, w, mod, d, br)
    B, H, W, C = hin.shape
    _f32(w, mod)
    BC, NCT, warps, mt, tgt = _sct_cfg("ks_mid_fwd", C)
    RCH, RPP = _srow_grid(B, H, W, mt, tgt)
    t = torch.empty((B, H, W, C), dtype=br, device=hin.device)
    ks_mid_fwd_k(B * RCH, warps, hin, w, mod, t, H, W, RPP, RCH, NCT, C, BC, int(d))
    return t


def ks_bwd_a(Gd, gh2, x1, st, gamma, hin, w, mod, ls, r, d, br):
    B, H, W, C = x1.shape
    N = B * H * W
    BT, BC, warps, mt, tgt = _row_cfg("ks_bwd_a", C, True)
    CH, TPC, NT = _grid(B, H * W, BT, mt, tgt)
    dev = x1.device
    G = torch.empty_like(x1)
    gS = torch.empty((B, H, W, C), dtype=br, device=dev)
    part = torch.empty((B, CH, 14, C), dtype=torch.float32, device=dev)
    ks_bwd_a_k(B * CH, warps, Gd, gh2, x1, st, gamma, hin, w, mod, ls, r, G, gS, part,
               H, W, N, TPC, CH, NT, int(d), C, BT, BC, r is not None)
    ps = part.sum(1)                       # (B, 14, C) per-sample
    pc = ps.sum(0)                         # (14, C)   per-channel
    g_mod = ps[:, 3:5].reshape(B, 2 * C)
    return G, gS, pc[0], pc[1], pc[2], pc[5:14], g_mod


def ks_mid_bwd_a(gt, hin, w, mod, d, br):
    if d not in (1, 2):
        return _emu.ks_mid_bwd_a(gt, hin, w, mod, d, br)
    B, H, W, C = hin.shape
    BC, NCT, warps, mt, tgt = _sct_cfg("ks_mid_bwd_a", C, True)
    RCH, RPP = _srow_grid(B, H, W, mt, tgt, True)
    dev = hin.device
    gS = torch.empty((B, H, W, C), dtype=br, device=dev)
    part = torch.empty((B, RCH, 10, C), dtype=torch.float32, device=dev)
    ks_mid_bwd_a_k(B * RCH, warps, gt, hin, w, mod, gS, part, H, W, RPP, RCH, NCT, C, BC, int(d))
    ps = part.sum(1)
    return gS, ps[:, :9].sum(0), ps[:, 9]


def ks_bwd_b(gS, w, d, gmean, br):
    if d not in (1, 2):
        return _emu.ks_bwd_b(gS, w, d, gmean, br)
    B, H, W, C = gS.shape
    BC, NCT, warps, mt, tgt = _sct_cfg("ks_bwd_b", C)
    RCH, RPP = _srow_grid(B, H, W, mt, tgt)
    out = torch.empty((B, H, W, C), dtype=br, device=gS.device)
    ks_bwd_b_k(B * RCH, warps, gS, w, gmean, out, H, W, RPP, RCH, NCT, C, BC, int(d),
               gmean is not None)
    return out


def _rows_grid(nrows, BT, min_rows, target):
    rpp = BT * (-(-max(min_rows, -(-nrows // target)) // BT))
    return -(-nrows // rpp), rpp, rpp // BT


def glu_fwd(z, b1, br):
    N, M2 = z.shape[0], z.shape[-1]
    M = M2 // 2
    _f32(b1)
    _chk(z)
    BT, BC, NCT, warps, mt, tgt = _ct_cfg("glu_fwd", M)
    P, RPP, NT = _rows_grid(N, BT, mt, tgt)
    v = torch.empty((N, M), dtype=br, device=z.device)
    glu_fwd_k(P, warps, z, b1, v, N, RPP, NT, NCT, M, BT, BC)
    return v


def glu_bwd(gv, z, b1, br):
    N, M2 = z.shape[0], z.shape[-1]
    M = M2 // 2
    BT, BC, NCT, warps, mt, tgt = _ct_cfg("glu_bwd", M, True)
    P, RPP, NT = _rows_grid(N, BT, mt, tgt)
    gz = torch.empty((N, M2), dtype=br, device=z.device)
    part = torch.empty((P, M2), dtype=torch.float32, device=z.device)
    glu_bwd_k(P, warps, gv, z, b1, gz, part, N, RPP, NT, NCT, M, BT, BC)
    return gz, part.sum(0)


def head_fwd(x):
    B, H, W, C = x.shape
    _f32(x)
    HW = H * W
    BT = min(64, _pow2(HW))
    BC = 64
    NCT = -(-C // BC)
    out = torch.empty((B, 2 * C), dtype=torch.float32, device=x.device)
    head_fwd_k(B * NCT, 4, x, out, HW, -(-HW // BT), NCT, C, BT, BC)
    return out


def head_bwd(gp, x, pooled):
    B, H, W, C = x.shape
    HW = H * W
    BT = min(64, _pow2(HW))
    BC = 64
    NCT = -(-C // BC)
    G = torch.empty_like(x)
    head_bwd_k(B * NCT, 4, gp.contiguous(), x, pooled, G, HW, -(-HW // BT), NCT, C, BT, BC)
    return G


def patchify_fwd(img, ppos, p, br):
    B, CIN, HI, WI = img.shape
    BC = p * p
    if BC & (BC - 1):
        from . import emu
        return emu.patchify_fwd(img, ppos, p, br)
    _f32(img, ppos)
    _chk(img)
    img = img.contiguous()
    HT, WT = HI // p, WI // p
    cfg = dict(BT=max(1, 1024 // BC), warps=4, min_tok=16, target=TARGET_PROGRAMS)
    cfg.update(TUNED.get(("patchify", BC), {}))
    cfg.update(TUNE.get(("patchify", BC), {}))
    BT = FORCE_BT or cfg["BT"]
    CH, TPC, NT = _grid(B, HT * WT, BT, FORCE_MIN_TOK or cfg["min_tok"], cfg["target"])
    out = torch.empty((B, HT, WT, CIN * BC), dtype=br, device=img.device)
    patchify_k(B * CH, cfg["warps"], img, ppos, out, HT, WT, HI, WI, TPC, CH, NT, CIN, p, BT, BC)
    return out


def merge_fwd(x, mpos, br):
    B, H, W, C = x.shape
    _f32(x, mpos)
    H2, W2 = H // 2, W // 2
    BT, BC, NCT, warps, mt, tgt = _ct_cfg("merge_fwd", 4 * C)
    CH, TPC, NT = _grid(B, H2 * W2, BT, mt, tgt)
    out = torch.empty((B, H2, W2, 4 * C), dtype=br, device=x.device)
    merge_fwd_k(B * CH, warps, x, mpos, out, H2, W2, TPC, CH, NT, NCT, C, BT, BC)
    return out


def merge_bwd(g_tok, wd):
    B, H2, W2, C4 = g_tok.shape
    C = C4 // 4
    H, W = 2 * H2, 2 * W2
    BT, BC, NCT, warps, mt, tgt = _ct_cfg("merge_bwd", C)
    CH, TPC, NT = _grid(B, H * W, BT, mt, tgt)
    G = torch.empty((B, H, W, C), dtype=wd, device=g_tok.device)
    merge_bwd_k(B * CH, warps, g_tok, G, H, W, TPC, CH, NT, NCT, C, BT, BC)
    return G, g_tok.reshape(-1, 4, C).sum((0, 2), dtype=wd)


def embed_fwd(y, bias, ge, be, pos, g1, b1, eps_e, eps_1, br):
    B, H, W, C = y.shape
    _f32(bias, pos)
    _chk(y)
    HW, N = H * W, B * H * W
    BT, BC, warps, mt, tgt = _row_cfg("embed_fwd", C)
    CH, TPC, NT = _grid(B, HW, BT, mt, tgt)
    dev = y.device
    x = torch.empty((B, H, W, C), dtype=torch.float32, device=dev)
    h = torch.empty((B, H, W, C), dtype=br, device=dev)
    st = torch.empty((4, N), dtype=torch.float32, device=dev)
    part = torch.empty((B, CH, C), dtype=torch.float32, device=dev)
    embed_fwd_k(B * CH, warps, y, bias, ge, be, pos.contiguous(), g1, b1, x, h, st, part,
                HW, N, TPC, CH, NT, float(eps_e), float(eps_1), C, BT, BC)
    return x, h, part.sum(1), st


def embed_bwd(Gd, gh, x, y, st, bias, ge, g1, br):
    B, H, W, C = x.shape
    HW, N = H * W, B * H * W
    BC = _pow2(C)
    cfg = dict(BT=1, warps=max(1, BC // 128), target=TARGET_PROGRAMS, min_b=8)
    cfg.update(TUNED.get(("embed_bwd", C), {}))
    cfg.update(TUNE.get(("embed_bwd", C), {}))
    BT = FORCE_BT or cfg["BT"]
    NPOS = -(-HW // BT)
    min_b = 1 if FORCE_MIN_TOK else cfg["min_b"]
    NBC = max(1, min(B // max(1, min(min_b, B)), -(-cfg["target"] // NPOS)))   # batch chunks
    BPC = -(-B // NBC)
    NBC = -(-B // BPC)
    dev = x.device
    gy = torch.empty((B, H, W, C), dtype=br, device=dev)
    gpos = torch.empty((NBC, H, W, C), dtype=torch.float32, device=dev)
    part = torch.empty((NPOS * NBC, 5, C), dtype=torch.float32, device=dev)
    embed_bwd_k(NPOS * NBC, cfg["warps"], Gd, gh, x, y, st, bias, ge, g1, gy, gpos, part,
                B, HW, N, NPOS, BPC, NBC, C, BT, BC)
    p = part.sum(0)
    return gy, p[4], p[2], p[3], gpos.sum(0), p[0], p[1]
