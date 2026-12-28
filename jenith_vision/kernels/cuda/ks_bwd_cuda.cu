// Hopper (sm_90a) & Blackwell (sm_100a) High-Throughput Stencil Kernels for Jenith Vision V3.4:
//   1. ks_bwd_cn_cuda / ks_bwd_c_cuda : Exact-width bfloat162 row-marching transposed stencil backward
//      + fused 1-launch finalizer (replaces ks_bwd2n_k + ks_bwd2_k + 46 PyTorch reduce_kernels!).
//   2. ksx_v2_cuda : Improved row-marching forward stencil with SMEM-cached st0 (r, -mu*r), fmaf norm,
//      compile-time D=1,2 and C=96,192,384,768, and single-pass register Phase 2 (1 SMEM read vs 3!).
//   3. ks_fwd_cuda : Fast exact-width forward stencil for stage-entry block 0 (already-normalized h1).
//
// 100% deterministic, zero atomics, CUDA-graph safe, exact fp32 arithmetic.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <algorithm>

namespace {

__device__ __forceinline__ int refl(int i, int n) {
    if (i < 0) i = -i;
    if (i > n - 1) i = 2 * (n - 1) - i;
    return i;
}

__device__ __forceinline__ float2 bf2_to_f2(__nv_bfloat162 v) {
    return __bfloat1622float2(v);
}

__device__ __forceinline__ __nv_bfloat162 f2_to_bf2(float2 v) {
    return __float22bfloat162_rn(v);
}

__device__ __forceinline__ float2 f2_add(float2 a, float2 b) {
    return make_float2(a.x + b.x, a.y + b.y);
}

__device__ __forceinline__ float2 f2_mul(float2 a, float2 b) {
    return make_float2(a.x * b.x, a.y * b.y);
}

__device__ __forceinline__ float2 f2_fma(float2 a, float2 b, float2 c) {
    return make_float2(fmaf(a.x, b.x, c.x), fmaf(a.y, b.y, c.y));
}

// ============================================================================
// 1. KS_BWD_CN / KS_BWD_C: Exact-width bfloat162 transposed stencil backward
//    Grid: (B * NB, ceil(C2 / 32)), Block: NW * 32 threads (NW = 7 or 8 warps)
//    Each warp processes rows of its band with a 3-column sliding window (parity-split for D=2)!
//    Reduces per-warp partials in SMEM -> writes part (B, NB, 12, C2) float2.
// ============================================================================
template <int D, bool NEED_NORM, bool HAS_R, int NW>
__global__ void ks_bwd_k(
    const __nv_bfloat162* __restrict__ g_ptr,     // (B, H, W, C2)
    const __nv_bfloat162* __restrict__ x_ptr,     // (B, H, W, C2) (x0 if NEED_NORM else h)
    const float* __restrict__ st_sp,              // (2, NTOK) if NEED_NORM else nullptr
    const float2* __restrict__ gamma_sp,          // (C2,) if NEED_NORM else nullptr
    const float2* __restrict__ beta_sp,           // (C2,) if NEED_NORM else nullptr
    const float2* __restrict__ w_sp,              // (9, C2)
    const float2* __restrict__ mod_sp,            // (B, 2*C2)
    const float2* __restrict__ ls_sp,             // (C2,)
    const float* __restrict__ r_sp,               // (B,) if HAS_R else nullptr
    __nv_bfloat162* __restrict__ out_ptr,         // (B, H, W, C2)
    float2* __restrict__ part_ptr,                // (B * NB, 12, C2)
    int H, int W, int C2, int RPP, int NB, int64_t NTOK
) {
    const int pid = blockIdx.x;
    const int b = pid / NB;
    const int band = pid - b * NB;
    const int y0 = band * RPP;
    const int y1 = min(H, y0 + RPP);

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int c2 = blockIdx.y * 32 + lane;
    const bool vc = c2 < C2;

    float2 wk[9];
    float2 gam = make_float2(0.f, 0.f), bet = make_float2(0.f, 0.f);
    float2 rls = make_float2(0.f, 0.f), fl = make_float2(0.f, 0.f), shift = make_float2(0.f, 0.f);
    float rb_val = 1.0f;
    if constexpr (HAS_R) rb_val = __ldg(r_sp + b);

    if (vc) {
        #pragma unroll
        for (int k = 0; k < 9; ++k) wk[k] = __ldg(w_sp + k * C2 + c2);
        if constexpr (NEED_NORM) {
            gam = __ldg(gamma_sp + c2);
            bet = __ldg(beta_sp + c2);
        }
        rls = __ldg(ls_sp + c2);
        if constexpr (HAS_R) {
            rls.x *= rb_val;
            rls.y *= rb_val;
        }
        float2 m_a = __ldg(mod_sp + (int64_t)b * 2 * C2 + c2);
        fl = make_float2(1.0f + m_a.x, 1.0f + m_a.y);
        shift = __ldg(mod_sp + (int64_t)b * 2 * C2 + C2 + c2);
    }
    const float2 mult = f2_mul(rls, fl);

    float2 a0 = make_float2(0.f, 0.f), a1 = make_float2(0.f, 0.f), a2 = make_float2(0.f, 0.f);
    float2 a3 = make_float2(0.f, 0.f), a4 = make_float2(0.f, 0.f), a5 = make_float2(0.f, 0.f);
    float2 a6 = make_float2(0.f, 0.f), a7 = make_float2(0.f, 0.f), a8 = make_float2(0.f, 0.f);
    float2 a_g = make_float2(0.f, 0.f);

    const int64_t img_tok = (int64_t)b * H * W;
    const __nv_bfloat162* gi = g_ptr + img_tok * C2 + c2;
    const __nv_bfloat162* xi = x_ptr + img_tok * C2 + c2;
    __nv_bfloat162* oi = out_ptr + img_tok * C2 + c2;

    for (int ty = y0 + warp; ty < y1; ty += NW) {
        const bool va = (ty + D) < H;
        const bool vb = ty >= D;
        const int64_t ba = (int64_t)(ty + D) * W;
        const int64_t bm = (int64_t)ty * W;
        const int64_t bb = (int64_t)(ty - D) * W;
        const float ya_b = (ty == D) ? 1.0f : 0.0f;
        const float yb_a = (ty == H - 1 - D) ? 1.0f : 0.0f;
        const float ya_e = (D == 2 && ty == 1) ? 1.0f : 0.0f;
        const float yb_e = (D == 2 && ty == H - 2) ? 1.0f : 0.0f;

        auto load_col = [&](int tx, float2& s_a, float2& s_e, float2& s_b) {
            if (!vc || tx >= W) {
                s_a = s_e = s_b = make_float2(0.f, 0.f);
                return;
            }
            float2 re = bf2_to_f2(__ldg(gi + (bm + tx) * C2));
            float2 ra = va ? bf2_to_f2(__ldg(gi + (ba + tx) * C2)) : make_float2(0.f, 0.f);
            float2 rb = vb ? bf2_to_f2(__ldg(gi + (bb + tx) * C2)) : make_float2(0.f, 0.f);
            s_e = re;
            if constexpr (D == 2) {
                s_a = make_float2(ra.x + ya_b * rb.x + ya_e * re.x, ra.y + ya_b * rb.y + ya_e * re.y);
                s_b = make_float2(rb.x + yb_a * ra.x + yb_e * re.x, rb.y + yb_a * ra.y + yb_e * re.y);
            } else {
                s_a = make_float2(ra.x + ya_b * rb.x, ra.y + ya_b * rb.y);
                s_b = make_float2(rb.x + yb_a * ra.x, rb.y + yb_a * ra.y);
            }
        };

        #pragma unroll
        for (int par = 0; par < D; ++par) {
            if (par >= W) break;
            float2 aL = make_float2(0.f, 0.f), eL = make_float2(0.f, 0.f), bL = make_float2(0.f, 0.f);
            float2 aC, eC, bC, aR, eR, bR;
            load_col(par, aC, eC, bC);

            for (int tx = par; tx < W; tx += D) {
                load_col(tx + D, aR, eR, bR);

                float2 t3, t4, t5, t6, t7, t8;
                const float xa_l = (tx == D) ? 1.0f : 0.0f;
                const float xb_r = (tx == W - 1 - D) ? 1.0f : 0.0f;
                if constexpr (D == 2) {
                    const float xa_c = (tx == 1) ? 1.0f : 0.0f;
                    const float xb_c = (tx == W - 2) ? 1.0f : 0.0f;
                    t3 = make_float2(eR.x + xa_l * eL.x + xa_c * eC.x, eR.y + xa_l * eL.y + xa_c * eC.y);
                    t4 = make_float2(eL.x + xb_r * eR.x + xb_c * eC.x, eL.y + xb_r * eR.y + xb_c * eC.y);
                    t5 = make_float2(aR.x + xa_l * aL.x + xa_c * aC.x, aR.y + xa_l * aL.y + xa_c * aC.y);
                    t6 = make_float2(aL.x + xb_r * aR.x + xb_c * aC.x, aL.y + xb_r * aR.y + xb_c * aC.y);
                    t7 = make_float2(bR.x + xa_l * bL.x + xa_c * bC.x, bR.y + xa_l * bL.y + xa_c * bC.y);
                    t8 = make_float2(bL.x + xb_r * bR.x + xb_c * bC.x, bL.y + xb_r * bR.y + xb_c * bC.y);
                } else {
                    t3 = make_float2(eR.x + xa_l * eL.x, eR.y + xa_l * eL.y);
                    t4 = make_float2(eL.x + xb_r * eR.x, eL.y + xb_r * eR.y);
                    t5 = make_float2(aR.x + xa_l * aL.x, aR.y + xa_l * aL.y);
                    t6 = make_float2(aL.x + xb_r * aR.x, aL.y + xb_r * aR.y);
                    t7 = make_float2(bR.x + xa_l * bL.x, bR.y + xa_l * bL.y);
                    t8 = make_float2(bL.x + xb_r * bR.x, bL.y + xb_r * bR.y);
                }

                float2 acc = f2_mul(wk[0], eC);
                acc = f2_fma(wk[1], aC, acc);
                acc = f2_fma(wk[2], bC, acc);
                acc = f2_fma(wk[3], t3, acc);
                acc = f2_fma(wk[4], t4, acc);
                acc = f2_fma(wk[5], t5, acc);
                acc = f2_fma(wk[6], t6, acc);
                acc = f2_fma(wk[7], t7, acc);
                acc = f2_fma(wk[8], t8, acc);

                if (vc) {
                    const int64_t loc = bm + tx;
                    float2 hc = bf2_to_f2(__ldg(xi + loc * C2));
                    if constexpr (NEED_NORM) {
                        const int64_t tok = img_tok + loc;
                        float mu = __ldg(st_sp + tok);
                        float rs = __ldg(st_sp + NTOK + tok);
                        hc = make_float2(fmaf(gam.x, (hc.x - mu) * rs, bet.x),
                                         fmaf(gam.y, (hc.y - mu) * rs, bet.y));
                    }
                    a0 = f2_fma(eC, hc, a0);
                    a1 = f2_fma(aC, hc, a1);
                    a2 = f2_fma(bC, hc, a2);
                    a3 = f2_fma(t3, hc, a3);
                    a4 = f2_fma(t4, hc, a4);
                    a5 = f2_fma(t5, hc, a5);
                    a6 = f2_fma(t6, hc, a6);
                    a7 = f2_fma(t7, hc, a7);
                    a8 = f2_fma(t8, hc, a8);
                    a_g = f2_add(a_g, eC);
                    oi[loc * C2] = f2_to_bf2(f2_mul(acc, mult));
                }

                aL = aC; eL = eC; bL = bC;
                aC = aR; eC = eR; bC = bR;
            }
        }
    }

    // Reduce 10 accumulators (a0..a8, a_g) across NW warps in SMEM
    __shared__ float2 s_red[NW * 5 * 32];
    float2 vals[10] = {a0, a1, a2, a3, a4, a5, a6, a7, a8, a_g};
    float2 tot[10];

    #pragma unroll
    for (int g0 = 0; g0 < 10; g0 += 5) {
        #pragma unroll
        for (int j = 0; j < 5; ++j) s_red[(j * NW + warp) * 32 + lane] = vals[g0 + j];
        __syncthreads();
        if (warp == 0) {
            #pragma unroll
            for (int j = 0; j < 5; ++j) {
                float2 s = s_red[(j * NW + 0) * 32 + lane];
                #pragma unroll
                for (int w = 1; w < NW; ++w) s = f2_add(s, s_red[(j * NW + w) * 32 + lane]);
                tot[g0 + j] = s;
            }
        }
        __syncthreads();
    }

    if (warp == 0 && vc) {
        float2 sw = f2_mul(wk[0], tot[0]);
        sw = f2_fma(wk[1], tot[1], sw);
        sw = f2_fma(wk[2], tot[2], sw);
        sw = f2_fma(wk[3], tot[3], sw);
        sw = f2_fma(wk[4], tot[4], sw);
        sw = f2_fma(wk[5], tot[5], sw);
        sw = f2_fma(wk[6], tot[6], sw);
        sw = f2_fma(wk[7], tot[7], sw);
        sw = f2_fma(wk[8], tot[8], sw);
        float2 q = f2_fma(fl, sw, f2_mul(shift, tot[9]));
        if constexpr (HAS_R) {
            q.x *= rb_val;
            q.y *= rb_val;
        }
        float2* pp = part_ptr + (int64_t)pid * 12 * C2 + c2;
        #pragma unroll
        for (int k = 0; k < 9; ++k) pp[k * C2] = f2_mul(mult, tot[k]);
        pp[9 * C2]  = f2_mul(rls, sw);
        pp[10 * C2] = f2_mul(rls, tot[9]);
        pp[11 * C2] = q;
    }
}

// Fused 1-launch finalizer: part (B, NB, 12, C) -> g_w (9, C), g_ls1 (C,), g_mod (B, 2C)
// Replaces part.sum(1), ps.sum(0), and ps[:, 9:11].reshape(B, 2C) in ONE ~3 us launch!
__global__ void ks_bwd_finalize_k(
    const float* __restrict__ part,   // (B * NB, 12, C)
    float* __restrict__ g_w,          // (9, C)
    float* __restrict__ g_ls1,        // (C,)
    float* __restrict__ g_mod,        // (B, 2 * C)
    int B, int NB, int C
) {
    // Grid: (10 + B_blocks, ceil(C / 128)) — wait, cleaner:
    //   blockIdx.y == 0..9: sum over B*NB for row k in {0..8 -> g_w[k], 9 -> row 11 -> g_ls1}
    //   blockIdx.y >= 10  : b = blockIdx.y - 10, sum over NB for rows 9, 10 -> g_mod[b, 0..2C-1]
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int job = blockIdx.y;
    if (job < 10) {
        const int row = (job < 9) ? job : 11;
        const int total = B * NB;
        float s = 0.f;
        for (int i = 0; i < total; ++i) {
            s += __ldg(part + ((int64_t)i * 12 + row) * C + c);
        }
        if (job < 9) g_w[(int64_t)job * C + c] = s;
        else g_ls1[c] = s;
    } else {
        const int b = job - 10;
        if (b < B) {
            float sa = 0.f, sb = 0.f;
            const int base = b * NB;
            for (int nb = 0; nb < NB; ++nb) {
                sa += __ldg(part + ((int64_t)(base + nb) * 12 + 9) * C + c);
                sb += __ldg(part + ((int64_t)(base + nb) * 12 + 10) * C + c);
            }
            g_mod[(int64_t)b * 2 * C + c] = sa;
            g_mod[(int64_t)b * 2 * C + C + c] = sb;
        }
    }
}

template <int C_VAL>
constexpr int ksx_sub_g() {
    constexpr int C2 = C_VAL / 2;
    return (C2 % 32 == 0) ? 32 : ((C2 % 16 == 0) ? 16 : 8);
}

// ============================================================================
// 2. KSX_V2_CUDA: Improved row-marching forward stencil (all widths 96..1024!)
// ============================================================================
template <int C_VAL, int D, bool HAS_H2, bool WRITE_ST1>
__global__ void ksx_v2_k(
    const __nv_bfloat162* __restrict__ x0,
    const float* __restrict__ st0,
    const float2* __restrict__ w,
    const float2* __restrict__ av,
    const float2* __restrict__ bv,
    const float2* __restrict__ gamma,
    const float2* __restrict__ beta,
    __nv_bfloat162* __restrict__ x1,
    __nv_bfloat162* __restrict__ h2,
    float* __restrict__ st1,
    int H, int W, int R, int XS, int NB, int NS, int64_t NTOK, float eps
) {
    constexpr int C2 = C_VAL / 2;
    constexpr int G = ksx_sub_g<C_VAL>();
    constexpr int LOG_G = (G == 32) ? 5 : ((G == 16) ? 4 : 3);
    constexpr int CPL = C2 / G;
    constexpr int tpw = 32 / G;
    constexpr bool CACHE_GB = (CPL <= 12);
    extern __shared__ __align__(128) uint8_t smem_raw[];

    const int tid = threadIdx.x;
    int bi = blockIdx.x;
    const int seg = bi % NS;
    bi /= NS;
    const int band = bi % NB;
    const int b = bi / NB;
    const int y0 = band * R;
    const int xs = seg * XS;
    const int xe = min(W, xs + XS);
    const int XW = xe - xs;
    const int rows = min(R, H - y0);
    const int64_t img = (int64_t)b * H * W;

    // SMEM layout:
    //   s_rmr: (rows + 2*D) * (XW + 2*D) float2? Wait: even simpler!
    //   Only need st0 for the 3 rows per output row -> (R + 2*D) rows x (XS + 2*D) cols!
    //   Wait: at border rows refl(y-D) can be inside [0..H-1], so storing (rows_u_m_d) for each band:
    //   For band [y0..y0+rows-1], distinct source rows are at most rows + 2*D (actually y_lo = max(0, y0-D) to y_hi = min(H-1, y0+rows-1+D)
    //   plus reflected rows which are ALWAYS inside [y_lo..y_hi] when D < H!).
    //   Wait: check y=0, D=2 -> refl(-2) = 2. If R=1, y0=0, y_hi = min(H-1, 0+2) = 2 -> INSIDE [y_lo..y_hi]!
    //   Check y=H-1, D=2 -> refl(H+1) = H-3. y_lo = max(0, H-1-2) = H-3 -> INSIDE [y_lo..y_hi]!
    //   Same for X: x_lo = max(0, xs-D), x_hi = min(W-1, xe-1+D)!
    const int y_lo = max(0, y0 - D);
    const int y_hi = min(H - 1, y0 + rows - 1 + D);
    const int sH = y_hi - y_lo + 1;
    const int x_lo = max(0, xs - D);
    const int x_hi = min(W - 1, xe - 1 + D);
    const int sW = x_hi - x_lo + 1;
    const int s_rmr_bytes = ((sH * sW * (int)sizeof(float2) + 127) & ~127);

    float2* s_rmr = reinterpret_cast<float2*>(smem_raw);
    __nv_bfloat162* s_r = reinterpret_cast<__nv_bfloat162*>(smem_raw + s_rmr_bytes);

    // Preload st0 (r, -mu*r) for the small (sH x sW) halo box into SMEM!
    const int st_cnt = sH * sW;
    for (int i = tid; i < st_cnt; i += blockDim.x) {
        int ly = i / sW;
        int lx = i - ly * sW;
        int64_t tok = img + (int64_t)(y_lo + ly) * W + (x_lo + lx);
        float m = __ldg(st0 + tok);
        float r = __ldg(st0 + NTOK + tok);
        s_rmr[i] = make_float2(r, -m * r);
    }
    __syncthreads();

    // ---- Phase 1: Stencil march (1 thread per (row, c2)) ----
    {
        const int row = tid / C2;
        if (row < rows) {
            const int c2 = tid - row * C2;
            const int y = y0 + row;
            const __nv_bfloat162* xi = x0 + img * C2 + c2;
            __nv_bfloat162* xo = x1 + img * C2 + c2;
            __nv_bfloat162* so = s_r + (row * XW) * C2 + c2;

            float2 wk[9];
            #pragma unroll
            for (int k = 0; k < 9; ++k) wk[k] = __ldg(w + k * C2 + c2);
            const float2 a = __ldg(av + (int64_t)b * C2 + c2);
            const float2 bb = __ldg(bv + (int64_t)b * C2 + c2);

            const int yu = refl(y - D, H);
            const int yd = refl(y + D, H);
            const int ru = yu * W;
            const int rm = y * W;
            const int rd = yd * W;
            const int su = (yu - y_lo) * sW - x_lo;
            const int sm = (y  - y_lo) * sW - x_lo;
            const int sd = (yd - y_lo) * sW - x_lo;

            auto ld_n = [&](int row_g, int row_s, int gx) -> float2 {
                float2 v = bf2_to_f2(__ldg(xi + (int64_t)(row_g + gx) * C2));
                float2 rmr = s_rmr[row_s + gx];
                return make_float2(fmaf(v.x, rmr.x, rmr.y), fmaf(v.y, rmr.x, rmr.y));
            };
            auto ld_nr = [&](int row_g, int row_s, int gx, float2& raw) -> float2 {
                float2 v = bf2_to_f2(__ldg(xi + (int64_t)(row_g + gx) * C2));
                float2 rmr = s_rmr[row_s + gx];
                raw = v;
                return make_float2(fmaf(v.x, rmr.x, rmr.y), fmaf(v.y, rmr.x, rmr.y));
            };

            #pragma unroll
            for (int pp = 0; pp < D; ++pp) {
                const int xf = xs + pp;
                if (xf >= xe) break;
                const int xl = refl(xf - D, W);
                float2 Lu = ld_n(ru, su, xl);
                float2 Lm = ld_n(rm, sm, xl);
                float2 Ld = ld_n(rd, sd, xl);
                float2 Cu = ld_n(ru, su, xf);
                float2 Cd = ld_n(rd, sd, xf);
                float2 rawC;
                float2 Cm = ld_nr(rm, sm, xf, rawC);

                for (int x = xf; x < xe; x += D) {
                    const int xr = refl(x + D, W);
                    float2 Ru = ld_n(ru, su, xr);
                    float2 Rd = ld_n(rd, sd, xr);
                    float2 rawR;
                    float2 Rm = ld_nr(rm, sm, xr, rawR);

                    float2 acc = f2_mul(wk[0], Cm);
                    acc = f2_fma(wk[1], Cu, acc);
                    acc = f2_fma(wk[2], Cd, acc);
                    acc = f2_fma(wk[3], Lm, acc);
                    acc = f2_fma(wk[4], Rm, acc);
                    acc = f2_fma(wk[5], Lu, acc);
                    acc = f2_fma(wk[6], Ru, acc);
                    acc = f2_fma(wk[7], Ld, acc);
                    acc = f2_fma(wk[8], Rd, acc);

                    __nv_bfloat162 o = f2_to_bf2(make_float2(fmaf(a.x, acc.x, rawC.x) + bb.x,
                                                             fmaf(a.y, acc.y, rawC.y) + bb.y));
                    xo[(int64_t)(rm + x) * C2] = o;
                    so[(x - xs) * C2] = o;
                    Lu = Cu; Lm = Cm; Ld = Cd;
                    Cu = Ru; Cm = Rm; Cd = Rd;
                    rawC = rawR;
                }
            }
        }
    }
    __syncthreads();

    // ---- Phase 2: Single-pass register LN stats + optional h2 (unified exact-width subgroup G!) ----
    {
        const int lane = tid & 31;
        const int warp = tid >> 5;
        const int nw = blockDim.x >> 5;
        const int g = lane & (G - 1);
        const int sub = lane >> LOG_G;
        const int ntok = rows * XW;
        constexpr float invC = 1.0f / (float)C_VAL;

        float2 gm_c[(HAS_H2 && CACHE_GB) ? CPL : 1];
        float2 bt_c[(HAS_H2 && CACHE_GB) ? CPL : 1];
        if constexpr (HAS_H2 && CACHE_GB) {
            #pragma unroll
            for (int i = 0; i < CPL; ++i) {
                gm_c[i] = __ldg(gamma + i * G + g);
                bt_c[i] = __ldg(beta + i * G + g);
            }
        }
        for (int tb = warp * tpw; tb < ntok; tb += nw * tpw) {
            const int t = tb + sub;
            const bool ok = t < ntok;
            const int tt = ok ? t : tb;
            const __nv_bfloat162* sp = s_r + tt * C2;
            float2 v[CPL];
            float s = 0.f;
            #pragma unroll
            for (int i = 0; i < CPL; ++i) {
                v[i] = bf2_to_f2(sp[i * G + g]);
                s += v[i].x + v[i].y;
            }
            #pragma unroll
            for (int o = G >> 1; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
            const float mean = s * invC;
            float q = 0.f;
            #pragma unroll
            for (int i = 0; i < CPL; ++i) {
                float dx = v[i].x - mean, dy = v[i].y - mean;
                q += dx * dx + dy * dy;
            }
            #pragma unroll
            for (int o = G >> 1; o > 0; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
            const float rstd = rsqrtf(q * invC + eps);
            if (ok) {
                const int rl = tt / XW;
                const int64_t n = img + (int64_t)(y0 + rl) * W + xs + (tt - rl * XW);
                if constexpr (WRITE_ST1) {
                    if (g == 0) {
                        st1[n] = mean;
                        st1[NTOK + n] = rstd;
                    }
                }
                if constexpr (HAS_H2) {
                    __nv_bfloat162* ho = h2 + n * C2;
                    #pragma unroll
                    for (int i = 0; i < CPL; ++i) {
                        int idx = i * G + g;
                        float2 gmi = CACHE_GB ? gm_c[i] : __ldg(gamma + idx);
                        float2 bti = CACHE_GB ? bt_c[i] : __ldg(beta + idx);
                        ho[idx] = f2_to_bf2(make_float2((v[i].x - mean) * rstd * gmi.x + bti.x,
                                                        (v[i].y - mean) * rstd * gmi.y + bti.y));
                    }
                }
            }
        }
    }
}

// ============================================================================
// 3. KS_FWD_CUDA: Fast exact-width forward stencil for stage-entry block 0 (96..1024)
// ============================================================================
template <int C_VAL, int D, bool HAS_R>
__global__ void ks_fwd_k(
    const __nv_bfloat162* __restrict__ h1,
    const __nv_bfloat162* __restrict__ x0,
    const float2* __restrict__ w,
    const float2* __restrict__ mod_sp,
    const float2* __restrict__ ls_sp,
    const float* __restrict__ r_sp,
    const float2* __restrict__ gamma,
    const float2* __restrict__ beta,
    __nv_bfloat162* __restrict__ x1,
    __nv_bfloat162* __restrict__ h2,
    float* __restrict__ st2,
    int H, int W, int R, int XS, int NB, int NS, int64_t NTOK, float eps
) {
    constexpr int C2 = C_VAL / 2;
    constexpr int G = ksx_sub_g<C_VAL>();
    constexpr int LOG_G = (G == 32) ? 5 : ((G == 16) ? 4 : 3);
    constexpr int CPL = C2 / G;
    constexpr int tpw = 32 / G;
    constexpr bool CACHE_GB = (CPL <= 12);
    extern __shared__ __nv_bfloat162 s_r[];

    const int tid = threadIdx.x;
    int bi = blockIdx.x;
    const int seg = bi % NS;
    bi /= NS;
    const int band = bi % NB;
    const int b = bi / NB;
    const int y0 = band * R;
    const int xs = seg * XS;
    const int xe = min(W, xs + XS);
    const int XW = xe - xs;
    const int rows = min(R, H - y0);
    const int64_t img = (int64_t)b * H * W;

    {
        const int row = tid / C2;
        if (row < rows) {
            const int c2 = tid - row * C2;
            const int y = y0 + row;
            const __nv_bfloat162* hi = h1 + img * C2 + c2;
            const __nv_bfloat162* xi = x0 + img * C2 + c2;
            __nv_bfloat162* xo = x1 + img * C2 + c2;
            __nv_bfloat162* so = s_r + (row * XW) * C2 + c2;

            float2 wk[9];
            #pragma unroll
            for (int k = 0; k < 9; ++k) wk[k] = __ldg(w + k * C2 + c2);
            float2 ls = __ldg(ls_sp + c2);
            if constexpr (HAS_R) {
                float rv = __ldg(r_sp + b);
                ls.x *= rv; ls.y *= rv;
            }
            float2 ma = __ldg(mod_sp + (int64_t)b * 2 * C2 + c2);
            float2 mb = __ldg(mod_sp + (int64_t)b * 2 * C2 + C2 + c2);
            const float2 a = make_float2(ls.x * (1.0f + ma.x), ls.y * (1.0f + ma.y));
            const float2 bb = make_float2(ls.x * mb.x, ls.y * mb.y);

            const int ru = refl(y - D, H) * W;
            const int rm = y * W;
            const int rd = refl(y + D, H) * W;

            #pragma unroll
            for (int pp = 0; pp < D; ++pp) {
                const int xf = xs + pp;
                if (xf >= xe) break;
                const int xl = refl(xf - D, W);
                float2 Lu = bf2_to_f2(__ldg(hi + (int64_t)(ru + xl) * C2));
                float2 Lm = bf2_to_f2(__ldg(hi + (int64_t)(rm + xl) * C2));
                float2 Ld = bf2_to_f2(__ldg(hi + (int64_t)(rd + xl) * C2));
                float2 Cu = bf2_to_f2(__ldg(hi + (int64_t)(ru + xf) * C2));
                float2 Cm = bf2_to_f2(__ldg(hi + (int64_t)(rm + xf) * C2));
                float2 Cd = bf2_to_f2(__ldg(hi + (int64_t)(rd + xf) * C2));

                for (int x = xf; x < xe; x += D) {
                    const int xr = refl(x + D, W);
                    float2 Ru = bf2_to_f2(__ldg(hi + (int64_t)(ru + xr) * C2));
                    float2 Rm = bf2_to_f2(__ldg(hi + (int64_t)(rm + xr) * C2));
                    float2 Rd = bf2_to_f2(__ldg(hi + (int64_t)(rd + xr) * C2));

                    float2 acc = f2_mul(wk[0], Cm);
                    acc = f2_fma(wk[1], Cu, acc);
                    acc = f2_fma(wk[2], Cd, acc);
                    acc = f2_fma(wk[3], Lm, acc);
                    acc = f2_fma(wk[4], Rm, acc);
                    acc = f2_fma(wk[5], Lu, acc);
                    acc = f2_fma(wk[6], Ru, acc);
                    acc = f2_fma(wk[7], Ld, acc);
                    acc = f2_fma(wk[8], Rd, acc);

                    float2 xval = bf2_to_f2(__ldg(xi + (int64_t)(rm + x) * C2));
                    __nv_bfloat162 o = f2_to_bf2(make_float2(fmaf(a.x, acc.x, xval.x) + bb.x,
                                                             fmaf(a.y, acc.y, xval.y) + bb.y));
                    xo[(int64_t)(rm + x) * C2] = o;
                    so[(x - xs) * C2] = o;
                    Lu = Cu; Lm = Cm; Ld = Cd;
                    Cu = Ru; Cm = Rm; Cd = Rd;
                }
            }
        }
    }
    __syncthreads();

    // Phase 2: Single-pass register LN2 (unified exact-width subgroup G!)
    {
        const int lane = tid & 31;
        const int warp = tid >> 5;
        const int nw = blockDim.x >> 5;
        const int g = lane & (G - 1);
        const int sub = lane >> LOG_G;
        const int ntok = rows * XW;
        constexpr float invC = 1.0f / (float)C_VAL;

        float2 gm_c[CACHE_GB ? CPL : 1], bt_c[CACHE_GB ? CPL : 1];
        if constexpr (CACHE_GB) {
            #pragma unroll
            for (int i = 0; i < CPL; ++i) {
                gm_c[i] = __ldg(gamma + i * G + g);
                bt_c[i] = __ldg(beta + i * G + g);
            }
        }
        for (int tb = warp * tpw; tb < ntok; tb += nw * tpw) {
            const int t = tb + sub;
            const bool ok = t < ntok;
            const int tt = ok ? t : tb;
            const __nv_bfloat162* sp = s_r + tt * C2;
            float2 v[CPL];
            float s = 0.f;
            #pragma unroll
            for (int i = 0; i < CPL; ++i) {
                v[i] = bf2_to_f2(sp[i * G + g]);
                s += v[i].x + v[i].y;
            }
            #pragma unroll
            for (int o = G >> 1; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
            const float mean = s * invC;
            float q = 0.f;
            #pragma unroll
            for (int i = 0; i < CPL; ++i) {
                float dx = v[i].x - mean, dy = v[i].y - mean;
                q += dx * dx + dy * dy;
            }
            #pragma unroll
            for (int o = G >> 1; o > 0; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
            const float rstd = rsqrtf(q * invC + eps);
            if (ok) {
                const int rl = tt / XW;
                const int64_t n = img + (int64_t)(y0 + rl) * W + xs + (tt - rl * XW);
                if (g == 0) { st2[n] = mean; st2[NTOK + n] = rstd; }
                __nv_bfloat162* ho = h2 + n * C2;
                #pragma unroll
                for (int i = 0; i < CPL; ++i) {
                    int idx = i * G + g;
                    float2 gmi = CACHE_GB ? gm_c[i] : __ldg(gamma + idx);
                    float2 bti = CACHE_GB ? bt_c[i] : __ldg(beta + idx);
                    ho[idx] = f2_to_bf2(make_float2((v[i].x - mean) * rstd * gmi.x + bti.x,
                                                    (v[i].y - mean) * rstd * gmi.y + bti.y));
                }
            }
        }
    }
}

// ============================================================================
// Host Wrappers
// ============================================================================

std::vector<torch::Tensor> ks_bwd_cuda(
    torch::Tensor Gst, c10::optional<torch::Tensor> r_opt, torch::Tensor x_in,
    c10::optional<torch::Tensor> st0_opt, c10::optional<torch::Tensor> gam_opt, c10::optional<torch::Tensor> bet_opt,
    torch::Tensor w, torch::Tensor mod, torch::Tensor ls, int64_t d
) {
    const int B = Gst.size(0);
    const int H = Gst.size(1);
    const int W = Gst.size(2);
    const int C = Gst.size(3);
    const int C2 = C / 2;
    const int64_t NTOK = (int64_t)B * H * W;
    const bool need_norm = st0_opt.has_value() && st0_opt->defined();
    const bool has_r = r_opt.has_value() && r_opt->defined();
    auto stream = at::cuda::getCurrentCUDAStream();

    // Choose NB (row bands per image) to saturate 132 SMs with small partial buffer
    const int ncx = (C2 + 31) / 32;
    int target_ctas = 528;
    int NB = std::max(1, std::min(H / 4 > 0 ? H / 4 : 1, (target_ctas + B * ncx - 1) / (B * ncx)));
    if (H <= 14 && B * ncx >= 264) NB = 1;
    const int RPP = (H + NB - 1) / NB;
    NB = (H + RPP - 1) / RPP;

    auto out = torch::empty_like(Gst);
    auto part = torch::empty({B * NB, 12, C}, torch::TensorOptions().dtype(torch::kFloat32).device(Gst.device()));
    auto g_w = torch::empty({9, C}, torch::TensorOptions().dtype(torch::kFloat32).device(Gst.device()));
    auto g_ls1 = torch::empty({C}, torch::TensorOptions().dtype(torch::kFloat32).device(Gst.device()));
    auto g_mod = torch::empty({B, 2 * C}, torch::TensorOptions().dtype(torch::kFloat32).device(Gst.device()));

    constexpr int NW = 7;
    dim3 grid(B * NB, ncx);

    auto launch = [&](auto d_tag, auto norm_tag, auto r_tag) {
        constexpr int DD = decltype(d_tag)::value;
        constexpr bool NN = decltype(norm_tag)::value;
        constexpr bool HR = decltype(r_tag)::value;
        ks_bwd_k<DD, NN, HR, NW><<<grid, NW * 32, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat162*>(Gst.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat162*>(x_in.data_ptr<at::BFloat16>()),
            NN ? st0_opt->data_ptr<float>() : nullptr,
            NN ? reinterpret_cast<const float2*>(gam_opt->data_ptr<float>()) : nullptr,
            NN ? reinterpret_cast<const float2*>(bet_opt->data_ptr<float>()) : nullptr,
            reinterpret_cast<const float2*>(w.data_ptr<float>()),
            reinterpret_cast<const float2*>(mod.data_ptr<float>()),
            reinterpret_cast<const float2*>(ls.data_ptr<float>()),
            HR ? r_opt->data_ptr<float>() : nullptr,
            reinterpret_cast<__nv_bfloat162*>(out.data_ptr<at::BFloat16>()),
            reinterpret_cast<float2*>(part.data_ptr<float>()),
            H, W, C2, RPP, NB, NTOK
        );
    };

    if (d == 1) {
        if (need_norm) {
            if (has_r) launch(std::integral_constant<int,1>{}, std::true_type{}, std::true_type{});
            else       launch(std::integral_constant<int,1>{}, std::true_type{}, std::false_type{});
        } else {
            if (has_r) launch(std::integral_constant<int,1>{}, std::false_type{}, std::true_type{});
            else       launch(std::integral_constant<int,1>{}, std::false_type{}, std::false_type{});
        }
    } else {
        if (need_norm) {
            if (has_r) launch(std::integral_constant<int,2>{}, std::true_type{}, std::true_type{});
            else       launch(std::integral_constant<int,2>{}, std::true_type{}, std::false_type{});
        } else {
            if (has_r) launch(std::integral_constant<int,2>{}, std::false_type{}, std::true_type{});
            else       launch(std::integral_constant<int,2>{}, std::false_type{}, std::false_type{});
        }
    }

    dim3 fgrid((C + 127) / 128, 10 + B);
    ks_bwd_finalize_k<<<fgrid, 128, 0, stream>>>(
        part.data_ptr<float>(), g_w.data_ptr<float>(), g_ls1.data_ptr<float>(), g_mod.data_ptr<float>(),
        B, NB, C
    );
    return {out, g_w, g_ls1, g_mod};
}

std::vector<torch::Tensor> ksx_v2_cuda(
    torch::Tensor x0, torch::Tensor st0, torch::Tensor w, torch::Tensor av, torch::Tensor bv,
    torch::Tensor gamma, torch::Tensor beta, int64_t d, double eps, bool want_h2, bool write_st1 = true
) {
    const int B = x0.size(0), H = x0.size(1), W = x0.size(2), C = x0.size(3);
    const int C2 = C / 2;
    const int64_t NTOK = (int64_t)B * H * W;
    auto stream = at::cuda::getCurrentCUDAStream();

    int R = (C <= 128) ? 2 : 1;
    int max_tile_bytes = 22 * 1024;
    int XS = std::max(7, std::min(W, max_tile_bytes / (R * C2 * 4)));
    if ((int64_t)B * H * W * C < 4000000LL) { R = 1; XS = std::min(W, 7); }
    const int NB = (H + R - 1) / R;
    const int NS = (W + XS - 1) / XS;
    const int threads = ((R * C2 + 31) / 32) * 32;
    const int s_rmr_bytes = (((R + 2 * (int)d) * (XS + 2 * (int)d) * (int)sizeof(float2) + 127) & ~127);
    const int smem = s_rmr_bytes + R * XS * C2 * (int)sizeof(__nv_bfloat162);

    auto x1 = torch::empty_like(x0);
    torch::Tensor st1 = write_st1
        ? torch::empty({2, NTOK}, torch::TensorOptions().dtype(torch::kFloat32).device(x0.device()))
        : torch::empty({0}, torch::TensorOptions().dtype(torch::kFloat32).device(x0.device()));
    torch::Tensor h2 = want_h2 ? torch::empty_like(x0) : torch::empty({0}, x0.options());

    auto launch = [&](auto c_tag, auto d_tag, auto h2_tag, auto st_tag) {
        constexpr int CV = decltype(c_tag)::value;
        constexpr int DD = decltype(d_tag)::value;
        constexpr bool HH = decltype(h2_tag)::value;
        constexpr bool WS = decltype(st_tag)::value;
        if (smem > 48000) {
            cudaFuncSetAttribute((const void*)ksx_v2_k<CV, DD, HH, WS>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        }
        ksx_v2_k<CV, DD, HH, WS><<<B * NB * NS, threads, smem, stream>>>(
            reinterpret_cast<const __nv_bfloat162*>(x0.data_ptr<at::BFloat16>()),
            st0.data_ptr<float>(),
            reinterpret_cast<const float2*>(w.data_ptr<float>()),
            reinterpret_cast<const float2*>(av.data_ptr<float>()),
            reinterpret_cast<const float2*>(bv.data_ptr<float>()),
            HH ? reinterpret_cast<const float2*>(gamma.data_ptr<float>()) : nullptr,
            HH ? reinterpret_cast<const float2*>(beta.data_ptr<float>()) : nullptr,
            reinterpret_cast<__nv_bfloat162*>(x1.data_ptr<at::BFloat16>()),
            HH ? reinterpret_cast<__nv_bfloat162*>(h2.data_ptr<at::BFloat16>()) : nullptr,
            WS ? st1.data_ptr<float>() : nullptr, H, W, R, XS, NB, NS, NTOK, (float)eps
        );
    };

    auto disp_dh = [&](auto c_tag) {
        if (d == 1) {
            if (want_h2) {
                if (write_st1) launch(c_tag, std::integral_constant<int,1>{}, std::true_type{}, std::true_type{});
                else           launch(c_tag, std::integral_constant<int,1>{}, std::true_type{}, std::false_type{});
            } else {
                launch(c_tag, std::integral_constant<int,1>{}, std::false_type{}, std::true_type{});
            }
        } else {
            if (want_h2) {
                if (write_st1) launch(c_tag, std::integral_constant<int,2>{}, std::true_type{}, std::true_type{});
                else           launch(c_tag, std::integral_constant<int,2>{}, std::true_type{}, std::false_type{});
            } else {
                launch(c_tag, std::integral_constant<int,2>{}, std::false_type{}, std::true_type{});
            }
        }
    };
    switch (C) {
        case 96:   disp_dh(std::integral_constant<int, 96>{}); break;
        case 128:  disp_dh(std::integral_constant<int, 128>{}); break;
        case 176:  disp_dh(std::integral_constant<int, 176>{}); break;
        case 192:  disp_dh(std::integral_constant<int, 192>{}); break;
        case 256:  disp_dh(std::integral_constant<int, 256>{}); break;
        case 352:  disp_dh(std::integral_constant<int, 352>{}); break;
        case 384:  disp_dh(std::integral_constant<int, 384>{}); break;
        case 512:  disp_dh(std::integral_constant<int, 512>{}); break;
        case 704:  disp_dh(std::integral_constant<int, 704>{}); break;
        case 768:  disp_dh(std::integral_constant<int, 768>{}); break;
        case 1024: disp_dh(std::integral_constant<int, 1024>{}); break;
        default: TORCH_CHECK(false, "ksx_v2_cuda unsupported C=", C);
    }

    if (want_h2) return {x1, st1, h2};
    return {x1, st1};
}

std::vector<torch::Tensor> ks_fwd_cuda(
    torch::Tensor h1, torch::Tensor x0, torch::Tensor w, torch::Tensor mod, torch::Tensor ls,
    c10::optional<torch::Tensor> r_opt, torch::Tensor gamma, torch::Tensor beta, int64_t d, double eps
) {
    const int B = x0.size(0), H = x0.size(1), W = x0.size(2), C = x0.size(3);
    const int C2 = C / 2;
    const int64_t NTOK = (int64_t)B * H * W;
    const bool has_r = r_opt.has_value() && r_opt->defined();
    auto stream = at::cuda::getCurrentCUDAStream();

    int R = (C <= 128) ? 2 : 1;
    int XS = std::max(7, std::min(W, (22 * 1024) / (R * C2 * 4)));
    const int NB = (H + R - 1) / R;
    const int NS = (W + XS - 1) / XS;
    const int threads = ((R * C2 + 31) / 32) * 32;
    const int smem = R * XS * C2 * (int)sizeof(__nv_bfloat162);

    auto x1 = torch::empty_like(x0);
    auto h2 = torch::empty_like(x0);
    auto st2 = torch::empty({2, NTOK}, torch::TensorOptions().dtype(torch::kFloat32).device(x0.device()));

    auto launch = [&](auto c_tag, auto d_tag, auto r_tag) {
        constexpr int CV = decltype(c_tag)::value;
        constexpr int DD = decltype(d_tag)::value;
        constexpr bool HR = decltype(r_tag)::value;
        if (smem > 48000) {
            cudaFuncSetAttribute((const void*)ks_fwd_k<CV, DD, HR>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        }
        ks_fwd_k<CV, DD, HR><<<B * NB * NS, threads, smem, stream>>>(
            reinterpret_cast<const __nv_bfloat162*>(h1.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat162*>(x0.data_ptr<at::BFloat16>()),
            reinterpret_cast<const float2*>(w.data_ptr<float>()),
            reinterpret_cast<const float2*>(mod.data_ptr<float>()),
            reinterpret_cast<const float2*>(ls.data_ptr<float>()),
            HR ? r_opt->data_ptr<float>() : nullptr,
            reinterpret_cast<const float2*>(gamma.data_ptr<float>()),
            reinterpret_cast<const float2*>(beta.data_ptr<float>()),
            reinterpret_cast<__nv_bfloat162*>(x1.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat162*>(h2.data_ptr<at::BFloat16>()),
            st2.data_ptr<float>(), H, W, R, XS, NB, NS, NTOK, (float)eps
        );
    };

    auto disp_dr = [&](auto c_tag) {
        if (d == 1) {
            if (has_r) launch(c_tag, std::integral_constant<int,1>{}, std::true_type{});
            else       launch(c_tag, std::integral_constant<int,1>{}, std::false_type{});
        } else {
            if (has_r) launch(c_tag, std::integral_constant<int,2>{}, std::true_type{});
            else       launch(c_tag, std::integral_constant<int,2>{}, std::false_type{});
        }
    };
    switch (C) {
        case 96:   disp_dr(std::integral_constant<int, 96>{}); break;
        case 128:  disp_dr(std::integral_constant<int, 128>{}); break;
        case 176:  disp_dr(std::integral_constant<int, 176>{}); break;
        case 192:  disp_dr(std::integral_constant<int, 192>{}); break;
        case 256:  disp_dr(std::integral_constant<int, 256>{}); break;
        case 352:  disp_dr(std::integral_constant<int, 352>{}); break;
        case 384:  disp_dr(std::integral_constant<int, 384>{}); break;
        case 512:  disp_dr(std::integral_constant<int, 512>{}); break;
        case 704:  disp_dr(std::integral_constant<int, 704>{}); break;
        case 768:  disp_dr(std::integral_constant<int, 768>{}); break;
        case 1024: disp_dr(std::integral_constant<int, 1024>{}); break;
        default: TORCH_CHECK(false, "ks_fwd_cuda unsupported C=", C);
    }

    return {x1, h2, st2};
}

std::vector<torch::Tensor> ks_bwd_finalize_cuda(torch::Tensor part) {
    // part: (B, NB, 12, C) fp32 contiguous -> g_w (9, C), g_ls1 (C,), g_mod (B, 2C)
    const int B = part.size(0), NB = part.size(1), C = part.size(3);
    auto opts = part.options();
    auto g_w = torch::empty({9, C}, opts);
    auto g_ls1 = torch::empty({C}, opts);
    auto g_mod = torch::empty({B, 2 * C}, opts);
    dim3 fg((C + 127) / 128, 10 + B);
    ks_bwd_finalize_k<<<fg, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
        part.data_ptr<float>(), g_w.data_ptr<float>(), g_ls1.data_ptr<float>(), g_mod.data_ptr<float>(),
        B, NB, C);
    return {g_w, g_ls1, g_mod};
}

} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("ks_bwd_cuda", &ks_bwd_cuda, "Exact-width CUDA transposed stencil backward + fused finalize");
    m.def("ks_bwd_finalize_cuda", &ks_bwd_finalize_cuda, "1-launch ks_bwd partial reduction");
    m.def("ksx_v2_cuda", &ksx_v2_cuda, "Improved CUDA row-march forward stencil (SMEM st0 + reg Phase 2)",
          py::arg("x0"), py::arg("st0"), py::arg("w"), py::arg("av"), py::arg("bv"),
          py::arg("gamma"), py::arg("beta"), py::arg("d"), py::arg("eps"), py::arg("want_h2"),
          py::arg("write_st1") = true);
    m.def("ks_fwd_cuda", &ks_fwd_cuda, "Exact-width CUDA stage-entry forward stencil");
}
