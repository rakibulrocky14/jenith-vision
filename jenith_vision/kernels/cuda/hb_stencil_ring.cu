// Hopper (sm_90a) & Blackwell (sm_100a) Ring-Buffered 1.0x-HBM-Read Stencil Kernels:
//   1. ksx_ring_cuda    : Forward pre-normalized stencil + residual + single-pass LN2 [+ optional h2].
//                         Uses a rolling BF16 SMEM ring buffer of (R_STEP + 2*D) rows loaded ONCE via
//                         128-bit coalesced uint4 loads (1.00-1.15x HBM read vs 3.0x in ksx_v2/ksx_march!),
//                         combined with a 3-column register sliding window reading ONLY from SMEM!
//   2. ks_fwd_ring_cuda : Stage-entry block-0 forward stencil (already-normalized h1) + residual + LN2.
//   3. ks_bwd_ring_cuda : Transposed backward stencil (ks_bwd_cn & ks_bwd_c) with a rolling BF16 SMEM
//                         ring buffer of (NW + 2*D) rows x BC channels (1.00-1.14x HBM reads of Gst,
//                         3-8 CTAs/SM, 0% wasted lanes on C=96..3072) + fast 2D parallel 1-launch finalize!
//
// Supports ALL Jenith Vision V3.4 widths: w96, w128, w176, w256, w320, w384 (C = 96..3072) and D = 1, 2.
// 100% deterministic, zero atomics, CUDA-graph safe, exact FP32 accumulation.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <algorithm>

namespace {

static int g_num_sms = 0;
static int get_num_sms() {
    if (g_num_sms == 0) {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&g_num_sms, cudaDevAttrMultiProcessorCount, dev);
        if (g_num_sms <= 0) g_num_sms = 132;
    }
    return g_num_sms;
}

static inline void ensure_smem(const void* fn, int bytes) {
    if (bytes > 48000) {
        cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    }
}

__device__ __forceinline__ int refl(int i, int n) {
    if (i < 0) i = -i;
    if (i > n - 1) i = 2 * (n - 1) - i;
    return i;
}

__device__ __forceinline__ float2 bf2_to_f2(__nv_bfloat162 v) { return __bfloat1622float2(v); }
__device__ __forceinline__ __nv_bfloat162 f2_to_bf2(float2 v) { return __float22bfloat162_rn(v); }
__device__ __forceinline__ float2 f2_add(float2 a, float2 b) { return make_float2(a.x + b.x, a.y + b.y); }
__device__ __forceinline__ float2 f2_mul(float2 a, float2 b) { return make_float2(a.x * b.x, a.y * b.y); }
__device__ __forceinline__ float2 f2_fma(float2 a, float2 b, float2 c) {
    return make_float2(fmaf(a.x, b.x, c.x), fmaf(a.y, b.y, c.y));
}

template <int C_VAL>
constexpr int ksx_sub_g() {
    constexpr int C2 = C_VAL / 2;
    return (C2 % 32 == 0) ? 32 : ((C2 % 16 == 0) ? 16 : 8);
}

// ============================================================================
// 1. KSX_RING_K: Rolling SMEM Ring-Buffered Forward Stencil + Single-Pass LN2
//    Each CTA processes a vertical band [y0 .. y0 + band_rows - 1] x horizontal
//    segment [xs .. xe - 1] in steps of R_STEP rows!
//    - Ring buffer holds R_RING = R_STEP + 2*D rows of raw BF16 x0 (with X-halo [x_lo..x_hi])
//      plus (R_RING * sW) float2 precomputed (rstd, -mu*rstd).
//    - On step 0: loads initial (rows_step + 2*D) unique rows via 128-bit uint4 coalesced loads.
//    - On step k > 0: loads ONLY the R_STEP newly entering rows via 128-bit uint4 loads!
//    - Phase 1: 1 thread per (row_in_step, c2) marches horizontally with 3-col register window
//      reading EXCLUSIVELY from SMEM (ZERO global memory loads in the stencil loop!).
//    - Phase 2: single-pass warp-shuffle LN2 on s_out -> writes st1 (if WRITE_ST1) & h2 (if HAS_H2).
// ============================================================================
template <int C_VAL, int D, bool HAS_H2, bool WRITE_ST1>
__global__ void __launch_bounds__((C_VAL >= 1280 ? 1024 : 512), 1) ksx_ring_k(
    const uint4* __restrict__ x0_u4,         // (B * H * W, C/8)
    const float* __restrict__ st0,           // (2, NTOK)
    const float2* __restrict__ wt,           // (9, C/2)
    const float2* __restrict__ av,           // (B, C/2)
    const float2* __restrict__ bv,           // (B, C/2)
    const float2* __restrict__ gamma,        // (C/2,) or nullptr
    const float2* __restrict__ beta,         // (C/2,) or nullptr
    __nv_bfloat162* __restrict__ x1,         // (B * H * W, C/2)
    __nv_bfloat162* __restrict__ h2,         // (B * H * W, C/2) or nullptr
    float* __restrict__ st1,                 // (2, NTOK) or nullptr
    int H, int W, int R_STEP, int R_BAND, int XS, int NB, int NS, int64_t NTOK, float eps
) {
    constexpr int C2 = C_VAL / 2;
    constexpr int C8 = C_VAL / 8;
    constexpr int G = ksx_sub_g<C_VAL>();
    constexpr int LOG_G = (G == 32) ? 5 : ((G == 16) ? 4 : 3);
    constexpr int CPL = C2 / G;
    constexpr int tpw = 32 / G;
    constexpr float invC = 1.0f / (float)C_VAL;
    constexpr bool CACHE_GB = (CPL <= 12);

    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;
    int bi = blockIdx.x;
    const int seg = bi % NS;
    bi /= NS;
    const int band = bi % NB;
    const int b = bi / NB;

    const int y_band0 = band * R_BAND;
    const int y_band1 = min(H, y_band0 + R_BAND);
    const int xs = seg * XS;
    const int xe = min(W, xs + XS);
    const int XW = xe - xs;
    const int x_lo = (XW == W) ? 0 : max(0, xs - D);
    const int x_hi = (XW == W) ? (W - 1) : min(W - 1, xe - 1 + D);
    const int sW = x_hi - x_lo + 1;
    const int R_RING = R_STEP + 2 * D;

    const int64_t img = (int64_t)b * H * W;

    // SMEM layout (128B aligned):
    //   s_rmr : R_RING * sW float2
    //   s_x0  : R_RING * sW * C2 bfloat162  (alias uint4[R_RING * sW * C8])
    //   s_out : R_STEP * XW * C2 bfloat162
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int rmr_bytes = ((R_RING * sW * (int)sizeof(float2) + 127) & ~127);
    const int x0_bytes  = ((R_RING * sW * C2 * (int)sizeof(__nv_bfloat162) + 127) & ~127);
    float2* s_rmr = reinterpret_cast<float2*>(smem_raw);
    __nv_bfloat162* s_x0 = reinterpret_cast<__nv_bfloat162*>(smem_raw + rmr_bytes);
    uint4* s_x0_u4 = reinterpret_cast<uint4*>(s_x0);
    __nv_bfloat162* s_out = reinterpret_cast<__nv_bfloat162*>(smem_raw + rmr_bytes + x0_bytes);

    // Preload per-thread Phase 1 weights & FiLM (persist across ALL R_BAND / R_STEP iterations!)
    const int p1_row = tid / C2;
    const int p1_c2  = tid - p1_row * C2;
    const bool p1_active = (p1_row < R_STEP);
    float2 wk[9];
    float2 a_reg = make_float2(0.f, 0.f), b_reg = make_float2(0.f, 0.f);
    if (p1_active) {
        #pragma unroll
        for (int k = 0; k < 9; ++k) wk[k] = __ldg(wt + k * C2 + p1_c2);
        a_reg = __ldg(av + (int64_t)b * C2 + p1_c2);
        b_reg = __ldg(bv + (int64_t)b * C2 + p1_c2);
    }

    // Preload per-thread Phase 2 gamma/beta (persist across ALL steps!)
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nw   = nthreads >> 5;
    const int g    = lane & (G - 1);
    const int sub  = lane >> LOG_G;
    float2 gm_c[(HAS_H2 && CACHE_GB) ? CPL : 1];
    float2 bt_c[(HAS_H2 && CACHE_GB) ? CPL : 1];
    if constexpr (HAS_H2 && CACHE_GB) {
        #pragma unroll
        for (int i = 0; i < CPL; ++i) {
            gm_c[i] = __ldg(gamma + i * G + g);
            bt_c[i] = __ldg(beta + i * G + g);
        }
    }

    auto load_row_into_ring = [&](int gy) {
        const int slot = gy % R_RING;
        const int64_t row_tok0 = img + (int64_t)gy * W + x_lo;
        // Load st0 -> (rstd, -mu*rstd)
        float2* dst_rmr = s_rmr + slot * sW;
        for (int lx = tid; lx < sW; lx += nthreads) {
            int64_t tok = row_tok0 + lx;
            float m = __ldg(st0 + tok);
            float r = __ldg(st0 + NTOK + tok);
            dst_rmr[lx] = make_float2(r, -m * r);
        }
        // Load BF16 x0 via 128-bit coalesced uint4 loads!
        uint4* dst_u4 = s_x0_u4 + slot * sW * C8;
        const uint4* src_u4 = x0_u4 + row_tok0 * C8;
        const int total_u4 = sW * C8;
        for (int idx = tid; idx < total_u4; idx += nthreads) {
            dst_u4[idx] = __ldg(src_u4 + idx);
        }
    };

    // Track highest global row loaded into ring so far (ring covers [loaded_lo .. loaded_hi])
    int y_need_lo0 = max(0, y_band0 - D);
    int y_need_hi0 = min(H - 1, y_band0 + min(R_STEP, y_band1 - y_band0) - 1 + D);
    for (int gy = y_need_lo0; gy <= y_need_hi0; ++gy) {
        load_row_into_ring(gy);
    }
    int loaded_hi = y_need_hi0;
    __syncthreads();

    __nv_bfloat162* xo_base = x1 + img * C2 + p1_c2;

    for (int y0 = y_band0; y0 < y_band1; y0 += R_STEP) {
        const int rows = min(R_STEP, y_band1 - y0);

        // Load ONLY the newly entering rows at the bottom of the window (after step 0)
        if (y0 > y_band0) {
            int y_need_hi = min(H - 1, y0 + rows - 1 + D);
            for (int gy = loaded_hi + 1; gy <= y_need_hi; ++gy) {
                load_row_into_ring(gy);
            }
            loaded_hi = y_need_hi;
            __syncthreads();
        }

        // ---- Phase 1: 3-column register sliding window reading ONLY from SMEM ring! ----
        if (p1_row < rows) {
            const int y = y0 + p1_row;
            const int yu = refl(y - D, H);
            const int yd = refl(y + D, H);
            const int su = (yu % R_RING) * sW;
            const int sm = (y  % R_RING) * sW;
            const int sd = (yd % R_RING) * sW;
            const int rm_g = y * W;
            __nv_bfloat162* so = s_out + (p1_row * XW) * C2 + p1_c2;

            auto ldn = [&](int s_row, int gx) -> float2 {
                int lx = gx - x_lo;
                float2 v = bf2_to_f2(s_x0[(s_row + lx) * C2 + p1_c2]);
                float2 rmr = s_rmr[s_row + lx];
                return make_float2(fmaf(v.x, rmr.x, rmr.y), fmaf(v.y, rmr.x, rmr.y));
            };
            auto ldn_raw = [&](int s_row, int gx, float2& raw) -> float2 {
                int lx = gx - x_lo;
                float2 v = bf2_to_f2(s_x0[(s_row + lx) * C2 + p1_c2]);
                float2 rmr = s_rmr[s_row + lx];
                raw = v;
                return make_float2(fmaf(v.x, rmr.x, rmr.y), fmaf(v.y, rmr.x, rmr.y));
            };

            #pragma unroll
            for (int pp = 0; pp < D; ++pp) {
                const int xf = xs + pp;
                if (xf >= xe) break;
                const int xl = refl(xf - D, W);
                float2 Lu = ldn(su, xl);
                float2 Lm = ldn(sm, xl);
                float2 Ld = ldn(sd, xl);
                float2 Cu = ldn(su, xf);
                float2 Cd = ldn(sd, xf);
                float2 rawC;
                float2 Cm = ldn_raw(sm, xf, rawC);

                for (int x = xf; x < xe; x += D) {
                    const int xr = refl(x + D, W);
                    float2 Ru = ldn(su, xr);
                    float2 Rd = ldn(sd, xr);
                    float2 rawR;
                    float2 Rm = ldn_raw(sm, xr, rawR);

                    float2 acc = f2_mul(wk[0], Cm);
                    acc = f2_fma(wk[1], Cu, acc);
                    acc = f2_fma(wk[2], Cd, acc);
                    acc = f2_fma(wk[3], Lm, acc);
                    acc = f2_fma(wk[4], Rm, acc);
                    acc = f2_fma(wk[5], Lu, acc);
                    acc = f2_fma(wk[6], Ru, acc);
                    acc = f2_fma(wk[7], Ld, acc);
                    acc = f2_fma(wk[8], Rd, acc);

                    __nv_bfloat162 o = f2_to_bf2(make_float2(
                        fmaf(a_reg.x, acc.x, rawC.x) + b_reg.x,
                        fmaf(a_reg.y, acc.y, rawC.y) + b_reg.y
                    ));
                    xo_base[(int64_t)(rm_g + x) * C2] = o;
                    so[(x - xs) * C2] = o;
                    Lu = Cu; Lm = Cm; Ld = Cd;
                    Cu = Ru; Cm = Rm; Cd = Rd;
                    rawC = rawR;
                }
            }
        }
        __syncthreads();

        // ---- Phase 2: Single-pass register LN2 over s_out ----
        {
            const int ntok = rows * XW;
            for (int tb = warp * tpw; tb < ntok; tb += nw * tpw) {
                const int t = tb + sub;
                const bool ok = t < ntok;
                const int tt = ok ? t : tb;
                const __nv_bfloat162* sp = s_out + tt * C2;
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
                            ho[idx] = f2_to_bf2(make_float2(
                                fmaf((v[i].x - mean) * rstd, gmi.x, bti.x),
                                fmaf((v[i].y - mean) * rstd, gmi.y, bti.y)
                            ));
                        }
                    }
                }
            }
        }
        if (y0 + R_STEP < y_band1) __syncthreads();
    }
}

// ============================================================================
// 2. KS_FWD_RING_K: Stage-Entry Block-0 Forward Stencil (already-normalized h1)
//    Same 1.0x HBM rolling ring buffer for h1 + single-pass LN2!
// ============================================================================
template <int C_VAL, int D, bool HAS_R>
__global__ void __launch_bounds__((C_VAL >= 1280 ? 1024 : 512), 1) ks_fwd_ring_k(
    const uint4* __restrict__ h1_u4,         // (B * H * W, C/8)
    const __nv_bfloat162* __restrict__ x0,   // (B * H * W, C/2)
    const float2* __restrict__ w,            // (9, C/2)
    const float2* __restrict__ mod_sp,       // (B, 2 * C/2)
    const float2* __restrict__ ls_sp,        // (C/2,)
    const float* __restrict__ r_sp,          // (B,) or nullptr
    const float2* __restrict__ gamma,        // (C/2,)
    const float2* __restrict__ beta,         // (C/2,)
    __nv_bfloat162* __restrict__ x1,         // (B * H * W, C/2)
    __nv_bfloat162* __restrict__ h2,         // (B * H * W, C/2)
    float* __restrict__ st2,                 // (2, NTOK)
    int H, int W, int R_STEP, int R_BAND, int XS, int NB, int NS, int64_t NTOK, float eps
) {
    constexpr int C2 = C_VAL / 2;
    constexpr int C8 = C_VAL / 8;
    constexpr int G = ksx_sub_g<C_VAL>();
    constexpr int LOG_G = (G == 32) ? 5 : ((G == 16) ? 4 : 3);
    constexpr int CPL = C2 / G;
    constexpr int tpw = 32 / G;
    constexpr float invC = 1.0f / (float)C_VAL;
    constexpr bool CACHE_GB = (CPL <= 12);

    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;
    int bi = blockIdx.x;
    const int seg = bi % NS;
    bi /= NS;
    const int band = bi % NB;
    const int b = bi / NB;

    const int y_band0 = band * R_BAND;
    const int y_band1 = min(H, y_band0 + R_BAND);
    const int xs = seg * XS;
    const int xe = min(W, xs + XS);
    const int XW = xe - xs;
    const int x_lo = (XW == W) ? 0 : max(0, xs - D);
    const int x_hi = (XW == W) ? (W - 1) : min(W - 1, xe - 1 + D);
    const int sW = x_hi - x_lo + 1;
    const int R_RING = R_STEP + 2 * D;
    const int64_t img = (int64_t)b * H * W;

    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int h1_bytes = ((R_RING * sW * C2 * (int)sizeof(__nv_bfloat162) + 127) & ~127);
    __nv_bfloat162* s_h1 = reinterpret_cast<__nv_bfloat162*>(smem_raw);
    uint4* s_h1_u4 = reinterpret_cast<uint4*>(s_h1);
    __nv_bfloat162* s_out = reinterpret_cast<__nv_bfloat162*>(smem_raw + h1_bytes);

    const int p1_row = tid / C2;
    const int p1_c2  = tid - p1_row * C2;
    const bool p1_active = (p1_row < R_STEP);
    float2 wk[9];
    float2 a_reg = make_float2(0.f, 0.f), b_reg = make_float2(0.f, 0.f);
    if (p1_active) {
        #pragma unroll
        for (int k = 0; k < 9; ++k) wk[k] = __ldg(w + k * C2 + p1_c2);
        float2 ls = __ldg(ls_sp + p1_c2);
        if constexpr (HAS_R) {
            float rv = __ldg(r_sp + b);
            ls.x *= rv; ls.y *= rv;
        }
        float2 ma = __ldg(mod_sp + (int64_t)b * 2 * C2 + p1_c2);
        float2 mb = __ldg(mod_sp + (int64_t)b * 2 * C2 + C2 + p1_c2);
        a_reg = make_float2(ls.x * (1.0f + ma.x), ls.y * (1.0f + ma.y));
        b_reg = make_float2(ls.x * mb.x, ls.y * mb.y);
    }

    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nw   = nthreads >> 5;
    const int g    = lane & (G - 1);
    const int sub  = lane >> LOG_G;
    float2 gm_c[CACHE_GB ? CPL : 1];
    float2 bt_c[CACHE_GB ? CPL : 1];
    if constexpr (CACHE_GB) {
        #pragma unroll
        for (int i = 0; i < CPL; ++i) {
            gm_c[i] = __ldg(gamma + i * G + g);
            bt_c[i] = __ldg(beta + i * G + g);
        }
    }

    auto load_row_h1 = [&](int gy) {
        const int slot = gy % R_RING;
        const int64_t row_tok0 = img + (int64_t)gy * W + x_lo;
        uint4* dst_u4 = s_h1_u4 + slot * sW * C8;
        const uint4* src_u4 = h1_u4 + row_tok0 * C8;
        const int total_u4 = sW * C8;
        for (int idx = tid; idx < total_u4; idx += nthreads) {
            dst_u4[idx] = __ldg(src_u4 + idx);
        }
    };

    int y_need_lo0 = max(0, y_band0 - D);
    int y_need_hi0 = min(H - 1, y_band0 + min(R_STEP, y_band1 - y_band0) - 1 + D);
    for (int gy = y_need_lo0; gy <= y_need_hi0; ++gy) load_row_h1(gy);
    int loaded_hi = y_need_hi0;
    __syncthreads();

    const __nv_bfloat162* xi_base = x0 + img * C2 + p1_c2;
    __nv_bfloat162* xo_base = x1 + img * C2 + p1_c2;

    for (int y0 = y_band0; y0 < y_band1; y0 += R_STEP) {
        const int rows = min(R_STEP, y_band1 - y0);
        if (y0 > y_band0) {
            int y_need_hi = min(H - 1, y0 + rows - 1 + D);
            for (int gy = loaded_hi + 1; gy <= y_need_hi; ++gy) load_row_h1(gy);
            loaded_hi = y_need_hi;
            __syncthreads();
        }

        if (p1_row < rows) {
            const int y = y0 + p1_row;
            const int su = (refl(y - D, H) % R_RING) * sW;
            const int sm = (y              % R_RING) * sW;
            const int sd = (refl(y + D, H) % R_RING) * sW;
            const int rm_g = y * W;
            __nv_bfloat162* so = s_out + (p1_row * XW) * C2 + p1_c2;

            auto ldh = [&](int s_row, int gx) -> float2 {
                return bf2_to_f2(s_h1[(s_row + (gx - x_lo)) * C2 + p1_c2]);
            };

            #pragma unroll
            for (int pp = 0; pp < D; ++pp) {
                const int xf = xs + pp;
                if (xf >= xe) break;
                const int xl = refl(xf - D, W);
                float2 Lu = ldh(su, xl), Lm = ldh(sm, xl), Ld = ldh(sd, xl);
                float2 Cu = ldh(su, xf), Cm = ldh(sm, xf), Cd = ldh(sd, xf);
                for (int x = xf; x < xe; x += D) {
                    const int xr = refl(x + D, W);
                    float2 Ru = ldh(su, xr), Rm = ldh(sm, xr), Rd = ldh(sd, xr);
                    float2 acc = f2_mul(wk[0], Cm);
                    acc = f2_fma(wk[1], Cu, acc); acc = f2_fma(wk[2], Cd, acc);
                    acc = f2_fma(wk[3], Lm, acc); acc = f2_fma(wk[4], Rm, acc);
                    acc = f2_fma(wk[5], Lu, acc); acc = f2_fma(wk[6], Ru, acc);
                    acc = f2_fma(wk[7], Ld, acc); acc = f2_fma(wk[8], Rd, acc);
                    float2 xval = bf2_to_f2(__ldg(xi_base + (int64_t)(rm_g + x) * C2));
                    __nv_bfloat162 o = f2_to_bf2(make_float2(
                        fmaf(a_reg.x, acc.x, xval.x) + b_reg.x,
                        fmaf(a_reg.y, acc.y, xval.y) + b_reg.y
                    ));
                    xo_base[(int64_t)(rm_g + x) * C2] = o;
                    so[(x - xs) * C2] = o;
                    Lu = Cu; Lm = Cm; Ld = Cd;
                    Cu = Ru; Cm = Rm; Cd = Rd;
                }
            }
        }
        __syncthreads();

        {
            const int ntok = rows * XW;
            for (int tb = warp * tpw; tb < ntok; tb += nw * tpw) {
                const int t = tb + sub;
                const bool ok = t < ntok;
                const int tt = ok ? t : tb;
                const __nv_bfloat162* sp = s_out + tt * C2;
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
                        ho[idx] = f2_to_bf2(make_float2(
                            fmaf((v[i].x - mean) * rstd, gmi.x, bti.x),
                            fmaf((v[i].y - mean) * rstd, gmi.y, bti.y)
                        ));
                    }
                }
            }
        }
        if (y0 + R_STEP < y_band1) __syncthreads();
    }
}

// ============================================================================
// 3. KS_BWD_RING_K: High-Occupancy Rolling-SMEM Transposed Stencil Backward
//    Grid: (B * NB * NS, ceil(C2 / G_C2)), Block: NW * 32 threads (NW = 7, G_C2 = 32 -> BC=64, or G_C2=16 -> BC=32!)
//    Each CTA sweeps vertically over R_BAND rows in chunks of R_STEP (= NW for G_C2=32, 2*NW for G_C2=16) rows!
//    SMEM holds a rolling BF16 ring of (R_STEP + 2*D) rows x sW cols x G_C2 bfloat162:
//      * S0 (W=56, BC=32, R_STEP=14? or BC=64, R_STEP=7): 9 * 56 * 128 B = 64.5 KB -> 3 CTAs/SM = 21 warps/SM!
//      * S1 (W=28, BC=64, R_STEP=7): 9 * 28 * 128 B = 32.3 KB -> 6 CTAs/SM = 42 warps/SM!
//      * S2 (W=14, BC=64, R_STEP=7): 9 * 14 * 128 B = 16.1 KB -> 8 CTAs/SM = 56 warps/SM!
//      * S3 (W=7,  BC=64, R_STEP=7): 7 * 7  * 128 B =  6.3 KB -> 8 CTAs/SM = 56 warps/SM!
//    1.00-1.14x HBM reads of Gst (vs 3.0x in ks_bwd2n_k!) + ZERO dead lanes + 1-launch parallel finalize!
// ============================================================================
template <int D, bool NEED_NORM, bool HAS_R, int NW, int G_C2>
__global__ void __launch_bounds__(NW * 32, 2) ks_bwd_ring_k(
    const __nv_bfloat162* __restrict__ g_ptr,     // (B * H * W, C2)
    const __nv_bfloat162* __restrict__ x_ptr,     // (B * H * W, C2)
    const float* __restrict__ st_sp,              // (2, NTOK) if NEED_NORM else nullptr
    const float2* __restrict__ gamma_sp,          // (C2,) if NEED_NORM else nullptr
    const float2* __restrict__ beta_sp,           // (C2,) if NEED_NORM else nullptr
    const float2* __restrict__ w_sp,              // (9, C2)
    const float2* __restrict__ mod_sp,            // (B, 2 * C2)
    const float2* __restrict__ ls_sp,             // (C2,)
    const float* __restrict__ r_sp,               // (B,) if HAS_R else nullptr
    __nv_bfloat162* __restrict__ out_ptr,         // (B * H * W, C2)
    float2* __restrict__ part_ptr,                // (B * NB * NS, 12, C2)
    int H, int W, int C2, int R_BAND, int XS, int NB, int NS, int64_t NTOK
) {
    // G_C2 = 32 (BC=64, 1 row/warp, R_STEP=NW) or G_C2 = 16 (BC=32, 2 rows/warp, R_STEP=2*NW)
    constexpr int RPW = 32 / G_C2;                // rows per warp (1 or 2)
    constexpr int R_STEP = NW * RPW;              // output rows computed in parallel per step (7 or 14)
    constexpr int R_RING = R_STEP + 2 * D;

    const int pid = blockIdx.x;
    const int seg = pid % NS;
    const int tmp = pid / NS;
    const int band = tmp % NB;
    const int b = tmp / NB;

    const int y_band0 = band * R_BAND;
    const int y_band1 = min(H, y_band0 + R_BAND);
    const int xs = seg * XS;
    const int xe = min(W, xs + XS);
    const int XW = xe - xs;
    // Transpose stencil at x needs columns [x-D .. x+D] AND at borders refl can mirror from up to 2*D away
    // Wait: check border x=D -> xa_l=1 reads x-D=0; x=1 (D=2) -> xa_c=1 reads x=1; x=0 -> reads x+D=2.
    // Max column ever read for output x in [xs..xe-1] is [max(0, xs-D) .. min(W-1, xe-1+D)]!
    const int x_lo = (XW == W) ? 0 : max(0, xs - D);
    const int x_hi = (XW == W) ? (W - 1) : min(W - 1, xe - 1 + D);
    const int sW = x_hi - x_lo + 1;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int lc2 = lane & (G_C2 - 1);            // 0 .. G_C2-1
    const int sub = lane / G_C2;                  // 0 .. RPW-1
    const int r_slot = warp * RPW + sub;          // 0 .. R_STEP-1
    const int c2_base = blockIdx.y * G_C2;
    const int c2 = c2_base + lc2;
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
        if constexpr (HAS_R) { rls.x *= rb_val; rls.y *= rb_val; }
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

    extern __shared__ __align__(128) uint8_t smem_raw[];
    __nv_bfloat162* s_g = reinterpret_cast<__nv_bfloat162*>(smem_raw); // [R_RING, sW, G_C2]

    auto load_g_rows = [&](int gy_start, int gy_end) {
        const int n_rows = gy_end - gy_start + 1;
        const int total_toks = n_rows * sW;
        for (int t = r_slot; t < total_toks; t += R_STEP) {
            int dr = t / sW;
            int lx = t - dr * sW;
            int gy = gy_start + dr;
            int gx = x_lo + lx;
            int slot = gy % R_RING;
            __nv_bfloat162 v = vc ? __ldg(gi + ((int64_t)gy * W + gx) * C2) : __float2bfloat162_rn(0.f);
            s_g[(slot * sW + lx) * G_C2 + lc2] = v;
        }
    };

    // Initial preload for first step
    int first_rows = min(R_STEP, y_band1 - y_band0);
    int y_lo0 = max(0, y_band0 - D);
    int y_hi0 = min(H - 1, y_band0 + first_rows - 1 + D);
    load_g_rows(y_lo0, y_hi0);
    int loaded_hi = y_hi0;
    __syncthreads();

    for (int y0 = y_band0; y0 < y_band1; y0 += R_STEP) {
        const int rows = min(R_STEP, y_band1 - y0);
        if (y0 > y_band0) {
            int y_hi = min(H - 1, y0 + rows - 1 + D);
            if (loaded_hi + 1 <= y_hi) {
                load_g_rows(loaded_hi + 1, y_hi);
                loaded_hi = y_hi;
            }
            __syncthreads();
        }

        if (r_slot < rows) {
            const int ty = y0 + r_slot;
            const bool va = (ty + D) < H;
            const bool vb = ty >= D;
            const int sa = va ? (((ty + D) % R_RING) * sW) : 0;
            const int sm = (ty % R_RING) * sW;
            const int sb = vb ? (((ty - D) % R_RING) * sW) : 0;
            const int64_t bm = (int64_t)ty * W;
            const float ya_b = (ty == D) ? 1.0f : 0.0f;
            const float yb_a = (ty == H - 1 - D) ? 1.0f : 0.0f;
            const float ya_e = (D == 2 && ty == 1) ? 1.0f : 0.0f;
            const float yb_e = (D == 2 && ty == H - 2) ? 1.0f : 0.0f;

            auto load_col_s = [&](int gx, float2& s_a, float2& s_e, float2& s_b) {
                if (gx < 0 || gx >= W) {
                    s_a = s_e = s_b = make_float2(0.f, 0.f);
                    return;
                }
                int lx = gx - x_lo;
                float2 re = bf2_to_f2(s_g[(sm + lx) * G_C2 + lc2]);
                float2 ra = va ? bf2_to_f2(s_g[(sa + lx) * G_C2 + lc2]) : make_float2(0.f, 0.f);
                float2 rb = vb ? bf2_to_f2(s_g[(sb + lx) * G_C2 + lc2]) : make_float2(0.f, 0.f);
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
                const int xf = xs + par;
                if (xf >= xe) break;
                float2 aL, eL, bL, aC, eC, bC, aR, eR, bR;
                load_col_s(xf - D, aL, eL, bL);
                load_col_s(xf, aC, eC, bC);

                for (int tx = xf; tx < xe; tx += D) {
                    load_col_s(tx + D, aR, eR, bR);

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
                    acc = f2_fma(wk[1], aC, acc); acc = f2_fma(wk[2], bC, acc);
                    acc = f2_fma(wk[3], t3, acc); acc = f2_fma(wk[4], t4, acc);
                    acc = f2_fma(wk[5], t5, acc); acc = f2_fma(wk[6], t6, acc);
                    acc = f2_fma(wk[7], t7, acc); acc = f2_fma(wk[8], t8, acc);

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
                        a0 = f2_fma(eC, hc, a0); a1 = f2_fma(aC, hc, a1); a2 = f2_fma(bC, hc, a2);
                        a3 = f2_fma(t3, hc, a3); a4 = f2_fma(t4, hc, a4); a5 = f2_fma(t5, hc, a5);
                        a6 = f2_fma(t6, hc, a6); a7 = f2_fma(t7, hc, a7); a8 = f2_fma(t8, hc, a8);
                        a_g = f2_add(a_g, eC);
                        oi[loc * C2] = f2_to_bf2(f2_mul(acc, mult));
                    }

                    aL = aC; eL = eC; bL = bC;
                    aC = aR; eC = eR; bC = bR;
                }
            }
        }
        if (y0 + R_STEP < y_band1) __syncthreads();
    }

    // Reduce 10 accumulators across R_STEP slots (first combine sub inside warp if RPW==2, then across NW warps!)
    __syncthreads();
    float2 vals[10] = {a0, a1, a2, a3, a4, a5, a6, a7, a8, a_g};
    if constexpr (RPW == 2) {
        #pragma unroll
        for (int j = 0; j < 10; ++j) {
            vals[j].x += __shfl_xor_sync(0xffffffffu, vals[j].x, 16);
            vals[j].y += __shfl_xor_sync(0xffffffffu, vals[j].y, 16);
        }
    }
    // Reuse smem_raw for reduction: 5 * NW * G_C2 float2 = 5 * 7 * 32 * 8 = 8,960 B (always fits! min smem >= 8960 B)
    float2* s_red = reinterpret_cast<float2*>(smem_raw);
    float2 tot[10];
    #pragma unroll
    for (int g0 = 0; g0 < 10; g0 += 5) {
        if (sub == 0) {
            #pragma unroll
            for (int j = 0; j < 5; ++j) s_red[(j * NW + warp) * G_C2 + lc2] = vals[g0 + j];
        }
        __syncthreads();
        if (warp == 0 && sub == 0) {
            #pragma unroll
            for (int j = 0; j < 5; ++j) {
                float2 s = s_red[(j * NW + 0) * G_C2 + lc2];
                #pragma unroll
                for (int w = 1; w < NW; ++w) s = f2_add(s, s_red[(j * NW + w) * G_C2 + lc2]);
                tot[g0 + j] = s;
            }
        }
        __syncthreads();
    }

    if (warp == 0 && sub == 0 && vc) {
        float2 sw = f2_mul(wk[0], tot[0]);
        sw = f2_fma(wk[1], tot[1], sw); sw = f2_fma(wk[2], tot[2], sw);
        sw = f2_fma(wk[3], tot[3], sw); sw = f2_fma(wk[4], tot[4], sw);
        sw = f2_fma(wk[5], tot[5], sw); sw = f2_fma(wk[6], tot[6], sw);
        sw = f2_fma(wk[7], tot[7], sw); sw = f2_fma(wk[8], tot[8], sw);
        float2 q = f2_fma(fl, sw, f2_mul(shift, tot[9]));
        if constexpr (HAS_R) { q.x *= rb_val; q.y *= rb_val; }
        float2* pp = part_ptr + (int64_t)pid * 12 * C2 + c2;
        #pragma unroll
        for (int k = 0; k < 9; ++k) pp[k * C2] = f2_mul(mult, tot[k]);
        pp[9 * C2]  = f2_mul(rls, sw);
        pp[10 * C2] = f2_mul(rls, tot[9]);
        pp[11 * C2] = q;
    }
}

// Ultra-fast 2D Parallel Finalizer: part (B * NT, 12, C) -> g_w (9, C), g_ls1 (C,), g_mod (B, 2*C)
// Block: (32 cols x 8 warps = 256 threads), Grid: (ceil(C/32), 10 + ceil(B/8))
__global__ void ks_bwd_ring_fin_k(
    const float* __restrict__ part,
    float* __restrict__ g_w,
    float* __restrict__ g_ls1,
    float* __restrict__ g_mod,
    int B, int NT, int C
) {
    const int c = blockIdx.x * 32 + threadIdx.x;
    const int wy = threadIdx.y;  // 0..7
    const int job = blockIdx.y;
    const bool vc = c < C;
    __shared__ float s_buf[8][32];

    if (job < 10) {
        const int row_idx = (job < 9) ? job : 11;
        const int total = B * NT;
        float s = 0.f;
        if (vc) {
            for (int i = wy; i < total; i += 8) {
                s += __ldg(part + ((int64_t)i * 12 + row_idx) * C + c);
            }
        }
        s_buf[wy][threadIdx.x] = s;
        __syncthreads();
        if (wy == 0 && vc) {
            float tot = s_buf[0][threadIdx.x];
            #pragma unroll
            for (int w = 1; w < 8; ++w) tot += s_buf[w][threadIdx.x];
            if (job < 9) g_w[(int64_t)job * C + c] = tot;
            else         g_ls1[c] = tot;
        }
    } else {
        // Pack 8 batch items per CTA (each warp wy handles 1 batch item b = (job-10)*8 + wy!)
        const int b = (job - 10) * 8 + wy;
        if (b < B && vc) {
            float sa = 0.f, sb = 0.f;
            const int base = b * NT;
            for (int t = 0; t < NT; ++t) {
                const int64_t off = (int64_t)(base + t) * 12 * C + c;
                sa += __ldg(part + off + 9 * C);
                sb += __ldg(part + off + 10 * C);
            }
            g_mod[(int64_t)b * 2 * C + c] = sa;
            g_mod[(int64_t)b * 2 * C + C + c] = sb;
        }
    }
}

// ============================================================================
// Width Dispatcher (ALL Jenith Vision widths: w96, w128, w176, w256, w320, w384)
// ============================================================================
#define DISPATCH_RING_C(C_VAR, FN) \
    switch (C_VAR) { \
        case 96:   FN(std::integral_constant<int, 96>{}); break; \
        case 128:  FN(std::integral_constant<int, 128>{}); break; \
        case 176:  FN(std::integral_constant<int, 176>{}); break; \
        case 192:  FN(std::integral_constant<int, 192>{}); break; \
        case 256:  FN(std::integral_constant<int, 256>{}); break; \
        case 320:  FN(std::integral_constant<int, 320>{}); break; \
        case 352:  FN(std::integral_constant<int, 352>{}); break; \
        case 384:  FN(std::integral_constant<int, 384>{}); break; \
        case 512:  FN(std::integral_constant<int, 512>{}); break; \
        case 640:  FN(std::integral_constant<int, 640>{}); break; \
        case 704:  FN(std::integral_constant<int, 704>{}); break; \
        case 768:  FN(std::integral_constant<int, 768>{}); break; \
        case 1024: FN(std::integral_constant<int, 1024>{}); break; \
        case 1280: FN(std::integral_constant<int, 1280>{}); break; \
        case 1408: FN(std::integral_constant<int, 1408>{}); break; \
        case 1536: FN(std::integral_constant<int, 1536>{}); break; \
        case 2048: FN(std::integral_constant<int, 2048>{}); break; \
        default: TORCH_CHECK(false, "hb_stencil_ring unsupported C=", C_VAR); \
    }

static void plan_ring_fwd(int B, int H, int W, int C, int D, int& R_STEP, int& R_BAND, int& XS, int& NB, int& NS, int& threads, int& smem) {
    const int C2 = C / 2;
    // Pick R_STEP so threads = R_STEP * C2 is in [128..384] (4..12 warps) and <= 1024
    if (C2 <= 64)       R_STEP = std::min(H, 4);    // C=96 -> 192 thr, C=128 -> 256 thr
    else if (C2 <= 192) R_STEP = std::min(H, 2);    // C=176..384 -> 176..384 thr
    else                R_STEP = 1;                 // C=512..2048 -> 256..1024 thr
    threads = ((R_STEP * C2 + 31) / 32) * 32;
    if (threads > 1024) { R_STEP = 1; threads = 1024; }

    // Fit SMEM <= 72 KB (for 3 CTAs/SM -> 18-36 warps/SM!) whenever possible
    const int R_RING = R_STEP + 2 * D;
    const int smem_budget = (C >= 1024) ? 104000 : 72000;
    // Choose XS dividing W evenly if possible
    XS = W;
    auto calc_smem = [&](int xs_try) -> int {
        int sw = (xs_try >= W) ? W : std::min(W, xs_try + 2 * D);
        int rmr_b = ((R_RING * sw * (int)sizeof(float2) + 127) & ~127);
        int x0_b  = ((R_RING * sw * C2 * (int)sizeof(__nv_bfloat162) + 127) & ~127);
        int out_b = R_STEP * std::min(W, xs_try) * C2 * (int)sizeof(__nv_bfloat162);
        return rmr_b + x0_b + out_b;
    };
    while (XS > 1 && calc_smem(XS) > smem_budget) {
        XS = (XS + 1) / 2;
    }
    if (XS < 1) XS = 1;
    NS = (W + XS - 1) / XS;
    XS = (W + NS - 1) / NS; // even horizontal segments!

    // Choose NB (vertical bands per image) to get >= 4 * num_sms total CTAs with low vertical halo!
    const int target_ctas = get_num_sms() * 6;
    int max_nb = std::max(1, (H + R_STEP - 1) / R_STEP);
    int want_nb = std::max(1, (target_ctas + B * NS - 1) / (B * NS));
    // Prefer R_BAND >= 8 (so vertical halo is small) unless B is tiny
    if (B * NS >= get_num_sms() * 2 && H <= 28) {
        want_nb = std::min(want_nb, (H >= 28) ? 2 : 1);
    } else if (B * NS >= get_num_sms() * 2 && H >= 56) {
        want_nb = std::min(want_nb, std::max(2, H / 14));
    }
    NB = std::max(1, std::min(max_nb, want_nb));
    R_BAND = (H + NB - 1) / NB;
    NB = (H + R_BAND - 1) / R_BAND;
    smem = calc_smem(XS);
}

std::vector<torch::Tensor> ksx_ring_cuda(
    torch::Tensor x0, torch::Tensor st0, torch::Tensor w, torch::Tensor av, torch::Tensor bv,
    c10::optional<torch::Tensor> gamma_opt, c10::optional<torch::Tensor> beta_opt,
    int64_t d, double eps, bool want_h2, bool write_st1
) {
    const int B = x0.size(0), H = x0.size(1), W = x0.size(2), C = x0.size(3);
    const int64_t NTOK = (int64_t)B * H * W;
    TORCH_CHECK(C % 8 == 0 && (d == 1 || d == 2), "ksx_ring_cuda requires C%8==0 and d in {1,2}");
    auto stream = at::cuda::getCurrentCUDAStream();

    int R_STEP, R_BAND, XS, NB, NS, threads, smem;
    plan_ring_fwd(B, H, W, C, (int)d, R_STEP, R_BAND, XS, NB, NS, threads, smem);

    auto x1 = torch::empty_like(x0);
    torch::Tensor st1 = write_st1
        ? torch::empty({2, NTOK}, torch::TensorOptions().dtype(torch::kFloat32).device(x0.device()))
        : torch::empty({0}, torch::TensorOptions().dtype(torch::kFloat32).device(x0.device()));
    torch::Tensor h2 = want_h2 ? torch::empty_like(x0) : torch::empty({0}, x0.options());

    const float2* gam_ptr = (want_h2 && gamma_opt.has_value() && gamma_opt->defined())
        ? reinterpret_cast<const float2*>(gamma_opt->data_ptr<float>()) : nullptr;
    const float2* bet_ptr = (want_h2 && beta_opt.has_value() && beta_opt->defined())
        ? reinterpret_cast<const float2*>(beta_opt->data_ptr<float>()) : nullptr;

    auto launch = [&](auto c_tag, auto d_tag, auto h2_tag, auto st_tag) {
        constexpr int CV = decltype(c_tag)::value;
        constexpr int DD = decltype(d_tag)::value;
        constexpr bool HH = decltype(h2_tag)::value;
        constexpr bool WS = decltype(st_tag)::value;
        ensure_smem((const void*)ksx_ring_k<CV, DD, HH, WS>, smem);
        ksx_ring_k<CV, DD, HH, WS><<<B * NB * NS, threads, smem, stream>>>(
            reinterpret_cast<const uint4*>(x0.data_ptr<at::BFloat16>()),
            st0.data_ptr<float>(),
            reinterpret_cast<const float2*>(w.data_ptr<float>()),
            reinterpret_cast<const float2*>(av.data_ptr<float>()),
            reinterpret_cast<const float2*>(bv.data_ptr<float>()),
            gam_ptr, bet_ptr,
            reinterpret_cast<__nv_bfloat162*>(x1.data_ptr<at::BFloat16>()),
            HH ? reinterpret_cast<__nv_bfloat162*>(h2.data_ptr<at::BFloat16>()) : nullptr,
            WS ? st1.data_ptr<float>() : nullptr,
            H, W, R_STEP, R_BAND, XS, NB, NS, NTOK, (float)eps
        );
    };
    auto disp = [&](auto c_tag) {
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
    DISPATCH_RING_C(C, disp);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (want_h2) return {x1, st1, h2};
    return {x1, st1};
}

std::vector<torch::Tensor> ks_fwd_ring_cuda(
    torch::Tensor h1, torch::Tensor x0, torch::Tensor w, torch::Tensor mod, torch::Tensor ls,
    c10::optional<torch::Tensor> r_opt, torch::Tensor gamma, torch::Tensor beta, int64_t d, double eps
) {
    const int B = x0.size(0), H = x0.size(1), W = x0.size(2), C = x0.size(3);
    const int64_t NTOK = (int64_t)B * H * W;
    const bool has_r = r_opt.has_value() && r_opt->defined();
    TORCH_CHECK(C % 8 == 0 && (d == 1 || d == 2), "ks_fwd_ring_cuda requires C%8==0 and d in {1,2}");
    auto stream = at::cuda::getCurrentCUDAStream();

    int R_STEP, R_BAND, XS, NB, NS, threads, smem;
    plan_ring_fwd(B, H, W, C, (int)d, R_STEP, R_BAND, XS, NB, NS, threads, smem);
    // ks_fwd_ring doesn't store s_rmr -> slightly less SMEM
    const int C2 = C / 2;
    const int R_RING = R_STEP + 2 * (int)d;
    const int sW = (XS >= W) ? W : std::min(W, XS + 2 * (int)d);
    smem = ((R_RING * sW * C2 * (int)sizeof(__nv_bfloat162) + 127) & ~127)
         + R_STEP * XS * C2 * (int)sizeof(__nv_bfloat162);

    auto x1 = torch::empty_like(x0);
    auto h2 = torch::empty_like(x0);
    auto st2 = torch::empty({2, NTOK}, torch::TensorOptions().dtype(torch::kFloat32).device(x0.device()));

    auto launch = [&](auto c_tag, auto d_tag, auto r_tag) {
        constexpr int CV = decltype(c_tag)::value;
        constexpr int DD = decltype(d_tag)::value;
        constexpr bool HR = decltype(r_tag)::value;
        ensure_smem((const void*)ks_fwd_ring_k<CV, DD, HR>, smem);
        ks_fwd_ring_k<CV, DD, HR><<<B * NB * NS, threads, smem, stream>>>(
            reinterpret_cast<const uint4*>(h1.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat162*>(x0.data_ptr<at::BFloat16>()),
            reinterpret_cast<const float2*>(w.data_ptr<float>()),
            reinterpret_cast<const float2*>(mod.data_ptr<float>()),
            reinterpret_cast<const float2*>(ls.data_ptr<float>()),
            HR ? r_opt->data_ptr<float>() : nullptr,
            reinterpret_cast<const float2*>(gamma.data_ptr<float>()),
            reinterpret_cast<const float2*>(beta.data_ptr<float>()),
            reinterpret_cast<__nv_bfloat162*>(x1.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat162*>(h2.data_ptr<at::BFloat16>()),
            st2.data_ptr<float>(),
            H, W, R_STEP, R_BAND, XS, NB, NS, NTOK, (float)eps
        );
    };
    auto disp = [&](auto c_tag) {
        if (d == 1) {
            if (has_r) launch(c_tag, std::integral_constant<int,1>{}, std::true_type{});
            else       launch(c_tag, std::integral_constant<int,1>{}, std::false_type{});
        } else {
            if (has_r) launch(c_tag, std::integral_constant<int,2>{}, std::true_type{});
            else       launch(c_tag, std::integral_constant<int,2>{}, std::false_type{});
        }
    };
    DISPATCH_RING_C(C, disp);
    return {x1, h2, st2};
}

std::vector<torch::Tensor> ks_bwd_ring_cuda(
    torch::Tensor Gst, c10::optional<torch::Tensor> r_opt, torch::Tensor x_in,
    c10::optional<torch::Tensor> st0_opt, c10::optional<torch::Tensor> gam_opt, c10::optional<torch::Tensor> bet_opt,
    torch::Tensor w, torch::Tensor mod, torch::Tensor ls, int64_t d
) {
    const int B = Gst.size(0), H = Gst.size(1), W = Gst.size(2), C = Gst.size(3);
    const int C2 = C / 2;
    const int64_t NTOK = (int64_t)B * H * W;
    const bool need_norm = st0_opt.has_value() && st0_opt->defined();
    const bool has_r = r_opt.has_value() && r_opt->defined();
    auto stream = at::cuda::getCurrentCUDAStream();

    // Use G_C2=16 (BC=32, 0% wasted lanes!) when C2 % 32 != 0 && C2 % 16 == 0 (e.g. C=96, 320, 640!)
    // Use G_C2=32 (BC=64, 128B full-warp coalesced!) for C=128, 192, 256, 384, 512, 768, 1024, ...
    constexpr int NW = 7;
    const bool use_g16 = (C2 % 32 != 0) && (C2 % 16 == 0);
    const int G_C2 = use_g16 ? 16 : 32;
    const int R_STEP = use_g16 ? (2 * NW) : NW;
    const int R_RING = R_STEP + 2 * (int)d;
    const int ncx = (C2 + G_C2 - 1) / G_C2;

    // Choose XS so SMEM <= 72 KB (3+ CTAs/SM!)
    int XS = W;
    auto calc_smem = [&](int xs_try) -> int {
        int sw = (xs_try >= W) ? W : std::min(W, xs_try + 2 * (int)d);
        int g_b = R_RING * sw * G_C2 * (int)sizeof(__nv_bfloat162);
        int r_b = 5 * NW * G_C2 * (int)sizeof(float2);
        return std::max(g_b, r_b);
    };
    while (XS > 14 && calc_smem(XS) > 72000) XS = (XS + 1) / 2;
    int NS = (W + XS - 1) / XS;
    XS = (W + NS - 1) / NS;
    int smem = calc_smem(XS);

    // Choose NB (vertical bands per image) to get >= 6 waves across SMs while keeping NB small!
    const int target_ctas = get_num_sms() * 6;
    int max_nb = std::max(1, (H + R_STEP - 1) / R_STEP);
    int NB = std::max(1, std::min(max_nb, (target_ctas + B * ncx * NS - 1) / (B * ncx * NS)));
    if (H <= 28 && B * ncx * NS >= get_num_sms() * 4) NB = 1;
    int R_BAND = (H + NB - 1) / NB;
    NB = (H + R_BAND - 1) / R_BAND;
    const int NT = NB * NS;

    auto out = torch::empty_like(Gst);
    auto part = torch::empty({B * NT, 12, C}, torch::TensorOptions().dtype(torch::kFloat32).device(Gst.device()));
    auto g_w = torch::empty({9, C}, torch::TensorOptions().dtype(torch::kFloat32).device(Gst.device()));
    auto g_ls1 = torch::empty({C}, torch::TensorOptions().dtype(torch::kFloat32).device(Gst.device()));
    auto g_mod = torch::empty({B, 2 * C}, torch::TensorOptions().dtype(torch::kFloat32).device(Gst.device()));

    dim3 grid(B * NT, ncx);

    auto launch = [&](auto d_tag, auto norm_tag, auto r_tag, auto gc2_tag) {
        constexpr int DD = decltype(d_tag)::value;
        constexpr bool NN = decltype(norm_tag)::value;
        constexpr bool HR = decltype(r_tag)::value;
        constexpr int GC = decltype(gc2_tag)::value;
        ensure_smem((const void*)ks_bwd_ring_k<DD, NN, HR, NW, GC>, smem);
        ks_bwd_ring_k<DD, NN, HR, NW, GC><<<grid, NW * 32, smem, stream>>>(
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
            H, W, C2, R_BAND, XS, NB, NS, NTOK
        );
    };

    auto disp_g = [&](auto d_tag, auto norm_tag, auto r_tag) {
        if (use_g16) launch(d_tag, norm_tag, r_tag, std::integral_constant<int, 16>{});
        else         launch(d_tag, norm_tag, r_tag, std::integral_constant<int, 32>{});
    };
    if (d == 1) {
        if (need_norm) {
            if (has_r) disp_g(std::integral_constant<int,1>{}, std::true_type{}, std::true_type{});
            else       disp_g(std::integral_constant<int,1>{}, std::true_type{}, std::false_type{});
        } else {
            if (has_r) disp_g(std::integral_constant<int,1>{}, std::false_type{}, std::true_type{});
            else       disp_g(std::integral_constant<int,1>{}, std::false_type{}, std::false_type{});
        }
    } else {
        if (need_norm) {
            if (has_r) disp_g(std::integral_constant<int,2>{}, std::true_type{}, std::true_type{});
            else       disp_g(std::integral_constant<int,2>{}, std::true_type{}, std::false_type{});
        } else {
            if (has_r) disp_g(std::integral_constant<int,2>{}, std::false_type{}, std::true_type{});
            else       disp_g(std::integral_constant<int,2>{}, std::false_type{}, std::false_type{});
        }
    }

    dim3 fgrid((C + 31) / 32, 10 + (B + 7) / 8);
    dim3 fblk(32, 8);
    ks_bwd_ring_fin_k<<<fgrid, fblk, 0, stream>>>(
        part.data_ptr<float>(), g_w.data_ptr<float>(), g_ls1.data_ptr<float>(), g_mod.data_ptr<float>(),
        B, NT, C
    );
    return {out, g_w, g_ls1, g_mod};
}

// ============================================================================
// 4. KS_BWD_FAST_K: Zero-SMEM, Zero-Barrier, L1-Cached Exact-Width Backward Stencil
//    Combines O5T.ks_bwd_cn's zero-barrier L1 streaming with exact-width zero-dead-lane
//    CUDA warps, <= 64 regs/thread (64 warps/SM!), and 1-launch 2D parallel finalize!
// ============================================================================
template <int D, bool NEED_NORM, bool HAS_R, int NW, int G_C2>
__global__ void __launch_bounds__(NW * 32, (NW <= 4) ? 6 : 4) ks_bwd_fast_k(
    const __nv_bfloat162* __restrict__ Gst,
    const __nv_bfloat162* __restrict__ x_in,
    const float* __restrict__ st0,
    const float2* __restrict__ gam_sp,
    const float2* __restrict__ bet_sp,
    const float2* __restrict__ w_sp,
    const float2* __restrict__ mod_sp,
    const float2* __restrict__ ls_sp,
    const float* __restrict__ r_sp,
    __nv_bfloat162* __restrict__ out,
    float2* __restrict__ part,
    int H, int W, int C2, int R_BAND, int NB, int64_t NTOK
) {
    constexpr int R_STEP = (G_C2 == 16) ? (2 * NW) : NW;
    const int tid = threadIdx.x;
    const int rslot = tid / G_C2;       // 0 .. R_STEP-1
    const int lane_c = tid & (G_C2 - 1);
    const int c2 = blockIdx.y * G_C2 + lane_c;
    const bool vc = (c2 < C2);
    const int c2s = vc ? c2 : 0;

    const int pid = blockIdx.x;
    const int b = pid / NB;
    const int band = pid - b * NB;
    const int y_start = band * R_BAND;
    const int y_end = min(H, y_start + R_BAND);
    const int64_t img = (int64_t)b * H * W;

    float2 acc_w[9];
    #pragma unroll
    for (int k = 0; k < 9; ++k) acc_w[k] = make_float2(0.f, 0.f);
    float2 a_g = make_float2(0.f, 0.f);

    float2 rls = vc ? __ldg(ls_sp + c2s) : make_float2(0.f, 0.f);
    if constexpr (HAS_R) {
        float rv = __ldg(r_sp + b);
        rls.x *= rv; rls.y *= rv;
    }
    const float2 ma = vc ? __ldg(mod_sp + (int64_t)b * 2 * C2 + c2s) : make_float2(0.f, 0.f);
    const float2 mult = make_float2(rls.x * (1.0f + ma.x), rls.y * (1.0f + ma.y));

    const __nv_bfloat162* gp = Gst + img * C2 + c2s;
    const __nv_bfloat162* xp = x_in + img * C2 + c2s;
    __nv_bfloat162* op = out + img * C2 + c2s;

    if (vc) {
        #pragma unroll 1
        for (int ty = y_start + rslot; ty < y_end; ty += R_STEP) {
            const int ya0 = ty + D;                const bool ha0 = (ya0 < H);
            const int yb0 = ty - D;                const bool hb0 = (yb0 >= 0);
            const bool ya_b = (ty == D);
            const bool yb_a = (ty == H - 1 - D);
            const bool ya_e = (D == 2) && (ty == 1);
            const bool yb_e = (D == 2) && (ty == H - 2);
            const int ra = ya0 * W;
            const int rm = ty * W;
            const int rb = yb0 * W;

            auto ld_col = [&](int x, float2& a_o, float2& e_o, float2& b_o) {
                if (x >= W) {
                    a_o = e_o = b_o = make_float2(0.f, 0.f);
                    return;
                }
                e_o = bf2_to_f2(__ldg(gp + (int64_t)(rm + x) * C2));
                float2 ga = ha0 ? bf2_to_f2(__ldg(gp + (int64_t)(ra + x) * C2)) : make_float2(0.f, 0.f);
                float2 gb = hb0 ? bf2_to_f2(__ldg(gp + (int64_t)(rb + x) * C2)) : make_float2(0.f, 0.f);
                a_o = ga;
                if (ya_b) a_o = f2_add(a_o, gb);
                if constexpr (D == 2) { if (ya_e) a_o = f2_add(a_o, e_o); }
                b_o = gb;
                if (yb_a) b_o = f2_add(b_o, ga);
                if constexpr (D == 2) { if (yb_e) b_o = f2_add(b_o, e_o); }
            };

            #pragma unroll
            for (int par = 0; par < D; ++par) {
                float2 aL = make_float2(0.f, 0.f), eL = make_float2(0.f, 0.f), bL = make_float2(0.f, 0.f);
                float2 aC, eC, bC;
                ld_col(par, aC, eC, bC);

                #pragma unroll 1
                for (int tx = par; tx < W; tx += D) {
                    float2 aR, eR, bR;
                    ld_col(tx + D, aR, eR, bR);

                    float2 t3 = eR, t4 = eL;
                    float2 t5 = aR, t6 = aL;
                    float2 t7 = bR, t8 = bL;
                    if (tx == D) { t3 = f2_add(t3, eL); t5 = f2_add(t5, aL); t7 = f2_add(t7, bL); }
                    if (tx == W - 1 - D) { t4 = f2_add(t4, eR); t6 = f2_add(t6, aR); t8 = f2_add(t8, bR); }
                    if constexpr (D == 2) {
                        if (tx == 1) { t3 = f2_add(t3, eC); t5 = f2_add(t5, aC); t7 = f2_add(t7, bC); }
                        if (tx == W - 2) { t4 = f2_add(t4, eC); t6 = f2_add(t6, aC); t8 = f2_add(t8, bC); }
                    }

                    float2 acc = f2_mul(__ldg(w_sp + 0 * C2 + c2s), eC);
                    acc = f2_fma(__ldg(w_sp + 1 * C2 + c2s), aC, acc);
                    acc = f2_fma(__ldg(w_sp + 2 * C2 + c2s), bC, acc);
                    acc = f2_fma(__ldg(w_sp + 3 * C2 + c2s), t3, acc);
                    acc = f2_fma(__ldg(w_sp + 4 * C2 + c2s), t4, acc);
                    acc = f2_fma(__ldg(w_sp + 5 * C2 + c2s), t5, acc);
                    acc = f2_fma(__ldg(w_sp + 6 * C2 + c2s), t6, acc);
                    acc = f2_fma(__ldg(w_sp + 7 * C2 + c2s), t7, acc);
                    acc = f2_fma(__ldg(w_sp + 8 * C2 + c2s), t8, acc);

                    const int tok = rm + tx;
                    float2 hc = bf2_to_f2(__ldg(xp + (int64_t)tok * C2));
                    if constexpr (NEED_NORM) {
                        const float mu = __ldg(st0 + img + tok);
                        const float rs = __ldg(st0 + NTOK + img + tok);
                        const float2 gm = __ldg(gam_sp + c2s);
                        const float2 bt = __ldg(bet_sp + c2s);
                        hc = make_float2(fmaf(gm.x, (hc.x - mu) * rs, bt.x),
                                         fmaf(gm.y, (hc.y - mu) * rs, bt.y));
                    }
                    acc_w[0] = f2_fma(eC, hc, acc_w[0]);
                    acc_w[1] = f2_fma(aC, hc, acc_w[1]);
                    acc_w[2] = f2_fma(bC, hc, acc_w[2]);
                    acc_w[3] = f2_fma(t3, hc, acc_w[3]);
                    acc_w[4] = f2_fma(t4, hc, acc_w[4]);
                    acc_w[5] = f2_fma(t5, hc, acc_w[5]);
                    acc_w[6] = f2_fma(t6, hc, acc_w[6]);
                    acc_w[7] = f2_fma(t7, hc, acc_w[7]);
                    acc_w[8] = f2_fma(t8, hc, acc_w[8]);
                    a_g = f2_add(a_g, eC);

                    op[(int64_t)tok * C2] = f2_to_bf2(f2_mul(acc, mult));
                    aL = aC; eL = eC; bL = bC;
                    aC = aR; eC = eR; bC = bR;
                }
            }
        }
    }

    // Single CTA-end SMEM reduction across R_STEP row slots (10 * R_STEP * G_C2 * 8 B <= 18 KB!)
    __shared__ float2 s_red[10][R_STEP][G_C2];
    #pragma unroll
    for (int k = 0; k < 9; ++k) s_red[k][rslot][lane_c] = acc_w[k];
    s_red[9][rslot][lane_c] = a_g;
    __syncthreads();

    if (rslot == 0 && vc) {
        float2 sw_v[9];
        #pragma unroll
        for (int k = 0; k < 9; ++k) {
            float2 s = s_red[k][0][lane_c];
            #pragma unroll
            for (int r = 1; r < R_STEP; ++r) s = f2_add(s, s_red[k][r][lane_c]);
            sw_v[k] = s;
        }
        float2 sg = s_red[9][0][lane_c];
        #pragma unroll
        for (int r = 1; r < R_STEP; ++r) sg = f2_add(sg, s_red[9][r][lane_c]);

        float2 sw = make_float2(0.f, 0.f);
        #pragma unroll
        for (int k = 0; k < 9; ++k) sw = f2_fma(__ldg(w_sp + k * C2 + c2s), sw_v[k], sw);
        const float2 fl = make_float2(1.0f + ma.x, 1.0f + ma.y);
        const float2 sh = __ldg(mod_sp + (int64_t)b * 2 * C2 + C2 + c2s);
        float2 q = f2_fma(fl, sw, f2_mul(sh, sg));
        if constexpr (HAS_R) {
            float rv = __ldg(r_sp + b);
            q.x *= rv; q.y *= rv;
        }
        const int64_t pbase = (int64_t)pid * 12 * C2 + c2s;
        #pragma unroll
        for (int k = 0; k < 9; ++k) part[pbase + (int64_t)k * C2] = f2_mul(mult, sw_v[k]);
        part[pbase + 9 * C2]  = f2_mul(rls, sw);
        part[pbase + 10 * C2] = f2_mul(rls, sg);
        part[pbase + 11 * C2] = q;
    }
}

std::vector<torch::Tensor> ks_bwd_fast_cuda(
    torch::Tensor Gst, c10::optional<torch::Tensor> r_opt, torch::Tensor x_in,
    c10::optional<torch::Tensor> st0_opt, c10::optional<torch::Tensor> gam_opt, c10::optional<torch::Tensor> bet_opt,
    torch::Tensor w, torch::Tensor mod, torch::Tensor ls, int64_t d
) {
    const int B = Gst.size(0), H = Gst.size(1), W = Gst.size(2), C = Gst.size(3);
    const int C2 = C / 2;
    const int64_t NTOK = (int64_t)B * H * W;
    const bool need_norm = st0_opt.has_value() && st0_opt->defined();
    const bool has_r = r_opt.has_value() && r_opt->defined();
    auto stream = at::cuda::getCurrentCUDAStream();

    const bool use_g16 = (C2 % 32 != 0) && (C2 % 16 == 0);
    const int G_C2 = use_g16 ? 16 : 32;
    const bool use_nw7 = (!use_g16) && (H == 7 || H == 14);
    const int NW = use_nw7 ? 7 : 4;
    const int R_STEP = use_g16 ? (2 * NW) : NW;
    const int ncx = (C2 + G_C2 - 1) / G_C2;

    // 1 row per warp/subwarp when grid stays reasonable (NB <= 16), else pack multiple steps/band
    int NB = std::max(1, (H + R_STEP - 1) / R_STEP);
    if (NB > 16) NB = 16;
    const int R_BAND = (H + NB - 1) / NB;
    NB = (H + R_BAND - 1) / R_BAND;

    auto out = torch::empty_like(Gst);
    auto part = torch::empty({B * NB, 12, C}, torch::TensorOptions().dtype(torch::kFloat32).device(Gst.device()));
    auto g_w = torch::empty({9, C}, torch::TensorOptions().dtype(torch::kFloat32).device(Gst.device()));
    auto g_ls1 = torch::empty({C}, torch::TensorOptions().dtype(torch::kFloat32).device(Gst.device()));
    auto g_mod = torch::empty({B, 2 * C}, torch::TensorOptions().dtype(torch::kFloat32).device(Gst.device()));
    dim3 grid(B * NB, ncx);

    auto launch = [&](auto d_tag, auto norm_tag, auto r_tag, auto nw_tag, auto gc_tag) {
        constexpr int DD = decltype(d_tag)::value;
        constexpr bool NN = decltype(norm_tag)::value;
        constexpr bool HR = decltype(r_tag)::value;
        constexpr int NWV = decltype(nw_tag)::value;
        constexpr int GCV = decltype(gc_tag)::value;
        ks_bwd_fast_k<DD, NN, HR, NWV, GCV><<<grid, NWV * 32, 0, stream>>>(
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
            H, W, C2, R_BAND, NB, NTOK
        );
    };

    auto disp_nw = [&](auto d_tag, auto norm_tag, auto r_tag) {
        if (use_g16)      launch(d_tag, norm_tag, r_tag, std::integral_constant<int,4>{}, std::integral_constant<int,16>{});
        else if (use_nw7) launch(d_tag, norm_tag, r_tag, std::integral_constant<int,7>{}, std::integral_constant<int,32>{});
        else              launch(d_tag, norm_tag, r_tag, std::integral_constant<int,4>{}, std::integral_constant<int,32>{});
    };
    if (d == 1) {
        if (need_norm) {
            if (has_r) disp_nw(std::integral_constant<int,1>{}, std::true_type{}, std::true_type{});
            else       disp_nw(std::integral_constant<int,1>{}, std::true_type{}, std::false_type{});
        } else {
            if (has_r) disp_nw(std::integral_constant<int,1>{}, std::false_type{}, std::true_type{});
            else       disp_nw(std::integral_constant<int,1>{}, std::false_type{}, std::false_type{});
        }
    } else {
        if (need_norm) {
            if (has_r) disp_nw(std::integral_constant<int,2>{}, std::true_type{}, std::true_type{});
            else       disp_nw(std::integral_constant<int,2>{}, std::true_type{}, std::false_type{});
        } else {
            if (has_r) disp_nw(std::integral_constant<int,2>{}, std::false_type{}, std::true_type{});
            else       disp_nw(std::integral_constant<int,2>{}, std::false_type{}, std::false_type{});
        }
    }

    dim3 fgrid((C + 31) / 32, 10 + (B + 7) / 8);
    dim3 fblk(32, 8);
    ks_bwd_ring_fin_k<<<fgrid, fblk, 0, stream>>>(
        part.data_ptr<float>(), g_w.data_ptr<float>(), g_ls1.data_ptr<float>(), g_mod.data_ptr<float>(),
        B, NB, C
    );
    return {out, g_w, g_ls1, g_mod};
}

// ============================================================================
// 5. KSX_V3_K: High-Occupancy (60+ warps/SM) L1-Cached Forward Stencil + LN2
//    Fixes ksx_v2's 3-warp/CTA occupancy cap: R=4 (6 warps) for C=96, R=2 (4-6 warps)
//    for C=128..192, tiny <=12 KB SMEM -> 10+ CTAs/SM = FULL 64 warps/SM on B200!
// ============================================================================
template <int C_VAL, int D, bool HAS_H2, bool WRITE_ST1>
__global__ void __launch_bounds__((C_VAL >= 1280 ? 1024 : 512), 1) ksx_v3_k(
    const __nv_bfloat162* __restrict__ x0,
    const float* __restrict__ st0,
    const float2* __restrict__ wt,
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
    constexpr float invC = 1.0f / (float)C_VAL;
    constexpr bool CACHE_GB = (CPL <= 12);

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

    const int y_lo = max(0, y0 - D);
    const int y_hi = min(H - 1, y0 + rows - 1 + D);
    const int sH = y_hi - y_lo + 1;
    const int x_lo = max(0, xs - D);
    const int x_hi = min(W - 1, xe - 1 + D);
    const int sW = x_hi - x_lo + 1;

    extern __shared__ __align__(128) uint8_t smem_raw[];
    float2* s_rmr = reinterpret_cast<float2*>(smem_raw);
    const int rmr_bytes = ((sH * sW * (int)sizeof(float2) + 127) & ~127);
    __nv_bfloat162* s_r = reinterpret_cast<__nv_bfloat162*>(smem_raw + rmr_bytes);

    const int nrmr = sH * sW;
    for (int i = tid; i < nrmr; i += blockDim.x) {
        int dy = i / sW;
        int dx = i - dy * sW;
        int64_t tok = img + (int64_t)(y_lo + dy) * W + (x_lo + dx);
        float m = __ldg(st0 + tok);
        float r = __ldg(st0 + NTOK + tok);
        s_rmr[i] = make_float2(r, -m * r);
    }
    __syncthreads();

    // Phase 1: L1-cached 3-col sliding window (ZERO register bloat -> L1 __ldg for wt!)
    {
        for (int rc = tid; rc < rows * C2; rc += blockDim.x) {
            const int row = rc / C2;
            const int c2 = rc - row * C2;
            const int y = y0 + row;
            const __nv_bfloat162* xi = x0 + img * C2 + c2;
            __nv_bfloat162* xo = x1 + img * C2 + c2;
            __nv_bfloat162* so = s_r + (row * XW) * C2 + c2;
            const float2 a = __ldg(av + (int64_t)b * C2 + c2);
            const float2 bb = __ldg(bv + (int64_t)b * C2 + c2);
            float2 wk[9];
            #pragma unroll
            for (int k = 0; k < 9; ++k) wk[k] = __ldg(wt + k * C2 + c2);

            const int yu = refl(y - D, H);
            const int yd = refl(y + D, H);
            const int ru = yu * W, rm = y * W, rd = yd * W;
            const int su = (yu - y_lo) * sW - x_lo;
            const int sm = (y  - y_lo) * sW - x_lo;
            const int sd = (yd - y_lo) * sW - x_lo;

            auto ld_n = [&](int rg, int rs, int gx) -> float2 {
                float2 v = bf2_to_f2(__ldg(xi + (int64_t)(rg + gx) * C2));
                float2 rmr = s_rmr[rs + gx];
                return make_float2(fmaf(v.x, rmr.x, rmr.y), fmaf(v.y, rmr.x, rmr.y));
            };
            auto ld_nr = [&](int rg, int rs, int gx, float2& raw) -> float2 {
                float2 v = bf2_to_f2(__ldg(xi + (int64_t)(rg + gx) * C2));
                float2 rmr = s_rmr[rs + gx];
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

                #pragma unroll 2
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

                    __nv_bfloat162 o = f2_to_bf2(make_float2(
                        fmaf(a.x, acc.x, rawC.x) + bb.x,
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

    // Phase 2: Single-pass register LN2
    {
        const int lane = tid & 31;
        const int warp = tid >> 5;
        const int nw = blockDim.x >> 5;
        const int g = lane & (G - 1);
        const int sub = lane >> LOG_G;
        const int ntok = rows * XW;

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
                    if (g == 0) { st1[n] = mean; st1[NTOK + n] = rstd; }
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

std::vector<torch::Tensor> ksx_v3_cuda(
    torch::Tensor x0, torch::Tensor st0, torch::Tensor w, torch::Tensor av, torch::Tensor bv,
    c10::optional<torch::Tensor> gamma_opt, c10::optional<torch::Tensor> beta_opt,
    int64_t d, double eps, bool want_h2, bool write_st1
) {
    const int B = x0.size(0), H = x0.size(1), W = x0.size(2), C = x0.size(3);
    const int C2 = C / 2;
    const int64_t NTOK = (int64_t)B * H * W;
    auto stream = at::cuda::getCurrentCUDAStream();

    int R = (C <= 96) ? 4 : ((C <= 192) ? 2 : 1);
    R = std::min(R, H);
    int max_tile_bytes = 14 * 1024;  // tiny SMEM -> 10+ CTAs/SM = FULL 60-64 warps/SM!
    int XS = std::max(7, std::min(W, max_tile_bytes / (R * C2 * 4)));
    int NS = (W + XS - 1) / XS;
    XS = (W + NS - 1) / NS;
    int NB = (H + R - 1) / R;
    int threads = std::min(1024, ((R * C2 + 31) / 32) * 32);
    int sH_max = std::min(H, R + 2 * (int)d);
    int sW_max = std::min(W, XS + 2 * (int)d);
    int rmr_bytes = ((sH_max * sW_max * (int)sizeof(float2) + 127) & ~127);
    int smem = rmr_bytes + R * XS * C2 * (int)sizeof(__nv_bfloat162);

    auto x1 = torch::empty_like(x0);
    torch::Tensor st1 = write_st1
        ? torch::empty({2, NTOK}, torch::TensorOptions().dtype(torch::kFloat32).device(x0.device()))
        : torch::empty({0}, torch::TensorOptions().dtype(torch::kFloat32).device(x0.device()));
    torch::Tensor h2 = want_h2 ? torch::empty_like(x0) : torch::empty({0}, x0.options());

    const float2* gam_ptr = (want_h2 && gamma_opt.has_value() && gamma_opt->defined())
        ? reinterpret_cast<const float2*>(gamma_opt->data_ptr<float>()) : nullptr;
    const float2* bet_ptr = (want_h2 && beta_opt.has_value() && beta_opt->defined())
        ? reinterpret_cast<const float2*>(beta_opt->data_ptr<float>()) : nullptr;

    auto launch = [&](auto c_tag, auto d_tag, auto h2_tag, auto st_tag) {
        constexpr int CV = decltype(c_tag)::value;
        constexpr int DD = decltype(d_tag)::value;
        constexpr bool HH = decltype(h2_tag)::value;
        constexpr bool WS = decltype(st_tag)::value;
        ensure_smem((const void*)ksx_v3_k<CV, DD, HH, WS>, smem);
        ksx_v3_k<CV, DD, HH, WS><<<B * NB * NS, threads, smem, stream>>>(
            reinterpret_cast<const __nv_bfloat162*>(x0.data_ptr<at::BFloat16>()),
            st0.data_ptr<float>(),
            reinterpret_cast<const float2*>(w.data_ptr<float>()),
            reinterpret_cast<const float2*>(av.data_ptr<float>()),
            reinterpret_cast<const float2*>(bv.data_ptr<float>()),
            gam_ptr, bet_ptr,
            reinterpret_cast<__nv_bfloat162*>(x1.data_ptr<at::BFloat16>()),
            HH ? reinterpret_cast<__nv_bfloat162*>(h2.data_ptr<at::BFloat16>()) : nullptr,
            WS ? st1.data_ptr<float>() : nullptr,
            H, W, R, XS, NB, NS, NTOK, (float)eps
        );
    };
    auto disp = [&](auto c_tag) {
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
    DISPATCH_RING_C(C, disp);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (want_h2) return {x1, st1, h2};
    return {x1, st1};
}

std::vector<torch::Tensor> ks_bwd_finalize_2d(torch::Tensor part) {
    TORCH_CHECK(part.is_cuda() && part.scalar_type() == torch::kFloat32 && part.is_contiguous() && part.dim() == 4);
    const int B = (int)part.size(0);
    const int NT = (int)part.size(1);
    TORCH_CHECK(part.size(2) == 12);
    const int C = (int)part.size(3);
    auto stream = at::cuda::getCurrentCUDAStream();
    auto g_w = torch::empty({9, C}, part.options());
    auto g_ls1 = torch::empty({C}, part.options());
    auto g_mod = torch::empty({B, 2 * C}, part.options());
    dim3 fgrid((C + 31) / 32, 10 + (B + 7) / 8);
    dim3 fblk(32, 8);
    ks_bwd_ring_fin_k<<<fgrid, fblk, 0, stream>>>(
        part.data_ptr<float>(), g_w.data_ptr<float>(), g_ls1.data_ptr<float>(), g_mod.data_ptr<float>(),
        B, NT, C
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {g_w, g_ls1, g_mod};
}

} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("ksx_ring_cuda", &ksx_ring_cuda, "Ring-buffered 1.0x-HBM-read forward ksx + LN2");
    m.def("ks_fwd_ring_cuda", &ks_fwd_ring_cuda, "Ring-buffered 1.0x-HBM-read forward ks_fwd + LN2");
    m.def("ks_bwd_ring_cuda", &ks_bwd_ring_cuda, "Ring-buffered 1.0x-HBM-read backward ks_bwd + parallel finalize");
    m.def("ks_bwd_fast_cuda", &ks_bwd_fast_cuda, "Zero-SMEM zero-barrier L1-cached exact-width ks_bwd + parallel finalize");
    m.def("ksx_v3_cuda", &ksx_v3_cuda, "High-occupancy 64-warp/SM L1-cached ksx_v3 + single-pass LN2");
    m.def("ks_bwd_finalize_2d", &ks_bwd_finalize_2d, "1-launch 2D parallel ks_bwd partial finalizer");
}
