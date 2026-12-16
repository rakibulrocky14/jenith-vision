// Hopper (sm_90a) & Blackwell (sm_100a) High-Occupancy 1.0x-Read Ring-Buffered
// Fused ksx + LN2 + Cascade Forward Megakernel for Jenith Vision V3.4 Inference.
//
// Upgrades over v1:
//   * 128-bit coalesced uint4 rolling SMEM ring buffer for x0 in Phase 1 (1.0x HBM read vs 3.0x!)
//     overlaid on s_c1 (zero extra SMEM cost!).
//   * S2 (14x14, C=384): 28 warps (896 threads) = 2x occupancy + 2 parallel 64-ch cascade chunks
//     (only 3 sync iterations instead of 6!) + supports BOTH d_ks=1 and d_ks=2!
//   * S2 (14x14, C=512): w128 Stage 2 fused ksx+LN2+cascade (eliminates h2 HBM round-trip!).
//   * S3 (7x7, C=768): 14 warps (448 threads), 108 KB SMEM -> 2 CTAs/SM = 28 warps/SM (2.33x occ!)
//     with 1.0x uint4 ring read!
//   * S3 (7x7, C=1024, 1408, 2048): w128, w176, w256 Stage 3 fused ksx+LN2+cascade!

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

__device__ __forceinline__ float2 f2_mul(float2 a, float2 b) {
    return make_float2(a.x * b.x, a.y * b.y);
}

__device__ __forceinline__ float2 f2_fma(float2 a, float2 b, float2 c) {
    return make_float2(fmaf(a.x, b.x, c.x), fmaf(a.y, b.y, c.y));
}

__device__ __forceinline__ float2 norm_bf2(__nv_bfloat162 raw_bf, float2 rmr) {
    float2 v = bf2_to_f2(raw_bf);
    return make_float2(fmaf(v.x, rmr.x, rmr.y), fmaf(v.y, rmr.x, rmr.y));
}

__device__ __forceinline__ float2 norm_bf2_raw(__nv_bfloat162 raw_bf, float2 rmr, float2& raw) {
    float2 v = bf2_to_f2(raw_bf);
    raw = v;
    return make_float2(fmaf(v.x, rmr.x, rmr.y), fmaf(v.y, rmr.x, rmr.y));
}

// ============================================================================
// 1. S2 (H=14, W=14) Fused ksx + LN2 + Cascade Forward
//    C_VAL=384: N_PAR=2 (28 warps=896 thr), USE_RING=true (R_STEP=4 for D=1, R_STEP=2 for D=2)
//    C_VAL=512: N_PAR=1 (14 warps=448 thr), USE_RING=false (227.8 KB SMEM)
// ============================================================================
template <int C_VAL, int D_KS, bool USE_RING, int N_PAR>
__global__ void __launch_bounds__(14 * N_PAR * 32, 1) ksx_cas_14x14_k(
    const uint4* __restrict__ x0_u4,
    const __nv_bfloat162* __restrict__ x0,
    const float* __restrict__ st0,
    const float2* __restrict__ wt,
    const float2* __restrict__ av,
    const float2* __restrict__ bv,
    const float2* __restrict__ gamma2,
    const float2* __restrict__ beta2,
    const float2* __restrict__ w1,
    const float2* __restrict__ w2,
    const float2* __restrict__ al1_p,
    const float2* __restrict__ al2_p,
    const float2* __restrict__ be1_p,
    const float2* __restrict__ be2_p,
    __nv_bfloat162* __restrict__ x1_out,
    __nv_bfloat162* __restrict__ out_a,
    __nv_bfloat162* __restrict__ out_b,
    int64_t NTOK, float eps2
) {
    constexpr int H = 14, W = 14, HW = 196;
    constexpr int C2 = C_VAL / 2;
    constexpr int C8 = C_VAL / 8;
    constexpr int NW = 14 * N_PAR;          // 28 for C=384, 14 for C=512
    constexpr int NTHR = NW * 32;           // 896 or 448
    constexpr int CPL = C2 / 32;            // 6 for C=384, 8 for C=512
    constexpr int R_STEP = (D_KS == 1) ? 4 : 2;
    constexpr int R_RING = R_STEP + 2 * D_KS;   // 6 rows for both D=1 and D=2!

    extern __shared__ __align__(128) uint8_t smem_raw[];
    float2* s_rmr = reinterpret_cast<float2*>(smem_raw);
    __nv_bfloat162* s_h2 = reinterpret_cast<__nv_bfloat162*>(smem_raw + 2048);
    uint8_t* s_tail = smem_raw + 2048 + HW * C2 * sizeof(__nv_bfloat162);
    __nv_bfloat162* s_ring = reinterpret_cast<__nv_bfloat162*>(s_tail);
    uint4* s_ring_u4 = reinterpret_cast<uint4*>(s_tail);
    __nv_bfloat162* s_c1 = reinterpret_cast<__nv_bfloat162*>(s_tail);

    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int64_t img = (int64_t)b * HW;

    if (tid < HW) {
        float m = __ldg(st0 + img + tid);
        float r = __ldg(st0 + NTOK + img + tid);
        s_rmr[tid] = make_float2(r, -m * r);
    }
    __syncthreads();

    // ---- Phase 1: ksx stencil -> write x1_out (HBM) & s_h2 (SMEM) ----
    if constexpr (USE_RING) {
        const int rslot = tid / C2;
        const int c2 = tid - rslot * C2;
        const bool active = (rslot < R_STEP);
        float2 wk[9];
        float2 a = make_float2(0.f, 0.f), bb = make_float2(0.f, 0.f);
        if (active) {
            #pragma unroll
            for (int k = 0; k < 9; ++k) wk[k] = __ldg(wt + k * C2 + c2);
            a = __ldg(av + (int64_t)b * C2 + c2);
            bb = __ldg(bv + (int64_t)b * C2 + c2);
        }
        __nv_bfloat162* xo = x1_out + img * C2 + c2;
        int prev_r_hi = -1;

        #pragma unroll 1
        for (int y_blk = 0; y_blk < H; y_blk += R_STEP) {
            const int y_end = (y_blk + R_STEP < H) ? (y_blk + R_STEP) : H;
            const int r_lo = (y_blk == 0) ? 0 : (prev_r_hi + 1);
            const int r_hi = (y_end - 1 + D_KS < H) ? (y_end - 1 + D_KS) : (H - 1);
            const int n_load = (r_hi >= r_lo) ? (r_hi - r_lo + 1) : 0;

            // Cooperative 128-bit uint4 coalesced load of newly entering rows (1.0x HBM read!)
            const int total_u4 = n_load * W * C8;
            for (int idx = tid; idx < total_u4; idx += NTHR) {
                int tmp = idx / C8;
                int c8 = idx - tmp * C8;
                int dr = tmp / W;
                int x = tmp - dr * W;
                int gy = r_lo + dr;
                int slot = gy % R_RING;
                s_ring_u4[(slot * W + x) * C8 + c8] = __ldg(x0_u4 + (img + gy * W + x) * C8 + c8);
            }
            prev_r_hi = r_hi;
            __syncthreads();

            const int y = y_blk + rslot;
            if (active && y < y_end) {
                const int yu_g = refl(y - D_KS, H);
                const int yd_g = refl(y + D_KS, H);
                const int su = (yu_g % R_RING) * W;
                const int sm = (y    % R_RING) * W;
                const int sd = (yd_g % R_RING) * W;
                const int ru = yu_g * W;
                const int rm = y * W;
                const int rd = yd_g * W;

                #pragma unroll
                for (int pp = 0; pp < D_KS; ++pp) {
                    const int xl = refl(pp - D_KS, W);
                    float2 Lu = norm_bf2(s_ring[(su + xl) * C2 + c2], s_rmr[ru + xl]);
                    float2 Lm = norm_bf2(s_ring[(sm + xl) * C2 + c2], s_rmr[rm + xl]);
                    float2 Ld = norm_bf2(s_ring[(sd + xl) * C2 + c2], s_rmr[rd + xl]);
                    float2 Cu = norm_bf2(s_ring[(su + pp) * C2 + c2], s_rmr[ru + pp]);
                    float2 Cd = norm_bf2(s_ring[(sd + pp) * C2 + c2], s_rmr[rd + pp]);
                    float2 rawC;
                    float2 Cm = norm_bf2_raw(s_ring[(sm + pp) * C2 + c2], s_rmr[rm + pp], rawC);
                    #pragma unroll 2
                    for (int x = pp; x < W; x += D_KS) {
                        const int xr = refl(x + D_KS, W);
                        float2 Ru = norm_bf2(s_ring[(su + xr) * C2 + c2], s_rmr[ru + xr]);
                        float2 Rd = norm_bf2(s_ring[(sd + xr) * C2 + c2], s_rmr[rd + xr]);
                        float2 rawR;
                        float2 Rm = norm_bf2_raw(s_ring[(sm + xr) * C2 + c2], s_rmr[rm + xr], rawR);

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
                        xo[(rm + x) * C2] = o;
                        s_h2[(rm + x) * C2 + c2] = o;
                        Lu = Cu; Lm = Cm; Ld = Cd;
                        Cu = Ru; Cm = Rm; Cd = Rd;
                        rawC = rawR;
                    }
                }
            }
            __syncthreads();
        }
    } else {
        // Direct L1-cached __ldg path (e.g., C=512 where s_h2 takes 200 KB)
        if (tid < C2) {
            const int c2 = tid;
            const __nv_bfloat162* xi = x0 + img * C2 + c2;
            __nv_bfloat162* xo = x1_out + img * C2 + c2;
            float2 wk[9];
            #pragma unroll
            for (int k = 0; k < 9; ++k) wk[k] = __ldg(wt + k * C2 + c2);
            const float2 a = __ldg(av + (int64_t)b * C2 + c2);
            const float2 bb = __ldg(bv + (int64_t)b * C2 + c2);

            #pragma unroll 1
            for (int y = 0; y < H; ++y) {
                const int ru = refl(y - D_KS, H) * W;
                const int rm = y * W;
                const int rd = refl(y + D_KS, H) * W;
                #pragma unroll
                for (int pp = 0; pp < D_KS; ++pp) {
                    const int xl = refl(pp - D_KS, W);
                    float2 Lu = norm_bf2(__ldg(xi + (int64_t)(ru + xl) * C2), s_rmr[ru + xl]);
                    float2 Lm = norm_bf2(__ldg(xi + (int64_t)(rm + xl) * C2), s_rmr[rm + xl]);
                    float2 Ld = norm_bf2(__ldg(xi + (int64_t)(rd + xl) * C2), s_rmr[rd + xl]);
                    float2 Cu = norm_bf2(__ldg(xi + (int64_t)(ru + pp) * C2), s_rmr[ru + pp]);
                    float2 Cd = norm_bf2(__ldg(xi + (int64_t)(rd + pp) * C2), s_rmr[rd + pp]);
                    float2 rawC;
                    float2 Cm = norm_bf2_raw(__ldg(xi + (int64_t)(rm + pp) * C2), s_rmr[rm + pp], rawC);
                    #pragma unroll 2
                    for (int x = pp; x < W; x += D_KS) {
                        const int xr = refl(x + D_KS, W);
                        float2 Ru = norm_bf2(__ldg(xi + (int64_t)(ru + xr) * C2), s_rmr[ru + xr]);
                        float2 Rd = norm_bf2(__ldg(xi + (int64_t)(rd + xr) * C2), s_rmr[rd + xr]);
                        float2 rawR;
                        float2 Rm = norm_bf2_raw(__ldg(xi + (int64_t)(rm + xr) * C2), s_rmr[rm + xr], rawR);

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
                        xo[(rm + x) * C2] = o;
                        s_h2[(rm + x) * C2 + c2] = o;
                        Lu = Cu; Lm = Cm; Ld = Cd;
                        Cu = Ru; Cm = Rm; Cd = Rd;
                        rawC = rawR;
                    }
                }
            }
        }
        __syncthreads();
    }

    // ---- Phase 2: Single-pass register LN2 across all 196 tokens ----
    {
        float2 gm[CPL], bt[CPL];
        #pragma unroll
        for (int i = 0; i < CPL; ++i) {
            int idx = i * 32 + lane;
            gm[i] = __ldg(gamma2 + idx);
            bt[i] = __ldg(beta2 + idx);
        }
        constexpr float invC = 1.0f / (float)C_VAL;
        for (int tok = warp; tok < HW; tok += NW) {
            __nv_bfloat162* sp = s_h2 + tok * C2;
            float2 vals[CPL];
            float s = 0.f;
            #pragma unroll
            for (int i = 0; i < CPL; ++i) {
                vals[i] = bf2_to_f2(sp[i * 32 + lane]);
                s += vals[i].x + vals[i].y;
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
            float mean = s * invC;
            float q = 0.f;
            #pragma unroll
            for (int i = 0; i < CPL; ++i) {
                float dx = vals[i].x - mean;
                float dy = vals[i].y - mean;
                q += dx * dx + dy * dy;
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
            float rstd = rsqrtf(q * invC + eps2);
            #pragma unroll
            for (int i = 0; i < CPL; ++i) {
                float nx = (vals[i].x - mean) * rstd * gm[i].x + bt[i].x;
                float ny = (vals[i].y - mean) * rstd * gm[i].y + bt[i].y;
                sp[i * 32 + lane] = f2_to_bf2(make_float2(nx, ny));
            }
        }
    }
    __syncthreads();

    // ---- Phase 3+4: Cascade forward (N_PAR parallel 64-ch chunks!) ----
    {
        const int sub_c = (N_PAR == 1) ? 0 : (warp / H);   // 0 or 1
        const int ty    = (N_PAR == 1) ? warp : (warp - sub_c * H); // 0..13
        const int ym = ty * W;
        const int yu1 = refl(ty - 1, H) * W;
        const int yd1 = refl(ty + 1, H) * W;
        const int yu2 = refl(ty - 2, H) * W;
        const int yd2 = refl(ty + 2, H) * W;
        __nv_bfloat162* my_c1 = s_c1 + sub_c * HW * 32;

        constexpr int N_ITERS = (C_VAL / 64) / N_PAR;
        #pragma unroll 1
        for (int it = 0; it < N_ITERS; ++it) {
            const int c2 = (it * N_PAR + sub_c) * 32 + lane;
            const int64_t img_off = img * C2 + c2;

            // Step 3: c1 = S_{d1=1}(h2) -> my_c1
            {
                float2 u[9];
                #pragma unroll
                for (int k = 0; k < 9; ++k) u[k] = __ldg(w1 + k * C2 + c2);
                float2 uL = bf2_to_f2(s_h2[(yu1 + 1) * C2 + c2]);
                float2 mL = bf2_to_f2(s_h2[(ym  + 1) * C2 + c2]);
                float2 dL = bf2_to_f2(s_h2[(yd1 + 1) * C2 + c2]);
                float2 uC = bf2_to_f2(s_h2[(yu1 + 0) * C2 + c2]);
                float2 mC = bf2_to_f2(s_h2[(ym  + 0) * C2 + c2]);
                float2 dC = bf2_to_f2(s_h2[(yd1 + 0) * C2 + c2]);
                #pragma unroll 2
                for (int tx = 0; tx < W; ++tx) {
                    const int xr = (tx + 1 < W) ? (tx + 1) : (W - 2);
                    float2 uR = bf2_to_f2(s_h2[(yu1 + xr) * C2 + c2]);
                    float2 mR = bf2_to_f2(s_h2[(ym  + xr) * C2 + c2]);
                    float2 dR = bf2_to_f2(s_h2[(yd1 + xr) * C2 + c2]);
                    float2 acc = f2_mul(u[0], mC);
                    acc = f2_fma(u[1], uC, acc);
                    acc = f2_fma(u[2], dC, acc);
                    acc = f2_fma(u[3], mL, acc);
                    acc = f2_fma(u[4], mR, acc);
                    acc = f2_fma(u[5], uL, acc);
                    acc = f2_fma(u[6], uR, acc);
                    acc = f2_fma(u[7], dL, acc);
                    acc = f2_fma(u[8], dR, acc);
                    my_c1[(ym + tx) * 32 + lane] = f2_to_bf2(acc);
                    uL = uC; mL = mC; dL = dC;
                    uC = uR; mC = mR; dC = dR;
                }
            }
            __syncthreads();

            // Step 4: c2 = S_{d2=2}(c1) -> write a, b
            {
                float2 u[9];
                #pragma unroll
                for (int k = 0; k < 9; ++k) u[k] = __ldg(w2 + k * C2 + c2);
                const float2 al1 = __ldg(al1_p + c2), al2 = __ldg(al2_p + c2);
                const float2 be1 = __ldg(be1_p + c2), be2 = __ldg(be2_p + c2);
                #pragma unroll
                for (int parity = 0; parity < 2; ++parity) {
                    const int xl0 = (parity == 0) ? 2 : 1;
                    float2 uL = bf2_to_f2(my_c1[(yu2 + xl0) * 32 + lane]);
                    float2 mL = bf2_to_f2(my_c1[(ym  + xl0) * 32 + lane]);
                    float2 dL = bf2_to_f2(my_c1[(yd2 + xl0) * 32 + lane]);
                    float2 uC = bf2_to_f2(my_c1[(yu2 + parity) * 32 + lane]);
                    float2 mC = bf2_to_f2(my_c1[(ym  + parity) * 32 + lane]);
                    float2 dC = bf2_to_f2(my_c1[(yd2 + parity) * 32 + lane]);
                    #pragma unroll 2
                    for (int tx = parity; tx < W; tx += 2) {
                        const int xr = (tx + 2 < W) ? (tx + 2) : (2 * (W - 1) - (tx + 2));
                        float2 uR = bf2_to_f2(my_c1[(yu2 + xr) * 32 + lane]);
                        float2 mR = bf2_to_f2(my_c1[(ym  + xr) * 32 + lane]);
                        float2 dR = bf2_to_f2(my_c1[(yd2 + xr) * 32 + lane]);
                        float2 c2v = f2_mul(u[0], mC);
                        c2v = f2_fma(u[1], uC, c2v);
                        c2v = f2_fma(u[2], dC, c2v);
                        c2v = f2_fma(u[3], mL, c2v);
                        c2v = f2_fma(u[4], mR, c2v);
                        c2v = f2_fma(u[5], uL, c2v);
                        c2v = f2_fma(u[6], uR, c2v);
                        c2v = f2_fma(u[7], dL, c2v);
                        c2v = f2_fma(u[8], dR, c2v);

                        float2 hc = bf2_to_f2(s_h2[(ym + tx) * C2 + c2]);
                        int64_t off = img_off + (int64_t)(ym + tx) * C2;
                        out_a[off] = f2_to_bf2(f2_fma(al2, c2v, f2_fma(al1, mC, hc)));
                        out_b[off] = f2_to_bf2(f2_fma(be2, c2v, f2_fma(be1, mC, hc)));
                        uL = uC; mL = mC; dL = dC;
                        uC = uR; mC = mR; dC = dR;
                    }
                }
            }
            if (it + 1 < N_ITERS) __syncthreads();
        }
    }
}

// ============================================================================
// 2. S3 (H=7, W=7) High-Occupancy Fused ksx + LN2 + Cascade Forward
//    14 warps (448 threads = 2 parallel 64-ch chunks x 7 rows!).
//    C_VAL=768 (D=1): 108 KB SMEM -> 2 CTAs/SM = 28 warps/SM + 1.0x uint4 ring read!
//    Also supports C_VAL = 1024 (w128), 1408 (w176), 2048 (w256)!
// ============================================================================
template <int C_VAL, int D_KS, bool USE_RING>
__global__ void __launch_bounds__(448, (C_VAL == 768 && (D_KS == 1 || !USE_RING)) ? 2 : 1)
ksx_cas_7x7_k(
    const uint4* __restrict__ x0_u4,
    const __nv_bfloat162* __restrict__ x0,
    const float* __restrict__ st0,
    const float2* __restrict__ wt,
    const float2* __restrict__ av,
    const float2* __restrict__ bv,
    const float2* __restrict__ gamma2,
    const float2* __restrict__ beta2,
    const float2* __restrict__ w1,
    const float2* __restrict__ w2,
    const float2* __restrict__ al1_p,
    const float2* __restrict__ al2_p,
    const float2* __restrict__ be1_p,
    const float2* __restrict__ be2_p,
    __nv_bfloat162* __restrict__ x1_out,
    __nv_bfloat162* __restrict__ out_a,
    __nv_bfloat162* __restrict__ out_b,
    int64_t NTOK, float eps2
) {
    constexpr int H = 7, W = 7, HW = 49;
    constexpr int C2 = C_VAL / 2;
    constexpr int C8 = C_VAL / 8;
    constexpr int NW = 14;
    constexpr int NTHR = 448;
    constexpr int CPL = C2 / 32;            // 12 (C=768), 16 (C=1024), 22 (C=1408), 32 (C=2048)
    constexpr bool CACHE_LN = (CPL <= 16);
    constexpr int R_RING = 1 + 2 * D_KS;    // 3 rows for D=1, 5 rows for D=2

    extern __shared__ __align__(128) uint8_t smem_raw[];
    float2* s_rmr = reinterpret_cast<float2*>(smem_raw);
    __nv_bfloat162* s_h2 = reinterpret_cast<__nv_bfloat162*>(smem_raw + 512);
    uint8_t* s_tail = smem_raw + 512 + HW * C2 * sizeof(__nv_bfloat162);
    __nv_bfloat162* s_ring = reinterpret_cast<__nv_bfloat162*>(s_tail);
    uint4* s_ring_u4 = reinterpret_cast<uint4*>(s_tail);
    __nv_bfloat162* s_c1 = reinterpret_cast<__nv_bfloat162*>(s_tail);

    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int64_t img = (int64_t)b * HW;

    if (tid < HW) {
        float m = __ldg(st0 + img + tid);
        float r = __ldg(st0 + NTOK + img + tid);
        s_rmr[tid] = make_float2(r, -m * r);
    }
    __syncthreads();

    // ---- Phase 1: ksx stencil ----
    if constexpr (USE_RING) {
        int prev_r_hi = -1;
        #pragma unroll 1
        for (int y = 0; y < H; ++y) {
            const int r_lo = (y == 0) ? 0 : (prev_r_hi + 1);
            const int r_hi = (y + D_KS < H) ? (y + D_KS) : (H - 1);
            const int n_load = (r_hi >= r_lo) ? (r_hi - r_lo + 1) : 0;
            const int total_u4 = n_load * W * C8;
            for (int idx = tid; idx < total_u4; idx += NTHR) {
                int tmp = idx / C8;
                int c8 = idx - tmp * C8;
                int dr = tmp / W;
                int x = tmp - dr * W;
                int gy = r_lo + dr;
                int slot = gy % R_RING;
                s_ring_u4[(slot * W + x) * C8 + c8] = __ldg(x0_u4 + (img + gy * W + x) * C8 + c8);
            }
            prev_r_hi = r_hi;
            __syncthreads();

            const int yu_g = refl(y - D_KS, H);
            const int yd_g = refl(y + D_KS, H);
            const int su = (yu_g % R_RING) * W;
            const int sm = (y    % R_RING) * W;
            const int sd = (yd_g % R_RING) * W;
            const int ru = yu_g * W;
            const int rm = y * W;
            const int rd = yd_g * W;

            for (int c2 = tid; c2 < C2; c2 += NTHR) {
                float2 wk[9];
                #pragma unroll
                for (int k = 0; k < 9; ++k) wk[k] = __ldg(wt + k * C2 + c2);
                const float2 a = __ldg(av + (int64_t)b * C2 + c2);
                const float2 bb = __ldg(bv + (int64_t)b * C2 + c2);
                __nv_bfloat162* xo = x1_out + img * C2 + c2;

                #pragma unroll
                for (int pp = 0; pp < D_KS; ++pp) {
                    const int xl = refl(pp - D_KS, W);
                    float2 Lu = norm_bf2(s_ring[(su + xl) * C2 + c2], s_rmr[ru + xl]);
                    float2 Lm = norm_bf2(s_ring[(sm + xl) * C2 + c2], s_rmr[rm + xl]);
                    float2 Ld = norm_bf2(s_ring[(sd + xl) * C2 + c2], s_rmr[rd + xl]);
                    float2 Cu = norm_bf2(s_ring[(su + pp) * C2 + c2], s_rmr[ru + pp]);
                    float2 Cd = norm_bf2(s_ring[(sd + pp) * C2 + c2], s_rmr[rd + pp]);
                    float2 rawC;
                    float2 Cm = norm_bf2_raw(s_ring[(sm + pp) * C2 + c2], s_rmr[rm + pp], rawC);
                    #pragma unroll 2
                    for (int x = pp; x < W; x += D_KS) {
                        const int xr = refl(x + D_KS, W);
                        float2 Ru = norm_bf2(s_ring[(su + xr) * C2 + c2], s_rmr[ru + xr]);
                        float2 Rd = norm_bf2(s_ring[(sd + xr) * C2 + c2], s_rmr[rd + xr]);
                        float2 rawR;
                        float2 Rm = norm_bf2_raw(s_ring[(sm + xr) * C2 + c2], s_rmr[rm + xr], rawR);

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
                        xo[(rm + x) * C2] = o;
                        s_h2[(rm + x) * C2 + c2] = o;
                        Lu = Cu; Lm = Cm; Ld = Cd;
                        Cu = Ru; Cm = Rm; Cd = Rd;
                        rawC = rawR;
                    }
                }
            }
            __syncthreads();
        }
    } else {
        for (int c2 = tid; c2 < C2; c2 += NTHR) {
            const __nv_bfloat162* xi = x0 + img * C2 + c2;
            __nv_bfloat162* xo = x1_out + img * C2 + c2;
            float2 wk[9];
            #pragma unroll
            for (int k = 0; k < 9; ++k) wk[k] = __ldg(wt + k * C2 + c2);
            const float2 a = __ldg(av + (int64_t)b * C2 + c2);
            const float2 bb = __ldg(bv + (int64_t)b * C2 + c2);

            #pragma unroll 1
            for (int y = 0; y < H; ++y) {
                const int ru = refl(y - D_KS, H) * W;
                const int rm = y * W;
                const int rd = refl(y + D_KS, H) * W;
                #pragma unroll
                for (int pp = 0; pp < D_KS; ++pp) {
                    const int xl = refl(pp - D_KS, W);
                    float2 Lu = norm_bf2(__ldg(xi + (int64_t)(ru + xl) * C2), s_rmr[ru + xl]);
                    float2 Lm = norm_bf2(__ldg(xi + (int64_t)(rm + xl) * C2), s_rmr[rm + xl]);
                    float2 Ld = norm_bf2(__ldg(xi + (int64_t)(rd + xl) * C2), s_rmr[rd + xl]);
                    float2 Cu = norm_bf2(__ldg(xi + (int64_t)(ru + pp) * C2), s_rmr[ru + pp]);
                    float2 Cd = norm_bf2(__ldg(xi + (int64_t)(rd + pp) * C2), s_rmr[rd + pp]);
                    float2 rawC;
                    float2 Cm = norm_bf2_raw(__ldg(xi + (int64_t)(rm + pp) * C2), s_rmr[rm + pp], rawC);
                    #pragma unroll 2
                    for (int x = pp; x < W; x += D_KS) {
                        const int xr = refl(x + D_KS, W);
                        float2 Ru = norm_bf2(__ldg(xi + (int64_t)(ru + xr) * C2), s_rmr[ru + xr]);
                        float2 Rd = norm_bf2(__ldg(xi + (int64_t)(rd + xr) * C2), s_rmr[rd + xr]);
                        float2 rawR;
                        float2 Rm = norm_bf2_raw(__ldg(xi + (int64_t)(rm + xr) * C2), s_rmr[rm + xr], rawR);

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
                        xo[(rm + x) * C2] = o;
                        s_h2[(rm + x) * C2 + c2] = o;
                        Lu = Cu; Lm = Cm; Ld = Cd;
                        Cu = Ru; Cm = Rm; Cd = Rd;
                        rawC = rawR;
                    }
                }
            }
        }
        __syncthreads();
    }

    // ---- Phase 2: LN2 across all 49 tokens (14 warps = 3-4 tokens/warp!) ----
    {
        constexpr float invC = 1.0f / (float)C_VAL;
        if constexpr (CACHE_LN) {
            for (int tok = warp; tok < HW; tok += NW) {
                __nv_bfloat162* sp = s_h2 + tok * C2;
                float2 vals[CPL];
                float s = 0.f;
                #pragma unroll
                for (int i = 0; i < CPL; ++i) {
                    vals[i] = bf2_to_f2(sp[i * 32 + lane]);
                    s += vals[i].x + vals[i].y;
                }
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
                float mean = s * invC;
                float q = 0.f;
                #pragma unroll
                for (int i = 0; i < CPL; ++i) {
                    float dx = vals[i].x - mean;
                    float dy = vals[i].y - mean;
                    q += dx * dx + dy * dy;
                }
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
                float rstd = rsqrtf(q * invC + eps2);
                #pragma unroll
                for (int i = 0; i < CPL; ++i) {
                    int idx = i * 32 + lane;
                    float2 gm = __ldg(gamma2 + idx);
                    float2 bt = __ldg(beta2 + idx);
                    float nx = (vals[i].x - mean) * rstd * gm.x + bt.x;
                    float ny = (vals[i].y - mean) * rstd * gm.y + bt.y;
                    sp[idx] = f2_to_bf2(make_float2(nx, ny));
                }
            }
        } else {
            // 2-pass SMEM LN2 for wide C=1408, 2048 -> zero register spills!
            for (int tok = warp; tok < HW; tok += NW) {
                __nv_bfloat162* sp = s_h2 + tok * C2;
                float s = 0.f;
                for (int i = 0; i < CPL; ++i) {
                    float2 v = bf2_to_f2(sp[i * 32 + lane]);
                    s += v.x + v.y;
                }
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
                float mean = s * invC;
                float q = 0.f;
                for (int i = 0; i < CPL; ++i) {
                    float2 v = bf2_to_f2(sp[i * 32 + lane]);
                    float dx = v.x - mean, dy = v.y - mean;
                    q += dx * dx + dy * dy;
                }
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
                float rstd = rsqrtf(q * invC + eps2);
                for (int i = 0; i < CPL; ++i) {
                    int idx = i * 32 + lane;
                    float2 v = bf2_to_f2(sp[idx]);
                    float2 g = __ldg(gamma2 + idx);
                    float2 bt = __ldg(beta2 + idx);
                    sp[idx] = f2_to_bf2(make_float2(
                        (v.x - mean) * rstd * g.x + bt.x,
                        (v.y - mean) * rstd * g.y + bt.y));
                }
            }
        }
    }
    __syncthreads();

    // ---- Phase 3+4: Cascade forward (2 parallel 64-ch chunks x 7 rows!) ----
    {
        const int sub_c = warp / H;          // 0 or 1
        const int ty    = warp - sub_c * H;  // 0..6
        const int ym = ty * W;
        const int yu1 = refl(ty - 1, H) * W;
        const int yd1 = refl(ty + 1, H) * W;
        const int yu2 = refl(ty - 2, H) * W;
        const int yd2 = refl(ty + 2, H) * W;
        __nv_bfloat162* my_c1 = s_c1 + sub_c * HW * 32;

        constexpr int N_ITERS = (C_VAL / 64) / 2;   // 6 (C=768), 8 (C=1024), 11 (C=1408), 16 (C=2048)
        #pragma unroll 1
        for (int it = 0; it < N_ITERS; ++it) {
            const int c2 = (it * 2 + sub_c) * 32 + lane;
            const int64_t img_off = img * C2 + c2;

            {
                float2 u[9];
                #pragma unroll
                for (int k = 0; k < 9; ++k) u[k] = __ldg(w1 + k * C2 + c2);
                float2 uL = bf2_to_f2(s_h2[(yu1 + 1) * C2 + c2]);
                float2 mL = bf2_to_f2(s_h2[(ym  + 1) * C2 + c2]);
                float2 dL = bf2_to_f2(s_h2[(yd1 + 1) * C2 + c2]);
                float2 uC = bf2_to_f2(s_h2[(yu1 + 0) * C2 + c2]);
                float2 mC = bf2_to_f2(s_h2[(ym  + 0) * C2 + c2]);
                float2 dC = bf2_to_f2(s_h2[(yd1 + 0) * C2 + c2]);
                #pragma unroll 2
                for (int tx = 0; tx < W; ++tx) {
                    const int xr = (tx + 1 < W) ? (tx + 1) : (W - 2);
                    float2 uR = bf2_to_f2(s_h2[(yu1 + xr) * C2 + c2]);
                    float2 mR = bf2_to_f2(s_h2[(ym  + xr) * C2 + c2]);
                    float2 dR = bf2_to_f2(s_h2[(yd1 + xr) * C2 + c2]);
                    float2 acc = f2_mul(u[0], mC);
                    acc = f2_fma(u[1], uC, acc);
                    acc = f2_fma(u[2], dC, acc);
                    acc = f2_fma(u[3], mL, acc);
                    acc = f2_fma(u[4], mR, acc);
                    acc = f2_fma(u[5], uL, acc);
                    acc = f2_fma(u[6], uR, acc);
                    acc = f2_fma(u[7], dL, acc);
                    acc = f2_fma(u[8], dR, acc);
                    my_c1[(ym + tx) * 32 + lane] = f2_to_bf2(acc);
                    uL = uC; mL = mC; dL = dC;
                    uC = uR; mC = mR; dC = dR;
                }
            }
            __syncthreads();

            {
                float2 u[9];
                #pragma unroll
                for (int k = 0; k < 9; ++k) u[k] = __ldg(w2 + k * C2 + c2);
                const float2 al1 = __ldg(al1_p + c2), al2 = __ldg(al2_p + c2);
                const float2 be1 = __ldg(be1_p + c2), be2 = __ldg(be2_p + c2);
                #pragma unroll
                for (int parity = 0; parity < 2; ++parity) {
                    const int xl0 = (parity == 0) ? 2 : 1;
                    float2 uL = bf2_to_f2(my_c1[(yu2 + xl0) * 32 + lane]);
                    float2 mL = bf2_to_f2(my_c1[(ym  + xl0) * 32 + lane]);
                    float2 dL = bf2_to_f2(my_c1[(yd2 + xl0) * 32 + lane]);
                    float2 uC = bf2_to_f2(my_c1[(yu2 + parity) * 32 + lane]);
                    float2 mC = bf2_to_f2(my_c1[(ym  + parity) * 32 + lane]);
                    float2 dC = bf2_to_f2(my_c1[(yd2 + parity) * 32 + lane]);
                    #pragma unroll 2
                    for (int tx = parity; tx < W; tx += 2) {
                        const int xr = (tx + 2 < W) ? (tx + 2) : (2 * (W - 1) - (tx + 2));
                        float2 uR = bf2_to_f2(my_c1[(yu2 + xr) * 32 + lane]);
                        float2 mR = bf2_to_f2(my_c1[(ym  + xr) * 32 + lane]);
                        float2 dR = bf2_to_f2(my_c1[(yd2 + xr) * 32 + lane]);
                        float2 c2v = f2_mul(u[0], mC);
                        c2v = f2_fma(u[1], uC, c2v);
                        c2v = f2_fma(u[2], dC, c2v);
                        c2v = f2_fma(u[3], mL, c2v);
                        c2v = f2_fma(u[4], mR, c2v);
                        c2v = f2_fma(u[5], uL, c2v);
                        c2v = f2_fma(u[6], uR, c2v);
                        c2v = f2_fma(u[7], dL, c2v);
                        c2v = f2_fma(u[8], dR, c2v);

                        float2 hc = bf2_to_f2(s_h2[(ym + tx) * C2 + c2]);
                        int64_t off = img_off + (int64_t)(ym + tx) * C2;
                        out_a[off] = f2_to_bf2(f2_fma(al2, c2v, f2_fma(al1, mC, hc)));
                        out_b[off] = f2_to_bf2(f2_fma(be2, c2v, f2_fma(be1, mC, hc)));
                        uL = uC; mL = mC; dL = dC;
                        uC = uR; mC = mR; dC = dR;
                    }
                }
            }
            if (it + 1 < N_ITERS) __syncthreads();
        }
    }
}

static void ensure_smem(const void* fn, int bytes) {
    if (bytes > 48000) {
        cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    }
}

std::vector<torch::Tensor> ksx_cas_fwd_infer(
    torch::Tensor x0, torch::Tensor st0, torch::Tensor wt, torch::Tensor av, torch::Tensor bv,
    torch::Tensor gamma2, torch::Tensor beta2, int64_t d_ks, double eps2,
    torch::Tensor cs, torch::Tensor al1, torch::Tensor al2, torch::Tensor be1, torch::Tensor be2
) {
    const int B = x0.size(0);
    const int H = x0.size(1);
    const int W = x0.size(2);
    const int C = x0.size(3);
    const int64_t NTOK = (int64_t)B * H * W;
    auto stream = at::cuda::getCurrentCUDAStream();

    auto x1 = torch::empty_like(x0);
    auto a = torch::empty_like(x0);
    auto b = torch::empty_like(x0);

    const float* w1_p = cs.data_ptr<float>();
    const float* w2_p = w1_p + 9 * C;

    auto launch_14 = [&](auto c_tag, auto d_tag, auto ring_tag, auto npar_tag) {
        constexpr int CV = decltype(c_tag)::value;
        constexpr int DD = decltype(d_tag)::value;
        constexpr bool UR = decltype(ring_tag)::value;
        constexpr int NP = decltype(npar_tag)::value;
        constexpr int C2 = CV / 2;
        constexpr int R_RING = ((DD == 1) ? 4 : 2) + 2 * DD;
        constexpr int ring_bytes = UR ? (R_RING * 14 * C2 * (int)sizeof(__nv_bfloat162)) : 0;
        constexpr int c1_bytes = NP * 196 * 32 * (int)sizeof(__nv_bfloat162);
        constexpr int tail_bytes = (ring_bytes > c1_bytes) ? ring_bytes : c1_bytes;
        constexpr int smem = 2048 + 196 * C2 * (int)sizeof(__nv_bfloat162) + tail_bytes;
        ensure_smem((const void*)ksx_cas_14x14_k<CV, DD, UR, NP>, smem);
        ksx_cas_14x14_k<CV, DD, UR, NP><<<B, 14 * NP * 32, smem, stream>>>(
            reinterpret_cast<const uint4*>(x0.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat162*>(x0.data_ptr<at::BFloat16>()),
            st0.data_ptr<float>(), reinterpret_cast<const float2*>(wt.data_ptr<float>()),
            reinterpret_cast<const float2*>(av.data_ptr<float>()), reinterpret_cast<const float2*>(bv.data_ptr<float>()),
            reinterpret_cast<const float2*>(gamma2.data_ptr<float>()), reinterpret_cast<const float2*>(beta2.data_ptr<float>()),
            reinterpret_cast<const float2*>(w1_p), reinterpret_cast<const float2*>(w2_p),
            reinterpret_cast<const float2*>(al1.data_ptr<float>()), reinterpret_cast<const float2*>(al2.data_ptr<float>()),
            reinterpret_cast<const float2*>(be1.data_ptr<float>()), reinterpret_cast<const float2*>(be2.data_ptr<float>()),
            reinterpret_cast<__nv_bfloat162*>(x1.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat162*>(a.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat162*>(b.data_ptr<at::BFloat16>()), NTOK, (float)eps2);
    };

    auto launch_7 = [&](auto c_tag, auto d_tag, auto ring_tag) {
        constexpr int CV = decltype(c_tag)::value;
        constexpr int DD = decltype(d_tag)::value;
        constexpr bool UR = decltype(ring_tag)::value;
        constexpr int C2 = CV / 2;
        constexpr int R_RING = 1 + 2 * DD;
        constexpr int ring_bytes = UR ? (R_RING * 7 * C2 * (int)sizeof(__nv_bfloat162)) : 0;
        constexpr int c1_bytes = 2 * 49 * 32 * (int)sizeof(__nv_bfloat162);
        constexpr int tail_bytes = (ring_bytes > c1_bytes) ? ring_bytes : c1_bytes;
        constexpr int smem = 512 + 49 * C2 * (int)sizeof(__nv_bfloat162) + tail_bytes;
        ensure_smem((const void*)ksx_cas_7x7_k<CV, DD, UR>, smem);
        ksx_cas_7x7_k<CV, DD, UR><<<B, 14 * 32, smem, stream>>>(
            reinterpret_cast<const uint4*>(x0.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat162*>(x0.data_ptr<at::BFloat16>()),
            st0.data_ptr<float>(), reinterpret_cast<const float2*>(wt.data_ptr<float>()),
            reinterpret_cast<const float2*>(av.data_ptr<float>()), reinterpret_cast<const float2*>(bv.data_ptr<float>()),
            reinterpret_cast<const float2*>(gamma2.data_ptr<float>()), reinterpret_cast<const float2*>(beta2.data_ptr<float>()),
            reinterpret_cast<const float2*>(w1_p), reinterpret_cast<const float2*>(w2_p),
            reinterpret_cast<const float2*>(al1.data_ptr<float>()), reinterpret_cast<const float2*>(al2.data_ptr<float>()),
            reinterpret_cast<const float2*>(be1.data_ptr<float>()), reinterpret_cast<const float2*>(be2.data_ptr<float>()),
            reinterpret_cast<__nv_bfloat162*>(x1.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat162*>(a.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat162*>(b.data_ptr<at::BFloat16>()), NTOK, (float)eps2);
    };

    if (H == 14 && W == 14 && C == 384) {
        if (d_ks == 1) launch_14(std::integral_constant<int,384>{}, std::integral_constant<int,1>{}, std::true_type{}, std::integral_constant<int,2>{});
        else           launch_14(std::integral_constant<int,384>{}, std::integral_constant<int,2>{}, std::true_type{}, std::integral_constant<int,2>{});
    } else if (H == 14 && W == 14 && C == 512) {
        if (d_ks == 1) launch_14(std::integral_constant<int,512>{}, std::integral_constant<int,1>{}, std::false_type{}, std::integral_constant<int,1>{});
        else           launch_14(std::integral_constant<int,512>{}, std::integral_constant<int,2>{}, std::false_type{}, std::integral_constant<int,1>{});
    } else if (H == 7 && W == 7 && C == 768) {
        if (d_ks == 1) launch_7(std::integral_constant<int,768>{}, std::integral_constant<int,1>{}, std::true_type{});
        else           launch_7(std::integral_constant<int,768>{}, std::integral_constant<int,2>{}, std::false_type{});
    } else if (H == 7 && W == 7 && C == 1024) {
        if (d_ks == 1) launch_7(std::integral_constant<int,1024>{}, std::integral_constant<int,1>{}, std::true_type{});
        else           launch_7(std::integral_constant<int,1024>{}, std::integral_constant<int,2>{}, std::true_type{});
    } else if (H == 7 && W == 7 && C == 1408) {
        if (d_ks == 1) launch_7(std::integral_constant<int,1408>{}, std::integral_constant<int,1>{}, std::true_type{});
        else           launch_7(std::integral_constant<int,1408>{}, std::integral_constant<int,2>{}, std::false_type{});
    } else if (H == 7 && W == 7 && C == 2048) {
        if (d_ks == 1) launch_7(std::integral_constant<int,2048>{}, std::integral_constant<int,1>{}, std::false_type{});
        else           launch_7(std::integral_constant<int,2048>{}, std::integral_constant<int,2>{}, std::false_type{});
    } else {
        TORCH_CHECK(false, "ksx_cas_fwd_infer unsupported shape (", H, ",", W, ",", C, ")");
    }
    return {x1, a, b};
}

} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("ksx_cas_fwd_infer", &ksx_cas_fwd_infer, "Ring-buffered fused ksx + LN2 + cascade forward for inference S2/S3");
}
