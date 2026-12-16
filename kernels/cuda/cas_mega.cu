// Hopper (sm_90a) & Blackwell (sm_100a) in-SMEM fused Cascade Forward & Backward Megakernels for Jenith Vision V3.4.
// Replaces:
//   Forward : st_fwd + cas_fwd                         (5 HBM passes -> 3 HBM passes, c1 stays in SMEM)
//   Backward: cas_bwd2 + ks_bwd_t + add + ks_bwd_c + add (14 HBM passes -> 4 HBM passes, recomputes c1 in SMEM!)
//
// Exact channel widths (BC=64 for bf16 -> 32 threads x bfloat162 = 128B/warp coalesced, 0 SMEM bank conflicts;
// BC=32 for fp32 -> 32 threads x float = 128B/warp coalesced, 0 SMEM bank conflicts).
// 100% bit-deterministic: no global atomics; per-CTA partials summed cleanly in fp32.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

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
// 1. WHOLE-IMAGE FUSED CASCADE FORWARD (HW <= 256, BF16, BC=64, 256 threads)
// ============================================================================
// Grid: (B, ceil(C / 64)), Block: 256 (8 warps, each warp owns 1 token at a time across 64 channels)
__global__ void cas_fwd_whole_bf16_k(
    const __nv_bfloat162* __restrict__ h2,   // (B, HW, C/2)
    const float2* __restrict__ w1,           // (9, C/2)
    const float2* __restrict__ w2,           // (9, C/2)
    const float2* __restrict__ al1_p,        // (C/2,)
    const float2* __restrict__ al2_p,
    const float2* __restrict__ be1_p,
    const float2* __restrict__ be2_p,
    __nv_bfloat162* __restrict__ out_a,      // (B, HW, C/2)
    __nv_bfloat162* __restrict__ out_b,      // (B, HW, C/2)
    __nv_bfloat162* __restrict__ out_c1,     // optional (B, HW, C/2) or nullptr
    int H, int W, int C2, int d1, int d2
) {
    extern __shared__ __nv_bfloat162 smem[];
    const int HW = H * W;
    const int b = blockIdx.x;
    const int c2_base = blockIdx.y * 32;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int c2 = c2_base + lane;
    const bool vc = c2 < C2;

    __nv_bfloat162* s_h2 = smem;
    __nv_bfloat162* s_c1 = smem + HW * 32;

    // Load tap weights & mixing scalars into registers (warp-uniform channel offsets)
    float2 u1[9], u2[9];
    float2 al1 = make_float2(0.f, 0.f), al2 = make_float2(0.f, 0.f);
    float2 be1 = make_float2(0.f, 0.f), be2 = make_float2(0.f, 0.f);
    if (vc) {
        #pragma unroll
        for (int k = 0; k < 9; ++k) {
            u1[k] = w1[k * C2 + c2];
            u2[k] = w2[k * C2 + c2];
        }
        al1 = al1_p[c2];
        al2 = al2_p[c2];
        be1 = be1_p[c2];
        be2 = be2_p[c2];
    }

    const int64_t img_off = (int64_t)b * HW * C2 + c2;

    // Step 1: Load entire image slice h2 into SMEM (coalesced 128B/warp)
    for (int tok = warp; tok < HW; tok += 8) {
        __nv_bfloat162 v = vc ? __ldg(h2 + img_off + (int64_t)tok * C2) : __float2bfloat162_rn(0.f);
        s_h2[tok * 32 + lane] = v;
    }
    __syncthreads();

    // Step 2: Compute c1 = bf16(S_{d1}(h2; w1)) into SMEM (and optionally HBM)
    for (int tok = warp; tok < HW; tok += 8) {
        int ty = tok / W;
        int tx = tok - ty * W;
        int yu = refl(ty - d1, H) * W;
        int ym = ty * W;
        int yd = refl(ty + d1, H) * W;
        int xl = refl(tx - d1, W);
        int xr = refl(tx + d1, W);

        float2 acc = f2_mul(u1[0], bf2_to_f2(s_h2[(ym + tx) * 32 + lane]));
        acc = f2_fma(u1[1], bf2_to_f2(s_h2[(yu + tx) * 32 + lane]), acc);
        acc = f2_fma(u1[2], bf2_to_f2(s_h2[(yd + tx) * 32 + lane]), acc);
        acc = f2_fma(u1[3], bf2_to_f2(s_h2[(ym + xl) * 32 + lane]), acc);
        acc = f2_fma(u1[4], bf2_to_f2(s_h2[(ym + xr) * 32 + lane]), acc);
        acc = f2_fma(u1[5], bf2_to_f2(s_h2[(yu + xl) * 32 + lane]), acc);
        acc = f2_fma(u1[6], bf2_to_f2(s_h2[(yu + xr) * 32 + lane]), acc);
        acc = f2_fma(u1[7], bf2_to_f2(s_h2[(yd + xl) * 32 + lane]), acc);
        acc = f2_fma(u1[8], bf2_to_f2(s_h2[(yd + xr) * 32 + lane]), acc);

        __nv_bfloat162 c1v = f2_to_bf2(acc);
        s_c1[tok * 32 + lane] = c1v;
        if (out_c1 && vc) {
            out_c1[img_off + (int64_t)tok * C2] = c1v;
        }
    }
    __syncthreads();

    // Step 3: Compute c2 = S_{d2}(c1; w2), write a & b to HBM
    for (int tok = warp; tok < HW; tok += 8) {
        int ty = tok / W;
        int tx = tok - ty * W;
        int yu = refl(ty - d2, H) * W;
        int ym = ty * W;
        int yd = refl(ty + d2, H) * W;
        int xl = refl(tx - d2, W);
        int xr = refl(tx + d2, W);

        float2 c1c = bf2_to_f2(s_c1[(ym + tx) * 32 + lane]);
        float2 c2 = f2_mul(u2[0], c1c);
        c2 = f2_fma(u2[1], bf2_to_f2(s_c1[(yu + tx) * 32 + lane]), c2);
        c2 = f2_fma(u2[2], bf2_to_f2(s_c1[(yd + tx) * 32 + lane]), c2);
        c2 = f2_fma(u2[3], bf2_to_f2(s_c1[(ym + xl) * 32 + lane]), c2);
        c2 = f2_fma(u2[4], bf2_to_f2(s_c1[(ym + xr) * 32 + lane]), c2);
        c2 = f2_fma(u2[5], bf2_to_f2(s_c1[(yu + xl) * 32 + lane]), c2);
        c2 = f2_fma(u2[6], bf2_to_f2(s_c1[(yu + xr) * 32 + lane]), c2);
        c2 = f2_fma(u2[7], bf2_to_f2(s_c1[(yd + xl) * 32 + lane]), c2);
        c2 = f2_fma(u2[8], bf2_to_f2(s_c1[(yd + xr) * 32 + lane]), c2);

        if (vc) {
            float2 hc = bf2_to_f2(s_h2[tok * 32 + lane]);
            float2 av = f2_fma(al2, c2, f2_fma(al1, c1c, hc));
            float2 bv = f2_fma(be2, c2, f2_fma(be1, c1c, hc));
            int64_t off = img_off + (int64_t)tok * C2;
            out_a[off] = f2_to_bf2(av);
            out_b[off] = f2_to_bf2(bv);
        }
    }
}

// ============================================================================
// 1b. FAST SPECIALIZED WHOLE-IMAGE FUSED CASCADE FORWARD (H=W=14 or 7, D1=1, D2=2)
// ============================================================================
// 1 warp per row (14 warps=448 threads for 14x14; 7 warps=224 threads for 7x7), BC=64.
// Uses 3-column register sliding window (parity-split for D2=2): 3x fewer SMEM loads &
// bf16->fp32 conversions, zero integer division, compile-time folded reflections, 56 warps/SM!
template <int H, int W, int D1, int D2>
__global__ void cas_fwd_fast_bf16_k(
    const __nv_bfloat162* __restrict__ h2,
    const float2* __restrict__ w1,
    const float2* __restrict__ w2,
    const float2* __restrict__ al1_p,
    const float2* __restrict__ al2_p,
    const float2* __restrict__ be1_p,
    const float2* __restrict__ be2_p,
    __nv_bfloat162* __restrict__ out_a,
    __nv_bfloat162* __restrict__ out_b,
    __nv_bfloat162* __restrict__ out_c1,
    int C2
) {
    static_assert(D1 == 1 && D2 == 2, "fast kernel expects D1=1, D2=2");
    constexpr int HW = H * W;
    extern __shared__ __nv_bfloat162 smem[];
    const int b = blockIdx.x;
    const int c2_base = blockIdx.y * 32;
    const int ty = threadIdx.x >> 5;   // 0 .. H-1
    const int lane = threadIdx.x & 31;
    const int c2 = c2_base + lane;
    const bool vc = c2 < C2;

    __nv_bfloat162* s_h2 = smem;
    __nv_bfloat162* s_c1 = smem + HW * 32;

    const int64_t img_off = (int64_t)b * HW * C2 + c2;
    const int ym = ty * W;

    // Step 1: Load row `ty` of h2 into SMEM
    #pragma unroll
    for (int tx = 0; tx < W; ++tx) {
        __nv_bfloat162 v = vc ? __ldg(h2 + img_off + (int64_t)(ym + tx) * C2) : __float2bfloat162_rn(0.f);
        s_h2[(ym + tx) * 32 + lane] = v;
    }
    __syncthreads();

    // Step 2: c1 = bf16(S_{d1=1}(h2; w1)) via 3-column sliding window
    {
        float2 u[9];
        if (vc) {
            #pragma unroll
            for (int k = 0; k < 9; ++k) u[k] = __ldg(w1 + k * C2 + c2);
        } else {
            #pragma unroll
            for (int k = 0; k < 9; ++k) u[k] = make_float2(0.f, 0.f);
        }
        const int yu = refl(ty - 1, H) * W;
        const int yd = refl(ty + 1, H) * W;

        float2 uL = bf2_to_f2(s_h2[(yu + 1) * 32 + lane]);
        float2 mL = bf2_to_f2(s_h2[(ym + 1) * 32 + lane]);
        float2 dL = bf2_to_f2(s_h2[(yd + 1) * 32 + lane]);
        float2 uC = bf2_to_f2(s_h2[(yu + 0) * 32 + lane]);
        float2 mC = bf2_to_f2(s_h2[(ym + 0) * 32 + lane]);
        float2 dC = bf2_to_f2(s_h2[(yd + 0) * 32 + lane]);

        #pragma unroll
        for (int tx = 0; tx < W; ++tx) {
            const int xr = (tx + 1 < W) ? (tx + 1) : (W - 2);
            float2 uR = bf2_to_f2(s_h2[(yu + xr) * 32 + lane]);
            float2 mR = bf2_to_f2(s_h2[(ym + xr) * 32 + lane]);
            float2 dR = bf2_to_f2(s_h2[(yd + xr) * 32 + lane]);

            float2 acc = f2_mul(u[0], mC);
            acc = f2_fma(u[1], uC, acc);
            acc = f2_fma(u[2], dC, acc);
            acc = f2_fma(u[3], mL, acc);
            acc = f2_fma(u[4], mR, acc);
            acc = f2_fma(u[5], uL, acc);
            acc = f2_fma(u[6], uR, acc);
            acc = f2_fma(u[7], dL, acc);
            acc = f2_fma(u[8], dR, acc);

            __nv_bfloat162 c1v = f2_to_bf2(acc);
            s_c1[(ym + tx) * 32 + lane] = c1v;
            if (out_c1 && vc) {
                out_c1[img_off + (int64_t)(ym + tx) * C2] = c1v;
            }
            uL = uC; mL = mC; dL = dC;
            uC = uR; mC = mR; dC = dR;
        }
    }
    __syncthreads();

    // Step 3: c2 = S_{d2=2}(c1; w2) via parity-split 3-column sliding window -> write a, b
    {
        float2 u[9];
        float2 al1 = make_float2(0.f, 0.f), al2 = make_float2(0.f, 0.f);
        float2 be1 = make_float2(0.f, 0.f), be2 = make_float2(0.f, 0.f);
        if (vc) {
            #pragma unroll
            for (int k = 0; k < 9; ++k) u[k] = __ldg(w2 + k * C2 + c2);
            al1 = __ldg(al1_p + c2);
            al2 = __ldg(al2_p + c2);
            be1 = __ldg(be1_p + c2);
            be2 = __ldg(be2_p + c2);
        } else {
            #pragma unroll
            for (int k = 0; k < 9; ++k) u[k] = make_float2(0.f, 0.f);
        }
        const int yu = refl(ty - 2, H) * W;
        const int yd = refl(ty + 2, H) * W;

        #pragma unroll
        for (int parity = 0; parity < 2; ++parity) {
            const int xl0 = (parity == 0) ? 2 : 1;
            float2 uL = bf2_to_f2(s_c1[(yu + xl0) * 32 + lane]);
            float2 mL = bf2_to_f2(s_c1[(ym + xl0) * 32 + lane]);
            float2 dL = bf2_to_f2(s_c1[(yd + xl0) * 32 + lane]);
            float2 uC = bf2_to_f2(s_c1[(yu + parity) * 32 + lane]);
            float2 mC = bf2_to_f2(s_c1[(ym + parity) * 32 + lane]);
            float2 dC = bf2_to_f2(s_c1[(yd + parity) * 32 + lane]);

            #pragma unroll
            for (int tx = parity; tx < W; tx += 2) {
                const int xr = (tx + 2 < W) ? (tx + 2) : (2 * (W - 1) - (tx + 2));
                float2 uR = bf2_to_f2(s_c1[(yu + xr) * 32 + lane]);
                float2 mR = bf2_to_f2(s_c1[(ym + xr) * 32 + lane]);
                float2 dR = bf2_to_f2(s_c1[(yd + xr) * 32 + lane]);

                float2 c2v = f2_mul(u[0], mC);
                c2v = f2_fma(u[1], uC, c2v);
                c2v = f2_fma(u[2], dC, c2v);
                c2v = f2_fma(u[3], mL, c2v);
                c2v = f2_fma(u[4], mR, c2v);
                c2v = f2_fma(u[5], uL, c2v);
                c2v = f2_fma(u[6], uR, c2v);
                c2v = f2_fma(u[7], dL, c2v);
                c2v = f2_fma(u[8], dR, c2v);

                if (vc) {
                    float2 hc = bf2_to_f2(s_h2[(ym + tx) * 32 + lane]);
                    float2 av = f2_fma(al2, c2v, f2_fma(al1, mC, hc));
                    float2 bv = f2_fma(be2, c2v, f2_fma(be1, mC, hc));
                    int64_t off = img_off + (int64_t)(ym + tx) * C2;
                    out_a[off] = f2_to_bf2(av);
                    out_b[off] = f2_to_bf2(bv);
                }
                uL = uC; mL = mC; dL = dC;
                uC = uR; mC = mR; dC = dR;
            }
        }
    }
}

// ============================================================================
// 2. 2D-TILED FUSED CASCADE FORWARD (ANY H, W, e.g. 384/512/1024/2048px, BF16)
// ============================================================================
// Tile output: TH=10, TW=10. For d1=1, d2=2: c1 tile <= 14x14 (196), h2 tile <= 16x16 (256).
// Grid: (B * num_tiles, ceil(C / 64)), Block: 256 (8 warps)
__global__ void cas_fwd_tiled_bf16_k(
    const __nv_bfloat162* __restrict__ h2,
    const float2* __restrict__ w1,
    const float2* __restrict__ w2,
    const float2* __restrict__ al1_p,
    const float2* __restrict__ al2_p,
    const float2* __restrict__ be1_p,
    const float2* __restrict__ be2_p,
    __nv_bfloat162* __restrict__ out_a,
    __nv_bfloat162* __restrict__ out_b,
    int H, int W, int C2, int d1, int d2, int TH, int TW, int nty, int ntx
) {
    extern __shared__ __nv_bfloat162 smem[];
    const int ntiles = nty * ntx;
    const int b = blockIdx.x / ntiles;
    const int tidx = blockIdx.x - b * ntiles;
    const int ty_blk = (tidx / ntx) * TH;
    const int tx_blk = (tidx % ntx) * TW;

    const int c2_base = blockIdx.y * 32;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int c2 = c2_base + lane;
    const bool vc = c2 < C2;

    const int oy_end = min(H, ty_blk + TH);
    const int ox_end = min(W, tx_blk + TW);
    const int oy_n = oy_end - ty_blk;
    const int ox_n = ox_end - tx_blk;

    // Exact bounding box for c1 and h2 needed by output [ty_blk..oy_end-1] x [tx_blk..ox_end-1]
    const int cy0 = max(0, ty_blk - d2);
    const int cy1 = min(H - 1, oy_end - 1 + d2);
    const int cx0 = max(0, tx_blk - d2);
    const int cx1 = min(W - 1, ox_end - 1 + d2);
    const int cH = cy1 - cy0 + 1;
    const int cW = cx1 - cx0 + 1;
    const int cHW = cH * cW;

    const int hy0 = max(0, cy0 - d1);
    const int hy1 = min(H - 1, cy1 + d1);
    const int hx0 = max(0, cx0 - d1);
    const int hx1 = min(W - 1, cx1 + d1);
    const int hH = hy1 - hy0 + 1;
    const int hW = hx1 - hx0 + 1;
    const int hHW = hH * hW;

    __nv_bfloat162* s_h2 = smem;
    __nv_bfloat162* s_c1 = smem + hHW * 32;

    float2 u1[9], u2[9];
    float2 al1 = make_float2(0.f, 0.f), al2 = make_float2(0.f, 0.f);
    float2 be1 = make_float2(0.f, 0.f), be2 = make_float2(0.f, 0.f);
    if (vc) {
        #pragma unroll
        for (int k = 0; k < 9; ++k) {
            u1[k] = w1[k * C2 + c2];
            u2[k] = w2[k * C2 + c2];
        }
        al1 = al1_p[c2];
        al2 = al2_p[c2];
        be1 = be1_p[c2];
        be2 = be2_p[c2];
    }

    const int64_t img_off = (int64_t)b * H * W * C2 + c2;

    // Step 1: Load h2 tile into SMEM
    for (int t = warp; t < hHW; t += 8) {
        int ly = t / hW;
        int lx = t - ly * hW;
        int gy = hy0 + ly;
        int gx = hx0 + lx;
        __nv_bfloat162 v = vc ? __ldg(h2 + img_off + (int64_t)(gy * W + gx) * C2) : __float2bfloat162_rn(0.f);
        s_h2[t * 32 + lane] = v;
    }
    __syncthreads();

    // Step 2: Compute c1 tile into SMEM
    for (int t = warp; t < cHW; t += 8) {
        int ly = t / cW;
        int lx = t - ly * cW;
        int gy = cy0 + ly;
        int gx = cx0 + lx;

        int yu = (refl(gy - d1, H) - hy0) * hW;
        int ym = (gy - hy0) * hW;
        int yd = (refl(gy + d1, H) - hy0) * hW;
        int xl = refl(gx - d1, W) - hx0;
        int xm = gx - hx0;
        int xr = refl(gx + d1, W) - hx0;

        float2 acc = f2_mul(u1[0], bf2_to_f2(s_h2[(ym + xm) * 32 + lane]));
        acc = f2_fma(u1[1], bf2_to_f2(s_h2[(yu + xm) * 32 + lane]), acc);
        acc = f2_fma(u1[2], bf2_to_f2(s_h2[(yd + xm) * 32 + lane]), acc);
        acc = f2_fma(u1[3], bf2_to_f2(s_h2[(ym + xl) * 32 + lane]), acc);
        acc = f2_fma(u1[4], bf2_to_f2(s_h2[(ym + xr) * 32 + lane]), acc);
        acc = f2_fma(u1[5], bf2_to_f2(s_h2[(yu + xl) * 32 + lane]), acc);
        acc = f2_fma(u1[6], bf2_to_f2(s_h2[(yu + xr) * 32 + lane]), acc);
        acc = f2_fma(u1[7], bf2_to_f2(s_h2[(yd + xl) * 32 + lane]), acc);
        acc = f2_fma(u1[8], bf2_to_f2(s_h2[(yd + xr) * 32 + lane]), acc);

        s_c1[t * 32 + lane] = f2_to_bf2(acc);
    }
    __syncthreads();

    // Step 3: Compute output tile a, b
    const int oHW = oy_n * ox_n;
    for (int t = warp; t < oHW; t += 8) {
        int ly = t / ox_n;
        int lx = t - ly * ox_n;
        int gy = ty_blk + ly;
        int gx = tx_blk + lx;

        int yu = (refl(gy - d2, H) - cy0) * cW;
        int ym = (gy - cy0) * cW;
        int yd = (refl(gy + d2, H) - cy0) * cW;
        int xl = refl(gx - d2, W) - cx0;
        int xm = gx - cx0;
        int xr = refl(gx + d2, W) - cx0;

        float2 c1c = bf2_to_f2(s_c1[(ym + xm) * 32 + lane]);
        float2 c2 = f2_mul(u2[0], c1c);
        c2 = f2_fma(u2[1], bf2_to_f2(s_c1[(yu + xm) * 32 + lane]), c2);
        c2 = f2_fma(u2[2], bf2_to_f2(s_c1[(yd + xm) * 32 + lane]), c2);
        c2 = f2_fma(u2[3], bf2_to_f2(s_c1[(ym + xl) * 32 + lane]), c2);
        c2 = f2_fma(u2[4], bf2_to_f2(s_c1[(ym + xr) * 32 + lane]), c2);
        c2 = f2_fma(u2[5], bf2_to_f2(s_c1[(yu + xl) * 32 + lane]), c2);
        c2 = f2_fma(u2[6], bf2_to_f2(s_c1[(yu + xr) * 32 + lane]), c2);
        c2 = f2_fma(u2[7], bf2_to_f2(s_c1[(yd + xl) * 32 + lane]), c2);
        c2 = f2_fma(u2[8], bf2_to_f2(s_c1[(yd + xr) * 32 + lane]), c2);

        if (vc) {
            float2 hc = bf2_to_f2(s_h2[((gy - hy0) * hW + (gx - hx0)) * 32 + lane]);
            float2 av = f2_fma(al2, c2, f2_fma(al1, c1c, hc));
            float2 bv = f2_fma(be2, c2, f2_fma(be1, c1c, hc));
            int64_t off = img_off + (int64_t)(gy * W + gx) * C2;
            out_a[off] = f2_to_bf2(av);
            out_b[off] = f2_to_bf2(bv);
        }
    }
}

// ============================================================================
// 2b. FAST 1D ROW-BAND SLIDING-WINDOW CASCADE FORWARD (ANY H, W, D1=1, D2=2, BF16)
// ============================================================================
// Output band: TH rows x TW cols (TW = W when W <= 64 -> ZERO X halo!).
// Block: 14 warps (448 threads = 1 warp per row of hH <= 14), BC=64.
// Uses 3-column register shift windows for BOTH c1 (d1=1) and c2 (d2=2, parity-split)!
__global__ void cas_fwd_band_bf16_k(
    const __nv_bfloat162* __restrict__ h2,
    const float2* __restrict__ w1,
    const float2* __restrict__ w2,
    const float2* __restrict__ al1_p,
    const float2* __restrict__ al2_p,
    const float2* __restrict__ be1_p,
    const float2* __restrict__ be2_p,
    __nv_bfloat162* __restrict__ out_a,
    __nv_bfloat162* __restrict__ out_b,
    int H, int W, int C2, int TH, int TW, int nty, int ntx
) {
    extern __shared__ __nv_bfloat162 smem[];
    const int ntiles = nty * ntx;
    const int b = blockIdx.x / ntiles;
    const int tidx = blockIdx.x - b * ntiles;
    const int ty_blk = (tidx / ntx) * TH;
    const int tx_blk = (tidx % ntx) * TW;

    const int c2_base = blockIdx.y * 32;
    const int warp = threadIdx.x >> 5;   // 0..13
    const int lane = threadIdx.x & 31;
    const int c2 = c2_base + lane;
    const bool vc = c2 < C2;

    const int oy_end = min(H, ty_blk + TH);
    const int ox_end = min(W, tx_blk + TW);
    const int oy_n = oy_end - ty_blk;
    const int ox_n = ox_end - tx_blk;

    const int cy0 = max(0, ty_blk - 2);
    const int cy1 = min(H - 1, oy_end - 1 + 2);
    const int cx0 = max(0, tx_blk - 2);
    const int cx1 = min(W - 1, ox_end - 1 + 2);
    const int cH = cy1 - cy0 + 1;
    const int cW = cx1 - cx0 + 1;

    const int hy0 = max(0, cy0 - 1);
    const int hy1 = min(H - 1, cy1 + 1);
    const int hx0 = max(0, cx0 - 1);
    const int hx1 = min(W - 1, cx1 + 1);
    const int hH = hy1 - hy0 + 1;
    const int hW = hx1 - hx0 + 1;

    __nv_bfloat162* s_h2 = smem;
    __nv_bfloat162* s_c1 = smem + hH * hW * 32;

    const int64_t img_off = (int64_t)b * H * W * C2 + c2;

    // Step 1: Load h2 band into SMEM (1 warp per row, coalesced 128B/warp)
    for (int ly = warp; ly < hH; ly += 14) {
        const int gy = hy0 + ly;
        const int64_t row_off = img_off + (int64_t)gy * W * C2;
        __nv_bfloat162* dst = s_h2 + ly * hW * 32 + lane;
        for (int lx = 0; lx < hW; ++lx) {
            const int gx = hx0 + lx;
            dst[lx * 32] = vc ? __ldg(h2 + row_off + (int64_t)gx * C2) : __float2bfloat162_rn(0.f);
        }
    }
    __syncthreads();

    // Step 2: Compute c1 = S_{d1=1}(h2; w1) via 3-column sliding window
    {
        float2 u[9];
        if (vc) {
            #pragma unroll
            for (int k = 0; k < 9; ++k) u[k] = __ldg(w1 + k * C2 + c2);
        } else {
            #pragma unroll
            for (int k = 0; k < 9; ++k) u[k] = make_float2(0.f, 0.f);
        }
        for (int ly = warp; ly < cH; ly += 14) {
            const int gy = cy0 + ly;
            const int yu = (refl(gy - 1, H) - hy0) * hW;
            const int ym = (gy - hy0) * hW;
            const int yd = (refl(gy + 1, H) - hy0) * hW;

            const int xl0 = refl(cx0 - 1, W) - hx0;
            const int xm0 = cx0 - hx0;
            float2 uL = bf2_to_f2(s_h2[(yu + xl0) * 32 + lane]);
            float2 mL = bf2_to_f2(s_h2[(ym + xl0) * 32 + lane]);
            float2 dL = bf2_to_f2(s_h2[(yd + xl0) * 32 + lane]);
            float2 uC = bf2_to_f2(s_h2[(yu + xm0) * 32 + lane]);
            float2 mC = bf2_to_f2(s_h2[(ym + xm0) * 32 + lane]);
            float2 dC = bf2_to_f2(s_h2[(yd + xm0) * 32 + lane]);

            __nv_bfloat162* dst = s_c1 + ly * cW * 32 + lane;
            for (int lx = 0; lx < cW; ++lx) {
                const int gx = cx0 + lx;
                const int xr = refl(gx + 1, W) - hx0;
                float2 uR = bf2_to_f2(s_h2[(yu + xr) * 32 + lane]);
                float2 mR = bf2_to_f2(s_h2[(ym + xr) * 32 + lane]);
                float2 dR = bf2_to_f2(s_h2[(yd + xr) * 32 + lane]);

                float2 acc = f2_mul(u[0], mC);
                acc = f2_fma(u[1], uC, acc);
                acc = f2_fma(u[2], dC, acc);
                acc = f2_fma(u[3], mL, acc);
                acc = f2_fma(u[4], mR, acc);
                acc = f2_fma(u[5], uL, acc);
                acc = f2_fma(u[6], uR, acc);
                acc = f2_fma(u[7], dL, acc);
                acc = f2_fma(u[8], dR, acc);

                dst[lx * 32] = f2_to_bf2(acc);
                uL = uC; mL = mC; dL = dC;
                uC = uR; mC = mR; dC = dR;
            }
        }
    }
    __syncthreads();

    // Step 3: Compute c2 = S_{d2=2}(c1; w2) via parity-split 3-column sliding window -> write a, b
    {
        float2 u[9];
        float2 al1 = make_float2(0.f, 0.f), al2 = make_float2(0.f, 0.f);
        float2 be1 = make_float2(0.f, 0.f), be2 = make_float2(0.f, 0.f);
        if (vc) {
            #pragma unroll
            for (int k = 0; k < 9; ++k) u[k] = __ldg(w2 + k * C2 + c2);
            al1 = __ldg(al1_p + c2);
            al2 = __ldg(al2_p + c2);
            be1 = __ldg(be1_p + c2);
            be2 = __ldg(be2_p + c2);
        } else {
            #pragma unroll
            for (int k = 0; k < 9; ++k) u[k] = make_float2(0.f, 0.f);
        }
        for (int ly = warp; ly < oy_n; ly += 14) {
            const int gy = ty_blk + ly;
            const int yu = (refl(gy - 2, H) - cy0) * cW;
            const int ym = (gy - cy0) * cW;
            const int yd = (refl(gy + 2, H) - cy0) * cW;
            const int hy_row = (gy - hy0) * hW;
            const int64_t out_row = img_off + (int64_t)gy * W * C2;

            #pragma unroll
            for (int parity = 0; parity < 2; ++parity) {
                if (parity >= ox_n) break;
                const int gx0 = tx_blk + parity;
                const int xl0 = refl(gx0 - 2, W) - cx0;
                const int xm0 = gx0 - cx0;
                float2 uL = bf2_to_f2(s_c1[(yu + xl0) * 32 + lane]);
                float2 mL = bf2_to_f2(s_c1[(ym + xl0) * 32 + lane]);
                float2 dL = bf2_to_f2(s_c1[(yd + xl0) * 32 + lane]);
                float2 uC = bf2_to_f2(s_c1[(yu + xm0) * 32 + lane]);
                float2 mC = bf2_to_f2(s_c1[(ym + xm0) * 32 + lane]);
                float2 dC = bf2_to_f2(s_c1[(yd + xm0) * 32 + lane]);

                for (int lx = parity; lx < ox_n; lx += 2) {
                    const int gx = tx_blk + lx;
                    const int xr = refl(gx + 2, W) - cx0;
                    float2 uR = bf2_to_f2(s_c1[(yu + xr) * 32 + lane]);
                    float2 mR = bf2_to_f2(s_c1[(ym + xr) * 32 + lane]);
                    float2 dR = bf2_to_f2(s_c1[(yd + xr) * 32 + lane]);

                    float2 c2v = f2_mul(u[0], mC);
                    c2v = f2_fma(u[1], uC, c2v);
                    c2v = f2_fma(u[2], dC, c2v);
                    c2v = f2_fma(u[3], mL, c2v);
                    c2v = f2_fma(u[4], mR, c2v);
                    c2v = f2_fma(u[5], uL, c2v);
                    c2v = f2_fma(u[6], uR, c2v);
                    c2v = f2_fma(u[7], dL, c2v);
                    c2v = f2_fma(u[8], dR, c2v);

                    if (vc) {
                        float2 hc = bf2_to_f2(s_h2[(hy_row + (gx - hx0)) * 32 + lane]);
                        float2 av = f2_fma(al2, c2v, f2_fma(al1, mC, hc));
                        float2 bv = f2_fma(be2, c2v, f2_fma(be1, mC, hc));
                        const int64_t off = out_row + (int64_t)gx * C2;
                        out_a[off] = f2_to_bf2(av);
                        out_b[off] = f2_to_bf2(bv);
                    }
                    uL = uC; mL = mC; dL = dC;
                    uC = uR; mC = mR; dC = dR;
                }
            }
        }
    }
}

// ============================================================================
// 2c. FAST 1D ROW-BAND SLIDING-WINDOW CASCADE BACKWARD (ANY H, W, D1=1, D2=2, BF16)
// ============================================================================
// Brings 14->4 HBM pass fusion to high-res (384/512/1024px: 24x24, 32x32, 64x64)!
// Owned output tile: [ty_blk..oy_end-1] x [tx_blk..ox_end-1] (TH=8, TW<=32).
// Block: 14 warps (448 threads), BC=64. 100% deterministic, zero atomics.
__global__ void cas_bwd_band_bf16_k(
    const __nv_bfloat162* __restrict__ ga,
    const __nv_bfloat162* __restrict__ gb,
    const __nv_bfloat162* __restrict__ h2,
    const float2* __restrict__ w1,
    const float2* __restrict__ w2,
    const float2* __restrict__ al1_p,
    const float2* __restrict__ al2_p,
    const float2* __restrict__ be1_p,
    const float2* __restrict__ be2_p,
    __nv_bfloat162* __restrict__ out_gh2,
    float2* __restrict__ part,   // (B * ntiles, 22, C2) fp32
    int H, int W, int C2, int TH, int TW, int nty, int ntx
) {
    extern __shared__ __nv_bfloat162 smem[];
    const int ntiles = nty * ntx;
    const int tile_global = blockIdx.x;
    const int b = tile_global / ntiles;
    const int tidx = tile_global - b * ntiles;
    const int ty_blk = (tidx / ntx) * TH;
    const int tx_blk = (tidx % ntx) * TW;

    const int c2_base = blockIdx.y * 32;
    const int warp = threadIdx.x >> 5;   // 0..13
    const int lane = threadIdx.x & 31;
    const int c2 = c2_base + lane;
    const bool vc = c2 < C2;

    const int oy_end = min(H, ty_blk + TH);
    const int ox_end = min(W, tx_blk + TW);
    const int oy_n = oy_end - ty_blk;
    const int ox_n = ox_end - tx_blk;

    // Box G (owned +/- 1): gC and g_c1
    const int gy0 = max(0, ty_blk - 1);
    const int gy1 = min(H - 1, oy_end - 1 + 1);
    const int gx0 = max(0, tx_blk - 1);
    const int gx1 = min(W - 1, ox_end - 1 + 1);
    const int gH = gy1 - gy0 + 1;
    const int gW = gx1 - gx0 + 1;

    // Box C (owned +/- 2): c1
    const int cy0 = max(0, ty_blk - 2);
    const int cy1 = min(H - 1, oy_end - 1 + 2);
    const int cx0 = max(0, tx_blk - 2);
    const int cx1 = min(W - 1, ox_end - 1 + 2);
    const int cH = cy1 - cy0 + 1;
    const int cW = cx1 - cx0 + 1;

    // Box H (owned +/- 3): h2 (Steps 1-2), then gS (Steps 3-4)
    const int sy0 = max(0, ty_blk - 3);
    const int sy1 = min(H - 1, oy_end - 1 + 3);
    const int sx0 = max(0, tx_blk - 3);
    const int sx1 = min(W - 1, ox_end - 1 + 3);
    const int hH = sy1 - sy0 + 1;
    const int hW = sx1 - sx0 + 1;

    const int h_slots = max(hH * hW, 140);
    const int c_slots = max(cH * cW, 196);
    __nv_bfloat162* buf0 = smem;                        // h_slots * 32  (h2 -> gS -> gw1 red)
    __nv_bfloat162* buf1 = buf0 + h_slots * 32;         // c_slots * 32  (c1 -> gw2 red -> g_c1)
    __nv_bfloat162* buf2 = buf1 + c_slots * 32;         // gH * gW * 32  (gC)

    const int64_t img_off = (int64_t)b * H * W * C2 + c2;

    // Step 1: Load h2 on Box H into buf0
    for (int ly = warp; ly < hH; ly += 14) {
        const int gy = sy0 + ly;
        const int64_t row_off = img_off + (int64_t)gy * W * C2;
        __nv_bfloat162* dst = buf0 + ly * hW * 32 + lane;
        for (int lx = 0; lx < hW; ++lx) {
            const int gx = sx0 + lx;
            dst[lx * 32] = vc ? __ldg(h2 + row_off + (int64_t)gx * C2) : __float2bfloat162_rn(0.f);
        }
    }
    __syncthreads();

    // Step 2: Recompute c1 on Box C into buf1 via 3-col sliding window
    {
        float2 u[9];
        if (vc) {
            #pragma unroll
            for (int k = 0; k < 9; ++k) u[k] = __ldg(w1 + k * C2 + c2);
        } else {
            #pragma unroll
            for (int k = 0; k < 9; ++k) u[k] = make_float2(0.f, 0.f);
        }
        for (int ly = warp; ly < cH; ly += 14) {
            const int gy = cy0 + ly;
            const int yu = (refl(gy - 1, H) - sy0) * hW;
            const int ym = (gy - sy0) * hW;
            const int yd = (refl(gy + 1, H) - sy0) * hW;
            const int xl0 = refl(cx0 - 1, W) - sx0;
            const int xm0 = cx0 - sx0;
            float2 uL = bf2_to_f2(buf0[(yu + xl0) * 32 + lane]);
            float2 mL = bf2_to_f2(buf0[(ym + xl0) * 32 + lane]);
            float2 dL = bf2_to_f2(buf0[(yd + xl0) * 32 + lane]);
            float2 uC = bf2_to_f2(buf0[(yu + xm0) * 32 + lane]);
            float2 mC = bf2_to_f2(buf0[(ym + xm0) * 32 + lane]);
            float2 dC = bf2_to_f2(buf0[(yd + xm0) * 32 + lane]);
            __nv_bfloat162* dst = buf1 + ly * cW * 32 + lane;
            for (int lx = 0; lx < cW; ++lx) {
                const int gx = cx0 + lx;
                const int xr = refl(gx + 1, W) - sx0;
                float2 uR = bf2_to_f2(buf0[(yu + xr) * 32 + lane]);
                float2 mR = bf2_to_f2(buf0[(ym + xr) * 32 + lane]);
                float2 dR = bf2_to_f2(buf0[(yd + xr) * 32 + lane]);
                float2 acc = f2_mul(u[0], mC);
                acc = f2_fma(u[1], uC, acc);
                acc = f2_fma(u[2], dC, acc);
                acc = f2_fma(u[3], mL, acc);
                acc = f2_fma(u[4], mR, acc);
                acc = f2_fma(u[5], uL, acc);
                acc = f2_fma(u[6], uR, acc);
                acc = f2_fma(u[7], dL, acc);
                acc = f2_fma(u[8], dR, acc);
                dst[lx * 32] = f2_to_bf2(acc);
                uL = uC; mL = mC; dL = dC;
                uC = uR; mC = mR; dC = dR;
            }
        }
    }
    __syncthreads();

    // Step 3: Populate gS (Box H -> buf0), gC (Box G -> buf2), gH (owned -> out_gh2),
    //         and accumulate gw2[0..8], al1, al2, be1, be2 over OWNED pixels only!
    {
        float2 u[9];
        float2 al1 = make_float2(0.f, 0.f), al2 = make_float2(0.f, 0.f);
        float2 be1 = make_float2(0.f, 0.f), be2 = make_float2(0.f, 0.f);
        if (vc) {
            #pragma unroll
            for (int k = 0; k < 9; ++k) u[k] = __ldg(w2 + k * C2 + c2);
            al1 = __ldg(al1_p + c2);
            al2 = __ldg(al2_p + c2);
            be1 = __ldg(be1_p + c2);
            be2 = __ldg(be2_p + c2);
        } else {
            #pragma unroll
            for (int k = 0; k < 9; ++k) u[k] = make_float2(0.f, 0.f);
        }

        float2 acc_w2[9];
        #pragma unroll
        for (int k = 0; k < 9; ++k) acc_w2[k] = make_float2(0.f, 0.f);
        float2 acc_al1 = make_float2(0.f, 0.f), acc_al2 = make_float2(0.f, 0.f);
        float2 acc_be1 = make_float2(0.f, 0.f), acc_be2 = make_float2(0.f, 0.f);

        // 3a: All rows of Box H -> compute gS (buf0) and gC (buf2 if in Box G) for non-owned pixels,
        //     and full c2v + acc_w2 + mix + gH for owned rows/cols!
        for (int ly = warp; ly < hH; ly += 14) {
            const int gy = sy0 + ly;
            const bool y_owned = (gy >= ty_blk && gy < oy_end);
            const bool y_in_g  = (gy >= gy0 && gy <= gy1);
            const int64_t row_off = img_off + (int64_t)gy * W * C2;
            __nv_bfloat162* dst_gS = buf0 + ly * hW * 32 + lane;
            __nv_bfloat162* dst_gC = y_in_g ? (buf2 + (gy - gy0) * gW * 32 + lane) : nullptr;

            if (!y_owned) {
                for (int lx = 0; lx < hW; ++lx) {
                    const int gx = sx0 + lx;
                    const int64_t off = row_off + (int64_t)gx * C2;
                    float2 gav = vc ? bf2_to_f2(__ldg(ga + off)) : make_float2(0.f, 0.f);
                    float2 gbv = vc ? bf2_to_f2(__ldg(gb + off)) : make_float2(0.f, 0.f);
                    dst_gS[lx * 32] = f2_to_bf2(f2_fma(be2, gbv, f2_mul(al2, gav)));
                    if (y_in_g && gx >= gx0 && gx <= gx1) {
                        dst_gC[(gx - gx0) * 32] = f2_to_bf2(f2_fma(be1, gbv, f2_mul(al1, gav)));
                    }
                }
            } else {
                // Left/right X-halo pixels on owned row
                for (int gx = sx0; gx < tx_blk; ++gx) {
                    const int64_t off = row_off + (int64_t)gx * C2;
                    float2 gav = vc ? bf2_to_f2(__ldg(ga + off)) : make_float2(0.f, 0.f);
                    float2 gbv = vc ? bf2_to_f2(__ldg(gb + off)) : make_float2(0.f, 0.f);
                    dst_gS[(gx - sx0) * 32] = f2_to_bf2(f2_fma(be2, gbv, f2_mul(al2, gav)));
                    if (gx >= gx0 && gx <= gx1) dst_gC[(gx - gx0) * 32] = f2_to_bf2(f2_fma(be1, gbv, f2_mul(al1, gav)));
                }
                for (int gx = ox_end; gx <= sx1; ++gx) {
                    const int64_t off = row_off + (int64_t)gx * C2;
                    float2 gav = vc ? bf2_to_f2(__ldg(ga + off)) : make_float2(0.f, 0.f);
                    float2 gbv = vc ? bf2_to_f2(__ldg(gb + off)) : make_float2(0.f, 0.f);
                    dst_gS[(gx - sx0) * 32] = f2_to_bf2(f2_fma(be2, gbv, f2_mul(al2, gav)));
                    if (gx >= gx0 && gx <= gx1) dst_gC[(gx - gx0) * 32] = f2_to_bf2(f2_fma(be1, gbv, f2_mul(al1, gav)));
                }
                // Owned pixels on owned row: parity-split 3-col window on buf1 (c1)!
                const int yu = (refl(gy - 2, H) - cy0) * cW;
                const int ym = (gy - cy0) * cW;
                const int yd = (refl(gy + 2, H) - cy0) * cW;
                #pragma unroll
                for (int parity = 0; parity < 2; ++parity) {
                    if (parity >= ox_n) break;
                    const int gx_start = tx_blk + parity;
                    const int xl0 = refl(gx_start - 2, W) - cx0;
                    const int xm0 = gx_start - cx0;
                    float2 uL = bf2_to_f2(buf1[(yu + xl0) * 32 + lane]);
                    float2 mL = bf2_to_f2(buf1[(ym + xl0) * 32 + lane]);
                    float2 dL = bf2_to_f2(buf1[(yd + xl0) * 32 + lane]);
                    float2 uC = bf2_to_f2(buf1[(yu + xm0) * 32 + lane]);
                    float2 mC = bf2_to_f2(buf1[(ym + xm0) * 32 + lane]);
                    float2 dC = bf2_to_f2(buf1[(yd + xm0) * 32 + lane]);

                    for (int lx = parity; lx < ox_n; lx += 2) {
                        const int gx = tx_blk + lx;
                        const int xr = refl(gx + 2, W) - cx0;
                        float2 uR = bf2_to_f2(buf1[(yu + xr) * 32 + lane]);
                        float2 mR = bf2_to_f2(buf1[(ym + xr) * 32 + lane]);
                        float2 dR = bf2_to_f2(buf1[(yd + xr) * 32 + lane]);

                        float2 c2v = f2_mul(u[0], mC);
                        c2v = f2_fma(u[1], uC, c2v);
                        c2v = f2_fma(u[2], dC, c2v);
                        c2v = f2_fma(u[3], mL, c2v);
                        c2v = f2_fma(u[4], mR, c2v);
                        c2v = f2_fma(u[5], uL, c2v);
                        c2v = f2_fma(u[6], uR, c2v);
                        c2v = f2_fma(u[7], dL, c2v);
                        c2v = f2_fma(u[8], dR, c2v);

                        const int64_t off = row_off + (int64_t)gx * C2;
                        float2 gav = vc ? bf2_to_f2(__ldg(ga + off)) : make_float2(0.f, 0.f);
                        float2 gbv = vc ? bf2_to_f2(__ldg(gb + off)) : make_float2(0.f, 0.f);
                        float2 gS = f2_fma(be2, gbv, f2_mul(al2, gav));
                        float2 gC = f2_fma(be1, gbv, f2_mul(al1, gav));
                        float2 gH = f2_add(gav, gbv);

                        dst_gS[(gx - sx0) * 32] = f2_to_bf2(gS);
                        dst_gC[(gx - gx0) * 32] = f2_to_bf2(gC);
                        if (vc) out_gh2[off] = f2_to_bf2(gH);

                        acc_al1 = f2_fma(gav, mC, acc_al1);
                        acc_al2 = f2_fma(gav, c2v, acc_al2);
                        acc_be1 = f2_fma(gbv, mC, acc_be1);
                        acc_be2 = f2_fma(gbv, c2v, acc_be2);

                        acc_w2[0] = f2_fma(gS, mC, acc_w2[0]);
                        acc_w2[1] = f2_fma(gS, uC, acc_w2[1]);
                        acc_w2[2] = f2_fma(gS, dC, acc_w2[2]);
                        acc_w2[3] = f2_fma(gS, mL, acc_w2[3]);
                        acc_w2[4] = f2_fma(gS, mR, acc_w2[4]);
                        acc_w2[5] = f2_fma(gS, uL, acc_w2[5]);
                        acc_w2[6] = f2_fma(gS, uR, acc_w2[6]);
                        acc_w2[7] = f2_fma(gS, dL, acc_w2[7]);
                        acc_w2[8] = f2_fma(gS, dR, acc_w2[8]);

                        uL = uC; mL = mC; dL = dC;
                        uC = uR; mC = mR; dC = dR;
                    }
                }
            }
        }
        __syncthreads();

        // Reduce 13 accumulators across 14 warps using dead buf1 (cH*cW >= 14*7 -> GSTEP=7 fits easily!)
        float2* red = reinterpret_cast<float2*>(buf1);
        float2 vals[13] = {
            acc_w2[0], acc_w2[1], acc_w2[2], acc_w2[3], acc_w2[4],
            acc_w2[5], acc_w2[6], acc_w2[7], acc_w2[8],
            acc_al1, acc_al2, acc_be1, acc_be2
        };
        const int64_t p_base = (int64_t)tile_global * 22 * C2 + c2;
        #pragma unroll
        for (int g0 = 0; g0 < 13; g0 += 7) {
            const int gn = min(7, 13 - g0);
            for (int j = 0; j < gn; ++j) red[(j * 14 + warp) * 32 + lane] = vals[g0 + j];
            __syncthreads();
            if (warp < gn && vc) {
                float2 s = red[(warp * 14 + 0) * 32 + lane];
                #pragma unroll
                for (int w = 1; w < 14; ++w) s = f2_add(s, red[(warp * 14 + w) * 32 + lane]);
                part[p_base + (int64_t)(9 + g0 + warp) * C2] = s;
            }
            __syncthreads();
        }
    }

    // Step 4: g_c1 = gC + S_{d2=2}^T(gS) on Box G -> store into buf1 (Box G layout: gH * gW * 32)
    {
        float2 u[9];
        if (vc) {
            #pragma unroll
            for (int k = 0; k < 9; ++k) u[k] = __ldg(w2 + k * C2 + c2);
        } else {
            #pragma unroll
            for (int k = 0; k < 9; ++k) u[k] = make_float2(0.f, 0.f);
        }
        for (int ly = warp; ly < gH; ly += 14) {
            const int py = gy0 + ly;
            const int ya0 = py + 2;
            const bool ha0 = ya0 < H;
            const int ya1 = 2 - py;
            const bool ha1 = (py >= 1) && (py <= 2);
            const int yb0 = py - 2;
            const bool hb0 = yb0 >= 0;
            const int yb1 = 2 * (H - 1) - 2 - py;
            const bool hb1 = (py >= H - 3) && (py <= H - 2);

            const int ym_s  = (py - sy0) * hW;
            const int ya0_s = ha0 ? (ya0 - sy0) * hW : 0;
            const int ya1_s = ha1 ? (ya1 - sy0) * hW : 0;
            const int yb0_s = hb0 ? (yb0 - sy0) * hW : 0;
            const int yb1_s = hb1 ? (yb1 - sy0) * hW : 0;

            __nv_bfloat162* dst_gc1 = buf1 + ly * gW * 32 + lane;
            const __nv_bfloat162* src_gC = buf2 + ly * gW * 32 + lane;

            #define LOAD_COL_S(GX, A_OUT, E_OUT, B_OUT) do { \
                const int _lxs = (GX) - sx0; \
                (E_OUT) = bf2_to_f2(buf0[(ym_s + _lxs) * 32 + lane]); \
                (A_OUT) = ha0 ? bf2_to_f2(buf0[(ya0_s + _lxs) * 32 + lane]) : make_float2(0.f, 0.f); \
                if (ha1) (A_OUT) = f2_add((A_OUT), bf2_to_f2(buf0[(ya1_s + _lxs) * 32 + lane])); \
                (B_OUT) = hb0 ? bf2_to_f2(buf0[(yb0_s + _lxs) * 32 + lane]) : make_float2(0.f, 0.f); \
                if (hb1) (B_OUT) = f2_add((B_OUT), bf2_to_f2(buf0[(yb1_s + _lxs) * 32 + lane])); \
            } while (0)

            #pragma unroll
            for (int parity = 0; parity < 2; ++parity) {
                if (parity >= gW) break;
                const int px_first = gx0 + parity;
                float2 aL = make_float2(0.f, 0.f), eL = make_float2(0.f, 0.f), bL = make_float2(0.f, 0.f);
                float2 aC, eC, bC, aR = make_float2(0.f, 0.f), eR = make_float2(0.f, 0.f), bR = make_float2(0.f, 0.f);
                if (px_first >= 2) LOAD_COL_S(px_first - 2, aL, eL, bL);
                LOAD_COL_S(px_first, aC, eC, bC);
                if (px_first + 2 < W) LOAD_COL_S(px_first + 2, aR, eR, bR);

                for (int lx = parity; lx < gW; lx += 2) {
                    const int px = gx0 + lx;
                    float2 gc = bf2_to_f2(src_gC[lx * 32]);
                    gc = f2_fma(u[0], eC, gc);
                    gc = f2_fma(u[1], aC, gc);
                    gc = f2_fma(u[2], bC, gc);
                    if (px + 2 < W) {
                        gc = f2_fma(u[3], eR, gc);
                        gc = f2_fma(u[5], aR, gc);
                        gc = f2_fma(u[7], bR, gc);
                    }
                    if (px == 1) {
                        gc = f2_fma(u[3], eC, gc);
                        gc = f2_fma(u[5], aC, gc);
                        gc = f2_fma(u[7], bC, gc);
                    }
                    if (px == 2) {
                        gc = f2_fma(u[3], eL, gc);
                        gc = f2_fma(u[5], aL, gc);
                        gc = f2_fma(u[7], bL, gc);
                    }
                    if (px >= 2) {
                        gc = f2_fma(u[4], eL, gc);
                        gc = f2_fma(u[6], aL, gc);
                        gc = f2_fma(u[8], bL, gc);
                    }
                    if (px == W - 3) {
                        gc = f2_fma(u[4], eR, gc);
                        gc = f2_fma(u[6], aR, gc);
                        gc = f2_fma(u[8], bR, gc);
                    }
                    if (px == W - 2) {
                        gc = f2_fma(u[4], eC, gc);
                        gc = f2_fma(u[6], aC, gc);
                        gc = f2_fma(u[8], bC, gc);
                    }
                    dst_gc1[lx * 32] = f2_to_bf2(gc);
                    aL = aC; eL = eC; bL = bC;
                    aC = aR; eC = eR; bC = bR;
                    if (px + 4 < W && px + 4 <= sx1) {
                        LOAD_COL_S(px + 4, aR, eR, bR);
                    }
                }
            }
            #undef LOAD_COL_S
        }
    }
    __syncthreads();

    // Step 5: g_h2 = out_gh2 + S_{d1=1}^T(g_c1) + gw1[0..8] on OWNED pixels only!
    {
        float2 u[9];
        if (vc) {
            #pragma unroll
            for (int k = 0; k < 9; ++k) u[k] = __ldg(w1 + k * C2 + c2);
        } else {
            #pragma unroll
            for (int k = 0; k < 9; ++k) u[k] = make_float2(0.f, 0.f);
        }
        float2 acc_w1[9];
        #pragma unroll
        for (int k = 0; k < 9; ++k) acc_w1[k] = make_float2(0.f, 0.f);

        for (int ly = warp; ly < oy_n; ly += 14) {
            const int py = ty_blk + ly;
            const int ya0 = py + 1;
            const bool ha0 = ya0 < H;
            const int ya1 = 1 - py;
            const bool ha1 = (py == 1);
            const int yb0 = py - 1;
            const bool hb0 = yb0 >= 0;
            const int yb1 = 2 * (H - 1) - 1 - py;
            const bool hb1 = (py == H - 2);

            const int ym_g  = (py - gy0) * gW;
            const int ya0_g = ha0 ? (ya0 - gy0) * gW : 0;
            const int ya1_g = ha1 ? (ya1 - gy0) * gW : 0;
            const int yb0_g = hb0 ? (yb0 - gy0) * gW : 0;
            const int yb1_g = hb1 ? (yb1 - gy0) * gW : 0;

            #define LOAD_COL_C(GX, A_OUT, E_OUT, B_OUT) do { \
                const int _lxg = (GX) - gx0; \
                (E_OUT) = bf2_to_f2(buf1[(ym_g + _lxg) * 32 + lane]); \
                (A_OUT) = ha0 ? bf2_to_f2(buf1[(ya0_g + _lxg) * 32 + lane]) : make_float2(0.f, 0.f); \
                if (ha1) (A_OUT) = f2_add((A_OUT), bf2_to_f2(buf1[(ya1_g + _lxg) * 32 + lane])); \
                (B_OUT) = hb0 ? bf2_to_f2(buf1[(yb0_g + _lxg) * 32 + lane]) : make_float2(0.f, 0.f); \
                if (hb1) (B_OUT) = f2_add((B_OUT), bf2_to_f2(buf1[(yb1_g + _lxg) * 32 + lane])); \
            } while (0)

            float2 aL = make_float2(0.f, 0.f), eL = make_float2(0.f, 0.f), bL = make_float2(0.f, 0.f);
            float2 aC, eC, bC, aR = make_float2(0.f, 0.f), eR = make_float2(0.f, 0.f), bR = make_float2(0.f, 0.f);
            if (tx_blk >= 1) LOAD_COL_C(tx_blk - 1, aL, eL, bL);
            LOAD_COL_C(tx_blk, aC, eC, bC);
            if (tx_blk + 1 < W) LOAD_COL_C(tx_blk + 1, aR, eR, bR);

            const int64_t row_off = img_off + (int64_t)py * W * C2;
            for (int lx = 0; lx < ox_n; ++lx) {
                const int px = tx_blk + lx;
                const int64_t off = row_off + (int64_t)px * C2;
                float2 hc = vc ? bf2_to_f2(__ldg(h2 + off)) : make_float2(0.f, 0.f);
                float2 gh = vc ? bf2_to_f2(out_gh2[off]) : make_float2(0.f, 0.f);

                gh = f2_fma(u[0], eC, gh);
                gh = f2_fma(u[1], aC, gh);
                gh = f2_fma(u[2], bC, gh);
                acc_w1[0] = f2_fma(hc, eC, acc_w1[0]);
                acc_w1[1] = f2_fma(hc, aC, acc_w1[1]);
                acc_w1[2] = f2_fma(hc, bC, acc_w1[2]);

                if (px + 1 < W) {
                    gh = f2_fma(u[3], eR, gh);
                    gh = f2_fma(u[5], aR, gh);
                    gh = f2_fma(u[7], bR, gh);
                    acc_w1[3] = f2_fma(hc, eR, acc_w1[3]);
                    acc_w1[5] = f2_fma(hc, aR, acc_w1[5]);
                    acc_w1[7] = f2_fma(hc, bR, acc_w1[7]);
                }
                if (px == 1) {
                    gh = f2_fma(u[3], eL, gh);
                    gh = f2_fma(u[5], aL, gh);
                    gh = f2_fma(u[7], bL, gh);
                    acc_w1[3] = f2_fma(hc, eL, acc_w1[3]);
                    acc_w1[5] = f2_fma(hc, aL, acc_w1[5]);
                    acc_w1[7] = f2_fma(hc, bL, acc_w1[7]);
                }
                if (px >= 1) {
                    gh = f2_fma(u[4], eL, gh);
                    gh = f2_fma(u[6], aL, gh);
                    gh = f2_fma(u[8], bL, gh);
                    acc_w1[4] = f2_fma(hc, eL, acc_w1[4]);
                    acc_w1[6] = f2_fma(hc, aL, acc_w1[6]);
                    acc_w1[8] = f2_fma(hc, bL, acc_w1[8]);
                }
                if (px == W - 2) {
                    gh = f2_fma(u[4], eR, gh);
                    gh = f2_fma(u[6], aR, gh);
                    gh = f2_fma(u[8], bR, gh);
                    acc_w1[4] = f2_fma(hc, eR, acc_w1[4]);
                    acc_w1[6] = f2_fma(hc, aR, acc_w1[6]);
                    acc_w1[8] = f2_fma(hc, bR, acc_w1[8]);
                }

                if (vc) out_gh2[off] = f2_to_bf2(gh);
                aL = aC; eL = eC; bL = bC;
                aC = aR; eC = eR; bC = bR;
                if (px + 2 < W && px + 2 <= gx1) {
                    LOAD_COL_C(px + 2, aR, eR, bR);
                }
            }
            #undef LOAD_COL_C
        }
        __syncthreads();

        // Reduce 9 gw1 accumulators across 14 warps using dead buf0
        float2* red = reinterpret_cast<float2*>(buf0);
        const int64_t p_base = (int64_t)tile_global * 22 * C2 + c2;
        #pragma unroll
        for (int g0 = 0; g0 < 9; g0 += 5) {
            const int gn = min(5, 9 - g0);
            for (int j = 0; j < gn; ++j) red[(j * 14 + warp) * 32 + lane] = acc_w1[g0 + j];
            __syncthreads();
            if (warp < gn && vc) {
                float2 s = red[(warp * 14 + 0) * 32 + lane];
                #pragma unroll
                for (int w = 1; w < 14; ++w) s = f2_add(s, red[(warp * 14 + w) * 32 + lane]);
                part[p_base + (int64_t)(g0 + warp) * C2] = s;
            }
            __syncthreads();
        }
    }
}

// ============================================================================
// 3. WHOLE-IMAGE FUSED CASCADE BACKWARD MEGAKERNEL (HW <= 256, BF16, BC=64)
// ============================================================================
// Fuses: recompute c1 (in SMEM) + cas_bwd2 + ks_bwd_t + add + ks_bwd_c + add
// Reads: h2, ga, gb (3 HBM reads). Writes: g_h2 (1 HBM write) + part (B, 22, C) fp32.
// SMEM: 5 * HW * 32 * 4 bytes (at 14x14: 125,440 B; at 7x7: 31,360 B).
// Block: 256 threads (8 warps), Grid: (B, ceil(C / 64)).
//
// Helper: compute exact transposed 9 taps T_0..T_8 of a 2D SMEM field `s` at (py, px) with dilation D.
__device__ __forceinline__ void transpose_taps_bf2(
    const __nv_bfloat162* __restrict__ s,
    int py, int px, int H, int W, int D, int lane,
    float2 T[9]
) {
    // Y-axis transpose sources for dy=-1 (a), dy=0 (e), dy=+1 (b)
    const int ya0 = py + D;
    const bool ha0 = ya0 < H;
    const int ya1 = D - py;
    const bool ha1 = (py >= 1) && (py <= D);

    const int yb0 = py - D;
    const bool hb0 = yb0 >= 0;
    const int yb1 = 2 * (H - 1) - D - py;
    const bool hb1 = (py >= H - 1 - D) && (py <= H - 2);

    // Helper lambda for loading row-combined (a, e, b) at column x
    auto load_col = [&](int x, float2& a, float2& e, float2& b) {
        e = bf2_to_f2(s[(py * W + x) * 32 + lane]);
        a = ha0 ? bf2_to_f2(s[(ya0 * W + x) * 32 + lane]) : make_float2(0.f, 0.f);
        if (ha1) a = f2_add(a, bf2_to_f2(s[(ya1 * W + x) * 32 + lane]));
        b = hb0 ? bf2_to_f2(s[(yb0 * W + x) * 32 + lane]) : make_float2(0.f, 0.f);
        if (hb1) b = f2_add(b, bf2_to_f2(s[(yb1 * W + x) * 32 + lane]));
    };

    // Center column (dx = 0): T[0]=eC, T[1]=aC, T[2]=bC
    float2 aC, eC, bC;
    load_col(px, aC, eC, bC);
    T[0] = eC;
    T[1] = aC;
    T[2] = bC;

    // X-axis dy=-1 / dx=-1 (taps 3=L, 5=UL, 7=DL)
    const int xa0 = px + D;
    const bool hxa0 = xa0 < W;
    const int xa1 = D - px;
    const bool hxa1 = (px >= 1) && (px <= D);

    float2 t3 = make_float2(0.f, 0.f), t5 = make_float2(0.f, 0.f), t7 = make_float2(0.f, 0.f);
    if (hxa0) {
        float2 a, e, b;
        load_col(xa0, a, e, b);
        t3 = e; t5 = a; t7 = b;
    }
    if (hxa1) {
        float2 a, e, b;
        load_col(xa1, a, e, b);
        t3 = f2_add(t3, e); t5 = f2_add(t5, a); t7 = f2_add(t7, b);
    }
    T[3] = t3; T[5] = t5; T[7] = t7;

    // X-axis dx=+1 (taps 4=R, 6=UR, 8=DR)
    const int xb0 = px - D;
    const bool hxb0 = xb0 >= 0;
    const int xb1 = 2 * (W - 1) - D - px;
    const bool hxb1 = (px >= W - 1 - D) && (px <= W - 2);

    float2 t4 = make_float2(0.f, 0.f), t6 = make_float2(0.f, 0.f), t8 = make_float2(0.f, 0.f);
    if (hxb0) {
        float2 a, e, b;
        load_col(xb0, a, e, b);
        t4 = e; t6 = a; t8 = b;
    }
    if (hxb1) {
        float2 a, e, b;
        load_col(xb1, a, e, b);
        t4 = f2_add(t4, e); t6 = f2_add(t6, a); t8 = f2_add(t8, b);
    }
    T[4] = t4; T[6] = t6; T[8] = t8;
}

__global__ void cas_bwd_whole_bf16_k(
    const __nv_bfloat162* __restrict__ ga,    // (B, HW, C/2)
    const __nv_bfloat162* __restrict__ gb,    // (B, HW, C/2)
    const __nv_bfloat162* __restrict__ h2,    // (B, HW, C/2)
    const float2* __restrict__ w1,            // (9, C/2)
    const float2* __restrict__ w2,            // (9, C/2)
    const float2* __restrict__ al1_p,         // (C/2,)
    const float2* __restrict__ al2_p,
    const float2* __restrict__ be1_p,
    const float2* __restrict__ be2_p,
    __nv_bfloat162* __restrict__ out_gh2,     // (B, HW, C/2)
    float2* __restrict__ part,                // (B, 22, C/2) fp32: [0..8 gw1, 9..17 gw2, 18 al1, 19 al2, 20 be1, 21 be2]
    int H, int W, int C2, int d1, int d2
) {
    extern __shared__ __nv_bfloat162 smem[];
    const int HW = H * W;
    const int b = blockIdx.x;
    const int c2_base = blockIdx.y * 32;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int c2 = c2_base + lane;
    const bool vc = c2 < C2;

    __nv_bfloat162* s_h2 = smem;
    __nv_bfloat162* s_c1 = smem + 1 * HW * 32;   // holds c1 in Steps 2-3, overwritten with g_c1 in Step 4!
    __nv_bfloat162* s_gS = smem + 2 * HW * 32;
    __nv_bfloat162* s_gC = smem + 3 * HW * 32;
    __nv_bfloat162* s_gH = smem + 4 * HW * 32;

    float2 u1[9], u2[9];
    float2 al1 = make_float2(0.f, 0.f), al2 = make_float2(0.f, 0.f);
    float2 be1 = make_float2(0.f, 0.f), be2 = make_float2(0.f, 0.f);
    if (vc) {
        #pragma unroll
        for (int k = 0; k < 9; ++k) {
            u1[k] = w1[k * C2 + c2];
            u2[k] = w2[k * C2 + c2];
        }
        al1 = al1_p[c2];
        al2 = al2_p[c2];
        be1 = be1_p[c2];
        be2 = be2_p[c2];
    }

    const int64_t img_off = (int64_t)b * HW * C2 + c2;

    // Step 1: Load h2 into s_h2
    for (int tok = warp; tok < HW; tok += 8) {
        __nv_bfloat162 v = vc ? __ldg(h2 + img_off + (int64_t)tok * C2) : __float2bfloat162_rn(0.f);
        s_h2[tok * 32 + lane] = v;
    }
    __syncthreads();

    // Step 2: Recompute c1 = bf16(S_{d1}(h2; w1)) into s_c1 (zero HBM reads/writes for c1!)
    for (int tok = warp; tok < HW; tok += 8) {
        int ty = tok / W;
        int tx = tok - ty * W;
        int yu = refl(ty - d1, H) * W;
        int ym = ty * W;
        int yd = refl(ty + d1, H) * W;
        int xl = refl(tx - d1, W);
        int xr = refl(tx + d1, W);

        float2 acc = f2_mul(u1[0], bf2_to_f2(s_h2[(ym + tx) * 32 + lane]));
        acc = f2_fma(u1[1], bf2_to_f2(s_h2[(yu + tx) * 32 + lane]), acc);
        acc = f2_fma(u1[2], bf2_to_f2(s_h2[(yd + tx) * 32 + lane]), acc);
        acc = f2_fma(u1[3], bf2_to_f2(s_h2[(ym + xl) * 32 + lane]), acc);
        acc = f2_fma(u1[4], bf2_to_f2(s_h2[(ym + xr) * 32 + lane]), acc);
        acc = f2_fma(u1[5], bf2_to_f2(s_h2[(yu + xl) * 32 + lane]), acc);
        acc = f2_fma(u1[6], bf2_to_f2(s_h2[(yu + xr) * 32 + lane]), acc);
        acc = f2_fma(u1[7], bf2_to_f2(s_h2[(yd + xl) * 32 + lane]), acc);
        acc = f2_fma(u1[8], bf2_to_f2(s_h2[(yd + xr) * 32 + lane]), acc);

        s_c1[tok * 32 + lane] = f2_to_bf2(acc);
    }
    __syncthreads();

    // Step 3: cas_bwd2 — read ga, gb from HBM; recompute c2 from s_c1;
    //         store gS -> s_gS, gC -> s_gC, gH = ga+gb -> s_gH; accumulate gw2[0..8], al1..be2.
    float2 acc_w2[9];
    #pragma unroll
    for (int k = 0; k < 9; ++k) acc_w2[k] = make_float2(0.f, 0.f);
    float2 acc_al1 = make_float2(0.f, 0.f), acc_al2 = make_float2(0.f, 0.f);
    float2 acc_be1 = make_float2(0.f, 0.f), acc_be2 = make_float2(0.f, 0.f);

    for (int tok = warp; tok < HW; tok += 8) {
        int ty = tok / W;
        int tx = tok - ty * W;
        int yu = refl(ty - d2, H) * W;
        int ym = ty * W;
        int yd = refl(ty + d2, H) * W;
        int xl = refl(tx - d2, W);
        int xr = refl(tx + d2, W);

        float2 t0 = bf2_to_f2(s_c1[(ym + tx) * 32 + lane]);
        float2 t1 = bf2_to_f2(s_c1[(yu + tx) * 32 + lane]);
        float2 t2 = bf2_to_f2(s_c1[(yd + tx) * 32 + lane]);
        float2 t3 = bf2_to_f2(s_c1[(ym + xl) * 32 + lane]);
        float2 t4 = bf2_to_f2(s_c1[(ym + xr) * 32 + lane]);
        float2 t5 = bf2_to_f2(s_c1[(yu + xl) * 32 + lane]);
        float2 t6 = bf2_to_f2(s_c1[(yu + xr) * 32 + lane]);
        float2 t7 = bf2_to_f2(s_c1[(yd + xl) * 32 + lane]);
        float2 t8 = bf2_to_f2(s_c1[(yd + xr) * 32 + lane]);

        float2 c2v = f2_mul(u2[0], t0);
        c2v = f2_fma(u2[1], t1, c2v);
        c2v = f2_fma(u2[2], t2, c2v);
        c2v = f2_fma(u2[3], t3, c2v);
        c2v = f2_fma(u2[4], t4, c2v);
        c2v = f2_fma(u2[5], t5, c2v);
        c2v = f2_fma(u2[6], t6, c2v);
        c2v = f2_fma(u2[7], t7, c2v);
        c2v = f2_fma(u2[8], t8, c2v);

        int64_t off = img_off + (int64_t)tok * C2;
        float2 gav = vc ? bf2_to_f2(__ldg(ga + off)) : make_float2(0.f, 0.f);
        float2 gbv = vc ? bf2_to_f2(__ldg(gb + off)) : make_float2(0.f, 0.f);

        float2 gS = f2_fma(be2, gbv, f2_mul(al2, gav));
        float2 gC = f2_fma(be1, gbv, f2_mul(al1, gav));
        float2 gH = f2_add(gav, gbv);

        s_gS[tok * 32 + lane] = f2_to_bf2(gS);
        s_gC[tok * 32 + lane] = f2_to_bf2(gC);
        s_gH[tok * 32 + lane] = f2_to_bf2(gH);

        acc_al1 = f2_fma(gav, t0, acc_al1);
        acc_al2 = f2_fma(gav, c2v, acc_al2);
        acc_be1 = f2_fma(gbv, t0, acc_be1);
        acc_be2 = f2_fma(gbv, c2v, acc_be2);

        acc_w2[0] = f2_fma(gS, t0, acc_w2[0]);
        acc_w2[1] = f2_fma(gS, t1, acc_w2[1]);
        acc_w2[2] = f2_fma(gS, t2, acc_w2[2]);
        acc_w2[3] = f2_fma(gS, t3, acc_w2[3]);
        acc_w2[4] = f2_fma(gS, t4, acc_w2[4]);
        acc_w2[5] = f2_fma(gS, t5, acc_w2[5]);
        acc_w2[6] = f2_fma(gS, t6, acc_w2[6]);
        acc_w2[7] = f2_fma(gS, t7, acc_w2[7]);
        acc_w2[8] = f2_fma(gS, t8, acc_w2[8]);
    }
    __syncthreads();

    // Step 4: g_c1 = gC + S_{d2}^T(gS) -> overwrite s_c1 (c1 is dead!)
    for (int tok = warp; tok < HW; tok += 8) {
        int py = tok / W;
        int px = tok - py * W;
        float2 T[9];
        transpose_taps_bf2(s_gS, py, px, H, W, d2, lane, T);
        float2 gc = bf2_to_f2(s_gC[tok * 32 + lane]);
        #pragma unroll
        for (int k = 0; k < 9; ++k) {
            gc = f2_fma(u2[k], T[k], gc);
        }
        s_c1[tok * 32 + lane] = f2_to_bf2(gc);
    }
    __syncthreads();

    // Step 5: g_h1 = S_{d1}^T(g_c1) + gw1[0..8] using s_h2; write g_h2 = gH + g_h1 to HBM!
    float2 acc_w1[9];
    #pragma unroll
    for (int k = 0; k < 9; ++k) acc_w1[k] = make_float2(0.f, 0.f);

    for (int tok = warp; tok < HW; tok += 8) {
        int py = tok / W;
        int px = tok - py * W;
        float2 T[9];
        transpose_taps_bf2(s_c1, py, px, H, W, d1, lane, T);
        float2 hc = bf2_to_f2(s_h2[tok * 32 + lane]);
        float2 gh = bf2_to_f2(s_gH[tok * 32 + lane]);
        #pragma unroll
        for (int k = 0; k < 9; ++k) {
            gh = f2_fma(u1[k], T[k], gh);
            acc_w1[k] = f2_fma(T[k], hc, acc_w1[k]);
        }
        if (vc) {
            out_gh2[img_off + (int64_t)tok * C2] = f2_to_bf2(gh);
        }
    }
    __syncthreads();

    // Step 6: Reduce 22 float2 accumulators across the 8 warps using dead SMEM!
    // Need 8 * 22 * 32 * 8B = 45,056 B. At HW=49, total smem = 31,360 B < 45KB, so reduce 4 at a time!
    // 4 * 8 * 32 * 8B = 8,192 B (always fits even at HW=49 where smem=31KB!).
    float2* s_red = reinterpret_cast<float2*>(smem); // [8, 4, 32]
    float2 all_acc[22];
    #pragma unroll
    for (int k = 0; k < 9; ++k) all_acc[k] = acc_w1[k];
    #pragma unroll
    for (int k = 0; k < 9; ++k) all_acc[9 + k] = acc_w2[k];
    all_acc[18] = acc_al1;
    all_acc[19] = acc_al2;
    all_acc[20] = acc_be1;
    all_acc[21] = acc_be2;

    for (int base_r = 0; base_r < 22; base_r += 4) {
        int cnt = min(4, 22 - base_r);
        for (int j = 0; j < cnt; ++j) {
            s_red[(warp * 4 + j) * 32 + lane] = all_acc[base_r + j];
        }
        __syncthreads();
        if (warp < cnt && vc) {
            float2 s = make_float2(0.f, 0.f);
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                s = f2_add(s, s_red[(w * 4 + warp) * 32 + lane]);
            }
            part[((int64_t)b * 22 + (base_r + warp)) * C2 + c2] = s;
        }
        __syncthreads();
    }
}

// ============================================================================
// 3b. FAST SPECIALIZED FUSED CASCADE BACKWARD (H=W=14 or 7, D1=1, D2=2, BF16)
// ============================================================================
// 1 warp per row (14 warps=448 threads for 14x14; 7 warps=224 threads for 7x7), BC=64.
// ONLY 3 SMEM buffers (75,264 B at 14x14 -> 3 CTAs/SM = 42 warps/SM; 18,816 B at 7x7 -> 56 warps/SM!).
// Eliminates register spills by flushing acc_w2/mix before Step 4 and eliminating T[9] array!
template <int H, int W, int D1, int D2>
__global__ void __launch_bounds__(H * 32, (H <= 7) ? 2 : 1) cas_bwd_fast_bf16_k(
    const __nv_bfloat162* __restrict__ ga,
    const __nv_bfloat162* __restrict__ gb,
    const __nv_bfloat162* __restrict__ h2,
    const float2* __restrict__ w1,
    const float2* __restrict__ w2,
    const float2* __restrict__ al1_p,
    const float2* __restrict__ al2_p,
    const float2* __restrict__ be1_p,
    const float2* __restrict__ be2_p,
    __nv_bfloat162* __restrict__ out_gh2,
    float2* __restrict__ part,   // (B, 22, C/2) fp32
    int C2
) {
    static_assert(D1 == 1 && D2 == 2, "fast bwd kernel expects D1=1, D2=2");
    constexpr int HW = H * W;
    extern __shared__ __nv_bfloat162 smem[];
    const int b = blockIdx.x;
    const int c2_base = blockIdx.y * 32;
    const int ty = threadIdx.x >> 5;   // 0 .. H-1
    const int lane = threadIdx.x & 31;
    const int c2 = c2_base + lane;
    const bool vc = c2 < C2;

    __nv_bfloat162* buf0 = smem;                  // Step 1-2: h2  | Step 3-4: gS
    __nv_bfloat162* buf1 = smem + 1 * HW * 32;    // Step 2-3: c1  | Step 4-5: g_c1
    __nv_bfloat162* buf2 = smem + 2 * HW * 32;    // Step 3-4: gC

    const int64_t img_off = (int64_t)b * HW * C2 + c2;
    const int ym = ty * W;

    // Step 1: Load row `ty` of h2 into buf0
    #pragma unroll
    for (int tx = 0; tx < W; ++tx) {
        __nv_bfloat162 v = vc ? __ldg(h2 + img_off + (int64_t)(ym + tx) * C2) : __float2bfloat162_rn(0.f);
        buf0[(ym + tx) * 32 + lane] = v;
    }
    __syncthreads();

    // Step 2: Recompute c1 = bf16(S_{d1=1}(h2; w1)) into buf1 via 3-col sliding window
    {
        float2 u[9];
        if (vc) {
            #pragma unroll
            for (int k = 0; k < 9; ++k) u[k] = __ldg(w1 + k * C2 + c2);
        } else {
            #pragma unroll
            for (int k = 0; k < 9; ++k) u[k] = make_float2(0.f, 0.f);
        }
        const int yu = refl(ty - 1, H) * W;
        const int yd = refl(ty + 1, H) * W;

        float2 uL = bf2_to_f2(buf0[(yu + 1) * 32 + lane]);
        float2 mL = bf2_to_f2(buf0[(ym + 1) * 32 + lane]);
        float2 dL = bf2_to_f2(buf0[(yd + 1) * 32 + lane]);
        float2 uC = bf2_to_f2(buf0[(yu + 0) * 32 + lane]);
        float2 mC = bf2_to_f2(buf0[(ym + 0) * 32 + lane]);
        float2 dC = bf2_to_f2(buf0[(yd + 0) * 32 + lane]);

        #pragma unroll
        for (int tx = 0; tx < W; ++tx) {
            const int xr = (tx + 1 < W) ? (tx + 1) : (W - 2);
            float2 uR = bf2_to_f2(buf0[(yu + xr) * 32 + lane]);
            float2 mR = bf2_to_f2(buf0[(ym + xr) * 32 + lane]);
            float2 dR = bf2_to_f2(buf0[(yd + xr) * 32 + lane]);

            float2 acc = f2_mul(u[0], mC);
            acc = f2_fma(u[1], uC, acc);
            acc = f2_fma(u[2], dC, acc);
            acc = f2_fma(u[3], mL, acc);
            acc = f2_fma(u[4], mR, acc);
            acc = f2_fma(u[5], uL, acc);
            acc = f2_fma(u[6], uR, acc);
            acc = f2_fma(u[7], dL, acc);
            acc = f2_fma(u[8], dR, acc);

            buf1[(ym + tx) * 32 + lane] = f2_to_bf2(acc);
            uL = uC; mL = mC; dL = dC;
            uC = uR; mC = mR; dC = dR;
        }
    }
    __syncthreads();

    // Step 3: cas_bwd2 — read buf1 (c1) via parity-split 3-col window, read ga/gb,
    //         write gS -> buf0, gC -> buf2, gH -> out_gh2 (L1/L2 cached!), accumulate gw2 + mix,
    //         then immediately flush gw2 + mix to `part` via dead buf1 to free registers!
    {
        float2 u[9];
        float2 al1 = make_float2(0.f, 0.f), al2 = make_float2(0.f, 0.f);
        float2 be1 = make_float2(0.f, 0.f), be2 = make_float2(0.f, 0.f);
        if (vc) {
            #pragma unroll
            for (int k = 0; k < 9; ++k) u[k] = __ldg(w2 + k * C2 + c2);
            al1 = __ldg(al1_p + c2);
            al2 = __ldg(al2_p + c2);
            be1 = __ldg(be1_p + c2);
            be2 = __ldg(be2_p + c2);
        } else {
            #pragma unroll
            for (int k = 0; k < 9; ++k) u[k] = make_float2(0.f, 0.f);
        }

        float2 acc_w2[9];
        #pragma unroll
        for (int k = 0; k < 9; ++k) acc_w2[k] = make_float2(0.f, 0.f);
        float2 acc_al1 = make_float2(0.f, 0.f), acc_al2 = make_float2(0.f, 0.f);
        float2 acc_be1 = make_float2(0.f, 0.f), acc_be2 = make_float2(0.f, 0.f);

        const int yu = refl(ty - 2, H) * W;
        const int yd = refl(ty + 2, H) * W;

        #pragma unroll
        for (int parity = 0; parity < 2; ++parity) {
            const int xl0 = (parity == 0) ? 2 : 1;
            float2 uL = bf2_to_f2(buf1[(yu + xl0) * 32 + lane]);
            float2 mL = bf2_to_f2(buf1[(ym + xl0) * 32 + lane]);
            float2 dL = bf2_to_f2(buf1[(yd + xl0) * 32 + lane]);
            float2 uC = bf2_to_f2(buf1[(yu + parity) * 32 + lane]);
            float2 mC = bf2_to_f2(buf1[(ym + parity) * 32 + lane]);
            float2 dC = bf2_to_f2(buf1[(yd + parity) * 32 + lane]);

            #pragma unroll
            for (int tx = parity; tx < W; tx += 2) {
                const int xr = (tx + 2 < W) ? (tx + 2) : (2 * (W - 1) - (tx + 2));
                float2 uR = bf2_to_f2(buf1[(yu + xr) * 32 + lane]);
                float2 mR = bf2_to_f2(buf1[(ym + xr) * 32 + lane]);
                float2 dR = bf2_to_f2(buf1[(yd + xr) * 32 + lane]);

                float2 c2v = f2_mul(u[0], mC);
                c2v = f2_fma(u[1], uC, c2v);
                c2v = f2_fma(u[2], dC, c2v);
                c2v = f2_fma(u[3], mL, c2v);
                c2v = f2_fma(u[4], mR, c2v);
                c2v = f2_fma(u[5], uL, c2v);
                c2v = f2_fma(u[6], uR, c2v);
                c2v = f2_fma(u[7], dL, c2v);
                c2v = f2_fma(u[8], dR, c2v);

                int64_t off = img_off + (int64_t)(ym + tx) * C2;
                float2 gav = vc ? bf2_to_f2(__ldg(ga + off)) : make_float2(0.f, 0.f);
                float2 gbv = vc ? bf2_to_f2(__ldg(gb + off)) : make_float2(0.f, 0.f);

                float2 gS = f2_fma(be2, gbv, f2_mul(al2, gav));
                float2 gC = f2_fma(be1, gbv, f2_mul(al1, gav));
                float2 gH = f2_add(gav, gbv);

                buf0[(ym + tx) * 32 + lane] = f2_to_bf2(gS);
                buf2[(ym + tx) * 32 + lane] = f2_to_bf2(gC);
                if (vc) out_gh2[off] = f2_to_bf2(gH);

                acc_al1 = f2_fma(gav, mC, acc_al1);
                acc_al2 = f2_fma(gav, c2v, acc_al2);
                acc_be1 = f2_fma(gbv, mC, acc_be1);
                acc_be2 = f2_fma(gbv, c2v, acc_be2);

                acc_w2[0] = f2_fma(gS, mC, acc_w2[0]);
                acc_w2[1] = f2_fma(gS, uC, acc_w2[1]);
                acc_w2[2] = f2_fma(gS, dC, acc_w2[2]);
                acc_w2[3] = f2_fma(gS, mL, acc_w2[3]);
                acc_w2[4] = f2_fma(gS, mR, acc_w2[4]);
                acc_w2[5] = f2_fma(gS, uL, acc_w2[5]);
                acc_w2[6] = f2_fma(gS, uR, acc_w2[6]);
                acc_w2[7] = f2_fma(gS, dL, acc_w2[7]);
                acc_w2[8] = f2_fma(gS, dR, acc_w2[8]);

                uL = uC; mL = mC; dL = dC;
                uC = uR; mC = mR; dC = dR;
            }
        }
        __syncthreads(); // buf1 (c1) is now dead; buf0 (gS) and buf2 (gC) are ready!

        // Reduce 13 accumulators across H warps using dead buf1 (GSTEP=7 for W>=14 -> only 2 passes!)
        constexpr int GSTEP = (W >= 14) ? 7 : 3;
        float2* red = reinterpret_cast<float2*>(buf1);
        float2 vals[13] = {
            acc_w2[0], acc_w2[1], acc_w2[2], acc_w2[3], acc_w2[4],
            acc_w2[5], acc_w2[6], acc_w2[7], acc_w2[8],
            acc_al1, acc_al2, acc_be1, acc_be2
        };
        const int64_t p_base = (int64_t)b * 22 * C2 + c2;
        #pragma unroll
        for (int g0 = 0; g0 < 13; g0 += GSTEP) {
            const int gn = (g0 + GSTEP <= 13) ? GSTEP : (13 - g0);
            for (int j = 0; j < gn; ++j) {
                red[(j * H + ty) * 32 + lane] = vals[g0 + j];
            }
            __syncthreads();
            if (ty < gn && vc) {
                float2 s = red[(ty * H + 0) * 32 + lane];
                #pragma unroll
                for (int w = 1; w < H; ++w) {
                    s = f2_add(s, red[(ty * H + w) * 32 + lane]);
                }
                part[p_base + (int64_t)(9 + g0 + ty) * C2] = s;
            }
            __syncthreads();
        }
    }

    // Step 4: g_c1 = gC + S_{d2=2}^T(gS) -> write into buf1 (parity-split 3-col sliding window: 3x fewer SMEM loads!)
    {
        float2 u[9];
        if (vc) {
            #pragma unroll
            for (int k = 0; k < 9; ++k) u[k] = __ldg(w2 + k * C2 + c2);
        } else {
            #pragma unroll
            for (int k = 0; k < 9; ++k) u[k] = make_float2(0.f, 0.f);
        }
        const int ya0 = ty + 2;
        const bool ha0 = ya0 < H;
        const int ya1 = 2 - ty;
        const bool ha1 = (ty >= 1) && (ty <= 2);
        const int yb0 = ty - 2;
        const bool hb0 = yb0 >= 0;
        const int yb1 = 2 * (H - 1) - 2 - ty;
        const bool hb1 = (ty >= H - 3) && (ty <= H - 2);

        auto load_col_s = [&](int x, float2& a, float2& e, float2& b_out) {
            e = bf2_to_f2(buf0[(ym + x) * 32 + lane]);
            a = ha0 ? bf2_to_f2(buf0[(ya0 * W + x) * 32 + lane]) : make_float2(0.f, 0.f);
            if (ha1) a = f2_add(a, bf2_to_f2(buf0[(ya1 * W + x) * 32 + lane]));
            b_out = hb0 ? bf2_to_f2(buf0[(yb0 * W + x) * 32 + lane]) : make_float2(0.f, 0.f);
            if (hb1) b_out = f2_add(b_out, bf2_to_f2(buf0[(yb1 * W + x) * 32 + lane]));
        };

        #pragma unroll
        for (int parity = 0; parity < 2; ++parity) {
            float2 aL = make_float2(0.f, 0.f), eL = make_float2(0.f, 0.f), bL = make_float2(0.f, 0.f);
            float2 aC, eC, bC, aR, eR, bR;
            load_col_s(parity, aC, eC, bC);
            load_col_s(parity + 2, aR, eR, bR);

            #pragma unroll
            for (int px = parity; px < W; px += 2) {
                float2 gc = bf2_to_f2(buf2[(ym + px) * 32 + lane]);
                // dx = 0 (taps 0, 1, 2)
                gc = f2_fma(u[0], eC, gc);
                gc = f2_fma(u[1], aC, gc);
                gc = f2_fma(u[2], bC, gc);
                // dx = -1 (taps 3, 5, 7)
                if (px + 2 < W) {
                    gc = f2_fma(u[3], eR, gc);
                    gc = f2_fma(u[5], aR, gc);
                    gc = f2_fma(u[7], bR, gc);
                }
                if (px == 1) {
                    gc = f2_fma(u[3], eC, gc);
                    gc = f2_fma(u[5], aC, gc);
                    gc = f2_fma(u[7], bC, gc);
                }
                if (px == 2) {
                    gc = f2_fma(u[3], eL, gc);
                    gc = f2_fma(u[5], aL, gc);
                    gc = f2_fma(u[7], bL, gc);
                }
                // dx = +1 (taps 4, 6, 8)
                if (px >= 2) {
                    gc = f2_fma(u[4], eL, gc);
                    gc = f2_fma(u[6], aL, gc);
                    gc = f2_fma(u[8], bL, gc);
                }
                if (px == W - 3) {
                    gc = f2_fma(u[4], eR, gc);
                    gc = f2_fma(u[6], aR, gc);
                    gc = f2_fma(u[8], bR, gc);
                }
                if (px == W - 2) {
                    gc = f2_fma(u[4], eC, gc);
                    gc = f2_fma(u[6], aC, gc);
                    gc = f2_fma(u[8], bC, gc);
                }
                buf1[(ym + px) * 32 + lane] = f2_to_bf2(gc);
                aL = aC; eL = eC; bL = bC;
                aC = aR; eC = eR; bC = bR;
                if (px + 4 < W) {
                    load_col_s(px + 4, aR, eR, bR);
                }
            }
        }
    }
    __syncthreads();

    // Step 5: g_h2 = out_gh2 + S_{d1=1}^T(g_c1) + gw1[0..8] (3-col sliding window: 3x fewer SMEM loads!)
    {
        float2 u[9];
        if (vc) {
            #pragma unroll
            for (int k = 0; k < 9; ++k) u[k] = __ldg(w1 + k * C2 + c2);
        } else {
            #pragma unroll
            for (int k = 0; k < 9; ++k) u[k] = make_float2(0.f, 0.f);
        }
        float2 acc_w1[9];
        #pragma unroll
        for (int k = 0; k < 9; ++k) acc_w1[k] = make_float2(0.f, 0.f);

        const int ya0 = ty + 1;
        const bool ha0 = ya0 < H;
        const int ya1 = 1 - ty;
        const bool ha1 = (ty == 1);
        const int yb0 = ty - 1;
        const bool hb0 = yb0 >= 0;
        const int yb1 = 2 * (H - 1) - 1 - ty;
        const bool hb1 = (ty == H - 2);

        auto load_col_c = [&](int x, float2& a, float2& e, float2& b_out) {
            e = bf2_to_f2(buf1[(ym + x) * 32 + lane]);
            a = ha0 ? bf2_to_f2(buf1[(ya0 * W + x) * 32 + lane]) : make_float2(0.f, 0.f);
            if (ha1) a = f2_add(a, bf2_to_f2(buf1[(ya1 * W + x) * 32 + lane]));
            b_out = hb0 ? bf2_to_f2(buf1[(yb0 * W + x) * 32 + lane]) : make_float2(0.f, 0.f);
            if (hb1) b_out = f2_add(b_out, bf2_to_f2(buf1[(yb1 * W + x) * 32 + lane]));
        };

        float2 aL = make_float2(0.f, 0.f), eL = make_float2(0.f, 0.f), bL = make_float2(0.f, 0.f);
        float2 aC, eC, bC, aR, eR, bR;
        load_col_c(0, aC, eC, bC);
        load_col_c(1, aR, eR, bR);

        #pragma unroll
        for (int px = 0; px < W; ++px) {
            int64_t off = img_off + (int64_t)(ym + px) * C2;
            float2 hc = vc ? bf2_to_f2(__ldg(h2 + off)) : make_float2(0.f, 0.f);
            float2 gh = vc ? bf2_to_f2(out_gh2[off]) : make_float2(0.f, 0.f);

            // dx = 0 (taps 0, 1, 2)
            gh = f2_fma(u[0], eC, gh);
            gh = f2_fma(u[1], aC, gh);
            gh = f2_fma(u[2], bC, gh);
            acc_w1[0] = f2_fma(hc, eC, acc_w1[0]);
            acc_w1[1] = f2_fma(hc, aC, acc_w1[1]);
            acc_w1[2] = f2_fma(hc, bC, acc_w1[2]);

            // dx = -1 (taps 3, 5, 7)
            if (px + 1 < W) {
                gh = f2_fma(u[3], eR, gh);
                gh = f2_fma(u[5], aR, gh);
                gh = f2_fma(u[7], bR, gh);
                acc_w1[3] = f2_fma(hc, eR, acc_w1[3]);
                acc_w1[5] = f2_fma(hc, aR, acc_w1[5]);
                acc_w1[7] = f2_fma(hc, bR, acc_w1[7]);
            }
            if (px == 1) {
                gh = f2_fma(u[3], eL, gh);
                gh = f2_fma(u[5], aL, gh);
                gh = f2_fma(u[7], bL, gh);
                acc_w1[3] = f2_fma(hc, eL, acc_w1[3]);
                acc_w1[5] = f2_fma(hc, aL, acc_w1[5]);
                acc_w1[7] = f2_fma(hc, bL, acc_w1[7]);
            }

            // dx = +1 (taps 4, 6, 8)
            if (px >= 1) {
                gh = f2_fma(u[4], eL, gh);
                gh = f2_fma(u[6], aL, gh);
                gh = f2_fma(u[8], bL, gh);
                acc_w1[4] = f2_fma(hc, eL, acc_w1[4]);
                acc_w1[6] = f2_fma(hc, aL, acc_w1[6]);
                acc_w1[8] = f2_fma(hc, bL, acc_w1[8]);
            }
            if (px == W - 2) {
                gh = f2_fma(u[4], eR, gh);
                gh = f2_fma(u[6], aR, gh);
                gh = f2_fma(u[8], bR, gh);
                acc_w1[4] = f2_fma(hc, eR, acc_w1[4]);
                acc_w1[6] = f2_fma(hc, aR, acc_w1[6]);
                acc_w1[8] = f2_fma(hc, bR, acc_w1[8]);
            }

            if (vc) out_gh2[off] = f2_to_bf2(gh);
            aL = aC; eL = eC; bL = bC;
            aC = aR; eC = eR; bC = bR;
            if (px + 2 < W) {
                load_col_c(px + 2, aR, eR, bR);
            }
        }
        __syncthreads();

        // Reduce all 9 acc_w1 across H warps in ONE sync using dead smem (buf0+buf1+buf2)!
        float2* red = reinterpret_cast<float2*>(smem);
        #pragma unroll
        for (int k = 0; k < 9; ++k) {
            red[(k * H + ty) * 32 + lane] = acc_w1[k];
        }
        __syncthreads();
        const int64_t p_base = (int64_t)b * 22 * C2 + c2;
        if (vc) {
            for (int k = ty; k < 9; k += H) {
                float2 s = red[(k * H + 0) * 32 + lane];
                #pragma unroll
                for (int w = 1; w < H; ++w) {
                    s = f2_add(s, red[(k * H + w) * 32 + lane]);
                }
                part[p_base + (int64_t)k * C2] = s;
            }
        }
    }
}

// ============================================================================
// 4. FP32 WHOLE-IMAGE FUSED CASCADE FORWARD & BACKWARD (for exact fp32 check!)
// ============================================================================
__global__ void cas_fwd_whole_f32_k(
    const float* __restrict__ h2,
    const float* __restrict__ w1,
    const float* __restrict__ w2,
    const float* __restrict__ al1_p,
    const float* __restrict__ al2_p,
    const float* __restrict__ be1_p,
    const float* __restrict__ be2_p,
    float* __restrict__ out_a,
    float* __restrict__ out_b,
    float* __restrict__ out_c1,
    int H, int W, int C, int d1, int d2
) {
    extern __shared__ float smem_f[];
    const int HW = H * W;
    const int b = blockIdx.x;
    const int c_base = blockIdx.y * 32;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int c = c_base + lane;
    const bool vc = c < C;

    float* s_h2 = smem_f;
    float* s_c1 = smem_f + HW * 32;

    float u1[9], u2[9];
    float al1 = 0.f, al2 = 0.f, be1 = 0.f, be2 = 0.f;
    if (vc) {
        #pragma unroll
        for (int k = 0; k < 9; ++k) {
            u1[k] = w1[k * C + c];
            u2[k] = w2[k * C + c];
        }
        al1 = al1_p[c]; al2 = al2_p[c]; be1 = be1_p[c]; be2 = be2_p[c];
    }

    const int64_t img_off = (int64_t)b * HW * C + c;
    for (int tok = warp; tok < HW; tok += 8) {
        s_h2[tok * 32 + lane] = vc ? h2[img_off + (int64_t)tok * C] : 0.f;
    }
    __syncthreads();

    for (int tok = warp; tok < HW; tok += 8) {
        int ty = tok / W, tx = tok - ty * W;
        int yu = refl(ty - d1, H) * W, ym = ty * W, yd = refl(ty + d1, H) * W;
        int xl = refl(tx - d1, W), xr = refl(tx + d1, W);
        float acc = u1[0] * s_h2[(ym + tx) * 32 + lane]
                  + u1[1] * s_h2[(yu + tx) * 32 + lane] + u1[2] * s_h2[(yd + tx) * 32 + lane]
                  + u1[3] * s_h2[(ym + xl) * 32 + lane] + u1[4] * s_h2[(ym + xr) * 32 + lane]
                  + u1[5] * s_h2[(yu + xl) * 32 + lane] + u1[6] * s_h2[(yu + xr) * 32 + lane]
                  + u1[7] * s_h2[(yd + xl) * 32 + lane] + u1[8] * s_h2[(yd + xr) * 32 + lane];
        s_c1[tok * 32 + lane] = acc;
        if (out_c1 && vc) out_c1[img_off + (int64_t)tok * C] = acc;
    }
    __syncthreads();

    for (int tok = warp; tok < HW; tok += 8) {
        int ty = tok / W, tx = tok - ty * W;
        int yu = refl(ty - d2, H) * W, ym = ty * W, yd = refl(ty + d2, H) * W;
        int xl = refl(tx - d2, W), xr = refl(tx + d2, W);
        float c1c = s_c1[(ym + tx) * 32 + lane];
        float c2 = u2[0] * c1c
                 + u2[1] * s_c1[(yu + tx) * 32 + lane] + u2[2] * s_c1[(yd + tx) * 32 + lane]
                 + u2[3] * s_c1[(ym + xl) * 32 + lane] + u2[4] * s_c1[(ym + xr) * 32 + lane]
                 + u2[5] * s_c1[(yu + xl) * 32 + lane] + u2[6] * s_c1[(yu + xr) * 32 + lane]
                 + u2[7] * s_c1[(yd + xl) * 32 + lane] + u2[8] * s_c1[(yd + xr) * 32 + lane];
        if (vc) {
            float hc = s_h2[tok * 32 + lane];
            int64_t off = img_off + (int64_t)tok * C;
            out_a[off] = hc + al1 * c1c + al2 * c2;
            out_b[off] = hc + be1 * c1c + be2 * c2;
        }
    }
}

__device__ __forceinline__ void transpose_taps_f32(
    const float* __restrict__ s,
    int py, int px, int H, int W, int D, int lane,
    float T[9]
) {
    const int ya0 = py + D; const bool ha0 = ya0 < H;
    const int ya1 = D - py; const bool ha1 = (py >= 1) && (py <= D);
    const int yb0 = py - D; const bool hb0 = yb0 >= 0;
    const int yb1 = 2 * (H - 1) - D - py; const bool hb1 = (py >= H - 1 - D) && (py <= H - 2);
    auto load_col = [&](int x, float& a, float& e, float& b) {
        e = s[(py * W + x) * 32 + lane];
        a = (ha0 ? s[(ya0 * W + x) * 32 + lane] : 0.f) + (ha1 ? s[(ya1 * W + x) * 32 + lane] : 0.f);
        b = (hb0 ? s[(yb0 * W + x) * 32 + lane] : 0.f) + (hb1 ? s[(yb1 * W + x) * 32 + lane] : 0.f);
    };
    load_col(px, T[1], T[0], T[2]);
    const int xa0 = px + D; const bool hxa0 = xa0 < W;
    const int xa1 = D - px; const bool hxa1 = (px >= 1) && (px <= D);
    float t3 = 0.f, t5 = 0.f, t7 = 0.f;
    if (hxa0) { float a, e, b; load_col(xa0, a, e, b); t3 = e; t5 = a; t7 = b; }
    if (hxa1) { float a, e, b; load_col(xa1, a, e, b); t3 += e; t5 += a; t7 += b; }
    T[3] = t3; T[5] = t5; T[7] = t7;
    const int xb0 = px - D; const bool hxb0 = xb0 >= 0;
    const int xb1 = 2 * (W - 1) - D - px; const bool hxb1 = (px >= W - 1 - D) && (px <= W - 2);
    float t4 = 0.f, t6 = 0.f, t8 = 0.f;
    if (hxb0) { float a, e, b; load_col(xb0, a, e, b); t4 = e; t6 = a; t8 = b; }
    if (hxb1) { float a, e, b; load_col(xb1, a, e, b); t4 += e; t6 += a; t8 += b; }
    T[4] = t4; T[6] = t6; T[8] = t8;
}

__global__ void cas_bwd_whole_f32_k(
    const float* __restrict__ ga,
    const float* __restrict__ gb,
    const float* __restrict__ h2,
    const float* __restrict__ w1,
    const float* __restrict__ w2,
    const float* __restrict__ al1_p,
    const float* __restrict__ al2_p,
    const float* __restrict__ be1_p,
    const float* __restrict__ be2_p,
    float* __restrict__ out_gh2,
    float* __restrict__ part,
    int H, int W, int C, int d1, int d2
) {
    extern __shared__ float smem_f[];
    const int HW = H * W;
    const int b = blockIdx.x;
    const int c_base = blockIdx.y * 32;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int c = c_base + lane;
    const bool vc = c < C;

    float* s_h2 = smem_f;
    float* s_c1 = smem_f + 1 * HW * 32;
    float* s_gS = smem_f + 2 * HW * 32;
    float* s_gC = smem_f + 3 * HW * 32;
    float* s_gH = smem_f + 4 * HW * 32;

    float u1[9], u2[9];
    float al1 = 0.f, al2 = 0.f, be1 = 0.f, be2 = 0.f;
    if (vc) {
        #pragma unroll
        for (int k = 0; k < 9; ++k) {
            u1[k] = w1[k * C + c];
            u2[k] = w2[k * C + c];
        }
        al1 = al1_p[c]; al2 = al2_p[c]; be1 = be1_p[c]; be2 = be2_p[c];
    }

    const int64_t img_off = (int64_t)b * HW * C + c;
    for (int tok = warp; tok < HW; tok += 8) {
        s_h2[tok * 32 + lane] = vc ? h2[img_off + (int64_t)tok * C] : 0.f;
    }
    __syncthreads();

    for (int tok = warp; tok < HW; tok += 8) {
        int ty = tok / W, tx = tok - ty * W;
        int yu = refl(ty - d1, H) * W, ym = ty * W, yd = refl(ty + d1, H) * W;
        int xl = refl(tx - d1, W), xr = refl(tx + d1, W);
        s_c1[tok * 32 + lane] =
            u1[0] * s_h2[(ym + tx) * 32 + lane]
          + u1[1] * s_h2[(yu + tx) * 32 + lane] + u1[2] * s_h2[(yd + tx) * 32 + lane]
          + u1[3] * s_h2[(ym + xl) * 32 + lane] + u1[4] * s_h2[(ym + xr) * 32 + lane]
          + u1[5] * s_h2[(yu + xl) * 32 + lane] + u1[6] * s_h2[(yu + xr) * 32 + lane]
          + u1[7] * s_h2[(yd + xl) * 32 + lane] + u1[8] * s_h2[(yd + xr) * 32 + lane];
    }
    __syncthreads();

    float acc_w2[9] = {0}, acc_al1 = 0, acc_al2 = 0, acc_be1 = 0, acc_be2 = 0;
    for (int tok = warp; tok < HW; tok += 8) {
        int ty = tok / W, tx = tok - ty * W;
        int yu = refl(ty - d2, H) * W, ym = ty * W, yd = refl(ty + d2, H) * W;
        int xl = refl(tx - d2, W), xr = refl(tx + d2, W);
        float t[9] = {
            s_c1[(ym + tx) * 32 + lane], s_c1[(yu + tx) * 32 + lane], s_c1[(yd + tx) * 32 + lane],
            s_c1[(ym + xl) * 32 + lane], s_c1[(ym + xr) * 32 + lane], s_c1[(yu + xl) * 32 + lane],
            s_c1[(yu + xr) * 32 + lane], s_c1[(yd + xl) * 32 + lane], s_c1[(yd + xr) * 32 + lane]
        };
        float c2v = 0.f;
        #pragma unroll
        for (int k = 0; k < 9; ++k) c2v += u2[k] * t[k];
        int64_t off = img_off + (int64_t)tok * C;
        float gav = vc ? ga[off] : 0.f;
        float gbv = vc ? gb[off] : 0.f;
        float gS = al2 * gav + be2 * gbv;
        s_gS[tok * 32 + lane] = gS;
        s_gC[tok * 32 + lane] = al1 * gav + be1 * gbv;
        s_gH[tok * 32 + lane] = gav + gbv;
        acc_al1 += gav * t[0]; acc_al2 += gav * c2v;
        acc_be1 += gbv * t[0]; acc_be2 += gbv * c2v;
        #pragma unroll
        for (int k = 0; k < 9; ++k) acc_w2[k] += gS * t[k];
    }
    __syncthreads();

    for (int tok = warp; tok < HW; tok += 8) {
        int py = tok / W, px = tok - py * W;
        float T[9];
        transpose_taps_f32(s_gS, py, px, H, W, d2, lane, T);
        float gc = s_gC[tok * 32 + lane];
        #pragma unroll
        for (int k = 0; k < 9; ++k) gc += u2[k] * T[k];
        s_c1[tok * 32 + lane] = gc;
    }
    __syncthreads();

    float acc_w1[9] = {0};
    for (int tok = warp; tok < HW; tok += 8) {
        int py = tok / W, px = tok - py * W;
        float T[9];
        transpose_taps_f32(s_c1, py, px, H, W, d1, lane, T);
        float hc = s_h2[tok * 32 + lane];
        float gh = s_gH[tok * 32 + lane];
        #pragma unroll
        for (int k = 0; k < 9; ++k) {
            gh += u1[k] * T[k];
            acc_w1[k] += T[k] * hc;
        }
        if (vc) out_gh2[img_off + (int64_t)tok * C] = gh;
    }
    __syncthreads();

    float all_acc[22];
    #pragma unroll
    for (int k = 0; k < 9; ++k) all_acc[k] = acc_w1[k];
    #pragma unroll
    for (int k = 0; k < 9; ++k) all_acc[9 + k] = acc_w2[k];
    all_acc[18] = acc_al1; all_acc[19] = acc_al2;
    all_acc[20] = acc_be1; all_acc[21] = acc_be2;

    for (int base_r = 0; base_r < 22; base_r += 4) {
        int cnt = min(4, 22 - base_r);
        for (int j = 0; j < cnt; ++j) smem_f[(warp * 4 + j) * 32 + lane] = all_acc[base_r + j];
        __syncthreads();
        if (warp < cnt && vc) {
            float s = 0.f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) s += smem_f[(w * 4 + warp) * 32 + lane];
            part[((int64_t)b * 22 + (base_r + warp)) * C + c] = s;
        }
        __syncthreads();
    }
}

void ensure_smem(const void* fn, int bytes) {
    if (bytes > 48 * 1024) {
        cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    }
}

} // anonymous namespace

std::vector<torch::Tensor> cas_fwd_mega(
    torch::Tensor h2,
    torch::Tensor cs,     // (2, 9, C) fp32 contiguous
    torch::Tensor al1,
    torch::Tensor al2,
    torch::Tensor be1,
    torch::Tensor be2,
    int64_t d1,
    int64_t d2,
    bool save_c1
) {
    const int B = h2.size(0);
    const int H = h2.size(1);
    const int W = h2.size(2);
    const int C = h2.size(3);
    const int HW = H * W;
    auto stream = at::cuda::getCurrentCUDAStream();

    auto a = torch::empty_like(h2);
    auto b = torch::empty_like(h2);
    torch::Tensor c1;
    if (save_c1) c1 = torch::empty_like(h2);

    const float* w1_p = cs.data_ptr<float>();
    const float* w2_p = w1_p + 9 * C;

    if (h2.scalar_type() == torch::kBFloat16) {
        TORCH_CHECK(C % 2 == 0, "C must be even for bf16 cas_fwd_mega");
        const int C2 = C / 2;
        if (H == 14 && W == 14 && d1 == 1 && d2 == 2) {
            dim3 grid(B, (C2 + 31) / 32);
            int smem = 2 * 196 * 32 * sizeof(__nv_bfloat162);
            ensure_smem((const void*)cas_fwd_fast_bf16_k<14, 14, 1, 2>, smem);
            cas_fwd_fast_bf16_k<14, 14, 1, 2><<<grid, 14 * 32, smem, stream>>>(
                reinterpret_cast<const __nv_bfloat162*>(h2.data_ptr<at::BFloat16>()),
                reinterpret_cast<const float2*>(w1_p), reinterpret_cast<const float2*>(w2_p),
                reinterpret_cast<const float2*>(al1.data_ptr<float>()), reinterpret_cast<const float2*>(al2.data_ptr<float>()),
                reinterpret_cast<const float2*>(be1.data_ptr<float>()), reinterpret_cast<const float2*>(be2.data_ptr<float>()),
                reinterpret_cast<__nv_bfloat162*>(a.data_ptr<at::BFloat16>()),
                reinterpret_cast<__nv_bfloat162*>(b.data_ptr<at::BFloat16>()),
                save_c1 ? reinterpret_cast<__nv_bfloat162*>(c1.data_ptr<at::BFloat16>()) : nullptr, C2);
        } else if (H == 7 && W == 7 && d1 == 1 && d2 == 2) {
            dim3 grid(B, (C2 + 31) / 32);
            int smem = 2 * 49 * 32 * sizeof(__nv_bfloat162);
            ensure_smem((const void*)cas_fwd_fast_bf16_k<7, 7, 1, 2>, smem);
            cas_fwd_fast_bf16_k<7, 7, 1, 2><<<grid, 7 * 32, smem, stream>>>(
                reinterpret_cast<const __nv_bfloat162*>(h2.data_ptr<at::BFloat16>()),
                reinterpret_cast<const float2*>(w1_p), reinterpret_cast<const float2*>(w2_p),
                reinterpret_cast<const float2*>(al1.data_ptr<float>()), reinterpret_cast<const float2*>(al2.data_ptr<float>()),
                reinterpret_cast<const float2*>(be1.data_ptr<float>()), reinterpret_cast<const float2*>(be2.data_ptr<float>()),
                reinterpret_cast<__nv_bfloat162*>(a.data_ptr<at::BFloat16>()),
                reinterpret_cast<__nv_bfloat162*>(b.data_ptr<at::BFloat16>()),
                save_c1 ? reinterpret_cast<__nv_bfloat162*>(c1.data_ptr<at::BFloat16>()) : nullptr, C2);
        } else if (H == 12 && W == 12 && d1 == 1 && d2 == 2) {
            dim3 grid(B, (C2 + 31) / 32);
            int smem = 2 * 144 * 32 * sizeof(__nv_bfloat162);
            ensure_smem((const void*)cas_fwd_fast_bf16_k<12, 12, 1, 2>, smem);
            cas_fwd_fast_bf16_k<12, 12, 1, 2><<<grid, 12 * 32, smem, stream>>>(
                reinterpret_cast<const __nv_bfloat162*>(h2.data_ptr<at::BFloat16>()),
                reinterpret_cast<const float2*>(w1_p), reinterpret_cast<const float2*>(w2_p),
                reinterpret_cast<const float2*>(al1.data_ptr<float>()), reinterpret_cast<const float2*>(al2.data_ptr<float>()),
                reinterpret_cast<const float2*>(be1.data_ptr<float>()), reinterpret_cast<const float2*>(be2.data_ptr<float>()),
                reinterpret_cast<__nv_bfloat162*>(a.data_ptr<at::BFloat16>()),
                reinterpret_cast<__nv_bfloat162*>(b.data_ptr<at::BFloat16>()),
                save_c1 ? reinterpret_cast<__nv_bfloat162*>(c1.data_ptr<at::BFloat16>()) : nullptr, C2);
        } else if (H == 16 && W == 16 && d1 == 1 && d2 == 2) {
            dim3 grid(B, (C2 + 31) / 32);
            int smem = 2 * 256 * 32 * sizeof(__nv_bfloat162);
            ensure_smem((const void*)cas_fwd_fast_bf16_k<16, 16, 1, 2>, smem);
            cas_fwd_fast_bf16_k<16, 16, 1, 2><<<grid, 16 * 32, smem, stream>>>(
                reinterpret_cast<const __nv_bfloat162*>(h2.data_ptr<at::BFloat16>()),
                reinterpret_cast<const float2*>(w1_p), reinterpret_cast<const float2*>(w2_p),
                reinterpret_cast<const float2*>(al1.data_ptr<float>()), reinterpret_cast<const float2*>(al2.data_ptr<float>()),
                reinterpret_cast<const float2*>(be1.data_ptr<float>()), reinterpret_cast<const float2*>(be2.data_ptr<float>()),
                reinterpret_cast<__nv_bfloat162*>(a.data_ptr<at::BFloat16>()),
                reinterpret_cast<__nv_bfloat162*>(b.data_ptr<at::BFloat16>()),
                save_c1 ? reinterpret_cast<__nv_bfloat162*>(c1.data_ptr<at::BFloat16>()) : nullptr, C2);
        } else if (H == 24 && W == 24 && d1 == 1 && d2 == 2) {
            dim3 grid(B, (C2 + 31) / 32);
            int smem = 2 * 576 * 32 * sizeof(__nv_bfloat162);
            ensure_smem((const void*)cas_fwd_fast_bf16_k<24, 24, 1, 2>, smem);
            cas_fwd_fast_bf16_k<24, 24, 1, 2><<<grid, 24 * 32, smem, stream>>>(
                reinterpret_cast<const __nv_bfloat162*>(h2.data_ptr<at::BFloat16>()),
                reinterpret_cast<const float2*>(w1_p), reinterpret_cast<const float2*>(w2_p),
                reinterpret_cast<const float2*>(al1.data_ptr<float>()), reinterpret_cast<const float2*>(al2.data_ptr<float>()),
                reinterpret_cast<const float2*>(be1.data_ptr<float>()), reinterpret_cast<const float2*>(be2.data_ptr<float>()),
                reinterpret_cast<__nv_bfloat162*>(a.data_ptr<at::BFloat16>()),
                reinterpret_cast<__nv_bfloat162*>(b.data_ptr<at::BFloat16>()),
                save_c1 ? reinterpret_cast<__nv_bfloat162*>(c1.data_ptr<at::BFloat16>()) : nullptr, C2);
        } else if (HW <= 256) {
            dim3 grid(B, (C2 + 31) / 32);
            int smem = 2 * HW * 32 * sizeof(__nv_bfloat162);
            ensure_smem((const void*)cas_fwd_whole_bf16_k, smem);
            cas_fwd_whole_bf16_k<<<grid, 256, smem, stream>>>(
                reinterpret_cast<const __nv_bfloat162*>(h2.data_ptr<at::BFloat16>()),
                reinterpret_cast<const float2*>(w1_p), reinterpret_cast<const float2*>(w2_p),
                reinterpret_cast<const float2*>(al1.data_ptr<float>()), reinterpret_cast<const float2*>(al2.data_ptr<float>()),
                reinterpret_cast<const float2*>(be1.data_ptr<float>()), reinterpret_cast<const float2*>(be2.data_ptr<float>()),
                reinterpret_cast<__nv_bfloat162*>(a.data_ptr<at::BFloat16>()),
                reinterpret_cast<__nv_bfloat162*>(b.data_ptr<at::BFloat16>()),
                save_c1 ? reinterpret_cast<__nv_bfloat162*>(c1.data_ptr<at::BFloat16>()) : nullptr,
                H, W, C2, (int)d1, (int)d2);
        } else if (!save_c1 && d1 == 1 && d2 == 2) {
            // Fast 1D row-band sliding-window cascade forward (ZERO X halo for W <= 64!)
            const int TH = (W <= 24) ? 12 : 8;
            const int TW = (W <= 64) ? W : 32;
            const int nty = (H + TH - 1) / TH;
            const int ntx = (W + TW - 1) / TW;
            const int max_hW = (ntx == 1) ? W : min(W, TW + 6);
            const int max_cW = (ntx == 1) ? W : min(W, TW + 4);
            const int max_hHW = min(H, TH + 6) * max_hW;
            const int max_cHW = min(H, TH + 4) * max_cW;
            int smem = (max_hHW + max_cHW) * 32 * sizeof(__nv_bfloat162);
            ensure_smem((const void*)cas_fwd_band_bf16_k, smem);
            dim3 grid(B * nty * ntx, (C2 + 31) / 32);
            cas_fwd_band_bf16_k<<<grid, 14 * 32, smem, stream>>>(
                reinterpret_cast<const __nv_bfloat162*>(h2.data_ptr<at::BFloat16>()),
                reinterpret_cast<const float2*>(w1_p), reinterpret_cast<const float2*>(w2_p),
                reinterpret_cast<const float2*>(al1.data_ptr<float>()), reinterpret_cast<const float2*>(al2.data_ptr<float>()),
                reinterpret_cast<const float2*>(be1.data_ptr<float>()), reinterpret_cast<const float2*>(be2.data_ptr<float>()),
                reinterpret_cast<__nv_bfloat162*>(a.data_ptr<at::BFloat16>()),
                reinterpret_cast<__nv_bfloat162*>(b.data_ptr<at::BFloat16>()),
                H, W, C2, TH, TW, nty, ntx);
        } else {
            TORCH_CHECK(!save_c1, "tiled cas_fwd_mega does not write c1");
            const int TH = 10, TW = 10;
            const int nty = (H + TH - 1) / TH;
            const int ntx = (W + TW - 1) / TW;
            const int max_hHW = (TH + 2 * (int)(d1 + d2)) * (TW + 2 * (int)(d1 + d2));
            const int max_cHW = (TH + 2 * (int)d2) * (TW + 2 * (int)d2);
            int smem = (max_hHW + max_cHW) * 32 * sizeof(__nv_bfloat162);
            ensure_smem((const void*)cas_fwd_tiled_bf16_k, smem);
            dim3 grid(B * nty * ntx, (C2 + 31) / 32);
            cas_fwd_tiled_bf16_k<<<grid, 256, smem, stream>>>(
                reinterpret_cast<const __nv_bfloat162*>(h2.data_ptr<at::BFloat16>()),
                reinterpret_cast<const float2*>(w1_p), reinterpret_cast<const float2*>(w2_p),
                reinterpret_cast<const float2*>(al1.data_ptr<float>()), reinterpret_cast<const float2*>(al2.data_ptr<float>()),
                reinterpret_cast<const float2*>(be1.data_ptr<float>()), reinterpret_cast<const float2*>(be2.data_ptr<float>()),
                reinterpret_cast<__nv_bfloat162*>(a.data_ptr<at::BFloat16>()),
                reinterpret_cast<__nv_bfloat162*>(b.data_ptr<at::BFloat16>()),
                H, W, C2, (int)d1, (int)d2, TH, TW, nty, ntx);
        }
    } else {
        TORCH_CHECK(h2.scalar_type() == torch::kFloat32 && HW <= 256, "fp32 cas_fwd_mega requires HW<=256");
        dim3 grid(B, (C + 31) / 32);
        int smem = 2 * HW * 32 * sizeof(float);
        ensure_smem((const void*)cas_fwd_whole_f32_k, smem);
        cas_fwd_whole_f32_k<<<grid, 256, smem, stream>>>(
            h2.data_ptr<float>(), w1_p, w2_p,
            al1.data_ptr<float>(), al2.data_ptr<float>(),
            be1.data_ptr<float>(), be2.data_ptr<float>(),
            a.data_ptr<float>(), b.data_ptr<float>(),
            save_c1 ? c1.data_ptr<float>() : nullptr,
            H, W, C, (int)d1, (int)d2
        );
    }
    if (save_c1) return {a, b, c1};
    return {a, b};
}

__global__ void cas_part_sum_f2_k(
    const float2* __restrict__ src,
    float2* __restrict__ dst,
    int R, int N2
) {
    __shared__ float2 sm[8][32];
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int col = blockIdx.x * 32 + tx;
    float sx = 0.0f, sy = 0.0f;
    if (col < N2) {
        for (int r = ty; r < R; r += 8) {
            float2 v = src[(size_t)r * N2 + col];
            sx += v.x;
            sy += v.y;
        }
    }
    sm[ty][tx] = make_float2(sx, sy);
    __syncthreads();
    if (ty == 0 && col < N2) {
        float ax = 0.0f, ay = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            ax += sm[k][tx].x;
            ay += sm[k][tx].y;
        }
        dst[col] = make_float2(ax, ay);
    }
}

std::vector<torch::Tensor> cas_bwd_mega(
    torch::Tensor ga,
    torch::Tensor gb,
    torch::Tensor h2,
    torch::Tensor cs,     // (2, 9, C) fp32 contiguous
    torch::Tensor al1,
    torch::Tensor al2,
    torch::Tensor be1,
    torch::Tensor be2,
    int64_t d1,
    int64_t d2
) {
    const int B = h2.size(0);
    const int H = h2.size(1);
    const int W = h2.size(2);
    const int C = h2.size(3);
    const int HW = H * W;
    auto stream = at::cuda::getCurrentCUDAStream();

    auto gh2 = torch::empty_like(h2);
    const float* w1_p = cs.data_ptr<float>();
    const float* w2_p = w1_p + 9 * C;
    torch::Tensor part;

    if (h2.scalar_type() == torch::kBFloat16) {
        TORCH_CHECK(C % 2 == 0, "C must be even for bf16 cas_bwd_mega");
        const int C2 = C / 2;
        if (HW <= 256) {
            part = torch::empty({B, 22, C}, torch::TensorOptions().dtype(torch::kFloat32).device(h2.device()));
            dim3 grid(B, (C2 + 31) / 32);
            if (H == 14 && W == 14 && d1 == 1 && d2 == 2) {
                int smem = 3 * 196 * 32 * sizeof(__nv_bfloat162);
                ensure_smem((const void*)cas_bwd_fast_bf16_k<14, 14, 1, 2>, smem);
                cas_bwd_fast_bf16_k<14, 14, 1, 2><<<grid, 14 * 32, smem, stream>>>(
                    reinterpret_cast<const __nv_bfloat162*>(ga.data_ptr<at::BFloat16>()),
                    reinterpret_cast<const __nv_bfloat162*>(gb.data_ptr<at::BFloat16>()),
                    reinterpret_cast<const __nv_bfloat162*>(h2.data_ptr<at::BFloat16>()),
                    reinterpret_cast<const float2*>(w1_p), reinterpret_cast<const float2*>(w2_p),
                    reinterpret_cast<const float2*>(al1.data_ptr<float>()), reinterpret_cast<const float2*>(al2.data_ptr<float>()),
                    reinterpret_cast<const float2*>(be1.data_ptr<float>()), reinterpret_cast<const float2*>(be2.data_ptr<float>()),
                    reinterpret_cast<__nv_bfloat162*>(gh2.data_ptr<at::BFloat16>()),
                    reinterpret_cast<float2*>(part.data_ptr<float>()), C2);
            } else if (H == 7 && W == 7 && d1 == 1 && d2 == 2) {
                int smem = 3 * 49 * 32 * sizeof(__nv_bfloat162);
                ensure_smem((const void*)cas_bwd_fast_bf16_k<7, 7, 1, 2>, smem);
                cas_bwd_fast_bf16_k<7, 7, 1, 2><<<grid, 7 * 32, smem, stream>>>(
                    reinterpret_cast<const __nv_bfloat162*>(ga.data_ptr<at::BFloat16>()),
                    reinterpret_cast<const __nv_bfloat162*>(gb.data_ptr<at::BFloat16>()),
                    reinterpret_cast<const __nv_bfloat162*>(h2.data_ptr<at::BFloat16>()),
                    reinterpret_cast<const float2*>(w1_p), reinterpret_cast<const float2*>(w2_p),
                    reinterpret_cast<const float2*>(al1.data_ptr<float>()), reinterpret_cast<const float2*>(al2.data_ptr<float>()),
                    reinterpret_cast<const float2*>(be1.data_ptr<float>()), reinterpret_cast<const float2*>(be2.data_ptr<float>()),
                    reinterpret_cast<__nv_bfloat162*>(gh2.data_ptr<at::BFloat16>()),
                    reinterpret_cast<float2*>(part.data_ptr<float>()), C2);
            } else if (H == 12 && W == 12 && d1 == 1 && d2 == 2) {
                int smem = 4 * 144 * 32 * sizeof(__nv_bfloat162);
                ensure_smem((const void*)cas_bwd_fast_bf16_k<12, 12, 1, 2>, smem);
                cas_bwd_fast_bf16_k<12, 12, 1, 2><<<grid, 12 * 32, smem, stream>>>(
                    reinterpret_cast<const __nv_bfloat162*>(ga.data_ptr<at::BFloat16>()),
                    reinterpret_cast<const __nv_bfloat162*>(gb.data_ptr<at::BFloat16>()),
                    reinterpret_cast<const __nv_bfloat162*>(h2.data_ptr<at::BFloat16>()),
                    reinterpret_cast<const float2*>(w1_p), reinterpret_cast<const float2*>(w2_p),
                    reinterpret_cast<const float2*>(al1.data_ptr<float>()), reinterpret_cast<const float2*>(al2.data_ptr<float>()),
                    reinterpret_cast<const float2*>(be1.data_ptr<float>()), reinterpret_cast<const float2*>(be2.data_ptr<float>()),
                    reinterpret_cast<__nv_bfloat162*>(gh2.data_ptr<at::BFloat16>()),
                    reinterpret_cast<float2*>(part.data_ptr<float>()), C2);
            } else if (H == 16 && W == 16 && d1 == 1 && d2 == 2) {
                int smem = 4 * 256 * 32 * sizeof(__nv_bfloat162);
                ensure_smem((const void*)cas_bwd_fast_bf16_k<16, 16, 1, 2>, smem);
                cas_bwd_fast_bf16_k<16, 16, 1, 2><<<grid, 16 * 32, smem, stream>>>(
                    reinterpret_cast<const __nv_bfloat162*>(ga.data_ptr<at::BFloat16>()),
                    reinterpret_cast<const __nv_bfloat162*>(gb.data_ptr<at::BFloat16>()),
                    reinterpret_cast<const __nv_bfloat162*>(h2.data_ptr<at::BFloat16>()),
                    reinterpret_cast<const float2*>(w1_p), reinterpret_cast<const float2*>(w2_p),
                    reinterpret_cast<const float2*>(al1.data_ptr<float>()), reinterpret_cast<const float2*>(al2.data_ptr<float>()),
                    reinterpret_cast<const float2*>(be1.data_ptr<float>()), reinterpret_cast<const float2*>(be2.data_ptr<float>()),
                    reinterpret_cast<__nv_bfloat162*>(gh2.data_ptr<at::BFloat16>()),
                    reinterpret_cast<float2*>(part.data_ptr<float>()), C2);
            } else {
                int smem = std::max((int)(5 * HW * 32 * sizeof(__nv_bfloat162)), (int)(8 * 4 * 32 * sizeof(float2)));
                ensure_smem((const void*)cas_bwd_whole_bf16_k, smem);
                cas_bwd_whole_bf16_k<<<grid, 256, smem, stream>>>(
                    reinterpret_cast<const __nv_bfloat162*>(ga.data_ptr<at::BFloat16>()),
                    reinterpret_cast<const __nv_bfloat162*>(gb.data_ptr<at::BFloat16>()),
                    reinterpret_cast<const __nv_bfloat162*>(h2.data_ptr<at::BFloat16>()),
                    reinterpret_cast<const float2*>(w1_p), reinterpret_cast<const float2*>(w2_p),
                    reinterpret_cast<const float2*>(al1.data_ptr<float>()), reinterpret_cast<const float2*>(al2.data_ptr<float>()),
                    reinterpret_cast<const float2*>(be1.data_ptr<float>()), reinterpret_cast<const float2*>(be2.data_ptr<float>()),
                    reinterpret_cast<__nv_bfloat162*>(gh2.data_ptr<at::BFloat16>()),
                    reinterpret_cast<float2*>(part.data_ptr<float>()), H, W, C2, (int)d1, (int)d2);
            }
        } else {
            TORCH_CHECK(d1 == 1 && d2 == 2, "cas_bwd_band requires d1=1, d2=2");
            const int TH = (W <= 24) ? 12 : 8;
            const int TW = (W <= 32) ? W : 32;
            const int nty = (H + TH - 1) / TH;
            const int ntx = (W + TW - 1) / TW;
            const int ntiles = nty * ntx;
            const int max_hW = (ntx == 1) ? W : min(W, TW + 6);
            const int max_cW = (ntx == 1) ? W : min(W, TW + 4);
            const int max_gW = (ntx == 1) ? W : min(W, TW + 2);
            const int max_h_slots = std::max(min(H, TH + 6) * max_hW, 140);
            const int max_c_slots = std::max(min(H, TH + 4) * max_cW, 196);
            const int max_g_slots = min(H, TH + 2) * max_gW;
            int smem = (max_h_slots + max_c_slots + max_g_slots) * 32 * sizeof(__nv_bfloat162);
            part = torch::empty({B * ntiles, 22, C}, torch::TensorOptions().dtype(torch::kFloat32).device(h2.device()));
            ensure_smem((const void*)cas_bwd_band_bf16_k, smem);
            dim3 grid(B * ntiles, (C2 + 31) / 32);
            cas_bwd_band_bf16_k<<<grid, 14 * 32, smem, stream>>>(
                reinterpret_cast<const __nv_bfloat162*>(ga.data_ptr<at::BFloat16>()),
                reinterpret_cast<const __nv_bfloat162*>(gb.data_ptr<at::BFloat16>()),
                reinterpret_cast<const __nv_bfloat162*>(h2.data_ptr<at::BFloat16>()),
                reinterpret_cast<const float2*>(w1_p), reinterpret_cast<const float2*>(w2_p),
                reinterpret_cast<const float2*>(al1.data_ptr<float>()), reinterpret_cast<const float2*>(al2.data_ptr<float>()),
                reinterpret_cast<const float2*>(be1.data_ptr<float>()), reinterpret_cast<const float2*>(be2.data_ptr<float>()),
                reinterpret_cast<__nv_bfloat162*>(gh2.data_ptr<at::BFloat16>()),
                reinterpret_cast<float2*>(part.data_ptr<float>()), H, W, C2, TH, TW, nty, ntx);
        }
    } else {
        TORCH_CHECK(h2.scalar_type() == torch::kFloat32 && HW <= 256, "fp32 cas_bwd_mega requires HW <= 256");
        part = torch::empty({B, 22, C}, torch::TensorOptions().dtype(torch::kFloat32).device(h2.device()));
        dim3 grid(B, (C + 31) / 32);
        int smem = std::max((int)(5 * HW * 32 * sizeof(float)), (int)(8 * 4 * 32 * sizeof(float)));
        ensure_smem((const void*)cas_bwd_whole_f32_k, smem);
        cas_bwd_whole_f32_k<<<grid, 256, smem, stream>>>(
            ga.data_ptr<float>(), gb.data_ptr<float>(), h2.data_ptr<float>(),
            w1_p, w2_p,
            al1.data_ptr<float>(), al2.data_ptr<float>(),
            be1.data_ptr<float>(), be2.data_ptr<float>(),
            gh2.data_ptr<float>(), part.data_ptr<float>(),
            H, W, C, (int)d1, (int)d2);
    }
    auto p = torch::empty({22, C}, part.options());
    const int total_rows = (int)part.size(0);
    const int N = 22 * C;
    if ((N & 1) == 0 && total_rows > 0) {
        const int N2 = N >> 1;
        dim3 block(32, 8);
        dim3 grid((N2 + 31) / 32);
        cas_part_sum_f2_k<<<grid, block, 0, stream>>>(
            reinterpret_cast<const float2*>(part.data_ptr<float>()),
            reinterpret_cast<float2*>(p.data_ptr<float>()),
            total_rows, N2);
    } else {
        p = part.sum(0);
    }
    return {gh2, p.narrow(0, 0, 18).view({2, 9, C}), p[18], p[19], p[20], p[21]};
}

// ============================================================================
// 5. HIGH-OCCUPANCY ZERO-SPILL V2 KERNELS (cas_fwd_fast_v2_k & cas_bwd_fast_v2_k)
//    - cas_fwd_fast_v2_k: NW=7 warps (224 threads) -> 3-4 CTAs/SM = 28 warps/SM!
//    - cas_bwd_fast_v2_k: eliminates register spills (~56-64 regs vs >144!),
//      keeps h2 in buf0 (ZERO h2 re-read!), optional KEEP_GH=true (5 bufs:
//      strict 1.0x HBM floor - ZERO out_gh2 HBM write+read!) or KEEP_GH=false
//      (4 bufs: 2 CTAs/SM at 14x14!).
// ============================================================================
template <int H, int W, int NW>
__global__ void __launch_bounds__(NW * 32, (H <= 7) ? 4 : 3) cas_fwd_fast_v2_k(
    const __nv_bfloat162* __restrict__ h2,
    const float2* __restrict__ w1,
    const float2* __restrict__ w2,
    const float2* __restrict__ al1_p,
    const float2* __restrict__ al2_p,
    const float2* __restrict__ be1_p,
    const float2* __restrict__ be2_p,
    __nv_bfloat162* __restrict__ out_a,
    __nv_bfloat162* __restrict__ out_b,
    __nv_bfloat162* __restrict__ out_c1,
    int C2
) {
    constexpr int HW = H * W;
    extern __shared__ __nv_bfloat162 smem[];
    const int b = blockIdx.x;
    const int c2_base = blockIdx.y * 32;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int c2 = c2_base + lane;
    const bool vc = c2 < C2;

    __nv_bfloat162* s_h2 = smem;
    __nv_bfloat162* s_c1 = smem + HW * 32;
    const int64_t img_off = (int64_t)b * HW * C2 + c2;

    // Step 1: Load h2 into SMEM
    #pragma unroll 1
    for (int ty = warp; ty < H; ty += NW) {
        const int ym = ty * W;
        #pragma unroll 2
        for (int tx = 0; tx < W; ++tx) {
            s_h2[(ym + tx) * 32 + lane] = vc ? __ldg(h2 + img_off + (int64_t)(ym + tx) * C2) : __float2bfloat162_rn(0.f);
        }
    }
    __syncthreads();

    // Step 2: c1 = S_{d1=1}(h2; w1) via 3-col sliding window
    {
        float2 u[9];
        #pragma unroll
        for (int k = 0; k < 9; ++k) u[k] = vc ? __ldg(w1 + k * C2 + c2) : make_float2(0.f, 0.f);

        #pragma unroll 1
        for (int ty = warp; ty < H; ty += NW) {
            const int yu = refl(ty - 1, H) * W;
            const int ym = ty * W;
            const int yd = refl(ty + 1, H) * W;
            float2 uL = bf2_to_f2(s_h2[(yu + 1) * 32 + lane]);
            float2 mL = bf2_to_f2(s_h2[(ym + 1) * 32 + lane]);
            float2 dL = bf2_to_f2(s_h2[(yd + 1) * 32 + lane]);
            float2 uC = bf2_to_f2(s_h2[(yu + 0) * 32 + lane]);
            float2 mC = bf2_to_f2(s_h2[(ym + 0) * 32 + lane]);
            float2 dC = bf2_to_f2(s_h2[(yd + 0) * 32 + lane]);

            #pragma unroll 2
            for (int tx = 0; tx < W; ++tx) {
                const int xr = (tx + 1 < W) ? (tx + 1) : (W - 2);
                float2 uR = bf2_to_f2(s_h2[(yu + xr) * 32 + lane]);
                float2 mR = bf2_to_f2(s_h2[(ym + xr) * 32 + lane]);
                float2 dR = bf2_to_f2(s_h2[(yd + xr) * 32 + lane]);
                float2 acc = f2_mul(u[0], mC);
                acc = f2_fma(u[1], uC, acc);
                acc = f2_fma(u[2], dC, acc);
                acc = f2_fma(u[3], mL, acc);
                acc = f2_fma(u[4], mR, acc);
                acc = f2_fma(u[5], uL, acc);
                acc = f2_fma(u[6], uR, acc);
                acc = f2_fma(u[7], dL, acc);
                acc = f2_fma(u[8], dR, acc);
                __nv_bfloat162 c1v = f2_to_bf2(acc);
                s_c1[(ym + tx) * 32 + lane] = c1v;
                if (out_c1 && vc) out_c1[img_off + (int64_t)(ym + tx) * C2] = c1v;
                uL = uC; mL = mC; dL = dC;
                uC = uR; mC = mR; dC = dR;
            }
        }
    }
    __syncthreads();

    // Step 3: c2 = S_{d2=2}(c1; w2) -> write a, b
    {
        float2 u[9];
        #pragma unroll
        for (int k = 0; k < 9; ++k) u[k] = vc ? __ldg(w2 + k * C2 + c2) : make_float2(0.f, 0.f);
        const float2 al1 = vc ? __ldg(al1_p + c2) : make_float2(0.f, 0.f);
        const float2 al2 = vc ? __ldg(al2_p + c2) : make_float2(0.f, 0.f);
        const float2 be1 = vc ? __ldg(be1_p + c2) : make_float2(0.f, 0.f);
        const float2 be2 = vc ? __ldg(be2_p + c2) : make_float2(0.f, 0.f);

        #pragma unroll 1
        for (int ty = warp; ty < H; ty += NW) {
            const int yu = refl(ty - 2, H) * W;
            const int ym = ty * W;
            const int yd = refl(ty + 2, H) * W;
            #pragma unroll
            for (int parity = 0; parity < 2; ++parity) {
                const int xl0 = (parity == 0) ? 2 : 1;
                float2 uL = bf2_to_f2(s_c1[(yu + xl0) * 32 + lane]);
                float2 mL = bf2_to_f2(s_c1[(ym + xl0) * 32 + lane]);
                float2 dL = bf2_to_f2(s_c1[(yd + xl0) * 32 + lane]);
                float2 uC = bf2_to_f2(s_c1[(yu + parity) * 32 + lane]);
                float2 mC = bf2_to_f2(s_c1[(ym + parity) * 32 + lane]);
                float2 dC = bf2_to_f2(s_c1[(yd + parity) * 32 + lane]);
                #pragma unroll 2
                for (int tx = parity; tx < W; tx += 2) {
                    const int xr = (tx + 2 < W) ? (tx + 2) : (2 * (W - 1) - (tx + 2));
                    float2 uR = bf2_to_f2(s_c1[(yu + xr) * 32 + lane]);
                    float2 mR = bf2_to_f2(s_c1[(ym + xr) * 32 + lane]);
                    float2 dR = bf2_to_f2(s_c1[(yd + xr) * 32 + lane]);
                    float2 c2v = f2_mul(u[0], mC);
                    c2v = f2_fma(u[1], uC, c2v);
                    c2v = f2_fma(u[2], dC, c2v);
                    c2v = f2_fma(u[3], mL, c2v);
                    c2v = f2_fma(u[4], mR, c2v);
                    c2v = f2_fma(u[5], uL, c2v);
                    c2v = f2_fma(u[6], uR, c2v);
                    c2v = f2_fma(u[7], dL, c2v);
                    c2v = f2_fma(u[8], dR, c2v);
                    if (vc) {
                        float2 hc = bf2_to_f2(s_h2[(ym + tx) * 32 + lane]);
                        int64_t off = img_off + (int64_t)(ym + tx) * C2;
                        out_a[off] = f2_to_bf2(f2_fma(al2, c2v, f2_fma(al1, mC, hc)));
                        out_b[off] = f2_to_bf2(f2_fma(be2, c2v, f2_fma(be1, mC, hc)));
                    }
                    uL = uC; mL = mC; dL = dC;
                    uC = uR; mC = mR; dC = dR;
                }
            }
        }
    }
}

template <int H, int W, int NW, bool KEEP_GH>
__global__ void __launch_bounds__(NW * 32, (H <= 7) ? 4 : (KEEP_GH ? 1 : 2)) cas_bwd_fast_v2_k(
    const __nv_bfloat162* __restrict__ ga,
    const __nv_bfloat162* __restrict__ gb,
    const __nv_bfloat162* __restrict__ h2,
    const float2* __restrict__ w1,
    const float2* __restrict__ w2,
    const float2* __restrict__ al1_p,
    const float2* __restrict__ al2_p,
    const float2* __restrict__ be1_p,
    const float2* __restrict__ be2_p,
    __nv_bfloat162* __restrict__ out_gh2,
    float2* __restrict__ part,
    int C2
) {
    constexpr int HW = H * W;
    extern __shared__ __nv_bfloat162 smem[];
    const int b = blockIdx.x;
    const int c2_base = blockIdx.y * 32;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int c2 = c2_base + lane;
    const bool vc = c2 < C2;

    __nv_bfloat162* s_h2 = smem;                  // KEPT ALIVE Steps 1..5 -> ZERO h2 HBM re-read!
    __nv_bfloat162* s_c1 = smem + 1 * HW * 32;    // Steps 2-3: c1 | Steps 4-5: g_c1
    __nv_bfloat162* s_gS = smem + 2 * HW * 32;    // Steps 3-4: gS
    __nv_bfloat162* s_gC = smem + 3 * HW * 32;    // Steps 3-4: gC
    __nv_bfloat162* s_gH = smem + 4 * HW * 32;    // Only used when KEEP_GH == true!

    const int64_t img_off = (int64_t)b * HW * C2 + c2;

    // Step 1: Load h2 into s_h2 ONCE
    #pragma unroll 1
    for (int ty = warp; ty < H; ty += NW) {
        const int ym = ty * W;
        #pragma unroll 2
        for (int tx = 0; tx < W; ++tx) {
            s_h2[(ym + tx) * 32 + lane] = vc ? __ldg(h2 + img_off + (int64_t)(ym + tx) * C2) : __float2bfloat162_rn(0.f);
        }
    }
    __syncthreads();

    // Step 2: c1 = bf16(S_{d1=1}(h2; w1)) into s_c1
    {
        float2 u[9];
        #pragma unroll
        for (int k = 0; k < 9; ++k) u[k] = vc ? __ldg(w1 + k * C2 + c2) : make_float2(0.f, 0.f);

        #pragma unroll 1
        for (int ty = warp; ty < H; ty += NW) {
            const int yu = refl(ty - 1, H) * W;
            const int ym = ty * W;
            const int yd = refl(ty + 1, H) * W;
            float2 uL = bf2_to_f2(s_h2[(yu + 1) * 32 + lane]);
            float2 mL = bf2_to_f2(s_h2[(ym + 1) * 32 + lane]);
            float2 dL = bf2_to_f2(s_h2[(yd + 1) * 32 + lane]);
            float2 uC = bf2_to_f2(s_h2[(yu + 0) * 32 + lane]);
            float2 mC = bf2_to_f2(s_h2[(ym + 0) * 32 + lane]);
            float2 dC = bf2_to_f2(s_h2[(yd + 0) * 32 + lane]);

            #pragma unroll 2
            for (int tx = 0; tx < W; ++tx) {
                const int xr = (tx + 1 < W) ? (tx + 1) : (W - 2);
                float2 uR = bf2_to_f2(s_h2[(yu + xr) * 32 + lane]);
                float2 mR = bf2_to_f2(s_h2[(ym + xr) * 32 + lane]);
                float2 dR = bf2_to_f2(s_h2[(yd + xr) * 32 + lane]);
                float2 acc = f2_mul(u[0], mC);
                acc = f2_fma(u[1], uC, acc);
                acc = f2_fma(u[2], dC, acc);
                acc = f2_fma(u[3], mL, acc);
                acc = f2_fma(u[4], mR, acc);
                acc = f2_fma(u[5], uL, acc);
                acc = f2_fma(u[6], uR, acc);
                acc = f2_fma(u[7], dL, acc);
                acc = f2_fma(u[8], dR, acc);
                s_c1[(ym + tx) * 32 + lane] = f2_to_bf2(acc);
                uL = uC; mL = mC; dL = dC;
                uC = uR; mC = mR; dC = dR;
            }
        }
    }
    __syncthreads();

    // Step 3: cas_bwd2 — zero register spills via L1 __ldg for w2/al/be + #pragma unroll 1!
    {
        float2 acc_w2[9];
        #pragma unroll
        for (int k = 0; k < 9; ++k) acc_w2[k] = make_float2(0.f, 0.f);
        float2 acc_al1 = make_float2(0.f, 0.f), acc_al2 = make_float2(0.f, 0.f);
        float2 acc_be1 = make_float2(0.f, 0.f), acc_be2 = make_float2(0.f, 0.f);
        const int c2_safe = vc ? c2 : 0;

        #pragma unroll 1
        for (int ty = warp; ty < H; ty += NW) {
            const int yu = refl(ty - 2, H) * W;
            const int ym = ty * W;
            const int yd = refl(ty + 2, H) * W;

            #pragma unroll 1
            for (int parity = 0; parity < 2; ++parity) {
                const int xl0 = (parity == 0) ? 2 : 1;
                float2 uL = bf2_to_f2(s_c1[(yu + xl0) * 32 + lane]);
                float2 mL = bf2_to_f2(s_c1[(ym + xl0) * 32 + lane]);
                float2 dL = bf2_to_f2(s_c1[(yd + xl0) * 32 + lane]);
                float2 uC = bf2_to_f2(s_c1[(yu + parity) * 32 + lane]);
                float2 mC = bf2_to_f2(s_c1[(ym + parity) * 32 + lane]);
                float2 dC = bf2_to_f2(s_c1[(yd + parity) * 32 + lane]);

                #pragma unroll 1
                for (int tx = parity; tx < W; tx += 2) {
                    const int xr = (tx + 2 < W) ? (tx + 2) : (2 * (W - 1) - (tx + 2));
                    float2 uR = bf2_to_f2(s_c1[(yu + xr) * 32 + lane]);
                    float2 mR = bf2_to_f2(s_c1[(ym + xr) * 32 + lane]);
                    float2 dR = bf2_to_f2(s_c1[(yd + xr) * 32 + lane]);

                    float2 c2v = f2_mul(__ldg(w2 + 0 * C2 + c2_safe), mC);
                    c2v = f2_fma(__ldg(w2 + 1 * C2 + c2_safe), uC, c2v);
                    c2v = f2_fma(__ldg(w2 + 2 * C2 + c2_safe), dC, c2v);
                    c2v = f2_fma(__ldg(w2 + 3 * C2 + c2_safe), mL, c2v);
                    c2v = f2_fma(__ldg(w2 + 4 * C2 + c2_safe), mR, c2v);
                    c2v = f2_fma(__ldg(w2 + 5 * C2 + c2_safe), uL, c2v);
                    c2v = f2_fma(__ldg(w2 + 6 * C2 + c2_safe), uR, c2v);
                    c2v = f2_fma(__ldg(w2 + 7 * C2 + c2_safe), dL, c2v);
                    c2v = f2_fma(__ldg(w2 + 8 * C2 + c2_safe), dR, c2v);

                    int64_t off = img_off + (int64_t)(ym + tx) * C2;
                    float2 gav = vc ? bf2_to_f2(__ldg(ga + off)) : make_float2(0.f, 0.f);
                    float2 gbv = vc ? bf2_to_f2(__ldg(gb + off)) : make_float2(0.f, 0.f);

                    float2 gS = f2_fma(__ldg(be2_p + c2_safe), gbv, f2_mul(__ldg(al2_p + c2_safe), gav));
                    float2 gC = f2_fma(__ldg(be1_p + c2_safe), gbv, f2_mul(__ldg(al1_p + c2_safe), gav));
                    float2 gH = f2_add(gav, gbv);

                    s_gS[(ym + tx) * 32 + lane] = f2_to_bf2(gS);
                    s_gC[(ym + tx) * 32 + lane] = f2_to_bf2(gC);
                    if constexpr (KEEP_GH) {
                        s_gH[(ym + tx) * 32 + lane] = f2_to_bf2(gH);
                    } else {
                        if (vc) out_gh2[off] = f2_to_bf2(gH);
                    }

                    acc_al1 = f2_fma(gav, mC, acc_al1);
                    acc_al2 = f2_fma(gav, c2v, acc_al2);
                    acc_be1 = f2_fma(gbv, mC, acc_be1);
                    acc_be2 = f2_fma(gbv, c2v, acc_be2);

                    acc_w2[0] = f2_fma(gS, mC, acc_w2[0]);
                    acc_w2[1] = f2_fma(gS, uC, acc_w2[1]);
                    acc_w2[2] = f2_fma(gS, dC, acc_w2[2]);
                    acc_w2[3] = f2_fma(gS, mL, acc_w2[3]);
                    acc_w2[4] = f2_fma(gS, mR, acc_w2[4]);
                    acc_w2[5] = f2_fma(gS, uL, acc_w2[5]);
                    acc_w2[6] = f2_fma(gS, uR, acc_w2[6]);
                    acc_w2[7] = f2_fma(gS, dL, acc_w2[7]);
                    acc_w2[8] = f2_fma(gS, dR, acc_w2[8]);

                    uL = uC; mL = mC; dL = dC;
                    uC = uR; mC = mR; dC = dR;
                }
            }
        }
        __syncthreads();

        // Reduce 13 accumulators across NW warps using dead s_c1!
        constexpr int GSTEP = (HW / (2 * NW) >= 13) ? 13 : ((HW / (2 * NW) >= 7) ? 7 : 3);
        float2* red = reinterpret_cast<float2*>(s_c1);
        float2 vals[13] = {
            acc_w2[0], acc_w2[1], acc_w2[2], acc_w2[3], acc_w2[4],
            acc_w2[5], acc_w2[6], acc_w2[7], acc_w2[8],
            acc_al1, acc_al2, acc_be1, acc_be2
        };
        const int64_t p_base = (int64_t)b * 22 * C2 + c2;
        #pragma unroll
        for (int g0 = 0; g0 < 13; g0 += GSTEP) {
            const int gn = (g0 + GSTEP <= 13) ? GSTEP : (13 - g0);
            for (int j = 0; j < gn; ++j) {
                red[(j * NW + warp) * 32 + lane] = vals[g0 + j];
            }
            __syncthreads();
            if (vc) {
                for (int j = warp; j < gn; j += NW) {
                    float2 s = red[(j * NW + 0) * 32 + lane];
                    #pragma unroll
                    for (int w = 1; w < NW; ++w) s = f2_add(s, red[(j * NW + w) * 32 + lane]);
                    part[p_base + (int64_t)(9 + g0 + j) * C2] = s;
                }
            }
            __syncthreads();
        }
    }

    // Step 4: g_c1 = gC + S_{d2=2}^T(gS) -> write into s_c1
    {
        float2 u[9];
        #pragma unroll
        for (int k = 0; k < 9; ++k) u[k] = vc ? __ldg(w2 + k * C2 + c2) : make_float2(0.f, 0.f);

        #pragma unroll 1
        for (int ty = warp; ty < H; ty += NW) {
            const int ym = ty * W;
            const int ya0 = ty + 2;              const bool ha0 = ya0 < H;
            const int ya1 = 2 - ty;              const bool ha1 = (ty >= 1) && (ty <= 2);
            const int yb0 = ty - 2;              const bool hb0 = yb0 >= 0;
            const int yb1 = 2 * (H - 1) - 2 - ty; const bool hb1 = (ty >= H - 3) && (ty <= H - 2);

            auto load_col_s = [&](int x, float2& a, float2& e, float2& b_out) {
                e = bf2_to_f2(s_gS[(ym + x) * 32 + lane]);
                a = ha0 ? bf2_to_f2(s_gS[(ya0 * W + x) * 32 + lane]) : make_float2(0.f, 0.f);
                if (ha1) a = f2_add(a, bf2_to_f2(s_gS[(ya1 * W + x) * 32 + lane]));
                b_out = hb0 ? bf2_to_f2(s_gS[(yb0 * W + x) * 32 + lane]) : make_float2(0.f, 0.f);
                if (hb1) b_out = f2_add(b_out, bf2_to_f2(s_gS[(yb1 * W + x) * 32 + lane]));
            };

            #pragma unroll 1
            for (int parity = 0; parity < 2; ++parity) {
                float2 aL = make_float2(0.f, 0.f), eL = make_float2(0.f, 0.f), bL = make_float2(0.f, 0.f);
                float2 aC, eC, bC, aR, eR, bR;
                load_col_s(parity, aC, eC, bC);
                load_col_s(parity + 2, aR, eR, bR);

                #pragma unroll 1
                for (int px = parity; px < W; px += 2) {
                    float2 gc = bf2_to_f2(s_gC[(ym + px) * 32 + lane]);
                    gc = f2_fma(u[0], eC, gc);
                    gc = f2_fma(u[1], aC, gc);
                    gc = f2_fma(u[2], bC, gc);
                    if (px + 2 < W) {
                        gc = f2_fma(u[3], eR, gc);
                        gc = f2_fma(u[5], aR, gc);
                        gc = f2_fma(u[7], bR, gc);
                    }
                    if (px == 1) {
                        gc = f2_fma(u[3], eC, gc);
                        gc = f2_fma(u[5], aC, gc);
                        gc = f2_fma(u[7], bC, gc);
                    }
                    if (px == 2) {
                        gc = f2_fma(u[3], eL, gc);
                        gc = f2_fma(u[5], aL, gc);
                        gc = f2_fma(u[7], bL, gc);
                    }
                    if (px >= 2) {
                        gc = f2_fma(u[4], eL, gc);
                        gc = f2_fma(u[6], aL, gc);
                        gc = f2_fma(u[8], bL, gc);
                    }
                    if (px == W - 3) {
                        gc = f2_fma(u[4], eR, gc);
                        gc = f2_fma(u[6], aR, gc);
                        gc = f2_fma(u[8], bR, gc);
                    }
                    if (px == W - 2) {
                        gc = f2_fma(u[4], eC, gc);
                        gc = f2_fma(u[6], aC, gc);
                        gc = f2_fma(u[8], bC, gc);
                    }
                    s_c1[(ym + px) * 32 + lane] = f2_to_bf2(gc);
                    aL = aC; eL = eC; bL = bC;
                    aC = aR; eC = eR; bC = bR;
                    if (px + 4 < W) load_col_s(px + 4, aR, eR, bR);
                }
            }
        }
    }
    __syncthreads();

    // Step 5: g_h2 = gH + S_{d1=1}^T(g_c1) + gw1[0..8], reading h2 directly from s_h2 (ZERO h2 re-read!)
    {
        float2 acc_w1[9];
        #pragma unroll
        for (int k = 0; k < 9; ++k) acc_w1[k] = make_float2(0.f, 0.f);
        const int c2_safe = vc ? c2 : 0;

        #pragma unroll 1
        for (int ty = warp; ty < H; ty += NW) {
            const int ym = ty * W;
            const int ya0 = ty + 1;              const bool ha0 = ya0 < H;
            const int ya1 = 1 - ty;              const bool ha1 = (ty == 1);
            const int yb0 = ty - 1;              const bool hb0 = yb0 >= 0;
            const int yb1 = 2 * (H - 1) - 1 - ty; const bool hb1 = (ty == H - 2);

            auto load_col_c = [&](int x, float2& a, float2& e, float2& b_out) {
                e = bf2_to_f2(s_c1[(ym + x) * 32 + lane]);
                a = ha0 ? bf2_to_f2(s_c1[(ya0 * W + x) * 32 + lane]) : make_float2(0.f, 0.f);
                if (ha1) a = f2_add(a, bf2_to_f2(s_c1[(ya1 * W + x) * 32 + lane]));
                b_out = hb0 ? bf2_to_f2(s_c1[(yb0 * W + x) * 32 + lane]) : make_float2(0.f, 0.f);
                if (hb1) b_out = f2_add(b_out, bf2_to_f2(s_c1[(yb1 * W + x) * 32 + lane]));
            };

            float2 aL = make_float2(0.f, 0.f), eL = make_float2(0.f, 0.f), bL = make_float2(0.f, 0.f);
            float2 aC, eC, bC, aR, eR, bR;
            load_col_c(0, aC, eC, bC);
            load_col_c(1, aR, eR, bR);

            #pragma unroll 1
            for (int px = 0; px < W; ++px) {
                int64_t off = img_off + (int64_t)(ym + px) * C2;
                float2 hc = bf2_to_f2(s_h2[(ym + px) * 32 + lane]);
                float2 gh;
                if constexpr (KEEP_GH) {
                    gh = bf2_to_f2(s_gH[(ym + px) * 32 + lane]);
                } else {
                    gh = vc ? bf2_to_f2(out_gh2[off]) : make_float2(0.f, 0.f);
                }

                gh = f2_fma(__ldg(w1 + 0 * C2 + c2_safe), eC, gh);
                gh = f2_fma(__ldg(w1 + 1 * C2 + c2_safe), aC, gh);
                gh = f2_fma(__ldg(w1 + 2 * C2 + c2_safe), bC, gh);
                acc_w1[0] = f2_fma(hc, eC, acc_w1[0]);
                acc_w1[1] = f2_fma(hc, aC, acc_w1[1]);
                acc_w1[2] = f2_fma(hc, bC, acc_w1[2]);

                if (px + 1 < W) {
                    gh = f2_fma(__ldg(w1 + 3 * C2 + c2_safe), eR, gh);
                    gh = f2_fma(__ldg(w1 + 5 * C2 + c2_safe), aR, gh);
                    gh = f2_fma(__ldg(w1 + 7 * C2 + c2_safe), bR, gh);
                    acc_w1[3] = f2_fma(hc, eR, acc_w1[3]);
                    acc_w1[5] = f2_fma(hc, aR, acc_w1[5]);
                    acc_w1[7] = f2_fma(hc, bR, acc_w1[7]);
                }
                if (px == 1) {
                    gh = f2_fma(__ldg(w1 + 3 * C2 + c2_safe), eL, gh);
                    gh = f2_fma(__ldg(w1 + 5 * C2 + c2_safe), aL, gh);
                    gh = f2_fma(__ldg(w1 + 7 * C2 + c2_safe), bL, gh);
                    acc_w1[3] = f2_fma(hc, eL, acc_w1[3]);
                    acc_w1[5] = f2_fma(hc, aL, acc_w1[5]);
                    acc_w1[7] = f2_fma(hc, bL, acc_w1[7]);
                }
                if (px >= 1) {
                    gh = f2_fma(__ldg(w1 + 4 * C2 + c2_safe), eL, gh);
                    gh = f2_fma(__ldg(w1 + 6 * C2 + c2_safe), aL, gh);
                    gh = f2_fma(__ldg(w1 + 8 * C2 + c2_safe), bL, gh);
                    acc_w1[4] = f2_fma(hc, eL, acc_w1[4]);
                    acc_w1[6] = f2_fma(hc, aL, acc_w1[6]);
                    acc_w1[8] = f2_fma(hc, bL, acc_w1[8]);
                }
                if (px == W - 2) {
                    gh = f2_fma(__ldg(w1 + 4 * C2 + c2_safe), eR, gh);
                    gh = f2_fma(__ldg(w1 + 6 * C2 + c2_safe), aR, gh);
                    gh = f2_fma(__ldg(w1 + 8 * C2 + c2_safe), bR, gh);
                    acc_w1[4] = f2_fma(hc, eR, acc_w1[4]);
                    acc_w1[6] = f2_fma(hc, aR, acc_w1[6]);
                    acc_w1[8] = f2_fma(hc, bR, acc_w1[8]);
                }

                if (vc) out_gh2[off] = f2_to_bf2(gh);
                aL = aC; eL = eC; bL = bC;
                aC = aR; eC = eR; bC = bR;
                if (px + 2 < W) load_col_c(px + 2, aR, eR, bR);
            }
        }
        __syncthreads();

        // Reduce all 9 acc_w1 across NW warps in ONE sync using dead smem!
        float2* red = reinterpret_cast<float2*>(smem);
        #pragma unroll
        for (int k = 0; k < 9; ++k) red[(k * NW + warp) * 32 + lane] = acc_w1[k];
        __syncthreads();
        const int64_t p_base = (int64_t)b * 22 * C2 + c2;
        if (vc) {
            for (int k = warp; k < 9; k += NW) {
                float2 s = red[(k * NW + 0) * 32 + lane];
                #pragma unroll
                for (int w = 1; w < NW; ++w) s = f2_add(s, red[(k * NW + w) * 32 + lane]);
                part[p_base + (int64_t)k * C2] = s;
            }
        }
    }
}

std::vector<torch::Tensor> cas_fwd_mega_v2(
    torch::Tensor h2, torch::Tensor cs,
    torch::Tensor al1, torch::Tensor al2, torch::Tensor be1, torch::Tensor be2,
    int64_t d1, int64_t d2, bool save_c1
) {
    const int B = h2.size(0), H = h2.size(1), W = h2.size(2), C = h2.size(3);
    if (h2.scalar_type() != torch::kBFloat16 || d1 != 1 || d2 != 2 ||
        !((H == 14 && W == 14) || (H == 7 && W == 7) || (H == 12 && W == 12) || (H == 16 && W == 16))) {
        return cas_fwd_mega(h2, cs, al1, al2, be1, be2, d1, d2, save_c1);
    }
    const int C2 = C / 2;
    auto stream = at::cuda::getCurrentCUDAStream();
    auto a = torch::empty_like(h2);
    auto b = torch::empty_like(h2);
    torch::Tensor c1 = save_c1 ? torch::empty_like(h2) : torch::Tensor();
    const float* w1_p = cs.data_ptr<float>();
    const float* w2_p = w1_p + 9 * C;
    dim3 grid(B, (C2 + 31) / 32);

    auto run_v2 = [&](auto h_tag, auto nw_tag) {
        constexpr int HV = decltype(h_tag)::value;
        constexpr int NW = decltype(nw_tag)::value;
        int smem = 2 * HV * HV * 32 * (int)sizeof(__nv_bfloat162);
        ensure_smem((const void*)cas_fwd_fast_v2_k<HV, HV, NW>, smem);
        cas_fwd_fast_v2_k<HV, HV, NW><<<grid, NW * 32, smem, stream>>>(
            reinterpret_cast<const __nv_bfloat162*>(h2.data_ptr<at::BFloat16>()),
            reinterpret_cast<const float2*>(w1_p), reinterpret_cast<const float2*>(w2_p),
            reinterpret_cast<const float2*>(al1.data_ptr<float>()), reinterpret_cast<const float2*>(al2.data_ptr<float>()),
            reinterpret_cast<const float2*>(be1.data_ptr<float>()), reinterpret_cast<const float2*>(be2.data_ptr<float>()),
            reinterpret_cast<__nv_bfloat162*>(a.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat162*>(b.data_ptr<at::BFloat16>()),
            save_c1 ? reinterpret_cast<__nv_bfloat162*>(c1.data_ptr<at::BFloat16>()) : nullptr, C2);
    };
    if (H == 14)      run_v2(std::integral_constant<int,14>{}, std::integral_constant<int,7>{});
    else if (H == 7)  run_v2(std::integral_constant<int,7>{},  std::integral_constant<int,7>{});
    else if (H == 12) run_v2(std::integral_constant<int,12>{}, std::integral_constant<int,6>{});
    else              run_v2(std::integral_constant<int,16>{}, std::integral_constant<int,8>{});
    if (save_c1) return {a, b, c1};
    return {a, b};
}

std::vector<torch::Tensor> cas_bwd_mega_v2(
    torch::Tensor ga, torch::Tensor gb, torch::Tensor h2, torch::Tensor cs,
    torch::Tensor al1, torch::Tensor al2, torch::Tensor be1, torch::Tensor be2,
    int64_t d1, int64_t d2, int64_t mode
) {
    const int B = h2.size(0), H = h2.size(1), W = h2.size(2), C = h2.size(3);
    if (mode == 0 || h2.scalar_type() != torch::kBFloat16 || d1 != 1 || d2 != 2 ||
        !((H == 14 && W == 14) || (H == 7 && W == 7) || (H == 12 && W == 12) || (H == 16 && W == 16))) {
        return cas_bwd_mega(ga, gb, h2, cs, al1, al2, be1, be2, d1, d2);
    }
    const int C2 = C / 2;
    auto stream = at::cuda::getCurrentCUDAStream();
    auto gh2 = torch::empty_like(h2);
    auto part = torch::empty({B, 22, C}, torch::TensorOptions().dtype(torch::kFloat32).device(h2.device()));
    const float* w1_p = cs.data_ptr<float>();
    const float* w2_p = w1_p + 9 * C;
    dim3 grid(B, (C2 + 31) / 32);

    auto run_bwd = [&](auto h_tag, auto nw_tag, auto keep_tag) {
        constexpr int HV = decltype(h_tag)::value;
        constexpr int NW = decltype(nw_tag)::value;
        constexpr bool KG = decltype(keep_tag)::value;
        constexpr int NBUF = KG ? 5 : 4;
        int smem = std::max(NBUF * HV * HV * 32 * (int)sizeof(__nv_bfloat162),
                            9 * NW * 32 * (int)sizeof(float2));
        ensure_smem((const void*)cas_bwd_fast_v2_k<HV, HV, NW, KG>, smem);
        cas_bwd_fast_v2_k<HV, HV, NW, KG><<<grid, NW * 32, smem, stream>>>(
            reinterpret_cast<const __nv_bfloat162*>(ga.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat162*>(gb.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat162*>(h2.data_ptr<at::BFloat16>()),
            reinterpret_cast<const float2*>(w1_p), reinterpret_cast<const float2*>(w2_p),
            reinterpret_cast<const float2*>(al1.data_ptr<float>()), reinterpret_cast<const float2*>(al2.data_ptr<float>()),
            reinterpret_cast<const float2*>(be1.data_ptr<float>()), reinterpret_cast<const float2*>(be2.data_ptr<float>()),
            reinterpret_cast<__nv_bfloat162*>(gh2.data_ptr<at::BFloat16>()),
            reinterpret_cast<float2*>(part.data_ptr<float>()), C2);
    };

    if (H == 14) {
        if (mode == 1)      run_bwd(std::integral_constant<int,14>{}, std::integral_constant<int,7>{},  std::false_type{});
        else if (mode == 2) run_bwd(std::integral_constant<int,14>{}, std::integral_constant<int,14>{}, std::true_type{});
        else                run_bwd(std::integral_constant<int,14>{}, std::integral_constant<int,7>{},  std::true_type{});
    } else if (H == 7) {
        run_bwd(std::integral_constant<int,7>{}, std::integral_constant<int,7>{}, std::true_type{});
    } else if (H == 12) {
        if (mode == 1) run_bwd(std::integral_constant<int,12>{}, std::integral_constant<int,6>{}, std::false_type{});
        else           run_bwd(std::integral_constant<int,12>{}, std::integral_constant<int,12>{}, std::true_type{});
    } else {
        if (mode == 1) run_bwd(std::integral_constant<int,16>{}, std::integral_constant<int,8>{}, std::false_type{});
        else           run_bwd(std::integral_constant<int,16>{}, std::integral_constant<int,8>{}, std::true_type{});
    }

    auto p = torch::empty({22, C}, part.options());
    const int N2 = (22 * C) >> 1;
    dim3 block(32, 8);
    dim3 fgrid((N2 + 31) / 32);
    cas_part_sum_f2_k<<<fgrid, block, 0, stream>>>(
        reinterpret_cast<const float2*>(part.data_ptr<float>()),
        reinterpret_cast<float2*>(p.data_ptr<float>()), B, N2);
    return {gh2, p.narrow(0, 0, 18).view({2, 9, C}), p[18], p[19], p[20], p[21]};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("cas_fwd_mega", &cas_fwd_mega, "Fused 2-level cascade forward (in-SMEM)");
    m.def("cas_bwd_mega", &cas_bwd_mega, "Fused 2-level cascade backward (in-SMEM)");
    m.def("cas_fwd_mega_v2", &cas_fwd_mega_v2, "High-occupancy 2-level cascade forward v2");
    m.def("cas_bwd_mega_v2", &cas_bwd_mega_v2, "Zero-spill 1.0x-HBM 2-level cascade backward v2",
          py::arg("ga"), py::arg("gb"), py::arg("h2"), py::arg("cs"),
          py::arg("al1"), py::arg("al2"), py::arg("be1"), py::arg("be2"),
          py::arg("d1"), py::arg("d2"), py::arg("mode") = 2);
}
