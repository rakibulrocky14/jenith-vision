// Forward stencil of the Jenith Vision block as a row-marching CUDA kernel.
//
// Replaces triton_ops5.ksx_k / h100_tok.ksx3_k (same mathematics):
//     n(t)   = (x0(t) - mean0(t)) * rstd0(t)                              LN1 of the stream, statistics given (st0)
//     acc(t) = sum_k w_k * n(neighbour_k(t))                              9 taps, dilation D, reflect at the border
//     x1(t)  = bf16(x0(t) + A_b * acc(t) + B_b)                           FiLM / LayerScale / shift folded into A, B
//     st1(t) = mean, 1 / sqrt(var + eps) over the channels of x1(t) as stored (bf16)
//     h2(t)  = bf16((x1(t) - mean) * rstd * gamma + beta)                 optional
//
// Why it is faster than the Triton kernel: that one normalises every tap on load (9 gathers of x0, 18 gathers of the
// statistics and 9 x (sub, mul) per output element, each with 64-bit address arithmetic). Here a thread owns one
// channel pair of one image row and marches along x with a three-column register window: every step loads and
// normalises ONE new column (3 rows) and reuses the two columns it already holds, so an output element costs 3 loads
// and 3 normalisations instead of 9. Dilation D: D interleaved chains per row segment. No atomics, deterministic.
//
// Layout: one CTA = one image x a band of R rows x a segment of XS columns; R * C/2 threads.
//   phase 1  thread = (row, channel pair): march, write x1 to HBM and to shared memory (bf16)
//   phase 2  G lanes = one token: statistics over the channels by warp shuffles, write st1 and h2
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstring>
#include <cstdint>

namespace {

__device__ __forceinline__ int refl(int i, int n) {
    if (i < 0) i = -i;
    if (i > n - 1) i = 2 * (n - 1) - i;
    return i;
}

// normalised channel pair of token `tok` (index inside the image)
__device__ __forceinline__ float2 ldn(const __nv_bfloat162* __restrict__ xi, const float* __restrict__ mu_p,
                                      const float* __restrict__ rs_p, int tok, int C2) {
    const float2 v = __bfloat1622float2(__ldg(xi + tok * C2));
    const float m = __ldg(mu_p + tok);
    const float r = __ldg(rs_p + tok);
    return make_float2((v.x - m) * r, (v.y - m) * r);
}

__device__ __forceinline__ float2 ldn_raw(const __nv_bfloat162* __restrict__ xi, const float* __restrict__ mu_p,
                                          const float* __restrict__ rs_p, int tok, int C2, float2& raw) {
    const float2 v = __bfloat1622float2(__ldg(xi + tok * C2));
    const float m = __ldg(mu_p + tok);
    const float r = __ldg(rs_p + tok);
    raw = v;
    return make_float2((v.x - m) * r, (v.y - m) * r);
}

__device__ __forceinline__ float2 fma2(float2 a, float2 b, float2 c) {
    return make_float2(fmaf(a.x, b.x, c.x), fmaf(a.y, b.y, c.y));
}

template <bool HAS_H2>
__global__ void ksx_march_k(
    const __nv_bfloat162* __restrict__ x0,    // (B, H, W, C2)
    const float* __restrict__ st0,            // (2, NTOK)
    const float2* __restrict__ w,             // (9, C2): centre, up, down, left, right, UL, UR, DL, DR
    const float2* __restrict__ av,            // (B, C2)
    const float2* __restrict__ bv,            // (B, C2)
    const float2* __restrict__ gamma,         // (C2) or nullptr
    const float2* __restrict__ beta,          // (C2) or nullptr
    __nv_bfloat162* __restrict__ x1,          // (B, H, W, C2)
    __nv_bfloat162* __restrict__ h2,          // (B, H, W, C2) or nullptr
    float* __restrict__ st1,                  // (2, NTOK)
    int H, int W, int C2, int D, int R, int XS, int NB, int NS, int G, int LG,
    long long NTOK, float eps, float invC
) {
    extern __shared__ __nv_bfloat162 s_r[];   // (R, XS, C2): x1 of the tile as stored
    const int tid = threadIdx.x;
    int bi = blockIdx.x;
    const int seg = bi % NS;
    bi /= NS;
    const int band = bi % NB;
    const int b = bi / NB;
    const int y0 = band * R;
    const int xs = seg * XS;
    const int xe = (xs + XS < W) ? (xs + XS) : W;
    const int XW = xe - xs;
    const int rows = (y0 + R <= H) ? R : (H - y0);
    const long long img = (long long)b * H * W;
    const float* mu_p = st0 + img;
    const float* rs_p = st0 + NTOK + img;

    // ---- phase 1: the stencil, one thread per (row, channel pair) --------------------------------------------------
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
            const float2 a = __ldg(av + (long long)b * C2 + c2);
            const float2 bb = __ldg(bv + (long long)b * C2 + c2);
            const int ru = refl(y - D, H) * W;
            const int rm = y * W;
            const int rd = refl(y + D, H) * W;
            for (int pp = 0; pp < D; ++pp) {
                const int xf = xs + pp;
                if (xf >= xe) break;
                const int xl = refl(xf - D, W);
                float2 Lu = ldn(xi, mu_p, rs_p, ru + xl, C2);
                float2 Lm = ldn(xi, mu_p, rs_p, rm + xl, C2);
                float2 Ld = ldn(xi, mu_p, rs_p, rd + xl, C2);
                float2 Cu = ldn(xi, mu_p, rs_p, ru + xf, C2);
                float2 Cd = ldn(xi, mu_p, rs_p, rd + xf, C2);
                float2 rawC;
                float2 Cm = ldn_raw(xi, mu_p, rs_p, rm + xf, C2, rawC);
                for (int x = xf; x < xe; x += D) {
                    const int xr = refl(x + D, W);
                    const float2 Ru = ldn(xi, mu_p, rs_p, ru + xr, C2);
                    const float2 Rd = ldn(xi, mu_p, rs_p, rd + xr, C2);
                    float2 rawR;
                    const float2 Rm = ldn_raw(xi, mu_p, rs_p, rm + xr, C2, rawR);
                    float2 acc = make_float2(wk[0].x * Cm.x, wk[0].y * Cm.y);
                    acc = fma2(wk[1], Cu, acc);
                    acc = fma2(wk[2], Cd, acc);
                    acc = fma2(wk[3], Lm, acc);
                    acc = fma2(wk[4], Rm, acc);
                    acc = fma2(wk[5], Lu, acc);
                    acc = fma2(wk[6], Ru, acc);
                    acc = fma2(wk[7], Ld, acc);
                    acc = fma2(wk[8], Rd, acc);
                    const __nv_bfloat162 o = __float22bfloat162_rn(
                        make_float2(fmaf(a.x, acc.x, rawC.x) + bb.x, fmaf(a.y, acc.y, rawC.y) + bb.y));
                    xo[(rm + x) * C2] = o;
                    so[(x - xs) * C2] = o;
                    Lu = Cu; Lm = Cm; Ld = Cd;
                    Cu = Ru; Cm = Rm; Cd = Rd;
                    rawC = rawR;
                }
            }
        }
    }
    __syncthreads();

    // ---- phase 2: statistics of the stored stream and h2 = LN2(x1); G lanes of a warp = one token -------------------
    {
        const int lane = tid & 31;
        const int warp = tid >> 5;
        const int nw = blockDim.x >> 5;
        const int TPW = 32 >> LG;                 // tokens a warp handles at a time
        const int g = lane & (G - 1);
        const int sub = lane >> LG;
        const int ntok = rows * XW;
        for (int tb = warp * TPW; tb < ntok; tb += nw * TPW) {      // warp-uniform loop (shuffles inside)
            const int t = tb + sub;
            const bool ok = t < ntok;
            const int tt = ok ? t : tb;
            const __nv_bfloat162* sp = s_r + tt * C2;
            float s = 0.f;
            for (int i = g; i < C2; i += G) {
                const float2 v = __bfloat1622float2(sp[i]);
                s += v.x + v.y;
            }
            for (int o = G >> 1; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
            const float mean = s * invC;
            float q = 0.f;
            for (int i = g; i < C2; i += G) {
                const float2 v = __bfloat1622float2(sp[i]);
                const float dx = v.x - mean, dy = v.y - mean;
                q += dx * dx + dy * dy;
            }
            for (int o = G >> 1; o > 0; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
            const float rstd = 1.0f / sqrtf(q * invC + eps);
            const int rl = tt / XW;
            const long long n = img + (long long)(y0 + rl) * W + xs + (tt - rl * XW);
            if (ok && g == 0) {
                st1[n] = mean;
                st1[NTOK + n] = rstd;
            }
            if (HAS_H2 && ok) {
                __nv_bfloat162* ho = h2 + n * C2;
                for (int i = g; i < C2; i += G) {
                    const float2 v = __bfloat1622float2(sp[i]);
                    const float2 gm = __ldg(gamma + i);
                    const float2 bt = __ldg(beta + i);
                    ho[i] = __float22bfloat162_rn(make_float2((v.x - mean) * rstd * gm.x + bt.x,
                                                              (v.y - mean) * rstd * gm.y + bt.y));
                }
            }
        }
    }
}


// =====================================================================================================================
// v2: four channels per thread (8-byte loads and stores), statistics pass with the token in registers.
// kb2a (v1): the kernel above is correct but no faster than the Triton kernel (0.94-1.1 TB/s): per element it issues
// 4.5 load instructions in the march (1.5 of x0, 3 of the statistics) and 3 memory operations in phase 2. Here a
// thread owns a channel QUAD: 0.75 + 1.5 loads per element in the march, and phase 2 reads the tile once (8-byte
// SMEM loads), keeps the token in registers for the mean, the variance and h2, with gamma / beta in registers.
//   phase 1  thread = (row, quad)                      C4 = C / 4 threads per row
//   phase 2  G lanes = one token, NQ quads per lane    C4 = NQ * G, G a power of two <= 32
// VAR (timing experiments only, results are wrong): bit 0 = no statistics loads, bit 1 = no phase 2.
// =====================================================================================================================
struct Q4 { float2 a, b; };

__device__ __forceinline__ Q4 unpack4(uint2 u) {
    __nv_bfloat162 x, y;
    memcpy(&x, &u.x, 4);
    memcpy(&y, &u.y, 4);
    Q4 q;
    q.a = __bfloat1622float2(x);
    q.b = __bfloat1622float2(y);
    return q;
}

__device__ __forceinline__ uint2 pack4(Q4 q) {
    const __nv_bfloat162 x = __float22bfloat162_rn(q.a), y = __float22bfloat162_rn(q.b);
    uint2 u;
    memcpy(&u.x, &x, 4);
    memcpy(&u.y, &y, 4);
    return u;
}

__device__ __forceinline__ Q4 ldq(const float2* __restrict__ p) {       // four fp32 values
    Q4 q;
    q.a = __ldg(p);
    q.b = __ldg(p + 1);
    return q;
}

template <int VAR>
__device__ __forceinline__ Q4 ldn4(const uint2* __restrict__ xi, const float* __restrict__ mu_p,
                                   const float* __restrict__ rs_p, int tok, int C4, Q4& raw) {
    raw = unpack4(__ldg(xi + tok * C4));
    if (VAR & 1) return raw;
    const float m = __ldg(mu_p + tok);
    const float r = __ldg(rs_p + tok);
    Q4 q;
    q.a = make_float2((raw.a.x - m) * r, (raw.a.y - m) * r);
    q.b = make_float2((raw.b.x - m) * r, (raw.b.y - m) * r);
    return q;
}

__device__ __forceinline__ Q4 qmul(Q4 w, Q4 v) {
    Q4 q;
    q.a = make_float2(w.a.x * v.a.x, w.a.y * v.a.y);
    q.b = make_float2(w.b.x * v.b.x, w.b.y * v.b.y);
    return q;
}

__device__ __forceinline__ Q4 qfma(Q4 w, Q4 v, Q4 c) {
    Q4 q;
    q.a = fma2(w.a, v.a, c.a);
    q.b = fma2(w.b, v.b, c.b);
    return q;
}

template <bool HAS_H2, int NQ, int VAR>
__global__ void ksx_march4_k(
    const uint2* __restrict__ x0,             // (B, H, W, C4) quads of bf16
    const float* __restrict__ st0,            // (2, NTOK)
    const float2* __restrict__ w,             // (9, C2)
    const float2* __restrict__ av,            // (B, C2)
    const float2* __restrict__ bv,            // (B, C2)
    const float2* __restrict__ gamma,         // (C2) or nullptr
    const float2* __restrict__ beta,          // (C2) or nullptr
    uint2* __restrict__ x1,                   // (B, H, W, C4)
    uint2* __restrict__ h2,                   // (B, H, W, C4) or nullptr
    float* __restrict__ st1,                  // (2, NTOK)
    int H, int W, int C4, int D, int R, int XS, int NB, int NS, int G, int LG,
    long long NTOK, float eps, float invC
) {
    extern __shared__ uint2 s_q[];            // (R, XS, C4): x1 of the tile as stored
    const int tid = threadIdx.x;
    int bi = blockIdx.x;
    const int seg = bi % NS;
    bi /= NS;
    const int band = bi % NB;
    const int b = bi / NB;
    const int y0 = band * R;
    const int xs = seg * XS;
    const int xe = (xs + XS < W) ? (xs + XS) : W;
    const int XW = xe - xs;
    const int rows = (y0 + R <= H) ? R : (H - y0);
    const long long img = (long long)b * H * W;
    const float* mu_p = st0 + img;
    const float* rs_p = st0 + NTOK + img;
    const int C2 = 2 * C4;

    {
        const int row = tid / C4;
        if (row < rows) {
            const int c4 = tid - row * C4;
            const int y = y0 + row;
            const uint2* xi = x0 + img * C4 + c4;
            uint2* xo = x1 + img * C4 + c4;
            uint2* so = s_q + (row * XW) * C4 + c4;
            Q4 wk[9];
            #pragma unroll
            for (int k = 0; k < 9; ++k) wk[k] = ldq(w + k * C2 + 2 * c4);
            const Q4 a = ldq(av + (long long)b * C2 + 2 * c4);
            const Q4 bb = ldq(bv + (long long)b * C2 + 2 * c4);
            const int ru = refl(y - D, H) * W;
            const int rm = y * W;
            const int rd = refl(y + D, H) * W;
            for (int pp = 0; pp < D; ++pp) {
                const int xf = xs + pp;
                if (xf >= xe) break;
                const int xl = refl(xf - D, W);
                Q4 junk, rawC;
                Q4 Lu = ldn4<VAR>(xi, mu_p, rs_p, ru + xl, C4, junk);
                Q4 Lm = ldn4<VAR>(xi, mu_p, rs_p, rm + xl, C4, junk);
                Q4 Ld = ldn4<VAR>(xi, mu_p, rs_p, rd + xl, C4, junk);
                Q4 Cu = ldn4<VAR>(xi, mu_p, rs_p, ru + xf, C4, junk);
                Q4 Cd = ldn4<VAR>(xi, mu_p, rs_p, rd + xf, C4, junk);
                Q4 Cm = ldn4<VAR>(xi, mu_p, rs_p, rm + xf, C4, rawC);
                for (int x = xf; x < xe; x += D) {
                    const int xr = refl(x + D, W);
                    Q4 rawR;
                    const Q4 Ru = ldn4<VAR>(xi, mu_p, rs_p, ru + xr, C4, junk);
                    const Q4 Rd = ldn4<VAR>(xi, mu_p, rs_p, rd + xr, C4, junk);
                    const Q4 Rm = ldn4<VAR>(xi, mu_p, rs_p, rm + xr, C4, rawR);
                    Q4 acc = qmul(wk[0], Cm);
                    acc = qfma(wk[1], Cu, acc);
                    acc = qfma(wk[2], Cd, acc);
                    acc = qfma(wk[3], Lm, acc);
                    acc = qfma(wk[4], Rm, acc);
                    acc = qfma(wk[5], Lu, acc);
                    acc = qfma(wk[6], Ru, acc);
                    acc = qfma(wk[7], Ld, acc);
                    acc = qfma(wk[8], Rd, acc);
                    Q4 o;
                    o.a = make_float2(fmaf(a.a.x, acc.a.x, rawC.a.x) + bb.a.x, fmaf(a.a.y, acc.a.y, rawC.a.y) + bb.a.y);
                    o.b = make_float2(fmaf(a.b.x, acc.b.x, rawC.b.x) + bb.b.x, fmaf(a.b.y, acc.b.y, rawC.b.y) + bb.b.y);
                    const uint2 ob = pack4(o);
                    xo[(rm + x) * C4] = ob;
                    so[(x - xs) * C4] = ob;
                    Lu = Cu; Lm = Cm; Ld = Cd;
                    Cu = Ru; Cm = Rm; Cd = Rd;
                    rawC = rawR;
                }
            }
        }
    }
    if (VAR & 2) return;
    __syncthreads();

    {
        const int lane = tid & 31;
        const int warp = tid >> 5;
        const int nw = blockDim.x >> 5;
        const int TPW = 32 >> LG;
        const int g = lane & (G - 1);
        const int sub = lane >> LG;
        const int ntok = rows * XW;
        Q4 gm[NQ], bt[NQ];
        if (HAS_H2) {
            #pragma unroll
            for (int j = 0; j < NQ; ++j) {
                gm[j] = ldq(gamma + 2 * (g + j * G));
                bt[j] = ldq(beta + 2 * (g + j * G));
            }
        }
        for (int tb = warp * TPW; tb < ntok; tb += nw * TPW) {      // warp-uniform loop (shuffles inside)
            const int t = tb + sub;
            const bool ok = t < ntok;
            const int tt = ok ? t : tb;
            const uint2* sp = s_q + tt * C4 + g;
            Q4 v[NQ];
            float s = 0.f;
            #pragma unroll
            for (int j = 0; j < NQ; ++j) {
                v[j] = unpack4(sp[j * G]);
                s += (v[j].a.x + v[j].a.y) + (v[j].b.x + v[j].b.y);
            }
            for (int o = G >> 1; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
            const float mean = s * invC;
            float q = 0.f;
            #pragma unroll
            for (int j = 0; j < NQ; ++j) {
                v[j].a.x -= mean; v[j].a.y -= mean; v[j].b.x -= mean; v[j].b.y -= mean;
                q += (v[j].a.x * v[j].a.x + v[j].a.y * v[j].a.y) + (v[j].b.x * v[j].b.x + v[j].b.y * v[j].b.y);
            }
            for (int o = G >> 1; o > 0; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
            const float rstd = 1.0f / sqrtf(q * invC + eps);
            const int rl = tt / XW;
            const long long n = img + (long long)(y0 + rl) * W + xs + (tt - rl * XW);
            if (ok && g == 0) {
                st1[n] = mean;
                st1[NTOK + n] = rstd;
            }
            if (HAS_H2 && ok) {
                uint2* ho = h2 + n * C4 + g;
                #pragma unroll
                for (int j = 0; j < NQ; ++j) {
                    Q4 h;
                    h.a = make_float2(v[j].a.x * rstd * gm[j].a.x + bt[j].a.x, v[j].a.y * rstd * gm[j].a.y + bt[j].a.y);
                    h.b = make_float2(v[j].b.x * rstd * gm[j].b.x + bt[j].b.x, v[j].b.y * rstd * gm[j].b.y + bt[j].b.y);
                    ho[j * G] = pack4(h);
                }
            }
        }
    }
}

template <bool HAS_H2, int NQ, int VAR>
void launch4(const dim3& grid, int threads, int smem, cudaStream_t stream,
             const torch::Tensor& x0, const torch::Tensor& st0, const torch::Tensor& w, const torch::Tensor& av,
             const torch::Tensor& bv, const torch::Tensor& gamma, const torch::Tensor& beta,
             torch::Tensor& x1, torch::Tensor& h2, torch::Tensor& st1,
             int H, int W, int C4, int D, int R, int XS, int NB, int NS, int G, int LG, long long N, float eps, float invC) {
    static int cur = 0;
    if (smem > 48 * 1024 && smem > cur) {
        cudaFuncSetAttribute((const void*)ksx_march4_k<HAS_H2, NQ, VAR>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        cur = smem;
    }
    ksx_march4_k<HAS_H2, NQ, VAR><<<grid, threads, smem, stream>>>(
        reinterpret_cast<const uint2*>(x0.data_ptr<at::BFloat16>()), st0.data_ptr<float>(),
        reinterpret_cast<const float2*>(w.data_ptr<float>()),
        reinterpret_cast<const float2*>(av.data_ptr<float>()),
        reinterpret_cast<const float2*>(bv.data_ptr<float>()),
        HAS_H2 ? reinterpret_cast<const float2*>(gamma.data_ptr<float>()) : nullptr,
        HAS_H2 ? reinterpret_cast<const float2*>(beta.data_ptr<float>()) : nullptr,
        reinterpret_cast<uint2*>(x1.data_ptr<at::BFloat16>()),
        HAS_H2 ? reinterpret_cast<uint2*>(h2.data_ptr<at::BFloat16>()) : nullptr,
        st1.data_ptr<float>(), H, W, C4, D, R, XS, NB, NS, G, LG, N, eps, invC);
}

template <bool HAS_H2, int VAR>
bool dispatch4(int NQ, const dim3& grid, int threads, int smem, cudaStream_t stream,
               const torch::Tensor& x0, const torch::Tensor& st0, const torch::Tensor& w, const torch::Tensor& av,
               const torch::Tensor& bv, const torch::Tensor& gamma, const torch::Tensor& beta,
               torch::Tensor& x1, torch::Tensor& h2, torch::Tensor& st1,
               int H, int W, int C4, int D, int R, int XS, int NB, int NS, int G, int LG, long long N, float eps, float invC) {
#define JENITH_L4(NQV) launch4<HAS_H2, NQV, VAR>(grid, threads, smem, stream, x0, st0, w, av, bv, gamma, beta, x1, h2, st1, \
                                              H, W, C4, D, R, XS, NB, NS, G, LG, N, eps, invC)
    switch (NQ) {
        case 1: JENITH_L4(1); return true;
        case 2: JENITH_L4(2); return true;
        case 3: JENITH_L4(3); return true;
        case 4: JENITH_L4(4); return true;
        case 6: JENITH_L4(6); return true;
        default: return false;
    }
#undef JENITH_L4
}

// quads per lane of the statistics pass: C4 = NQ * G with G a power of two <= 32; 0 = this width is not covered
int pick_nq(int C4, int& G, int& LG) {
    const int cand[5] = {3, 6, 1, 2, 4};
    for (int i = 0; i < 5; ++i) {
        const int nq = cand[i];
        if (C4 % nq) continue;
        const int g = C4 / nq;
        if (g > 32 || (g & (g - 1))) continue;
        G = g;
        LG = 0;
        while ((1 << LG) < g) ++LG;
        return nq;
    }
    return 0;
}

torch::Tensor aligned16(torch::Tensor t) {
    t = t.contiguous();
    if (reinterpret_cast<uintptr_t>(t.data_ptr()) & 15) t = t.clone();
    return t;
}

int g_smem_set[2] = {0, 0};

template <bool HAS_H2>
void ensure_smem(int bytes) {
    int& cur = g_smem_set[HAS_H2 ? 1 : 0];
    if (bytes > 48 * 1024 && bytes > cur) {
        cudaFuncSetAttribute((const void*)ksx_march_k<HAS_H2>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
        cur = bytes;
    }
}

} // anonymous namespace

// x0 (B, H, W, C) bf16 contiguous; st0 (2, N) fp32; w (9, C), av, bv (B, C), gamma, beta (C) fp32 contiguous.
// R rows x XS columns per CTA. -> {x1, st1} or {x1, st1, h2}
std::vector<torch::Tensor> ksx_march(
    torch::Tensor x0, torch::Tensor st0, torch::Tensor w, torch::Tensor av, torch::Tensor bv,
    torch::Tensor gamma, torch::Tensor beta, int64_t d, double eps, bool want_h2, int64_t R, int64_t XS
) {
    TORCH_CHECK(x0.scalar_type() == torch::kBFloat16 && x0.dim() == 4, "ksx_march: x0 must be (B, H, W, C) bf16");
    const int B = x0.size(0), H = x0.size(1), W = x0.size(2), C = x0.size(3);
    TORCH_CHECK(C % 2 == 0, "ksx_march: C must be even");
    const int C2 = C / 2;
    const long long N = (long long)B * H * W;
    TORCH_CHECK(d >= 1 && d < H && d < W, "ksx_march: dilation out of range");
    TORCH_CHECK(st0.numel() == 2 * N && w.numel() == 9 * (long long)C && av.numel() == (long long)B * C
                && bv.numel() == (long long)B * C, "ksx_march: operand shapes");
    TORCH_CHECK(R >= 1 && XS >= 1 && R * C2 <= 1024, "ksx_march: tile");
    if (R > H) R = H;
    if (XS > W) XS = W;
    const int NB = (H + (int)R - 1) / (int)R;
    const int NS = (W + (int)XS - 1) / (int)XS;
    const int threads = (((int)R * C2 + 31) / 32) * 32;
    const int G = (C2 <= 48) ? 16 : 32;
    const int LG = (G == 16) ? 4 : 5;
    const int smem = (int)R * (int)XS * C2 * (int)sizeof(__nv_bfloat162);
    auto stream = at::cuda::getCurrentCUDAStream();
    auto x1 = torch::empty_like(x0);
    auto st1 = torch::empty({(int64_t)2, (int64_t)N}, torch::TensorOptions().dtype(torch::kFloat32).device(x0.device()));
    torch::Tensor h2;
    const dim3 grid((unsigned)((long long)B * NB * NS));
    const __nv_bfloat162* x0p = reinterpret_cast<const __nv_bfloat162*>(x0.data_ptr<at::BFloat16>());
    __nv_bfloat162* x1p = reinterpret_cast<__nv_bfloat162*>(x1.data_ptr<at::BFloat16>());
    const float2* wp = reinterpret_cast<const float2*>(w.data_ptr<float>());
    const float2* avp = reinterpret_cast<const float2*>(av.data_ptr<float>());
    const float2* bvp = reinterpret_cast<const float2*>(bv.data_ptr<float>());
    if (want_h2) {
        TORCH_CHECK(gamma.numel() == C && beta.numel() == C, "ksx_march: gamma / beta");
        h2 = torch::empty_like(x0);
        ensure_smem<true>(smem);
        ksx_march_k<true><<<grid, threads, smem, stream>>>(
            x0p, st0.data_ptr<float>(), wp, avp, bvp,
            reinterpret_cast<const float2*>(gamma.data_ptr<float>()),
            reinterpret_cast<const float2*>(beta.data_ptr<float>()),
            x1p, reinterpret_cast<__nv_bfloat162*>(h2.data_ptr<at::BFloat16>()), st1.data_ptr<float>(),
            H, W, C2, (int)d, (int)R, (int)XS, NB, NS, G, LG, N, (float)eps, 1.0f / (float)C);
        return {x1, st1, h2};
    }
    ensure_smem<false>(smem);
    ksx_march_k<false><<<grid, threads, smem, stream>>>(
        x0p, st0.data_ptr<float>(), wp, avp, bvp, nullptr, nullptr,
        x1p, nullptr, st1.data_ptr<float>(),
        H, W, C2, (int)d, (int)R, (int)XS, NB, NS, G, LG, N, (float)eps, 1.0f / (float)C);
    return {x1, st1};
}

// v2 entry: same contract as ksx_march; var != 0 are timing experiments (wrong results). Returns {} if the width
// is not covered (the caller then uses ksx_march).
std::vector<torch::Tensor> ksx_march4(
    torch::Tensor x0, torch::Tensor st0, torch::Tensor w, torch::Tensor av, torch::Tensor bv,
    torch::Tensor gamma, torch::Tensor beta, int64_t d, double eps, bool want_h2, int64_t R, int64_t XS, int64_t var
) {
    TORCH_CHECK(x0.scalar_type() == torch::kBFloat16 && x0.dim() == 4, "ksx_march4: x0 must be (B, H, W, C) bf16");
    const int B = x0.size(0), H = x0.size(1), W = x0.size(2), C = x0.size(3);
    if (C % 4) return {};
    const int C4 = C / 4;
    int G = 0, LG = 0;
    const int NQ = pick_nq(C4, G, LG);
    if (NQ == 0) return {};
    const long long N = (long long)B * H * W;
    TORCH_CHECK(d >= 1 && d < H && d < W, "ksx_march4: dilation out of range");
    TORCH_CHECK(st0.numel() == 2 * N && w.numel() == 9 * (long long)C && av.numel() == (long long)B * C
                && bv.numel() == (long long)B * C, "ksx_march4: operand shapes");
    if (R > H) R = H;
    if (XS > W) XS = W;
    TORCH_CHECK(R >= 1 && XS >= 1 && R * C4 <= 1024, "ksx_march4: tile");
    x0 = aligned16(x0); st0 = st0.contiguous(); w = aligned16(w); av = aligned16(av); bv = aligned16(bv);
    const int NB = (H + (int)R - 1) / (int)R;
    const int NS = (W + (int)XS - 1) / (int)XS;
    const int threads = (((int)R * C4 + 31) / 32) * 32;
    const int smem = (int)R * (int)XS * C4 * (int)sizeof(uint2);
    auto stream = at::cuda::getCurrentCUDAStream();
    auto x1 = torch::empty_like(x0);
    auto st1 = torch::empty({(int64_t)2, (int64_t)N}, torch::TensorOptions().dtype(torch::kFloat32).device(x0.device()));
    torch::Tensor h2;
    const dim3 grid((unsigned)((long long)B * NB * NS));
    const float invC = 1.0f / (float)C;
    bool ok;
    if (want_h2) {
        TORCH_CHECK(gamma.numel() == C && beta.numel() == C, "ksx_march4: gamma / beta");
        gamma = aligned16(gamma); beta = aligned16(beta);
        h2 = torch::empty_like(x0);
        if (var == 0) ok = dispatch4<true, 0>(NQ, grid, threads, smem, stream, x0, st0, w, av, bv, gamma, beta, x1, h2, st1,
                                              H, W, C4, (int)d, (int)R, (int)XS, NB, NS, G, LG, N, (float)eps, invC);
        else if (var == 1) ok = dispatch4<true, 1>(NQ, grid, threads, smem, stream, x0, st0, w, av, bv, gamma, beta, x1, h2, st1,
                                                   H, W, C4, (int)d, (int)R, (int)XS, NB, NS, G, LG, N, (float)eps, invC);
        else if (var == 2) ok = dispatch4<true, 2>(NQ, grid, threads, smem, stream, x0, st0, w, av, bv, gamma, beta, x1, h2, st1,
                                                   H, W, C4, (int)d, (int)R, (int)XS, NB, NS, G, LG, N, (float)eps, invC);
        else ok = dispatch4<true, 3>(NQ, grid, threads, smem, stream, x0, st0, w, av, bv, gamma, beta, x1, h2, st1,
                                     H, W, C4, (int)d, (int)R, (int)XS, NB, NS, G, LG, N, (float)eps, invC);
        if (!ok) return {};
        return {x1, st1, h2};
    }
    ok = dispatch4<false, 0>(NQ, grid, threads, smem, stream, x0, st0, w, av, bv, gamma, beta, x1, h2, st1,
                             H, W, C4, (int)d, (int)R, (int)XS, NB, NS, G, LG, N, (float)eps, invC);
    if (!ok) return {};
    return {x1, st1};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("ksx_march", &ksx_march, "Forward stencil + LN statistics (+ h2), row-marching register window");
    m.def("ksx_march4", &ksx_march4, "The same, four channels per thread (v2)");
}
