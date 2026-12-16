// Hopper (sm_90a) & Blackwell (sm_100a) Exact-Width Token, LN, Embed, Merge, RSX & Glue Kernels.
// Generalized across ALL Jenith Vision V3.4 widths:
//   w96  : 96, 192, 384, 768
//   w128 : 128, 256, 512, 1024
//   w176 : 176, 352, 704, 1408
//   w256 : 256, 512, 1024, 2048
// Dynamic SM count; zero masked lanes; zero register spilling up to C=2048.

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

__device__ __forceinline__ float2 bf2_to_f2(__nv_bfloat162 v) { return __bfloat1622float2(v); }
__device__ __forceinline__ __nv_bfloat162 f2_to_bf2(float2 v) { return __float22bfloat162_rn(v); }
__device__ __forceinline__ float fast_silu(float x) { return x / (1.0f + __expf(-x)); }

template <int C_VAL>
constexpr int subgroup_g() {
    constexpr int C2 = C_VAL / 2;
    return (C2 % 32 == 0) ? 32 : ((C2 % 16 == 0) ? 16 : 8);
}

// ============================================================================
// 1. EMBED_FWD_INFER_CUDA: y -> (x (bf16), st_ln1 (2, N), gsum (B, C))
// ============================================================================
template <int C_VAL>
__global__ void embed_fwd_infer_k(
    const __nv_bfloat162* __restrict__ y_ptr,   // (B, HW, C2)
    const float2* __restrict__ bias_sp,
    const float2* __restrict__ ge_sp,
    const float2* __restrict__ be_sp,
    const float2* __restrict__ pos_sp,          // (HW, C2)
    const float2* __restrict__ g1_sp,
    const float2* __restrict__ b1_sp,
    __nv_bfloat162* __restrict__ x_ptr,         // (B, HW, C2)
    float* __restrict__ st1_ptr,                // (2, NTOK)
    float2* __restrict__ part_ptr,              // (B * CH, C2)
    int HW, int TPC, int CH, int64_t NTOK, float eps_e, float eps_1
) {
    constexpr int C2 = C_VAL / 2;
    constexpr int G = subgroup_g<C_VAL>();
    constexpr int LOG_G = (G == 32) ? 5 : ((G == 16) ? 4 : 3);
    constexpr int CPL = C2 / G;
    constexpr int tpw = 32 / G;
    constexpr float invC = 1.0f / (float)C_VAL;
    constexpr bool CACHE_PARAMS = (CPL <= 12);

    const int pid = blockIdx.x;
    const int b = pid / CH;
    const int ch = pid - b * CH;
    const int t0 = ch * TPC;
    const int t1 = min(HW, t0 + TPC);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nw = blockDim.x >> 5;
    const int g = lane & (G - 1);
    const int sub = lane >> LOG_G;

    float2 bias_c[CACHE_PARAMS ? CPL : 1];
    float2 ge_c[CACHE_PARAMS ? CPL : 1];
    float2 be_c[CACHE_PARAMS ? CPL : 1];
    float2 g1_c[CACHE_PARAMS ? CPL : 1];
    float2 b1_c[CACHE_PARAMS ? CPL : 1];
    float2 acc[CPL];
    #pragma unroll
    for (int i = 0; i < CPL; ++i) {
        if constexpr (CACHE_PARAMS) {
            int idx = i * G + g;
            bias_c[i] = __ldg(bias_sp + idx);
            ge_c[i]   = __ldg(ge_sp + idx);
            be_c[i]   = __ldg(be_sp + idx);
            g1_c[i]   = __ldg(g1_sp + idx);
            b1_c[i]   = __ldg(b1_sp + idx);
        }
        acc[i] = make_float2(0.f, 0.f);
    }

    const int64_t img = (int64_t)b * HW;
    for (int tb = t0 + warp * tpw; tb < t1; tb += nw * tpw) {
        const int tok = tb + sub;
        const bool ok = tok < t1;
        const int t_safe = ok ? tok : tb;
        const int64_t n = img + t_safe;
        const __nv_bfloat162* yp = y_ptr + n * C2;
        const float2* pp = pos_sp + (int64_t)t_safe * C2;

        float2 yv[CPL];
        float s1 = 0.f;
        #pragma unroll
        for (int i = 0; i < CPL; ++i) {
            int idx = i * G + g;
            float2 v = bf2_to_f2(__ldg(yp + idx));
            float2 bi = CACHE_PARAMS ? bias_c[i] : __ldg(bias_sp + idx);
            yv[i] = make_float2(v.x + bi.x, v.y + bi.y);
            s1 += yv[i].x + yv[i].y;
        }
        #pragma unroll
        for (int o = G >> 1; o > 0; o >>= 1) s1 += __shfl_xor_sync(0xffffffffu, s1, o);
        const float m1 = s1 * invC;

        float q1 = 0.f;
        #pragma unroll
        for (int i = 0; i < CPL; ++i) {
            yv[i].x -= m1;
            yv[i].y -= m1;
            q1 += yv[i].x * yv[i].x + yv[i].y * yv[i].y;
        }
        #pragma unroll
        for (int o = G >> 1; o > 0; o >>= 1) q1 += __shfl_xor_sync(0xffffffffu, q1, o);
        const float r1 = rsqrtf(q1 * invC + eps_e);

        __nv_bfloat162* xp = x_ptr + n * C2;
        float s2 = 0.f;
        #pragma unroll
        for (int i = 0; i < CPL; ++i) {
            int idx = i * G + g;
            float2 pv = __ldg(pp + idx);
            float2 gei = CACHE_PARAMS ? ge_c[i] : __ldg(ge_sp + idx);
            float2 bei = CACHE_PARAMS ? be_c[i] : __ldg(be_sp + idx);
            float xx = fmaf(yv[i].x * r1, gei.x, bei.x) + pv.x;
            float xy = fmaf(yv[i].y * r1, gei.y, bei.y) + pv.y;
            __nv_bfloat162 xb = f2_to_bf2(make_float2(xx, xy));
            if (ok) xp[idx] = xb;
            yv[i] = make_float2(xx, xy);
            s2 += xx + xy;
        }
        #pragma unroll
        for (int o = G >> 1; o > 0; o >>= 1) s2 += __shfl_xor_sync(0xffffffffu, s2, o);
        const float m2 = s2 * invC;

        float q2 = 0.f;
        #pragma unroll
        for (int i = 0; i < CPL; ++i) {
            yv[i].x -= m2;
            yv[i].y -= m2;
            q2 += yv[i].x * yv[i].x + yv[i].y * yv[i].y;
        }
        #pragma unroll
        for (int o = G >> 1; o > 0; o >>= 1) q2 += __shfl_xor_sync(0xffffffffu, q2, o);
        const float r2 = rsqrtf(q2 * invC + eps_1);

        if (ok) {
            if (g == 0) {
                st1_ptr[n] = m2;
                st1_ptr[NTOK + n] = r2;
            }
            #pragma unroll
            for (int i = 0; i < CPL; ++i) {
                int idx = i * G + g;
                float2 g1i = CACHE_PARAMS ? g1_c[i] : __ldg(g1_sp + idx);
                float2 b1i = CACHE_PARAMS ? b1_c[i] : __ldg(b1_sp + idx);
                acc[i].x += fmaf(yv[i].x * r2, g1i.x, b1i.x);
                acc[i].y += fmaf(yv[i].y * r2, g1i.y, b1i.y);
            }
        }
    }

    extern __shared__ float2 s_red[];
    const int slot = warp * tpw + sub;
    #pragma unroll
    for (int i = 0; i < CPL; ++i) s_red[slot * C2 + i * G + g] = acc[i];
    __syncthreads();

    const int nslots = nw * tpw;
    for (int c2 = tid; c2 < C2; c2 += blockDim.x) {
        float2 s = make_float2(0.f, 0.f);
        for (int sl = 0; sl < nslots; ++sl) {
            float2 v = s_red[sl * C2 + c2];
            s.x += v.x; s.y += v.y;
        }
        part_ptr[(int64_t)pid * C2 + c2] = s;
    }
}

// ============================================================================
// 2. MERGE_FWD_CUDA: Coalesced uint4 SMEM-interleaved patch merge
// ============================================================================
template <int C_VAL, int NW>
__global__ void merge_fwd_k(
    const uint4* __restrict__ x_v,       // (B * 4 * HW2, C4)
    const float* __restrict__ mpos,      // (4,)
    uint4* __restrict__ out_v,           // (B * HW2, 4 * C4)
    int H2, int W2, int64_t total_coarse
) {
    constexpr int C4 = C_VAL / 8;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t ctok = (int64_t)blockIdx.x * NW + warp;
    if (ctok >= total_coarse) return;

    const int HW2 = H2 * W2;
    const int b = (int)(ctok / HW2);
    const int rem = (int)(ctok - (int64_t)b * HW2);
    const int ti = rem / W2;
    const int tj = rem - ti * W2;
    const int W = 2 * W2;
    const int64_t img_base = (int64_t)b * 4 * HW2;

    const int64_t t0 = img_base + (int64_t)(2 * ti)     * W + (2 * tj);
    const int64_t t1 = t0 + 1;
    const int64_t t2 = img_base + (int64_t)(2 * ti + 1) * W + (2 * tj);
    const int64_t t3 = t2 + 1;

    __shared__ uint4 s_in[NW][4][C4];
    #pragma unroll
    for (int c = lane; c < C4; c += 32) {
        s_in[warp][0][c] = __ldg(x_v + t0 * C4 + c);
        s_in[warp][1][c] = __ldg(x_v + t1 * C4 + c);
        s_in[warp][2][c] = __ldg(x_v + t2 * C4 + c);
        s_in[warp][3][c] = __ldg(x_v + t3 * C4 + c);
    }
    __syncwarp();

    const float mp[4] = { __ldg(mpos), __ldg(mpos + 1), __ldg(mpos + 2), __ldg(mpos + 3) };
    const __nv_bfloat16* s0 = reinterpret_cast<const __nv_bfloat16*>(s_in[warp][0]);
    const __nv_bfloat16* s1 = reinterpret_cast<const __nv_bfloat16*>(s_in[warp][1]);
    const __nv_bfloat16* s2 = reinterpret_cast<const __nv_bfloat16*>(s_in[warp][2]);
    const __nv_bfloat16* s3 = reinterpret_cast<const __nv_bfloat16*>(s_in[warp][3]);

    uint4* dst = out_v + ctok * (4 * C4);
    for (int oc = lane; oc < 4 * C4; oc += 32) {
        int ci0 = oc * 8;
        int cc0 = ci0 >> 2;
        int cc1 = cc0 + 1;
        float m = mp[ci0 / C_VAL];
        uint4 v;
        __nv_bfloat162* pv = reinterpret_cast<__nv_bfloat162*>(&v);
        pv[0] = f2_to_bf2(make_float2(__bfloat162float(s0[cc0]) + m, __bfloat162float(s1[cc0]) + m));
        pv[1] = f2_to_bf2(make_float2(__bfloat162float(s2[cc0]) + m, __bfloat162float(s3[cc0]) + m));
        pv[2] = f2_to_bf2(make_float2(__bfloat162float(s0[cc1]) + m, __bfloat162float(s1[cc1]) + m));
        pv[3] = f2_to_bf2(make_float2(__bfloat162float(s2[cc1]) + m, __bfloat162float(s3[cc1]) + m));
        dst[oc] = v;
    }
}

// ============================================================================
// 3. RSX_CUDA: Exact-width 1-subgroup-per-token RSX (ZERO part.sum when CH=1!)
// ============================================================================
template <int C_VAL>
__global__ void rsx_k(
    const __nv_bfloat162* __restrict__ x_ptr,
    float* __restrict__ st_ptr,
    float2* __restrict__ part_ptr,
    int HW, int TPC, int CH, int64_t NTOK, float eps
) {
    constexpr int C2 = C_VAL / 2;
    constexpr int G = subgroup_g<C_VAL>();
    constexpr int LOG_G = (G == 32) ? 5 : ((G == 16) ? 4 : 3);
    constexpr int CPL = C2 / G;
    constexpr int tpw = 32 / G;
    constexpr float invC = 1.0f / (float)C_VAL;

    const int pid = blockIdx.x;
    const int b = pid / CH;
    const int ch = pid - b * CH;
    const int t0 = ch * TPC;
    const int t1 = min(HW, t0 + TPC);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nw = blockDim.x >> 5;
    const int g = lane & (G - 1);
    const int sub = lane >> LOG_G;

    float2 acc[CPL];
    #pragma unroll
    for (int i = 0; i < CPL; ++i) acc[i] = make_float2(0.f, 0.f);

    const int64_t img = (int64_t)b * HW;
    for (int tb = t0 + warp * tpw; tb < t1; tb += nw * tpw) {
        const int tok = tb + sub;
        const bool ok = tok < t1;
        const int64_t n = img + (ok ? tok : tb);
        const __nv_bfloat162* xp = x_ptr + n * C2;
        float2 v[CPL];
        float s = 0.f;
        #pragma unroll
        for (int i = 0; i < CPL; ++i) {
            v[i] = bf2_to_f2(__ldg(xp + i * G + g));
            s += v[i].x + v[i].y;
        }
        #pragma unroll
        for (int o = G >> 1; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        const float mean = s * invC;
        float q = 0.f;
        #pragma unroll
        for (int i = 0; i < CPL; ++i) {
            v[i].x -= mean;
            v[i].y -= mean;
            q += v[i].x * v[i].x + v[i].y * v[i].y;
        }
        #pragma unroll
        for (int o = G >> 1; o > 0; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
        const float rstd = rsqrtf(q * invC + eps);
        if (ok) {
            if (g == 0) {
                st_ptr[n] = mean;
                st_ptr[NTOK + n] = rstd;
            }
            #pragma unroll
            for (int i = 0; i < CPL; ++i) {
                acc[i].x += v[i].x * rstd;
                acc[i].y += v[i].y * rstd;
            }
        }
    }

    extern __shared__ float2 s_red[];
    const int slot = warp * tpw + sub;
    #pragma unroll
    for (int i = 0; i < CPL; ++i) s_red[slot * C2 + i * G + g] = acc[i];
    __syncthreads();

    const int nslots = nw * tpw;
    for (int c2 = tid; c2 < C2; c2 += blockDim.x) {
        float2 s = make_float2(0.f, 0.f);
        for (int sl = 0; sl < nslots; ++sl) {
            float2 v = s_red[sl * C2 + c2];
            s.x += v.x; s.y += v.y;
        }
        part_ptr[(int64_t)pid * C2 + c2] = s;
    }
}

// ============================================================================
// 4. LNB_CUDA & LN_BWD_CUDA: Exact-width LN backward (zero spill up to C=2048!)
// ============================================================================
template <int C_VAL, bool IS_LNB, bool HAS_GM>
__global__ void lnb_unified_k(
    const __nv_bfloat162* __restrict__ gd_ptr,
    const __nv_bfloat162* __restrict__ gh_ptr,
    const __nv_bfloat162* __restrict__ x_ptr,
    const float* __restrict__ st_ptr,
    const float2* __restrict__ gamma_sp,
    const float2* __restrict__ gm_sp,
    __nv_bfloat162* __restrict__ g_out,
    float2* __restrict__ part_ptr,
    int HW, int TPC, int CH, int64_t NTOK
) {
    constexpr int C2 = C_VAL / 2;
    constexpr int G = subgroup_g<C_VAL>();
    constexpr int LOG_G = (G == 32) ? 5 : ((G == 16) ? 4 : 3);
    constexpr int CPL = C2 / G;
    constexpr int tpw = 32 / G;
    constexpr int NP = IS_LNB ? 3 : 2;
    constexpr float invC = 1.0f / (float)C_VAL;
    constexpr bool CACHE_ALL = (CPL <= 12);

    const int pid = blockIdx.x;
    const int b = pid / CH;
    const int ch = pid - b * CH;
    const int t0 = ch * TPC;
    const int t1 = min(HW, t0 + TPC);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nw = blockDim.x >> 5;
    const int g = lane & (G - 1);
    const int sub = lane >> LOG_G;

    float2 gam_c[CACHE_ALL ? CPL : 1];
    float2 gm_c[(CACHE_ALL && HAS_GM) ? CPL : 1];
    float2 a_gam[CPL], a_bet[CPL], a_g[IS_LNB ? CPL : 1];
    #pragma unroll
    for (int i = 0; i < CPL; ++i) {
        if constexpr (CACHE_ALL) {
            int idx = i * G + g;
            gam_c[i] = __ldg(gamma_sp + idx);
            if constexpr (HAS_GM) gm_c[i] = __ldg(gm_sp + (int64_t)b * C2 + idx);
        }
        a_gam[i] = make_float2(0.f, 0.f);
        a_bet[i] = make_float2(0.f, 0.f);
        if constexpr (IS_LNB) a_g[i] = make_float2(0.f, 0.f);
    }

    const int64_t img = (int64_t)b * HW;
    for (int tb = t0 + warp * tpw; tb < t1; tb += nw * tpw) {
        const int tok = tb + sub;
        const bool ok = tok < t1;
        const int64_t n = img + (ok ? tok : tb);
        const float mean = __ldg(st_ptr + n);
        const float rstd = __ldg(st_ptr + NTOK + n);
        const float mr = -mean * rstd;

        const __nv_bfloat162* gdp = gd_ptr + n * C2;
        const __nv_bfloat162* ghp = gh_ptr + n * C2;
        const __nv_bfloat162* xp  = x_ptr  + n * C2;
        __nv_bfloat162* op        = g_out  + n * C2;

        if constexpr (CACHE_ALL) {
            float2 xh[CPL], av[CPL];
            float s1 = 0.f, s2 = 0.f;
            #pragma unroll
            for (int i = 0; i < CPL; ++i) {
                int idx = i * G + g;
                float2 xv = bf2_to_f2(__ldg(xp + idx));
                xh[i] = make_float2(fmaf(xv.x, rstd, mr), fmaf(xv.y, rstd, mr));
                float2 ghv = bf2_to_f2(__ldg(ghp + idx));
                if constexpr (HAS_GM) { ghv.x += gm_c[i].x; ghv.y += gm_c[i].y; }
                if (ok) {
                    a_gam[i].x = fmaf(ghv.x, xh[i].x, a_gam[i].x);
                    a_gam[i].y = fmaf(ghv.y, xh[i].y, a_gam[i].y);
                    a_bet[i].x += ghv.x;
                    a_bet[i].y += ghv.y;
                }
                av[i] = make_float2(ghv.x * gam_c[i].x, ghv.y * gam_c[i].y);
                s1 += av[i].x + av[i].y;
                s2 += av[i].x * xh[i].x + av[i].y * xh[i].y;
            }
            #pragma unroll
            for (int o = G >> 1; o > 0; o >>= 1) {
                s1 += __shfl_xor_sync(0xffffffffu, s1, o);
                s2 += __shfl_xor_sync(0xffffffffu, s2, o);
            }
            const float m1 = s1 * invC;
            const float m2 = s2 * invC;
            if (ok) {
                #pragma unroll
                for (int i = 0; i < CPL; ++i) {
                    int idx = i * G + g;
                    float2 gd = bf2_to_f2(__ldg(gdp + idx));
                    float gx = gd.x + rstd * (av[i].x - m1 - xh[i].x * m2);
                    float gy = gd.y + rstd * (av[i].y - m1 - xh[i].y * m2);
                    __nv_bfloat162 gb = f2_to_bf2(make_float2(gx, gy));
                    op[idx] = gb;
                    if constexpr (IS_LNB) {
                        float2 gbf = bf2_to_f2(gb);
                        a_g[i].x += gbf.x;
                        a_g[i].y += gbf.y;
                    }
                }
            }
        } else {
            // Wide C (1024, 1408, 2048): 2-pass L1-cached without holding xh/av arrays -> zero register spilling!
            float s1 = 0.f, s2 = 0.f;
            #pragma unroll
            for (int i = 0; i < CPL; ++i) {
                int idx = i * G + g;
                float2 xv = bf2_to_f2(__ldg(xp + idx));
                float2 xhi = make_float2(fmaf(xv.x, rstd, mr), fmaf(xv.y, rstd, mr));
                float2 ghv = bf2_to_f2(__ldg(ghp + idx));
                if constexpr (HAS_GM) {
                    float2 gmi = __ldg(gm_sp + (int64_t)b * C2 + idx);
                    ghv.x += gmi.x; ghv.y += gmi.y;
                }
                if (ok) {
                    a_gam[i].x = fmaf(ghv.x, xhi.x, a_gam[i].x);
                    a_gam[i].y = fmaf(ghv.y, xhi.y, a_gam[i].y);
                    a_bet[i].x += ghv.x;
                    a_bet[i].y += ghv.y;
                }
                float2 gi = __ldg(gamma_sp + idx);
                float ax = ghv.x * gi.x, ay = ghv.y * gi.y;
                s1 += ax + ay;
                s2 += ax * xhi.x + ay * xhi.y;
            }
            #pragma unroll
            for (int o = G >> 1; o > 0; o >>= 1) {
                s1 += __shfl_xor_sync(0xffffffffu, s1, o);
                s2 += __shfl_xor_sync(0xffffffffu, s2, o);
            }
            const float m1 = s1 * invC;
            const float m2 = s2 * invC;
            if (ok) {
                #pragma unroll
                for (int i = 0; i < CPL; ++i) {
                    int idx = i * G + g;
                    float2 xv = bf2_to_f2(__ldg(xp + idx));
                    float2 xhi = make_float2(fmaf(xv.x, rstd, mr), fmaf(xv.y, rstd, mr));
                    float2 ghv = bf2_to_f2(__ldg(ghp + idx));
                    if constexpr (HAS_GM) {
                        float2 gmi = __ldg(gm_sp + (int64_t)b * C2 + idx);
                        ghv.x += gmi.x; ghv.y += gmi.y;
                    }
                    float2 gi = __ldg(gamma_sp + idx);
                    float2 gd = bf2_to_f2(__ldg(gdp + idx));
                    float gx = gd.x + rstd * (ghv.x * gi.x - m1 - xhi.x * m2);
                    float gy = gd.y + rstd * (ghv.y * gi.y - m1 - xhi.y * m2);
                    __nv_bfloat162 gb = f2_to_bf2(make_float2(gx, gy));
                    op[idx] = gb;
                    if constexpr (IS_LNB) {
                        float2 gbf = bf2_to_f2(gb);
                        a_g[i].x += gbf.x;
                        a_g[i].y += gbf.y;
                    }
                }
            }
        }
    }

    extern __shared__ float2 s_red[];
    const int slot = warp * tpw + sub;
    const int nslots = nw * tpw;
    float2* pp = part_ptr + (int64_t)pid * NP * C2;

    #pragma unroll
    for (int r = 0; r < NP; ++r) {
        #pragma unroll
        for (int i = 0; i < CPL; ++i) {
            float2 val = (r == 0) ? a_gam[i] : ((r == 1) ? a_bet[i] : (IS_LNB ? a_g[i] : make_float2(0.f, 0.f)));
            s_red[slot * C2 + i * G + g] = val;
        }
        __syncthreads();
        for (int c2 = tid; c2 < C2; c2 += blockDim.x) {
            float2 s = make_float2(0.f, 0.f);
            for (int sl = 0; sl < nslots; ++sl) {
                float2 v = s_red[sl * C2 + c2];
                s.x += v.x; s.y += v.y;
            }
            pp[r * C2 + c2] = s;
        }
        if (r + 1 < NP) __syncthreads();
    }
}

// Fast 2D warp-parallel LN backward finalizer (16 warps/CTA cooperatively reduce g_gam/g_bet!)
__global__ void lnb_finalize_k(
    const float* __restrict__ part,
    float* __restrict__ g_gam,
    float* __restrict__ g_bet,
    float* __restrict__ sG,
    int B, int CH, int C, int NP
) {
    __shared__ float sm[16][32];
    const int tx = threadIdx.x;   // 0..31
    const int ty = threadIdx.y;   // 0..15
    const int c = blockIdx.x * 32 + tx;
    const int job = blockIdx.y;
    if (job < 2) {
        const int total = B * CH;
        float s = 0.f;
        if (c < C) {
            for (int i = ty; i < total; i += 16) s += __ldg(part + ((int64_t)i * NP + job) * C + c);
        }
        sm[ty][tx] = s;
        __syncthreads();
        if (ty == 0 && c < C) {
            float acc = 0.f;
            #pragma unroll
            for (int k = 0; k < 16; ++k) acc += sm[k][tx];
            if (job == 0) g_gam[c] = acc;
            else          g_bet[c] = acc;
        }
    } else if (sG != nullptr && c < C) {
        const int b = (job - 2) * 16 + ty;
        if (b < B) {
            float s = 0.f;
            const int base = b * CH;
            for (int ch = 0; ch < CH; ++ch) s += __ldg(part + ((int64_t)(base + ch) * NP + 2) * C + c);
            sG[(int64_t)b * C + c] = s;
        }
    }
}

__global__ void part_sum_b_k(const float* __restrict__ part, float* __restrict__ out, int B, int CH, int C) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (c >= C || b >= B) return;
    float s = 0.f;
    const int base = b * CH;
    for (int ch = 0; ch < CH; ++ch) s += __ldg(part + (int64_t)(base + ch) * C + c);
    out[(int64_t)b * C + c] = s;
}

// ============================================================================
// 5. FOLD2_CUDA & 6. W2_CHAIN_BWD_CUDA
// ============================================================================
__global__ void fold2_k(
    const float* __restrict__ W2,
    const float* __restrict__ ls2,
    const float* __restrict__ bf2,
    __nv_bfloat16* __restrict__ W2f,
    __nv_bfloat16* __restrict__ W2t,
    float* __restrict__ b2f,
    int C, int M
) {
    __shared__ __nv_bfloat16 tile[32][33];
    const int c0 = blockIdx.y * 32;
    const int m0 = blockIdx.x * 32;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;

    if (blockIdx.x == 0 && ty == 0) {
        int c = c0 + tx;
        if (c < C) b2f[c] = __ldg(ls2 + c) * __ldg(bf2 + c);
    }
    #pragma unroll
    for (int dy = 0; dy < 32; dy += 8) {
        int c = c0 + ty + dy;
        int m = m0 + tx;
        if (c < C && m < M) {
            __nv_bfloat16 v = __float2bfloat16_rn(__ldg(ls2 + c) * __ldg(W2 + (int64_t)c * M + m));
            W2f[(int64_t)c * M + m] = v;
            tile[ty + dy][tx] = v;
        }
    }
    __syncthreads();
    #pragma unroll
    for (int dy = 0; dy < 32; dy += 8) {
        int m = m0 + ty + dy;
        int c = c0 + tx;
        if (m < M && c < C) {
            W2t[(int64_t)m * C + c] = tile[tx][ty + dy];
        }
    }
}

template <bool HAS_R>
__global__ void w2_chain_bwd_k(
    const float* __restrict__ gW2f,
    const float* __restrict__ W2,
    const float* __restrict__ ls2,
    const float* __restrict__ bf2,
    const float* __restrict__ sG,
    const float* __restrict__ r2,
    float* __restrict__ g_W2,
    float* __restrict__ g_ls2,
    float* __restrict__ g_bf2,
    int B, int C, int M
) {
    const int c = blockIdx.x;
    const int tid = threadIdx.x;
    const float ls = __ldg(ls2 + c);

    float gb_p = 0.f;
    for (int b = tid; b < B; b += 256) {
        float v = __ldg(sG + (int64_t)b * C + c);
        if constexpr (HAS_R) v *= __ldg(r2 + b);
        gb_p += v;
    }

    float dot_p = 0.f;
    const int64_t row = (int64_t)c * M;
    for (int m = tid; m < M; m += 256) {
        float gw = __ldg(gW2f + row + m);
        float w = __ldg(W2 + row + m);
        g_W2[row + m] = ls * gw;
        dot_p = fmaf(w, gw, dot_p);
    }

    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        gb_p  += __shfl_xor_sync(0xffffffffu, gb_p, o);
        dot_p += __shfl_xor_sync(0xffffffffu, dot_p, o);
    }
    __shared__ float s_gb[8], s_dot[8];
    const int warp = tid >> 5, lane = tid & 31;
    if (lane == 0) { s_gb[warp] = gb_p; s_dot[warp] = dot_p; }
    __syncthreads();
    if (tid == 0) {
        float gb = 0.f, dot = 0.f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) { gb += s_gb[w]; dot += s_dot[w]; }
        g_ls2[c] = fmaf(__ldg(bf2 + c), gb, dot);
        g_bf2[c] = ls * gb;
    }
}

// ============================================================================
// 7. FILM_INFER_CUDA & 8. FILM PRE/POST FUSED EPILOGUES
// ============================================================================
template <bool HAS_G1>
__global__ void film_1l_mc_k(
    const float* __restrict__ gsum,
    const float* __restrict__ g1,
    const float* __restrict__ b1,
    const float* __restrict__ Wg1,
    const float* __restrict__ bg1,
    const float* __restrict__ Wg2,
    const float* __restrict__ bg2,
    const float* __restrict__ ls1,
    const float* __restrict__ cb,
    float* __restrict__ out_av,
    float* __restrict__ out_bv,
    float inv_hw, int C, int R, int CPB
) {
    extern __shared__ float smem[];
    float* s_g = smem;
    float* s_s = smem + C;

    const int kc = blockIdx.x;
    const int b = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nw = blockDim.x >> 5;

    for (int c = tid; c < C; c += blockDim.x) {
        float g = __ldg(gsum + (int64_t)b * C + c) * inv_hw;
        if constexpr (HAS_G1) g = fmaf(g, __ldg(g1 + c), __ldg(b1 + c));
        s_g[c] = g;
    }
    __syncthreads();

    const int C2 = C >> 1;
    const float2* s_g2 = reinterpret_cast<const float2*>(s_g);
    for (int r = warp; r < R; r += nw) {
        const float2* wr2 = reinterpret_cast<const float2*>(Wg1 + (int64_t)r * C);
        float acc = 0.f;
        for (int c2 = lane; c2 < C2; c2 += 32) {
            float2 wv = __ldg(wr2 + c2);
            float2 gv = s_g2[c2];
            acc = fmaf(wv.x, gv.x, fmaf(wv.y, gv.y, acc));
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
        if (lane == 0) s_s[r] = fast_silu(acc + __ldg(bg1 + r));
    }
    __syncthreads();

    const int c_start = kc * CPB;
    const int c_end = min(C, c_start + CPB);
    const int sub_c = tid >> 3;
    const int lane8 = tid & 7;
    const int ngrp = blockDim.x >> 3;
    for (int c = c_start + sub_c; c < c_end; c += ngrp) {
        const float* wa = Wg2 + (int64_t)c * R;
        const float* wb = Wg2 + (int64_t)(c + C) * R;
        float ma = 0.f, mb = 0.f;
        for (int r = lane8; r < R; r += 8) {
            float sv = s_s[r];
            ma = fmaf(__ldg(wa + r), sv, ma);
            mb = fmaf(__ldg(wb + r), sv, mb);
        }
        ma += __shfl_xor_sync(0xffffffffu, ma, 4);
        ma += __shfl_xor_sync(0xffffffffu, ma, 2);
        ma += __shfl_xor_sync(0xffffffffu, ma, 1);
        mb += __shfl_xor_sync(0xffffffffu, mb, 4);
        mb += __shfl_xor_sync(0xffffffffu, mb, 2);
        mb += __shfl_xor_sync(0xffffffffu, mb, 1);
        if (lane8 == 0) {
            ma += __ldg(bg2 + c);
            mb += __ldg(bg2 + C + c);
            float ls = __ldg(ls1 + c);
            float fl = 1.0f + ma;
            out_av[(int64_t)b * C + c] = ls * fl;
            out_bv[(int64_t)b * C + c] = ls * fmaf(fl, __ldg(cb + c), mb);
        }
    }
}

template <int MODE>
__global__ void film_pre_k(
    const float* __restrict__ src,
    const float* __restrict__ g1,
    const float* __restrict__ b1,
    float* __restrict__ out_g,
    int B, int C, float inv_hw, float hwf
) {
    const int64_t total = (int64_t)B * C;
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int c = (int)(idx % C);
    float v = __ldg(src + idx);
    if constexpr (MODE == 0) {
        out_g[idx] = v * inv_hw;
    } else if constexpr (MODE == 1) {
        out_g[idx] = fmaf(v * inv_hw, __ldg(g1 + c), __ldg(b1 + c));
    } else {
        out_g[idx] = fmaf(v, __ldg(g1 + c), hwf * __ldg(b1 + c)) * inv_hw;
    }
}

template <bool TRAIN, bool HAS_R>
__global__ void film_post_k(
    const float* __restrict__ mod,
    const float* __restrict__ ls1,
    const float* __restrict__ cb,
    const float* __restrict__ b1,
    const float* __restrict__ w,
    const float* __restrict__ r1,
    float* __restrict__ out_av,
    float* __restrict__ out_bv,
    int B, int C
) {
    const int64_t total = (int64_t)B * C;
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int b = (int)(idx / C);
    const int c = (int)(idx - (int64_t)b * C);
    const int64_t moff = (int64_t)b * 2 * C + c;
    float ma = __ldg(mod + moff);
    float mb = __ldg(mod + moff + C);
    float cbv;
    if constexpr (TRAIN) {
        float ws = 0.f;
        #pragma unroll
        for (int k = 0; k < 9; ++k) ws += __ldg(w + (int64_t)k * C + c);
        cbv = __ldg(b1 + c) * ws;
    } else {
        cbv = __ldg(cb + c);
    }
    float ls = __ldg(ls1 + c);
    float fl = 1.0f + ma;
    float av = ls * fl;
    float bv = ls * fmaf(fl, cbv, mb);
    if constexpr (HAS_R) {
        float rv = __ldg(r1 + b);
        av *= rv;
        bv *= rv;
    }
    out_av[idx] = av;
    out_bv[idx] = bv;
}

// ============================================================================
// Width Dispatcher Macro (all Jenith Vision V3.4 widths across w96/w128/w176/w256/w320/w384)
// ============================================================================
#define DISPATCH_ALL_C(C_VAR, FN) \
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
        case 2560: FN(std::integral_constant<int, 2560>{}); break; \
        case 3072: FN(std::integral_constant<int, 3072>{}); break; \
        default: TORCH_CHECK(false, "Unsupported width C=", C_VAR); \
    }

// ============================================================================
// Host Wrappers
// ============================================================================

std::vector<torch::Tensor> embed_fwd_infer_cuda(
    torch::Tensor y, torch::Tensor bias, torch::Tensor ge, torch::Tensor be,
    torch::Tensor pos, torch::Tensor g1, torch::Tensor b1, double eps_e, double eps_1
) {
    const int B = y.size(0), H = y.size(1), W = y.size(2), C = y.size(3);
    const int HW = H * W;
    const int64_t NTOK = (int64_t)B * HW;
    auto stream = at::cuda::getCurrentCUDAStream();
    const int sms2 = get_num_sms() * 2;

    int CH;
    if (B >= sms2 || (B <= 16 && HW <= 256)) {
        CH = 1;
    } else {
        int max_ch = std::max(1, HW / 32);
        CH = std::max(1, std::min(max_ch, (sms2 + B - 1) / B));
    }
    int TPC = (HW + CH - 1) / CH;
    CH = (HW + TPC - 1) / TPC;

    auto x = torch::empty_like(y);
    auto st1 = torch::empty({2, NTOK}, torch::TensorOptions().dtype(torch::kFloat32).device(y.device()));
    auto part = torch::empty({B * CH, C}, torch::TensorOptions().dtype(torch::kFloat32).device(y.device()));

    auto launch = [&](auto c_tag) {
        constexpr int CV = decltype(c_tag)::value;
        constexpr int G = subgroup_g<CV>();
        constexpr int tpw = 32 / G;
        int nw = (CV >= 1408) ? 4 : ((CH == 1 && B <= 16 && CV <= 192) ? 16 : 8);
        while (nw > 2 && nw * tpw * (CV / 2) * (int)sizeof(float2) > 48000) nw >>= 1;
        const int smem = nw * tpw * (CV / 2) * (int)sizeof(float2);
        embed_fwd_infer_k<CV><<<B * CH, nw * 32, smem, stream>>>(
            reinterpret_cast<const __nv_bfloat162*>(y.data_ptr<at::BFloat16>()),
            reinterpret_cast<const float2*>(bias.data_ptr<float>()),
            reinterpret_cast<const float2*>(ge.data_ptr<float>()),
            reinterpret_cast<const float2*>(be.data_ptr<float>()),
            reinterpret_cast<const float2*>(pos.data_ptr<float>()),
            reinterpret_cast<const float2*>(g1.data_ptr<float>()),
            reinterpret_cast<const float2*>(b1.data_ptr<float>()),
            reinterpret_cast<__nv_bfloat162*>(x.data_ptr<at::BFloat16>()),
            st1.data_ptr<float>(),
            reinterpret_cast<float2*>(part.data_ptr<float>()),
            HW, TPC, CH, NTOK, (float)eps_e, (float)eps_1
        );
    };
    DISPATCH_ALL_C(C, launch);

    if (CH == 1) return {x, st1, part};
    auto gsum = torch::empty({B, C}, torch::TensorOptions().dtype(torch::kFloat32).device(y.device()));
    dim3 fg((C + 127) / 128, B);
    part_sum_b_k<<<fg, 128, 0, stream>>>(part.data_ptr<float>(), gsum.data_ptr<float>(), B, CH, C);
    return {x, st1, gsum};
}

torch::Tensor merge_fwd_cuda(torch::Tensor x, torch::Tensor mpos) {
    const int B = x.size(0), H = x.size(1), W = x.size(2), C = x.size(3);
    const int H2 = H / 2, W2 = W / 2;
    const int64_t total_coarse = (int64_t)B * H2 * W2;
    auto out = torch::empty({B, H2, W2, 4 * C}, x.options());
    auto stream = at::cuda::getCurrentCUDAStream();

    auto launch = [&](auto c_tag) {
        constexpr int CV = decltype(c_tag)::value;
        constexpr int NW = (CV <= 512) ? 8 : ((CV <= 1024) ? 4 : 2);
        const int blocks = (int)((total_coarse + NW - 1) / NW);
        merge_fwd_k<CV, NW><<<blocks, NW * 32, 0, stream>>>(
            reinterpret_cast<const uint4*>(x.data_ptr<at::BFloat16>()), mpos.data_ptr<float>(),
            reinterpret_cast<uint4*>(out.data_ptr<at::BFloat16>()), H2, W2, total_coarse);
    };
    switch (C) {
        case 96:   launch(std::integral_constant<int, 96>{}); break;
        case 128:  launch(std::integral_constant<int, 128>{}); break;
        case 176:  launch(std::integral_constant<int, 176>{}); break;
        case 192:  launch(std::integral_constant<int, 192>{}); break;
        case 256:  launch(std::integral_constant<int, 256>{}); break;
        case 320:  launch(std::integral_constant<int, 320>{}); break;
        case 352:  launch(std::integral_constant<int, 352>{}); break;
        case 384:  launch(std::integral_constant<int, 384>{}); break;
        case 512:  launch(std::integral_constant<int, 512>{}); break;
        case 640:  launch(std::integral_constant<int, 640>{}); break;
        case 704:  launch(std::integral_constant<int, 704>{}); break;
        case 768:  launch(std::integral_constant<int, 768>{}); break;
        case 1024: launch(std::integral_constant<int, 1024>{}); break;
        case 1280: launch(std::integral_constant<int, 1280>{}); break;
        case 1536: launch(std::integral_constant<int, 1536>{}); break;
        default: TORCH_CHECK(false, "merge_fwd_cuda unsupported C=", C);
    }
    return out;
}

std::vector<torch::Tensor> rsx_cuda(torch::Tensor x, double eps) {
    const int B = x.size(0), H = x.size(1), W = x.size(2), C = x.size(3);
    const int HW = H * W;
    const int64_t NTOK = (int64_t)B * HW;
    auto stream = at::cuda::getCurrentCUDAStream();
    const int sms2 = get_num_sms() * 2;

    int CH;
    if (B >= sms2 || (B <= 16 && HW <= 256)) {
        CH = 1;
    } else {
        int max_ch = std::max(1, HW / 32);
        CH = std::max(1, std::min(max_ch, (sms2 + B - 1) / B));
    }
    int TPC = (HW + CH - 1) / CH;
    CH = (HW + TPC - 1) / TPC;

    auto st = torch::empty({2, NTOK}, torch::TensorOptions().dtype(torch::kFloat32).device(x.device()));
    auto part = torch::empty({B * CH, C}, torch::TensorOptions().dtype(torch::kFloat32).device(x.device()));

    auto launch = [&](auto c_tag) {
        constexpr int CV = decltype(c_tag)::value;
        constexpr int G = subgroup_g<CV>();
        constexpr int tpw = 32 / G;
        int nw = (CV >= 1408) ? 4 : 8;
        if (CH == 1 && B <= 16 && CV <= 768) {
            nw = (CV == 96 || CV == 176 || CV == 352 || CV == 768) ? 16 : 32;
        }
        while (nw > 2 && nw * tpw * (CV / 2) * (int)sizeof(float2) > 48000) nw >>= 1;
        const int smem = nw * tpw * (CV / 2) * (int)sizeof(float2);
        rsx_k<CV><<<B * CH, nw * 32, smem, stream>>>(
            reinterpret_cast<const __nv_bfloat162*>(x.data_ptr<at::BFloat16>()),
            st.data_ptr<float>(), reinterpret_cast<float2*>(part.data_ptr<float>()),
            HW, TPC, CH, NTOK, (float)eps);
    };
    DISPATCH_ALL_C(C, launch);

    if (CH == 1) return {st, part};
    auto gh = torch::empty({B, C}, torch::TensorOptions().dtype(torch::kFloat32).device(x.device()));
    dim3 fg((C + 127) / 128, B);
    part_sum_b_k<<<fg, 128, 0, stream>>>(part.data_ptr<float>(), gh.data_ptr<float>(), B, CH, C);
    return {st, gh};
}

std::vector<torch::Tensor> lnb_cuda(
    torch::Tensor Gd, torch::Tensor gh, torch::Tensor x, torch::Tensor st, torch::Tensor gamma,
    c10::optional<torch::Tensor> gm_opt, bool is_lnb
) {
    const int B = x.size(0), H = x.size(1), W = x.size(2), C = x.size(3);
    const int HW = H * W;
    const int64_t NTOK = (int64_t)B * HW;
    const bool has_gm = gm_opt.has_value() && gm_opt->defined();
    const int NP = is_lnb ? 3 : 2;
    auto stream = at::cuda::getCurrentCUDAStream();
    const int sms = get_num_sms();

    int CH;
    if (B >= sms * 2) {
        CH = (HW >= 784) ? 2 : 1;
    } else if (B >= sms) {
        CH = (HW >= 196) ? 2 : 1;
    } else {
        CH = std::max(1, std::min(HW / 32 > 0 ? HW / 32 : 1, (sms * 2 + B - 1) / B));
    }
    int TPC = (HW + CH - 1) / CH;
    CH = (HW + TPC - 1) / TPC;

    auto Gout = torch::empty_like(x);
    auto part = torch::empty({B * CH, NP, C}, torch::TensorOptions().dtype(torch::kFloat32).device(x.device()));
    auto g_gam = torch::empty({C}, torch::TensorOptions().dtype(torch::kFloat32).device(x.device()));
    auto g_bet = torch::empty({C}, torch::TensorOptions().dtype(torch::kFloat32).device(x.device()));
    torch::Tensor sG = is_lnb ? torch::empty({B, C}, torch::TensorOptions().dtype(torch::kFloat32).device(x.device()))
                              : torch::empty({0}, torch::TensorOptions().dtype(torch::kFloat32).device(x.device()));

    auto launch = [&](auto c_tag, auto lnb_tag, auto gm_tag) {
        constexpr int CV = decltype(c_tag)::value;
        constexpr bool IL = decltype(lnb_tag)::value;
        constexpr bool HG = decltype(gm_tag)::value;
        constexpr int G = subgroup_g<CV>();
        constexpr int tpw = 32 / G;
        int nw = (CV >= 1408) ? 4 : 8;
        while (nw > 2 && nw * tpw * (CV / 2) * (int)sizeof(float2) > 48000) nw >>= 1;
        const int smem = nw * tpw * (CV / 2) * (int)sizeof(float2);
        lnb_unified_k<CV, IL, HG><<<B * CH, nw * 32, smem, stream>>>(
            reinterpret_cast<const __nv_bfloat162*>(Gd.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat162*>(gh.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat162*>(x.data_ptr<at::BFloat16>()),
            st.data_ptr<float>(),
            reinterpret_cast<const float2*>(gamma.data_ptr<float>()),
            HG ? reinterpret_cast<const float2*>(gm_opt->data_ptr<float>()) : nullptr,
            reinterpret_cast<__nv_bfloat162*>(Gout.data_ptr<at::BFloat16>()),
            reinterpret_cast<float2*>(part.data_ptr<float>()),
            HW, TPC, CH, NTOK
        );
    };

    auto disp = [&](auto c_tag) {
        if (is_lnb) {
            if (has_gm) launch(c_tag, std::true_type{}, std::true_type{});
            else        launch(c_tag, std::true_type{}, std::false_type{});
        } else {
            launch(c_tag, std::false_type{}, std::false_type{});
        }
    };
    DISPATCH_ALL_C(C, disp);

    dim3 fg((C + 31) / 32, 2 + (is_lnb ? ((B + 15) / 16) : 0));
    dim3 fblk(32, 16);
    lnb_finalize_k<<<fg, fblk, 0, stream>>>(
        part.data_ptr<float>(), g_gam.data_ptr<float>(), g_bet.data_ptr<float>(),
        is_lnb ? sG.data_ptr<float>() : nullptr, B, CH, C, NP);

    if (is_lnb) return {Gout, g_gam, g_bet, sG};
    return {Gout, g_gam, g_bet};
}

std::vector<torch::Tensor> fold2_cuda(torch::Tensor W2, torch::Tensor ls2, torch::Tensor bf2) {
    const int C = W2.size(0), M = W2.size(1);
    auto opts_bf = torch::TensorOptions().dtype(torch::kBFloat16).device(W2.device());
    auto opts_f  = torch::TensorOptions().dtype(torch::kFloat32).device(W2.device());
    auto W2f = torch::empty({C, M}, opts_bf);
    auto W2t = torch::empty({M, C}, opts_bf);
    auto b2f = torch::empty({C}, opts_f);
    dim3 grid((M + 31) / 32, (C + 31) / 32);
    dim3 blk(32, 8);
    fold2_k<<<grid, blk, 0, at::cuda::getCurrentCUDAStream()>>>(
        W2.data_ptr<float>(), ls2.data_ptr<float>(), bf2.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(W2f.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(W2t.data_ptr<at::BFloat16>()),
        b2f.data_ptr<float>(), C, M);
    return {W2f, W2t, b2f};
}

std::vector<torch::Tensor> w2_chain_bwd_cuda(
    torch::Tensor gW2f, torch::Tensor W2, torch::Tensor ls2, torch::Tensor bf2,
    torch::Tensor sG, c10::optional<torch::Tensor> r2_opt
) {
    const int C = W2.size(0), M = W2.size(1), B = sG.size(0);
    auto g_W2 = torch::empty_like(gW2f);
    auto g_ls2 = torch::empty({C}, ls2.options());
    auto g_bf2 = torch::empty({C}, bf2.options());
    auto stream = at::cuda::getCurrentCUDAStream();
    if (r2_opt.has_value() && r2_opt->defined()) {
        w2_chain_bwd_k<true><<<C, 256, 0, stream>>>(
            gW2f.data_ptr<float>(), W2.data_ptr<float>(), ls2.data_ptr<float>(), bf2.data_ptr<float>(),
            sG.data_ptr<float>(), r2_opt->data_ptr<float>(),
            g_W2.data_ptr<float>(), g_ls2.data_ptr<float>(), g_bf2.data_ptr<float>(), B, C, M);
    } else {
        w2_chain_bwd_k<false><<<C, 256, 0, stream>>>(
            gW2f.data_ptr<float>(), W2.data_ptr<float>(), ls2.data_ptr<float>(), bf2.data_ptr<float>(),
            sG.data_ptr<float>(), nullptr,
            g_W2.data_ptr<float>(), g_ls2.data_ptr<float>(), g_bf2.data_ptr<float>(), B, C, M);
    }
    return {g_W2, g_ls2, g_bf2};
}

std::vector<torch::Tensor> film_infer_cuda(
    torch::Tensor gsum, double inv_hw, c10::optional<torch::Tensor> g1_opt, c10::optional<torch::Tensor> b1_opt,
    torch::Tensor Wg1, torch::Tensor bg1, torch::Tensor Wg2, torch::Tensor bg2,
    torch::Tensor ls1, torch::Tensor cb
) {
    const int B = gsum.size(0), C = gsum.size(1), R = Wg1.size(0);
    auto av = torch::empty({B, C}, gsum.options());
    auto bv = torch::empty({B, C}, gsum.options());
    const int smem = (C + R) * (int)sizeof(float);
    auto stream = at::cuda::getCurrentCUDAStream();
    const bool has_g1 = g1_opt.has_value() && g1_opt->defined();
    int max_k = std::max(1, C / 32);
    int k_cta = std::min(max_k, std::max(1, get_num_sms() / B));
    int cpb = (C + k_cta - 1) / k_cta;
    k_cta = (C + cpb - 1) / cpb;
    dim3 grid(k_cta, B);
    if (has_g1) {
        film_1l_mc_k<true><<<grid, 256, smem, stream>>>(
            gsum.data_ptr<float>(), g1_opt->data_ptr<float>(), b1_opt->data_ptr<float>(),
            Wg1.data_ptr<float>(), bg1.data_ptr<float>(), Wg2.data_ptr<float>(), bg2.data_ptr<float>(),
            ls1.data_ptr<float>(), cb.data_ptr<float>(), av.data_ptr<float>(), bv.data_ptr<float>(),
            (float)inv_hw, C, R, cpb);
    } else {
        film_1l_mc_k<false><<<grid, 256, smem, stream>>>(
            gsum.data_ptr<float>(), nullptr, nullptr,
            Wg1.data_ptr<float>(), bg1.data_ptr<float>(), Wg2.data_ptr<float>(), bg2.data_ptr<float>(),
            ls1.data_ptr<float>(), cb.data_ptr<float>(), av.data_ptr<float>(), bv.data_ptr<float>(),
            (float)inv_hw, C, R, cpb);
    }
    return {av, bv};
}

torch::Tensor film_pre_cuda(
    torch::Tensor src, c10::optional<torch::Tensor> g1_opt, c10::optional<torch::Tensor> b1_opt,
    double inv_hw, double hwf, int64_t mode
) {
    const int B = src.size(0), C = src.size(1);
    auto out = torch::empty_like(src);
    const int64_t total = (int64_t)B * C;
    const int blocks = (int)((total + 255) / 256);
    auto stream = at::cuda::getCurrentCUDAStream();
    if (mode == 0) {
        film_pre_k<0><<<blocks, 256, 0, stream>>>(
            src.data_ptr<float>(), nullptr, nullptr, out.data_ptr<float>(), B, C, (float)inv_hw, (float)hwf);
    } else if (mode == 1) {
        film_pre_k<1><<<blocks, 256, 0, stream>>>(
            src.data_ptr<float>(), g1_opt->data_ptr<float>(), b1_opt->data_ptr<float>(),
            out.data_ptr<float>(), B, C, (float)inv_hw, (float)hwf);
    } else {
        film_pre_k<2><<<blocks, 256, 0, stream>>>(
            src.data_ptr<float>(), g1_opt->data_ptr<float>(), b1_opt->data_ptr<float>(),
            out.data_ptr<float>(), B, C, (float)inv_hw, (float)hwf);
    }
    return out;
}

std::vector<torch::Tensor> film_post_infer_cuda(
    torch::Tensor mod, torch::Tensor ls1, torch::Tensor cb
) {
    const int B = mod.size(0), C = ls1.size(0);
    auto av = torch::empty({B, C}, mod.options());
    auto bv = torch::empty({B, C}, mod.options());
    const int64_t total = (int64_t)B * C;
    const int blocks = (int)((total + 255) / 256);
    film_post_k<false, false><<<blocks, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        mod.data_ptr<float>(), ls1.data_ptr<float>(), cb.data_ptr<float>(),
        nullptr, nullptr, nullptr, av.data_ptr<float>(), bv.data_ptr<float>(), B, C);
    return {av, bv};
}

std::vector<torch::Tensor> film_post_train_cuda(
    torch::Tensor mod, torch::Tensor ls1, torch::Tensor b1, torch::Tensor w,
    c10::optional<torch::Tensor> r1_opt
) {
    const int B = mod.size(0), C = ls1.size(0);
    auto av = torch::empty({B, C}, mod.options());
    auto bv = torch::empty({B, C}, mod.options());
    const int64_t total = (int64_t)B * C;
    const int blocks = (int)((total + 255) / 256);
    auto stream = at::cuda::getCurrentCUDAStream();
    if (r1_opt.has_value() && r1_opt->defined()) {
        film_post_k<true, true><<<blocks, 256, 0, stream>>>(
            mod.data_ptr<float>(), ls1.data_ptr<float>(), nullptr,
            b1.data_ptr<float>(), w.data_ptr<float>(), r1_opt->data_ptr<float>(),
            av.data_ptr<float>(), bv.data_ptr<float>(), B, C);
    } else {
        film_post_k<true, false><<<blocks, 256, 0, stream>>>(
            mod.data_ptr<float>(), ls1.data_ptr<float>(), nullptr,
            b1.data_ptr<float>(), w.data_ptr<float>(), nullptr,
            av.data_ptr<float>(), bv.data_ptr<float>(), B, C);
    }
    return {av, bv};
}

} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("embed_fwd_infer_cuda", &embed_fwd_infer_cuda, "Inference embed_fwd without dead h1/st_embed");
    m.def("merge_fwd_cuda", &merge_fwd_cuda, "Coalesced uint4 SMEM-interleaved merge_fwd");
    m.def("rsx_cuda", &rsx_cuda, "Exact-width RSX");
    m.def("lnb_cuda", &lnb_cuda, "Exact-width LN backward (lnb & ln_bwd)");
    m.def("fold2_cuda", &fold2_cuda, "Fused fold2 (W2f, W2t, b2f in 1 launch)");
    m.def("w2_chain_bwd_cuda", &w2_chain_bwd_cuda, "Fused W2/ls2/bf2 backward chain rule in 1 launch");
    m.def("film_infer_cuda", &film_infer_cuda, "Multi-CTA single-launch FiLM MLP for small-batch latency");
    m.def("film_pre_cuda", &film_pre_cuda, "Fused FiLM gmean pre-op");
    m.def("film_post_infer_cuda", &film_post_infer_cuda, "Fused FiLM av/bv post-op (infer)");
    m.def("film_post_train_cuda", &film_post_train_cuda, "Fused FiLM av/bv post-op (train)");
}
