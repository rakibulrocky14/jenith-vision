// Pure CUDA sm_90a & sm_100a Tensor-Core (mma.sync.m16n8k16 + ldmatrix.x4) FlashFFN v4
// for Jenith Vision V3.4 Stage 0/1 Inference:
//   * w96  S0 (C=96,  M=144): ALL 3 weights pinned in SMEM (115.7 KB -> 2 CTAs/SM = 16 warps/SM!)
//   * w128 S0 (C=128, M=192): ALL 3 weights pinned in SMEM (188.4 KB -> 1 CTA/SM, 0 weight reloads!)
//   * w96  S1 (C=192, M=288): 12 warps (384 thr, BM=192), streams 16-col weight chunks from L2!
//
// Fuses: f1x (folded LN2 + fc1 gate/val + SwiGLU) + f2x (fc2 + residual + bias) [+ optional rsx]!
// Direct register-to-register SwiGLU -> W2 MMA (ZERO SMEM/HBM round-trip for v!).

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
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

__device__ __forceinline__ uint32_t smem_u32addr(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr
) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr)
    );
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ uint32_t pack_bf2(float x, float y) {
    __nv_bfloat162 v = __float22bfloat162_rn(make_float2(x, y));
    return *reinterpret_cast<uint32_t*>(&v);
}

__device__ __forceinline__ float fast_silu(float x) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(1.0f + __expf(-x)));
    return x * r;
}

// ============================================================================
// 1. STAGE 0 w96 (C=96, M=144) — ALL 3 weights pinned in SMEM, 2 CTAs/SM!
// ============================================================================
template <bool FUSE_RSX>
__global__ void __launch_bounds__(256, 2) flash_ffn_s1_infer_k(
    const uint4* __restrict__ x1_v,
    const uint4* __restrict__ W1g_v,
    const uint4* __restrict__ W1v_v,
    const uint4* __restrict__ W2f_v,
    const float* __restrict__ s1,
    const float* __restrict__ bf1,
    const float* __restrict__ st1,
    const float* __restrict__ b2,
    uint4* __restrict__ out_v,
    float* __restrict__ st_next,
    float* __restrict__ wpart,
    float* __restrict__ part,
    int64_t N, int HW, int TPC, int CH, float eps_next
) {
    constexpr int C = 96, C2 = 48, C4 = 12, M = 144, M4 = 18;
    constexpr int S_C2 = 52, S_C4 = 13, S_M2 = 76, S_M4 = 19, BM = 128;

    extern __shared__ uint32_t smem[];
    uint32_t* s_W1g = smem;
    uint32_t* s_W1v = s_W1g + M * S_C2;
    uint32_t* s_W2f = s_W1v + M * S_C2;
    uint32_t* s_x   = s_W2f + C * S_M2;
    float*    s_gh  = reinterpret_cast<float*>(s_x + BM * S_C2);

    uint4* s_W1g_v = reinterpret_cast<uint4*>(s_W1g);
    uint4* s_W1v_v = reinterpret_cast<uint4*>(s_W1v);
    uint4* s_W2f_v = reinterpret_cast<uint4*>(s_W2f);
    uint4* s_x_v   = reinterpret_cast<uint4*>(s_x);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gID = lane >> 2;
    const int t4  = lane & 3;
    const int r_ld = lane & 15;
    const int c_ld = (lane >> 4) * 4;

    const int pid = blockIdx.x;
    const int b = pid / CH;
    const int ch = pid - b * CH;
    const int t_start = ch * TPC;
    const int t_end = min(HW, t_start + TPC);
    if (t_start >= t_end) return;

    for (int i = tid; i < M * C4; i += 256) {
        int r = i / C4;
        int c = i - r * C4;
        s_W1g_v[r * S_C4 + c] = __ldg(W1g_v + i);
        s_W1v_v[r * S_C4 + c] = __ldg(W1v_v + i);
    }
    for (int i = tid; i < C * M4; i += 256) {
        int r = i / M4;
        int c = i - r * M4;
        s_W2f_v[r * S_M4 + c] = __ldg(W2f_v + i);
    }
    __syncthreads();

    const int64_t img_base = (int64_t)b * HW;
    const int row_base_w = warp * 16;

    for (int t0 = t_start; t0 < t_end; t0 += BM) {
        const int r_w0 = t0 + row_base_w;

        #pragma unroll
        for (int idx = lane; idx < 16 * C4; idx += 32) {
            int r_loc = idx / C4;
            int c4 = idx - r_loc * C4;
            int tok = r_w0 + r_loc;
            s_x_v[(row_base_w + r_loc) * S_C4 + c4] =
                (tok < t_end) ? __ldg(x1_v + (img_base + tok) * C4 + c4) : make_uint4(0, 0, 0, 0);
        }
        __syncwarp();

        int tok0 = r_w0 + gID;
        int tok1 = r_w0 + gID + 8;
        float mu0 = (tok0 < t_end) ? __ldg(st1 + img_base + tok0) : 0.f;
        float rs0 = (tok0 < t_end) ? __ldg(st1 + N + img_base + tok0) : 0.f;
        float mu1 = (tok1 < t_end) ? __ldg(st1 + img_base + tok1) : 0.f;
        float rs1 = (tok1 < t_end) ? __ldg(st1 + N + img_base + tok1) : 0.f;

        float out_acc[12][4];
        #pragma unroll
        for (int n = 0; n < 12; ++n) {
            out_acc[n][0] = 0.f; out_acc[n][1] = 0.f; out_acc[n][2] = 0.f; out_acc[n][3] = 0.f;
        }

        #pragma unroll 1
        for (int m0 = 0; m0 < M; m0 += 16) {
            float gL0 = 0.f, gL1 = 0.f, gL2 = 0.f, gL3 = 0.f;
            float gR0 = 0.f, gR1 = 0.f, gR2 = 0.f, gR3 = 0.f;
            float vL0 = 0.f, vL1 = 0.f, vL2 = 0.f, vL3 = 0.f;
            float vR0 = 0.f, vR1 = 0.f, vR2 = 0.f, vR3 = 0.f;

            #pragma unroll 2
            for (int k2 = 0; k2 < C2; k2 += 8) {
                uint32_t a0, a1, a2, a3, bL0, bR0, bL1, bR1;
                ldmatrix_x4(a0, a1, a2, a3, smem_u32addr(&s_x[(row_base_w + r_ld) * S_C2 + k2 + c_ld]));
                ldmatrix_x4(bL0, bR0, bL1, bR1, smem_u32addr(&s_W1g[(m0 + r_ld) * S_C2 + k2 + c_ld]));
                mma_m16n8k16_bf16(gL0, gL1, gL2, gL3, a0, a1, a2, a3, bL0, bL1);
                mma_m16n8k16_bf16(gR0, gR1, gR2, gR3, a0, a1, a2, a3, bR0, bR1);

                ldmatrix_x4(bL0, bR0, bL1, bR1, smem_u32addr(&s_W1v[(m0 + r_ld) * S_C2 + k2 + c_ld]));
                mma_m16n8k16_bf16(vL0, vL1, vL2, vL3, a0, a1, a2, a3, bL0, bL1);
                mma_m16n8k16_bf16(vR0, vR1, vR2, vR3, a0, a1, a2, a3, bR0, bR1);
            }

            int colL0 = m0 + 2 * t4, colL1 = colL0 + 1;
            int colR0 = m0 + 8 + 2 * t4, colR1 = colR0 + 1;

            float sAL0 = __ldg(s1 + colL0), sAL1 = __ldg(s1 + colL1);
            float sBL0 = __ldg(s1 + M + colL0), sBL1 = __ldg(s1 + M + colL1);
            float bAL0 = __ldg(bf1 + colL0), bAL1 = __ldg(bf1 + colL1);
            float bBL0 = __ldg(bf1 + M + colL0), bBL1 = __ldg(bf1 + M + colL1);

            uint32_t va0 = pack_bf2(
                fast_silu(rs0 * (gL0 - mu0 * sAL0) + bAL0) * (rs0 * (vL0 - mu0 * sBL0) + bBL0),
                fast_silu(rs0 * (gL1 - mu0 * sAL1) + bAL1) * (rs0 * (vL1 - mu0 * sBL1) + bBL1));
            uint32_t va1 = pack_bf2(
                fast_silu(rs1 * (gL2 - mu1 * sAL0) + bAL0) * (rs1 * (vL2 - mu1 * sBL0) + bBL0),
                fast_silu(rs1 * (gL3 - mu1 * sAL1) + bAL1) * (rs1 * (vL3 - mu1 * sBL1) + bBL1));

            float sAR0 = __ldg(s1 + colR0), sAR1 = __ldg(s1 + colR1);
            float sBR0 = __ldg(s1 + M + colR0), sBR1 = __ldg(s1 + M + colR1);
            float bAR0 = __ldg(bf1 + colR0), bAR1 = __ldg(bf1 + colR1);
            float bBR0 = __ldg(bf1 + M + colR0), bBR1 = __ldg(bf1 + M + colR1);

            uint32_t va2 = pack_bf2(
                fast_silu(rs0 * (gR0 - mu0 * sAR0) + bAR0) * (rs0 * (vR0 - mu0 * sBR0) + bBR0),
                fast_silu(rs0 * (gR1 - mu0 * sAR1) + bAR1) * (rs0 * (vR1 - mu0 * sBR1) + bBR1));
            uint32_t va3 = pack_bf2(
                fast_silu(rs1 * (gR2 - mu1 * sAR0) + bAR0) * (rs1 * (vR2 - mu1 * sBR0) + bBR0),
                fast_silu(rs1 * (gR3 - mu1 * sAR1) + bAR1) * (rs1 * (vR3 - mu1 * sBR1) + bBR1));

            int m2 = m0 >> 1;
            #pragma unroll
            for (int p = 0; p < 6; ++p) {
                uint32_t w00, w10, w01, w11;
                ldmatrix_x4(w00, w10, w01, w11, smem_u32addr(&s_W2f[(p * 16 + r_ld) * S_M2 + m2 + c_ld]));
                int n0 = 2 * p, n1 = 2 * p + 1;
                mma_m16n8k16_bf16(out_acc[n0][0], out_acc[n0][1], out_acc[n0][2], out_acc[n0][3], va0, va1, va2, va3, w00, w01);
                mma_m16n8k16_bf16(out_acc[n1][0], out_acc[n1][1], out_acc[n1][2], out_acc[n1][3], va0, va1, va2, va3, w10, w11);
            }
        }

        #pragma unroll
        for (int n = 0; n < 12; ++n) {
            int c2_col = n * 4 + t4;
            int c_col0 = c2_col * 2;
            float b2_0 = __ldg(b2 + c_col0);
            float b2_1 = __ldg(b2 + c_col0 + 1);
            uint32_t u0 = s_x[(row_base_w + gID)     * S_C2 + c2_col];
            uint32_t u1 = s_x[(row_base_w + gID + 8) * S_C2 + c2_col];
            float2 f0 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&u0));
            float2 f1 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&u1));
            s_x[(row_base_w + gID)     * S_C2 + c2_col] = pack_bf2(f0.x + out_acc[n][0] + b2_0, f0.y + out_acc[n][1] + b2_1);
            s_x[(row_base_w + gID + 8) * S_C2 + c2_col] = pack_bf2(f1.x + out_acc[n][2] + b2_0, f1.y + out_acc[n][3] + b2_1);
        }
        __syncwarp();

        #pragma unroll
        for (int idx = lane; idx < 16 * C4; idx += 32) {
            int r_loc = idx / C4;
            int c4 = idx - r_loc * C4;
            int tok = r_w0 + r_loc;
            if (tok < t_end) {
                out_v[(img_base + tok) * C4 + c4] = s_x_v[(row_base_w + r_loc) * S_C4 + c4];
            }
        }

        if constexpr (FUSE_RSX) {
            const int half = lane >> 4;
            const int l16  = lane & 15;
            float g0 = 0.f, g1 = 0.f, g2 = 0.f, g3 = 0.f, g4 = 0.f, g5 = 0.f;
            #pragma unroll 4
            for (int r_loc = 0; r_loc < 16; r_loc += 2) {
                int tok = r_w0 + r_loc + half;
                if (tok < t_end) {
                    const __nv_bfloat162* row_bf2 = reinterpret_cast<const __nv_bfloat162*>(s_x + (row_base_w + r_loc + half) * S_C2);
                    float2 v0 = __bfloat1622float2(row_bf2[l16]);
                    float2 v1 = __bfloat1622float2(row_bf2[l16 + 16]);
                    float2 v2 = __bfloat1622float2(row_bf2[l16 + 32]);
                    float sum = (v0.x + v0.y) + (v1.x + v1.y) + (v2.x + v2.y);
                    #pragma unroll
                    for (int off = 8; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, off);
                    float mean = sum * (1.0f / 96.0f);
                    float d0 = v0.x - mean, d1 = v0.y - mean;
                    float d2 = v1.x - mean, d3 = v1.y - mean;
                    float d4 = v2.x - mean, d5 = v2.y - mean;
                    float vs = d0*d0 + d1*d1 + d2*d2 + d3*d3 + d4*d4 + d5*d5;
                    #pragma unroll
                    for (int off = 8; off > 0; off >>= 1) vs += __shfl_xor_sync(0xffffffff, vs, off);
                    float rstd = rsqrtf(vs * (1.0f / 96.0f) + eps_next);
                    if (l16 == 0) {
                        int64_t row_i = img_base + tok;
                        st_next[row_i] = mean;
                        st_next[N + row_i] = rstd;
                    }
                    g0 += d0 * rstd; g1 += d1 * rstd;
                    g2 += d2 * rstd; g3 += d3 * rstd;
                    g4 += d4 * rstd; g5 += d5 * rstd;
                }
            }
            g0 += __shfl_xor_sync(0xffffffff, g0, 16);
            g1 += __shfl_xor_sync(0xffffffff, g1, 16);
            g2 += __shfl_xor_sync(0xffffffff, g2, 16);
            g3 += __shfl_xor_sync(0xffffffff, g3, 16);
            g4 += __shfl_xor_sync(0xffffffff, g4, 16);
            g5 += __shfl_xor_sync(0xffffffff, g5, 16);
            if (lane < 16) {
                float* wp = wpart + ((int64_t)pid * 8 + warp) * 96;
                if (t0 == t_start) {
                    wp[2 * lane]          = g0; wp[2 * lane + 1]      = g1;
                    wp[32 + 2 * lane]     = g2; wp[32 + 2 * lane + 1] = g3;
                    wp[64 + 2 * lane]     = g4; wp[64 + 2 * lane + 1] = g5;
                } else {
                    wp[2 * lane]          += g0; wp[2 * lane + 1]      += g1;
                    wp[32 + 2 * lane]     += g2; wp[32 + 2 * lane + 1] += g3;
                    wp[64 + 2 * lane]     += g4; wp[64 + 2 * lane + 1] += g5;
                }
            }
        }
    }

    if constexpr (FUSE_RSX) {
        __syncthreads();
        if (tid < 96) {
            float s = 0.f;
            const float* wp = wpart + (int64_t)pid * 8 * 96 + tid;
            #pragma unroll
            for (int w = 0; w < 8; ++w) s += wp[w * 96];
            part[((int64_t)b * CH + ch) * 96 + tid] = s;
        }
    }
}

// ============================================================================
// 2. STAGE 0 w128 (C=128, M=192) — ALL 3 weights pinned in SMEM!
//    S_C2=68 (17 u4), S_M2=100 (25 u4) -> W1g(52.2K) + W1v(52.2K) + W2f(51.2K) + s_x(34.8K) = 190.4 KB!
// ============================================================================
template <bool FUSE_RSX>
__global__ void __launch_bounds__(256, 1) flash_ffn_w128_s0_infer_k(
    const uint4* __restrict__ x1_v,
    const uint4* __restrict__ W1g_v,
    const uint4* __restrict__ W1v_v,
    const uint4* __restrict__ W2f_v,
    const float* __restrict__ s1,
    const float* __restrict__ bf1,
    const float* __restrict__ st1,
    const float* __restrict__ b2,
    uint4* __restrict__ out_v,
    float* __restrict__ st_next,
    float* __restrict__ part,
    int64_t N, int HW, int TPC, int CH, float eps_next
) {
    constexpr int C = 128, C2 = 64, C4 = 16, M = 192, M4 = 24;
    constexpr int S_C2 = 68, S_C4 = 17, S_M2 = 100, S_M4 = 25, BM = 128;

    extern __shared__ uint32_t smem[];
    uint32_t* s_W1g = smem;
    uint32_t* s_W1v = s_W1g + M * S_C2;
    uint32_t* s_W2f = s_W1v + M * S_C2;
    uint32_t* s_x   = s_W2f + C * S_M2;
    float*    s_gh  = reinterpret_cast<float*>(s_x + BM * S_C2);

    uint4* s_W1g_v = reinterpret_cast<uint4*>(s_W1g);
    uint4* s_W1v_v = reinterpret_cast<uint4*>(s_W1v);
    uint4* s_W2f_v = reinterpret_cast<uint4*>(s_W2f);
    uint4* s_x_v   = reinterpret_cast<uint4*>(s_x);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gID = lane >> 2;
    const int t4  = lane & 3;
    const int r_ld = lane & 15;
    const int c_ld = (lane >> 4) * 4;

    const int pid = blockIdx.x;
    const int b = pid / CH;
    const int ch = pid - b * CH;
    const int t_start = ch * TPC;
    const int t_end = min(HW, t_start + TPC);
    if (t_start >= t_end) return;

    for (int i = tid; i < M * C4; i += 256) {
        int r = i >> 4;
        int c = i & 15;
        s_W1g_v[r * S_C4 + c] = __ldg(W1g_v + i);
        s_W1v_v[r * S_C4 + c] = __ldg(W1v_v + i);
    }
    for (int i = tid; i < C * M4; i += 256) {
        int r = i / M4;
        int c = i - r * M4;
        s_W2f_v[r * S_M4 + c] = __ldg(W2f_v + i);
    }
    if constexpr (FUSE_RSX) {
        for (int i = tid; i < 8 * 128; i += 256) s_gh[i] = 0.f;
    }
    __syncthreads();

    const int64_t img_base = (int64_t)b * HW;
    const int row_base_w = warp * 16;

    for (int t0 = t_start; t0 < t_end; t0 += BM) {
        const int r_w0 = t0 + row_base_w;

        #pragma unroll
        for (int idx = lane; idx < 16 * C4; idx += 32) {
            int r_loc = idx >> 4;
            int c4 = idx & 15;
            int tok = r_w0 + r_loc;
            s_x_v[(row_base_w + r_loc) * S_C4 + c4] =
                (tok < t_end) ? __ldg(x1_v + (img_base + tok) * C4 + c4) : make_uint4(0, 0, 0, 0);
        }
        __syncwarp();

        int tok0 = r_w0 + gID;
        int tok1 = r_w0 + gID + 8;
        float mu0 = (tok0 < t_end) ? __ldg(st1 + img_base + tok0) : 0.f;
        float rs0 = (tok0 < t_end) ? __ldg(st1 + N + img_base + tok0) : 0.f;
        float mu1 = (tok1 < t_end) ? __ldg(st1 + img_base + tok1) : 0.f;
        float rs1 = (tok1 < t_end) ? __ldg(st1 + N + img_base + tok1) : 0.f;

        float out_acc[16][4];
        #pragma unroll
        for (int n = 0; n < 16; ++n) {
            out_acc[n][0] = 0.f; out_acc[n][1] = 0.f; out_acc[n][2] = 0.f; out_acc[n][3] = 0.f;
        }

        #pragma unroll 1
        for (int m0 = 0; m0 < M; m0 += 16) {
            float gL0 = 0.f, gL1 = 0.f, gL2 = 0.f, gL3 = 0.f;
            float gR0 = 0.f, gR1 = 0.f, gR2 = 0.f, gR3 = 0.f;
            float vL0 = 0.f, vL1 = 0.f, vL2 = 0.f, vL3 = 0.f;
            float vR0 = 0.f, vR1 = 0.f, vR2 = 0.f, vR3 = 0.f;

            #pragma unroll 2
            for (int k2 = 0; k2 < C2; k2 += 8) {
                uint32_t a0, a1, a2, a3, bL0, bR0, bL1, bR1;
                ldmatrix_x4(a0, a1, a2, a3, smem_u32addr(&s_x[(row_base_w + r_ld) * S_C2 + k2 + c_ld]));
                ldmatrix_x4(bL0, bR0, bL1, bR1, smem_u32addr(&s_W1g[(m0 + r_ld) * S_C2 + k2 + c_ld]));
                mma_m16n8k16_bf16(gL0, gL1, gL2, gL3, a0, a1, a2, a3, bL0, bL1);
                mma_m16n8k16_bf16(gR0, gR1, gR2, gR3, a0, a1, a2, a3, bR0, bR1);

                ldmatrix_x4(bL0, bR0, bL1, bR1, smem_u32addr(&s_W1v[(m0 + r_ld) * S_C2 + k2 + c_ld]));
                mma_m16n8k16_bf16(vL0, vL1, vL2, vL3, a0, a1, a2, a3, bL0, bL1);
                mma_m16n8k16_bf16(vR0, vR1, vR2, vR3, a0, a1, a2, a3, bR0, bR1);
            }

            int colL0 = m0 + 2 * t4, colL1 = colL0 + 1;
            int colR0 = m0 + 8 + 2 * t4, colR1 = colR0 + 1;
            uint32_t va0 = pack_bf2(
                fast_silu(rs0 * (gL0 - mu0 * __ldg(s1 + colL0)) + __ldg(bf1 + colL0)) *
                          (rs0 * (vL0 - mu0 * __ldg(s1 + M + colL0)) + __ldg(bf1 + M + colL0)),
                fast_silu(rs0 * (gL1 - mu0 * __ldg(s1 + colL1)) + __ldg(bf1 + colL1)) *
                          (rs0 * (vL1 - mu0 * __ldg(s1 + M + colL1)) + __ldg(bf1 + M + colL1)));
            uint32_t va1 = pack_bf2(
                fast_silu(rs1 * (gL2 - mu1 * __ldg(s1 + colL0)) + __ldg(bf1 + colL0)) *
                          (rs1 * (vL2 - mu1 * __ldg(s1 + M + colL0)) + __ldg(bf1 + M + colL0)),
                fast_silu(rs1 * (gL3 - mu1 * __ldg(s1 + colL1)) + __ldg(bf1 + colL1)) *
                          (rs1 * (vL3 - mu1 * __ldg(s1 + M + colL1)) + __ldg(bf1 + M + colL1)));
            uint32_t va2 = pack_bf2(
                fast_silu(rs0 * (gR0 - mu0 * __ldg(s1 + colR0)) + __ldg(bf1 + colR0)) *
                          (rs0 * (vR0 - mu0 * __ldg(s1 + M + colR0)) + __ldg(bf1 + M + colR0)),
                fast_silu(rs0 * (gR1 - mu0 * __ldg(s1 + colR1)) + __ldg(bf1 + colR1)) *
                          (rs0 * (vR1 - mu0 * __ldg(s1 + M + colR1)) + __ldg(bf1 + M + colR1)));
            uint32_t va3 = pack_bf2(
                fast_silu(rs1 * (gR2 - mu1 * __ldg(s1 + colR0)) + __ldg(bf1 + colR0)) *
                          (rs1 * (vR2 - mu1 * __ldg(s1 + M + colR0)) + __ldg(bf1 + M + colR0)),
                fast_silu(rs1 * (gR3 - mu1 * __ldg(s1 + colR1)) + __ldg(bf1 + colR1)) *
                          (rs1 * (vR3 - mu1 * __ldg(s1 + M + colR1)) + __ldg(bf1 + M + colR1)));

            int m2 = m0 >> 1;
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                uint32_t w00, w10, w01, w11;
                ldmatrix_x4(w00, w10, w01, w11, smem_u32addr(&s_W2f[(p * 16 + r_ld) * S_M2 + m2 + c_ld]));
                int n0 = 2 * p, n1 = 2 * p + 1;
                mma_m16n8k16_bf16(out_acc[n0][0], out_acc[n0][1], out_acc[n0][2], out_acc[n0][3], va0, va1, va2, va3, w00, w01);
                mma_m16n8k16_bf16(out_acc[n1][0], out_acc[n1][1], out_acc[n1][2], out_acc[n1][3], va0, va1, va2, va3, w10, w11);
            }
        }

        #pragma unroll
        for (int n = 0; n < 16; ++n) {
            int c2_col = n * 4 + t4;
            int c_col0 = c2_col * 2;
            float b2_0 = __ldg(b2 + c_col0), b2_1 = __ldg(b2 + c_col0 + 1);
            uint32_t u0 = s_x[(row_base_w + gID)     * S_C2 + c2_col];
            uint32_t u1 = s_x[(row_base_w + gID + 8) * S_C2 + c2_col];
            float2 f0 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&u0));
            float2 f1 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&u1));
            s_x[(row_base_w + gID)     * S_C2 + c2_col] = pack_bf2(f0.x + out_acc[n][0] + b2_0, f0.y + out_acc[n][1] + b2_1);
            s_x[(row_base_w + gID + 8) * S_C2 + c2_col] = pack_bf2(f1.x + out_acc[n][2] + b2_0, f1.y + out_acc[n][3] + b2_1);
        }
        __syncwarp();

        #pragma unroll
        for (int idx = lane; idx < 16 * C4; idx += 32) {
            int r_loc = idx >> 4;
            int c4 = idx & 15;
            int tok = r_w0 + r_loc;
            if (tok < t_end) out_v[(img_base + tok) * C4 + c4] = s_x_v[(row_base_w + r_loc) * S_C4 + c4];
        }

        if constexpr (FUSE_RSX) {
            const int half = lane >> 4;
            const int l16  = lane & 15;
            float g0 = 0.f, g1 = 0.f, g2 = 0.f, g3 = 0.f;
            float g4 = 0.f, g5 = 0.f, g6 = 0.f, g7 = 0.f;
            #pragma unroll 4
            for (int r_loc = 0; r_loc < 16; r_loc += 2) {
                int tok = r_w0 + r_loc + half;
                if (tok < t_end) {
                    const __nv_bfloat162* row_bf2 = reinterpret_cast<const __nv_bfloat162*>(s_x + (row_base_w + r_loc + half) * S_C2);
                    float2 v0 = __bfloat1622float2(row_bf2[l16]);
                    float2 v1 = __bfloat1622float2(row_bf2[l16 + 16]);
                    float2 v2 = __bfloat1622float2(row_bf2[l16 + 32]);
                    float2 v3 = __bfloat1622float2(row_bf2[l16 + 48]);
                    float sum = (v0.x + v0.y) + (v1.x + v1.y) + (v2.x + v2.y) + (v3.x + v3.y);
                    #pragma unroll
                    for (int off = 8; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, off);
                    float mean = sum * (1.0f / 128.0f);
                    float d0 = v0.x - mean, d1 = v0.y - mean;
                    float d2 = v1.x - mean, d3 = v1.y - mean;
                    float d4 = v2.x - mean, d5 = v2.y - mean;
                    float d6 = v3.x - mean, d7 = v3.y - mean;
                    float vs = (d0*d0 + d1*d1 + d2*d2 + d3*d3) + (d4*d4 + d5*d5 + d6*d6 + d7*d7);
                    #pragma unroll
                    for (int off = 8; off > 0; off >>= 1) vs += __shfl_xor_sync(0xffffffff, vs, off);
                    float rstd = rsqrtf(vs * (1.0f / 128.0f) + eps_next);
                    if (l16 == 0) {
                        int64_t row_i = img_base + tok;
                        st_next[row_i] = mean;
                        st_next[N + row_i] = rstd;
                    }
                    g0 += d0 * rstd; g1 += d1 * rstd;
                    g2 += d2 * rstd; g3 += d3 * rstd;
                    g4 += d4 * rstd; g5 += d5 * rstd;
                    g6 += d6 * rstd; g7 += d7 * rstd;
                }
            }
            g0 += __shfl_xor_sync(0xffffffff, g0, 16);
            g1 += __shfl_xor_sync(0xffffffff, g1, 16);
            g2 += __shfl_xor_sync(0xffffffff, g2, 16);
            g3 += __shfl_xor_sync(0xffffffff, g3, 16);
            g4 += __shfl_xor_sync(0xffffffff, g4, 16);
            g5 += __shfl_xor_sync(0xffffffff, g5, 16);
            g6 += __shfl_xor_sync(0xffffffff, g6, 16);
            g7 += __shfl_xor_sync(0xffffffff, g7, 16);
            if (lane < 16) {
                float* wg_gh = s_gh + warp * 128;
                wg_gh[2 * lane]          += g0; wg_gh[2 * lane + 1]      += g1;
                wg_gh[32 + 2 * lane]     += g2; wg_gh[32 + 2 * lane + 1] += g3;
                wg_gh[64 + 2 * lane]     += g4; wg_gh[64 + 2 * lane + 1] += g5;
                wg_gh[96 + 2 * lane]     += g6; wg_gh[96 + 2 * lane + 1] += g7;
            }
        }
    }

    if constexpr (FUSE_RSX) {
        __syncthreads();
        if (tid < 128) {
            float s = 0.f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) s += s_gh[w * 128 + tid];
            part[((int64_t)b * CH + ch) * 128 + tid] = s;
        }
    }
}

// ============================================================================
// 3. STAGE 1 w96 (C=192, M=288) — 12 warps (384 thr, BM=192), double-buffered 32-col chunks!
// ============================================================================
template <bool FUSE_RSX>
__global__ void __launch_bounds__(384, 1) flash_ffn_s2_infer_k(
    const uint4* __restrict__ x1_v,      // (N, 24) uint4
    const uint4* __restrict__ W1g_v,     // (288, 24) uint4
    const uint4* __restrict__ W1v_v,     // (288, 24) uint4
    const uint4* __restrict__ W2f_v,     // (192, 36) uint4
    const float* __restrict__ s1,        // (576,)
    const float* __restrict__ bf1,       // (576,)
    const float* __restrict__ st1,       // (2, N)
    const float* __restrict__ b2,        // (192,)
    uint4* __restrict__ out_v,           // (N, 24) uint4
    float* __restrict__ st_next,
    float* __restrict__ part,
    int64_t N, int HW, int TPC, int CH, float eps_next
) {
    constexpr int C = 192, C2 = 96, C4 = 24, M = 288, M4 = 36;
    constexpr int S_C2 = 100, S_C4 = 25;  // +4 u32 pad -> 0 bank conflicts!
    constexpr int S_W2 = 20,  S_W4 = 5;   // 32 cols = 16 u32 -> pad to 20 u32 (5 u4)!
    constexpr int BM = 192;               // 12 warps x 16 rows/warp
    constexpr int W_CHUNK_U32 = 32 * S_C2 * 2 + C * S_W2; // 12800 + 3840 = 16640 u32 (66.56 KB? Wait: 32*100*2=6400, +3840=10240 u32 = 40,960 B!)

    extern __shared__ uint32_t smem[];
    uint32_t* s_W_buf[2] = { smem, smem + W_CHUNK_U32 };
    uint32_t* s_x        = smem + 2 * W_CHUNK_U32;   // 192 * 100 u32 = 76,800 B -> total 158,720 B <= 232 KB!
    uint4*    s_x_v      = reinterpret_cast<uint4*>(s_x);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;   // 0..11
    const int lane = tid & 31;
    const int gID = lane >> 2;
    const int t4  = lane & 3;
    const int r_ld = lane & 15;
    const int c_ld = (lane >> 4) * 4;

    const int pid = blockIdx.x;
    const int b = pid / CH;
    const int ch = pid - b * CH;
    const int t_start = ch * TPC;
    const int t_end = min(HW, t_start + TPC);
    if (t_start >= t_end) return;

    auto load_chunk = [&](int ch_m, int buf_idx) {
        const int m0 = ch_m * 32;
        const int m4_0 = ch_m * 4;
        uint4* s_w1g = reinterpret_cast<uint4*>(s_W_buf[buf_idx]);
        uint4* s_w1v = reinterpret_cast<uint4*>(s_W_buf[buf_idx] + 32 * S_C2);
        uint4* s_w2f = reinterpret_cast<uint4*>(s_W_buf[buf_idx] + 2 * 32 * S_C2);
        for (int i = tid; i < 32 * C4; i += 384) {
            int r = i / C4;
            int c = i - r * C4;
            s_w1g[r * S_C4 + c] = __ldg(W1g_v + (m0 + r) * C4 + c);
            s_w1v[r * S_C4 + c] = __ldg(W1v_v + (m0 + r) * C4 + c);
        }
        for (int i = tid; i < C * 4; i += 384) {
            int r = i >> 2;
            int c = i & 3;
            s_w2f[r * S_W4 + c] = __ldg(W2f_v + r * M4 + m4_0 + c);
        }
    };

    float gh[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const int64_t img_base = (int64_t)b * HW;
    const int row_base_w = warp * 16;

    for (int t0 = t_start; t0 < t_end; t0 += BM) {
        const int r_w0 = t0 + row_base_w;
        #pragma unroll
        for (int idx = lane; idx < 16 * C4; idx += 32) {
            int r_loc = idx / C4;
            int c4 = idx - r_loc * C4;
            int tok = r_w0 + r_loc;
            s_x_v[(row_base_w + r_loc) * S_C4 + c4] =
                (tok < t_end) ? __ldg(x1_v + (img_base + tok) * C4 + c4) : make_uint4(0, 0, 0, 0);
        }
        load_chunk(0, 0);
        __syncthreads();

        int tok0 = r_w0 + gID;
        int tok1 = r_w0 + gID + 8;
        float mu0 = (tok0 < t_end) ? __ldg(st1 + img_base + tok0) : 0.f;
        float rs0 = (tok0 < t_end) ? __ldg(st1 + N + img_base + tok0) : 0.f;
        float mu1 = (tok1 < t_end) ? __ldg(st1 + img_base + tok1) : 0.f;
        float rs1 = (tok1 < t_end) ? __ldg(st1 + N + img_base + tok1) : 0.f;

        float out_acc[24][4];
        #pragma unroll
        for (int n = 0; n < 24; ++n) {
            out_acc[n][0] = 0.f; out_acc[n][1] = 0.f; out_acc[n][2] = 0.f; out_acc[n][3] = 0.f;
        }

        #pragma unroll 1
        for (int ch_m = 0; ch_m < 9; ++ch_m) {
            const int cur = ch_m & 1;
            const int nxt = cur ^ 1;
            const uint32_t* s_w1g = s_W_buf[cur];
            const uint32_t* s_w1v = s_w1g + 32 * S_C2;
            const uint32_t* s_w2f = s_w1v + 32 * S_C2;

            #pragma unroll 1
            for (int sub = 0; sub < 2; ++sub) {
                const int m_loc = sub * 16;
                const int m0 = ch_m * 32 + m_loc;
                float gL0 = 0.f, gL1 = 0.f, gL2 = 0.f, gL3 = 0.f;
                float gR0 = 0.f, gR1 = 0.f, gR2 = 0.f, gR3 = 0.f;
                float vL0 = 0.f, vL1 = 0.f, vL2 = 0.f, vL3 = 0.f;
                float vR0 = 0.f, vR1 = 0.f, vR2 = 0.f, vR3 = 0.f;

                #pragma unroll 2
                for (int k2 = 0; k2 < C2; k2 += 8) {
                    uint32_t a0, a1, a2, a3, bL0, bR0, bL1, bR1;
                    ldmatrix_x4(a0, a1, a2, a3, smem_u32addr(&s_x[(row_base_w + r_ld) * S_C2 + k2 + c_ld]));
                    ldmatrix_x4(bL0, bR0, bL1, bR1, smem_u32addr(&s_w1g[(m_loc + r_ld) * S_C2 + k2 + c_ld]));
                    mma_m16n8k16_bf16(gL0, gL1, gL2, gL3, a0, a1, a2, a3, bL0, bL1);
                    mma_m16n8k16_bf16(gR0, gR1, gR2, gR3, a0, a1, a2, a3, bR0, bR1);

                    ldmatrix_x4(bL0, bR0, bL1, bR1, smem_u32addr(&s_w1v[(m_loc + r_ld) * S_C2 + k2 + c_ld]));
                    mma_m16n8k16_bf16(vL0, vL1, vL2, vL3, a0, a1, a2, a3, bL0, bL1);
                    mma_m16n8k16_bf16(vR0, vR1, vR2, vR3, a0, a1, a2, a3, bR0, bR1);
                }

                int colL0 = m0 + 2 * t4, colL1 = colL0 + 1;
                int colR0 = m0 + 8 + 2 * t4, colR1 = colR0 + 1;
                uint32_t va0 = pack_bf2(
                    fast_silu(rs0 * (gL0 - mu0 * __ldg(s1 + colL0)) + __ldg(bf1 + colL0)) *
                              (rs0 * (vL0 - mu0 * __ldg(s1 + M + colL0)) + __ldg(bf1 + M + colL0)),
                    fast_silu(rs0 * (gL1 - mu0 * __ldg(s1 + colL1)) + __ldg(bf1 + colL1)) *
                              (rs0 * (vL1 - mu0 * __ldg(s1 + M + colL1)) + __ldg(bf1 + M + colL1)));
                uint32_t va1 = pack_bf2(
                    fast_silu(rs1 * (gL2 - mu1 * __ldg(s1 + colL0)) + __ldg(bf1 + colL0)) *
                              (rs1 * (vL2 - mu1 * __ldg(s1 + M + colL0)) + __ldg(bf1 + M + colL0)),
                    fast_silu(rs1 * (gL3 - mu1 * __ldg(s1 + colL1)) + __ldg(bf1 + colL1)) *
                              (rs1 * (vL3 - mu1 * __ldg(s1 + M + colL1)) + __ldg(bf1 + M + colL1)));
                uint32_t va2 = pack_bf2(
                    fast_silu(rs0 * (gR0 - mu0 * __ldg(s1 + colR0)) + __ldg(bf1 + colR0)) *
                              (rs0 * (vR0 - mu0 * __ldg(s1 + M + colR0)) + __ldg(bf1 + M + colR0)),
                    fast_silu(rs0 * (gR1 - mu0 * __ldg(s1 + colR1)) + __ldg(bf1 + colR1)) *
                              (rs0 * (vR1 - mu0 * __ldg(s1 + M + colR1)) + __ldg(bf1 + M + colR1)));
                uint32_t va3 = pack_bf2(
                    fast_silu(rs1 * (gR2 - mu1 * __ldg(s1 + colR0)) + __ldg(bf1 + colR0)) *
                              (rs1 * (vR2 - mu1 * __ldg(s1 + M + colR0)) + __ldg(bf1 + M + colR0)),
                    fast_silu(rs1 * (gR3 - mu1 * __ldg(s1 + colR1)) + __ldg(bf1 + colR1)) *
                              (rs1 * (vR3 - mu1 * __ldg(s1 + M + colR1)) + __ldg(bf1 + M + colR1)));

                int m2 = sub * 8;
                #pragma unroll
                for (int p = 0; p < 12; ++p) {
                    uint32_t w00, w10, w01, w11;
                    ldmatrix_x4(w00, w10, w01, w11, smem_u32addr(&s_w2f[(p * 16 + r_ld) * S_W2 + m2 + c_ld]));
                    int n0 = 2 * p, n1 = 2 * p + 1;
                    mma_m16n8k16_bf16(out_acc[n0][0], out_acc[n0][1], out_acc[n0][2], out_acc[n0][3], va0, va1, va2, va3, w00, w01);
                    mma_m16n8k16_bf16(out_acc[n1][0], out_acc[n1][1], out_acc[n1][2], out_acc[n1][3], va0, va1, va2, va3, w10, w11);
                }
            }
            if (ch_m + 1 < 9) load_chunk(ch_m + 1, nxt);
            __syncthreads();
        }

        #pragma unroll
        for (int n = 0; n < 24; ++n) {
            int c2_col = n * 4 + t4;
            int c_col0 = c2_col * 2;
            float b2_0 = __ldg(b2 + c_col0), b2_1 = __ldg(b2 + c_col0 + 1);
            uint32_t u0 = s_x[(row_base_w + gID)     * S_C2 + c2_col];
            uint32_t u1 = s_x[(row_base_w + gID + 8) * S_C2 + c2_col];
            float2 f0 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&u0));
            float2 f1 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&u1));
            s_x[(row_base_w + gID)     * S_C2 + c2_col] = pack_bf2(f0.x + out_acc[n][0] + b2_0, f0.y + out_acc[n][1] + b2_1);
            s_x[(row_base_w + gID + 8) * S_C2 + c2_col] = pack_bf2(f1.x + out_acc[n][2] + b2_0, f1.y + out_acc[n][3] + b2_1);
        }
        __syncwarp();

        #pragma unroll
        for (int idx = lane; idx < 16 * C4; idx += 32) {
            int r_loc = idx / C4;
            int c4 = idx - r_loc * C4;
            int tok = r_w0 + r_loc;
            if (tok < t_end) out_v[(img_base + tok) * C4 + c4] = s_x_v[(row_base_w + r_loc) * S_C4 + c4];
        }

        if constexpr (FUSE_RSX) {
            #pragma unroll 2
            for (int r_loc = 0; r_loc < 16; ++r_loc) {
                int tok = r_w0 + r_loc;
                if (tok < t_end) {
                    int64_t row_i = img_base + tok;
                    const __nv_bfloat16* row_bf = reinterpret_cast<const __nv_bfloat16*>(s_x + (row_base_w + r_loc) * S_C2);
                    float f[6];
                    float sum = 0.f;
                    #pragma unroll
                    for (int j = 0; j < 6; ++j) { f[j] = __bfloat162float(row_bf[lane + j * 32]); sum += f[j]; }
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, off);
                    float mean = sum * (1.0f / 192.0f);
                    float vs = 0.f;
                    #pragma unroll
                    for (int j = 0; j < 6; ++j) { f[j] -= mean; vs += f[j] * f[j]; }
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) vs += __shfl_xor_sync(0xffffffff, vs, off);
                    float rstd = rsqrtf(vs * (1.0f / 192.0f) + eps_next);
                    if (lane == 0) { st_next[row_i] = mean; st_next[N + row_i] = rstd; }
                    #pragma unroll
                    for (int j = 0; j < 6; ++j) gh[j] += f[j] * rstd;
                }
            }
        }
        __syncthreads();
    }

    if constexpr (FUSE_RSX) {
        float* s_red = reinterpret_cast<float*>(s_x);
        #pragma unroll
        for (int j = 0; j < 6; ++j) s_red[warp * 192 + j * 32 + lane] = gh[j];
        __syncthreads();
        if (warp == 0) {
            int64_t p_off = ((int64_t)b * CH + ch) * 192;
            #pragma unroll
            for (int j = 0; j < 6; ++j) {
                float s = 0.f;
                #pragma unroll
                for (int w = 0; w < 12; ++w) s += s_red[w * 192 + j * 32 + lane];
                part[p_off + j * 32 + lane] = s;
            }
        }
    }
}

static void ensure_smem(const void* fn, int bytes) {
    cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
}

std::vector<torch::Tensor> flash_ffn_infer(
    torch::Tensor x1, torch::Tensor W1g, torch::Tensor W1v, torch::Tensor W2f,
    torch::Tensor s1, torch::Tensor bf1, torch::Tensor st1, torch::Tensor b2,
    torch::Tensor out, int64_t B, int64_t HW, double eps_next, bool fuse_rsx
) {
    const int64_t N = x1.size(0);
    const int C = (int)x1.size(1);
    TORCH_CHECK(C == 96 || C == 128 || C == 192, "flash_ffn_infer supports C=96, 128, or 192");
    auto stream = at::cuda::getCurrentCUDAStream();
    const int sms = get_num_sms();

    if (C == 96) {
        constexpr int BM = 128;
        const int tiles_per_img = (int)((HW + BM - 1) / BM);
        const int target_ctas = sms * 4;
        int CH = std::max(1, std::min(tiles_per_img, (target_ctas + (int)B - 1) / (int)B));
        int TPC = ((tiles_per_img + CH - 1) / CH) * BM;
        CH = (int)((HW + TPC - 1) / TPC);
        constexpr int smem_bytes = (144 * 52 * 2 + 96 * 76 + 128 * 52) * (int)sizeof(uint32_t); // 115,712 B
        if (fuse_rsx) {
            auto st_n = torch::empty({2, N}, torch::TensorOptions().dtype(torch::kFloat32).device(x1.device()));
            auto wpart = torch::empty({B * CH, 8, 96}, torch::TensorOptions().dtype(torch::kFloat32).device(x1.device()));
            auto part = torch::empty({B, CH, 96}, torch::TensorOptions().dtype(torch::kFloat32).device(x1.device()));
            ensure_smem((const void*)flash_ffn_s1_infer_k<true>, smem_bytes);
            flash_ffn_s1_infer_k<true><<<(int)(B * CH), 256, smem_bytes, stream>>>(
                reinterpret_cast<const uint4*>(x1.data_ptr<at::BFloat16>()),
                reinterpret_cast<const uint4*>(W1g.data_ptr<at::BFloat16>()),
                reinterpret_cast<const uint4*>(W1v.data_ptr<at::BFloat16>()),
                reinterpret_cast<const uint4*>(W2f.data_ptr<at::BFloat16>()),
                s1.data_ptr<float>(), bf1.data_ptr<float>(), st1.data_ptr<float>(), b2.data_ptr<float>(),
                reinterpret_cast<uint4*>(out.data_ptr<at::BFloat16>()),
                st_n.data_ptr<float>(), wpart.data_ptr<float>(), part.data_ptr<float>(),
                N, (int)HW, TPC, CH, (float)eps_next);
            auto gh = (CH == 1) ? part.select(1, 0) : part.sum(1);
            return {out, st_n, gh};
        } else {
            ensure_smem((const void*)flash_ffn_s1_infer_k<false>, smem_bytes);
            flash_ffn_s1_infer_k<false><<<(int)(B * CH), 256, smem_bytes, stream>>>(
                reinterpret_cast<const uint4*>(x1.data_ptr<at::BFloat16>()),
                reinterpret_cast<const uint4*>(W1g.data_ptr<at::BFloat16>()),
                reinterpret_cast<const uint4*>(W1v.data_ptr<at::BFloat16>()),
                reinterpret_cast<const uint4*>(W2f.data_ptr<at::BFloat16>()),
                s1.data_ptr<float>(), bf1.data_ptr<float>(), st1.data_ptr<float>(), b2.data_ptr<float>(),
                reinterpret_cast<uint4*>(out.data_ptr<at::BFloat16>()),
                nullptr, nullptr, nullptr, N, (int)HW, TPC, CH, 0.f);
            return {out};
        }
    } else if (C == 128) {
        constexpr int BM = 128;
        const int tiles_per_img = (int)((HW + BM - 1) / BM);
        const int target_ctas = sms * 2;
        int CH = std::max(1, std::min(tiles_per_img, (target_ctas + (int)B - 1) / (int)B));
        int TPC = ((tiles_per_img + CH - 1) / CH) * BM;
        CH = (int)((HW + TPC - 1) / TPC);
        constexpr int base_smem = (192 * 68 * 2 + 128 * 100 + 128 * 68) * (int)sizeof(uint32_t); // 190,464 B
        const int smem_bytes = base_smem + (fuse_rsx ? (8 * 128 * (int)sizeof(float)) : 0);
        if (fuse_rsx) {
            auto st_n = torch::empty({2, N}, torch::TensorOptions().dtype(torch::kFloat32).device(x1.device()));
            auto part = torch::empty({B, CH, 128}, torch::TensorOptions().dtype(torch::kFloat32).device(x1.device()));
            ensure_smem((const void*)flash_ffn_w128_s0_infer_k<true>, smem_bytes);
            flash_ffn_w128_s0_infer_k<true><<<(int)(B * CH), 256, smem_bytes, stream>>>(
                reinterpret_cast<const uint4*>(x1.data_ptr<at::BFloat16>()),
                reinterpret_cast<const uint4*>(W1g.data_ptr<at::BFloat16>()),
                reinterpret_cast<const uint4*>(W1v.data_ptr<at::BFloat16>()),
                reinterpret_cast<const uint4*>(W2f.data_ptr<at::BFloat16>()),
                s1.data_ptr<float>(), bf1.data_ptr<float>(), st1.data_ptr<float>(), b2.data_ptr<float>(),
                reinterpret_cast<uint4*>(out.data_ptr<at::BFloat16>()),
                st_n.data_ptr<float>(), part.data_ptr<float>(), N, (int)HW, TPC, CH, (float)eps_next);
            auto gh = (CH == 1) ? part.select(1, 0) : part.sum(1);
            return {out, st_n, gh};
        } else {
            ensure_smem((const void*)flash_ffn_w128_s0_infer_k<false>, smem_bytes);
            flash_ffn_w128_s0_infer_k<false><<<(int)(B * CH), 256, smem_bytes, stream>>>(
                reinterpret_cast<const uint4*>(x1.data_ptr<at::BFloat16>()),
                reinterpret_cast<const uint4*>(W1g.data_ptr<at::BFloat16>()),
                reinterpret_cast<const uint4*>(W1v.data_ptr<at::BFloat16>()),
                reinterpret_cast<const uint4*>(W2f.data_ptr<at::BFloat16>()),
                s1.data_ptr<float>(), bf1.data_ptr<float>(), st1.data_ptr<float>(), b2.data_ptr<float>(),
                reinterpret_cast<uint4*>(out.data_ptr<at::BFloat16>()),
                nullptr, nullptr, N, (int)HW, TPC, CH, 0.f);
            return {out};
        }
    } else {
        constexpr int BM = 192;
        const int tiles_per_img = (int)((HW + BM - 1) / BM);
        const int target_ctas = sms * 2;
        int CH = std::max(1, std::min(tiles_per_img, (target_ctas + (int)B - 1) / (int)B));
        int TPC = ((tiles_per_img + CH - 1) / CH) * BM;
        CH = (int)((HW + TPC - 1) / TPC);
        constexpr int W_CHUNK_U32 = 32 * 100 * 2 + 192 * 20;
        constexpr int smem_bytes = (2 * W_CHUNK_U32 + 192 * 100) * (int)sizeof(uint32_t); // 158,720 B
        if (fuse_rsx) {
            auto st_n = torch::empty({2, N}, torch::TensorOptions().dtype(torch::kFloat32).device(x1.device()));
            auto part = torch::empty({B, CH, 192}, torch::TensorOptions().dtype(torch::kFloat32).device(x1.device()));
            ensure_smem((const void*)flash_ffn_s2_infer_k<true>, smem_bytes);
            flash_ffn_s2_infer_k<true><<<(int)(B * CH), 384, smem_bytes, stream>>>(
                reinterpret_cast<const uint4*>(x1.data_ptr<at::BFloat16>()),
                reinterpret_cast<const uint4*>(W1g.data_ptr<at::BFloat16>()),
                reinterpret_cast<const uint4*>(W1v.data_ptr<at::BFloat16>()),
                reinterpret_cast<const uint4*>(W2f.data_ptr<at::BFloat16>()),
                s1.data_ptr<float>(), bf1.data_ptr<float>(), st1.data_ptr<float>(), b2.data_ptr<float>(),
                reinterpret_cast<uint4*>(out.data_ptr<at::BFloat16>()),
                st_n.data_ptr<float>(), part.data_ptr<float>(), N, (int)HW, TPC, CH, (float)eps_next);
            auto gh = (CH == 1) ? part.select(1, 0) : part.sum(1);
            return {out, st_n, gh};
        } else {
            ensure_smem((const void*)flash_ffn_s2_infer_k<false>, smem_bytes);
            flash_ffn_s2_infer_k<false><<<(int)(B * CH), 384, smem_bytes, stream>>>(
                reinterpret_cast<const uint4*>(x1.data_ptr<at::BFloat16>()),
                reinterpret_cast<const uint4*>(W1g.data_ptr<at::BFloat16>()),
                reinterpret_cast<const uint4*>(W1v.data_ptr<at::BFloat16>()),
                reinterpret_cast<const uint4*>(W2f.data_ptr<at::BFloat16>()),
                s1.data_ptr<float>(), bf1.data_ptr<float>(), st1.data_ptr<float>(), b2.data_ptr<float>(),
                reinterpret_cast<uint4*>(out.data_ptr<at::BFloat16>()),
                nullptr, nullptr, N, (int)HW, TPC, CH, 0.f);
            return {out};
        }
    }
}

} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("flash_ffn_s1_infer", &flash_ffn_infer, "Pure CUDA sm_90a/sm_100a FlashFFN v4 (C=96, 128, 192)");
    m.def("flash_ffn_infer", &flash_ffn_infer, "Pure CUDA sm_90a/sm_100a FlashFFN v4 (C=96, 128, 192)");
}
