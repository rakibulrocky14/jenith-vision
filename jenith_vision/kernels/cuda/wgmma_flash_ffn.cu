// Hopper (sm_90a) Native WGMMA FlashFFN v2 for Jenith Vision V3.4 Inference:
//   * Stage 0 w96  (C=96,  M=144): ALL 3 weights (81 KB) pinned in SMEM ONCE per CTA!
//       - Fixed FUSE_RSX register spill via 3 KB SMEM s_gh accumulator (~1.2 ms saved!)
//       - Zero-tail m64n48k16 variant (3 x 48 = 144, 40% fewer WGMMA-SS issues!) + n32 variant.
//   * Stage 0 w128 (C=128, M=192): ALL 3 weights (144 KB) pinned in SMEM ONCE per CTA!
//       - 3 x m64n64k16_ss + m64n128k16_rs (single RS instruction for full C=128!)
//   * Stage 1 w96  (C=192, M=288): 3 warpgroups (384 threads, BM=192 -> 1.5x weight reuse &
//       1.5x active warpgroups/SM!) + double-buffered weight streaming + spill-free s_gh!
//
// 100% CUDA-graph safe, deterministic, exact fp32 accumulation, matching infer5.py math.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <algorithm>

namespace {

__device__ __forceinline__ uint32_t smem_u32addr(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ uint64_t make_wgmma_desc(uint32_t smem_addr, uint32_t sbo_bytes, uint64_t swizzle_mode) {
    uint64_t d = 0;
    d |= (uint64_t)((smem_addr >> 4) & 0x3FFF);
    d |= ((uint64_t)1 << 16);
    d |= ((uint64_t)((sbo_bytes >> 4) & 0x3FFF) << 32);
    d |= (swizzle_mode << 62);
    return d;
}

__device__ __forceinline__ void wgmma_fence()  { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N_WAIT>
__device__ __forceinline__ void wgmma_wait()   { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N_WAIT) : "memory"); }

__device__ __forceinline__ uint32_t pack_bf2(float x, float y) {
    __nv_bfloat162 v = __float22bfloat162_rn(make_float2(x, y));
    return *reinterpret_cast<uint32_t*>(&v);
}

__device__ __forceinline__ float fast_silu(float x) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(1.0f + __expf(-x)));
    return x * r;
}

__device__ __forceinline__ int sw128(int row, int c16) { return c16 ^ (row & 7); }
__device__ __forceinline__ int sw64(int row, int c16)  { return c16 ^ ((row >> 1) & 3); }
__device__ __forceinline__ int sw32(int row, int c16)  { return c16 ^ ((row >> 2) & 1); }

// ---- WGMMA SS m64n64k16 (32 fp32 accumulators) ----
template <int SCALE_D>
__device__ __forceinline__ void wgmma_m64n64k16_ss(float d[32], uint64_t desc_a, uint64_t desc_b) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7, "
        " %8,  %9,  %10, %11, %12, %13, %14, %15, "
        " %16, %17, %18, %19, %20, %21, %22, %23, "
        " %24, %25, %26, %27, %28, %29, %30, %31}, "
        "%32, %33, %34, 1, 1, 0, 0;\n"
        : "+f"(d[0]),  "+f"(d[1]),  "+f"(d[2]),  "+f"(d[3]),
          "+f"(d[4]),  "+f"(d[5]),  "+f"(d[6]),  "+f"(d[7]),
          "+f"(d[8]),  "+f"(d[9]),  "+f"(d[10]), "+f"(d[11]),
          "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
          "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
          "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
        : "l"(desc_a), "l"(desc_b), "n"(SCALE_D)
    );
}

// ---- WGMMA SS m64n48k16 (24 fp32 accumulators) ----
template <int SCALE_D>
__device__ __forceinline__ void wgmma_m64n48k16_ss(float d[24], uint64_t desc_a, uint64_t desc_b) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 "
        "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7, "
        " %8,  %9,  %10, %11, %12, %13, %14, %15, "
        " %16, %17, %18, %19, %20, %21, %22, %23}, "
        "%24, %25, %26, 1, 1, 0, 0;\n"
        : "+f"(d[0]),  "+f"(d[1]),  "+f"(d[2]),  "+f"(d[3]),
          "+f"(d[4]),  "+f"(d[5]),  "+f"(d[6]),  "+f"(d[7]),
          "+f"(d[8]),  "+f"(d[9]),  "+f"(d[10]), "+f"(d[11]),
          "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23])
        : "l"(desc_a), "l"(desc_b), "n"(SCALE_D)
    );
}

// ---- WGMMA SS m64n32k16 (16 fp32 accumulators) ----
template <int SCALE_D>
__device__ __forceinline__ void wgmma_m64n32k16_ss(float d[16], uint64_t desc_a, uint64_t desc_b) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
        "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7, "
        " %8,  %9,  %10, %11, %12, %13, %14, %15}, "
        "%16, %17, %18, 1, 1, 0, 0;\n"
        : "+f"(d[0]),  "+f"(d[1]),  "+f"(d[2]),  "+f"(d[3]),
          "+f"(d[4]),  "+f"(d[5]),  "+f"(d[6]),  "+f"(d[7]),
          "+f"(d[8]),  "+f"(d[9]),  "+f"(d[10]), "+f"(d[11]),
          "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
        : "l"(desc_a), "l"(desc_b), "n"(SCALE_D)
    );
}

// ---- WGMMA SS m64n16k16 (8 fp32 accumulators) ----
template <int SCALE_D>
__device__ __forceinline__ void wgmma_m64n16k16_ss(float d[8], uint64_t desc_a, uint64_t desc_b) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, "
        "%8, %9, %10, 1, 1, 0, 0;\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
          "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "l"(desc_a), "l"(desc_b), "n"(SCALE_D)
    );
}

// ---- WGMMA RS m64n96k16 (48 fp32 accumulators) ----
template <int SCALE_D>
__device__ __forceinline__ void wgmma_m64n96k16_rs(
    float d[48], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc_b
) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 "
        "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7, "
        " %8,  %9,  %10, %11, %12, %13, %14, %15, "
        " %16, %17, %18, %19, %20, %21, %22, %23, "
        " %24, %25, %26, %27, %28, %29, %30, %31, "
        " %32, %33, %34, %35, %36, %37, %38, %39, "
        " %40, %41, %42, %43, %44, %45, %46, %47}, "
        "{%48, %49, %50, %51}, %52, %53, 1, 1, 0;\n"
        : "+f"(d[0]),  "+f"(d[1]),  "+f"(d[2]),  "+f"(d[3]),
          "+f"(d[4]),  "+f"(d[5]),  "+f"(d[6]),  "+f"(d[7]),
          "+f"(d[8]),  "+f"(d[9]),  "+f"(d[10]), "+f"(d[11]),
          "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
          "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
          "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
          "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]),
          "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
          "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]),
          "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc_b), "n"(SCALE_D)
    );
}

// ---- WGMMA RS m64n128k16 (64 fp32 accumulators) ----
template <int SCALE_D>
__device__ __forceinline__ void wgmma_m64n128k16_rs(
    float d[64], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc_b
) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
        "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7, "
        " %8,  %9,  %10, %11, %12, %13, %14, %15, "
        " %16, %17, %18, %19, %20, %21, %22, %23, "
        " %24, %25, %26, %27, %28, %29, %30, %31, "
        " %32, %33, %34, %35, %36, %37, %38, %39, "
        " %40, %41, %42, %43, %44, %45, %46, %47, "
        " %48, %49, %50, %51, %52, %53, %54, %55, "
        " %56, %57, %58, %59, %60, %61, %62, %63}, "
        "{%64, %65, %66, %67}, %68, %69, 1, 1, 0;\n"
        : "+f"(d[0]),  "+f"(d[1]),  "+f"(d[2]),  "+f"(d[3]),
          "+f"(d[4]),  "+f"(d[5]),  "+f"(d[6]),  "+f"(d[7]),
          "+f"(d[8]),  "+f"(d[9]),  "+f"(d[10]), "+f"(d[11]),
          "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
          "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
          "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
          "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]),
          "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
          "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]),
          "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
          "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]),
          "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
          "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]),
          "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc_b), "n"(SCALE_D)
    );
}

// Helper: Fused RSX epilogue for C=96 using spill-free SMEM s_gh[8][96]!
__device__ __forceinline__ void s1_rsx_accumulate(
    const uint4* s_x0, const uint4* s_x1, float* s_gh,
    float* __restrict__ st_next,
    int64_t N, int64_t img_base, int r_wg0, int row_in_wg, int t_end,
    int warp, int lane, float eps_next
) {
    const int half = lane >> 4;
    const int l16  = lane & 15;
    const int c_a  = l16 >> 2;
    const int e2_a = l16 & 3;
    float gh0 = 0.f, gh1 = 0.f, gh2 = 0.f, gh3 = 0.f, gh4 = 0.f, gh5 = 0.f;

    #pragma unroll 4
    for (int rl = 0; rl < 16; rl += 2) {
        int r = row_in_wg + rl + half;
        int tok = r_wg0 + r;
        if (tok < t_end) {
            const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&s_x0[r * 8 + sw128(r, c_a)]);
            const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&s_x0[r * 8 + sw128(r, c_a + 4)]);
            const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&s_x1[r * 4 + sw64(r, c_a)]);
            float2 v0 = __bfloat1622float2(p0[e2_a]);
            float2 v1 = __bfloat1622float2(p1[e2_a]);
            float2 v2 = __bfloat1622float2(p2[e2_a]);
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
            gh0 += d0 * rstd; gh1 += d1 * rstd;
            gh2 += d2 * rstd; gh3 += d3 * rstd;
            gh4 += d4 * rstd; gh5 += d5 * rstd;
        }
    }
    gh0 += __shfl_xor_sync(0xffffffff, gh0, 16);
    gh1 += __shfl_xor_sync(0xffffffff, gh1, 16);
    gh2 += __shfl_xor_sync(0xffffffff, gh2, 16);
    gh3 += __shfl_xor_sync(0xffffffff, gh3, 16);
    gh4 += __shfl_xor_sync(0xffffffff, gh4, 16);
    gh5 += __shfl_xor_sync(0xffffffff, gh5, 16);
    if (lane < 16) {
        float* wg_gh = s_gh + warp * 96;
        wg_gh[2 * lane]          += gh0;
        wg_gh[2 * lane + 1]      += gh1;
        wg_gh[32 + 2 * lane]     += gh2;
        wg_gh[32 + 2 * lane + 1] += gh3;
        wg_gh[64 + 2 * lane]     += gh4;
        wg_gh[64 + 2 * lane + 1] += gh5;
    }
}

// ============================================================================
// 1a. STAGE 0 w96 WGMMA FlashFFN (C=96, M=144) — Spill-Free n32 (4x32 + 1x16)
//     SMEM = 107,520 B (+ 3,072 B s_gh if FUSE_RSX = 110,592 B) -> 2 CTAs/SM!
// ============================================================================
template <bool FUSE_RSX>
__global__ void __launch_bounds__(256, 2) wgmma_flash_ffn_s1_k(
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
    int64_t N, int B, int HW, int TPC, int CH, float eps_next
) {
    constexpr int C = 96, C4 = 12, M = 144, M4 = 18, BM = 128;

    extern __shared__ __align__(128) uint4 smem[];
    uint4* s_W1g_0  = smem;
    uint4* s_W1g_1  = s_W1g_0 + 144 * 8;
    uint4* s_W1v_0  = s_W1g_1 + 144 * 4;
    uint4* s_W1v_1  = s_W1v_0 + 144 * 8;
    uint4* s_W2f_64 = s_W1v_1 + 144 * 4;
    uint4* s_W2f_32 = s_W2f_64 + 4 * 96 * 4;
    uint4* s_x_base = s_W2f_32 + 96 * 2;
    float* s_gh     = reinterpret_cast<float*>(s_x_base + 2 * 64 * 12);

    const int tid = threadIdx.x;
    const int wg = tid >> 7;
    const int wtid = tid & 127;
    const int warp_in_wg = wtid >> 5;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gID = lane >> 2;
    const int t4  = lane & 3;

    const int pid = blockIdx.x;
    const int b = pid / CH;
    const int ch = pid - b * CH;
    const int t_start = ch * TPC;
    const int t_end = min(HW, t_start + TPC);
    if (t_start >= t_end) return;

    for (int i = tid; i < M * C4; i += 256) {
        int r = i / C4;
        int c = i - r * C4;
        uint4 vg = __ldg(W1g_v + i);
        uint4 vv = __ldg(W1v_v + i);
        if (c < 8) {
            int sc = sw128(r, c);
            s_W1g_0[r * 8 + sc] = vg;
            s_W1v_0[r * 8 + sc] = vv;
        } else {
            int sc = sw64(r, c - 8);
            s_W1g_1[r * 4 + sc] = vg;
            s_W1v_1[r * 4 + sc] = vv;
        }
    }
    for (int i = tid; i < C * M4; i += 256) {
        int r = i / M4;
        int c = i - r * M4;
        uint4 v2 = __ldg(W2f_v + i);
        if (c < 16) {
            int slab = c >> 2;
            s_W2f_64[slab * (96 * 4) + r * 4 + sw64(r, c & 3)] = v2;
        } else {
            s_W2f_32[r * 2 + sw32(r, c - 16)] = v2;
        }
    }
    if constexpr (FUSE_RSX) {
        for (int i = tid; i < 8 * 96; i += 256) s_gh[i] = 0.f;
    }
    __syncthreads();

    uint4* s_x0 = s_x_base + wg * (64 * 12);
    uint4* s_x1 = s_x0 + 64 * 8;
    const uint32_t addr_x0   = smem_u32addr(s_x0);
    const uint32_t addr_x1   = smem_u32addr(s_x1);
    const uint32_t addr_w1g0 = smem_u32addr(s_W1g_0);
    const uint32_t addr_w1g1 = smem_u32addr(s_W1g_1);
    const uint32_t addr_w1v0 = smem_u32addr(s_W1v_0);
    const uint32_t addr_w1v1 = smem_u32addr(s_W1v_1);
    const uint32_t addr_w264 = smem_u32addr(s_W2f_64);
    const uint32_t addr_w232 = smem_u32addr(s_W2f_32);

    const int64_t img_base = (int64_t)b * HW;
    const int row_base_wg = wg * 64;
    const int row_in_wg = warp_in_wg * 16;

    for (int t0 = t_start; t0 < t_end; t0 += BM) {
        const int r_wg0 = t0 + row_base_wg;

        #pragma unroll
        for (int idx = wtid; idx < 64 * C4; idx += 128) {
            int r = idx / C4;
            int c = idx - r * C4;
            int tok = r_wg0 + r;
            uint4 val = (tok < t_end) ? __ldg(x1_v + (img_base + tok) * C4 + c) : make_uint4(0, 0, 0, 0);
            if (c < 8) s_x0[r * 8 + sw128(r, c)] = val;
            else       s_x1[r * 4 + sw64(r, c - 8)] = val;
        }
        asm volatile("bar.sync %0, 128;" :: "r"(wg + 1) : "memory");

        int tok0 = r_wg0 + row_in_wg + gID;
        int tok1 = tok0 + 8;
        float mu0 = (tok0 < t_end) ? __ldg(st1 + img_base + tok0) : 0.f;
        float rs0 = (tok0 < t_end) ? __ldg(st1 + N + img_base + tok0) : 0.f;
        float mu1 = (tok1 < t_end) ? __ldg(st1 + img_base + tok1) : 0.f;
        float rs1 = (tok1 < t_end) ? __ldg(st1 + N + img_base + tok1) : 0.f;

        float out_acc[48];

        #pragma unroll 1
        for (int ch_m = 0; ch_m < 4; ++ch_m) {
            const int m0 = ch_m * 32;
            float g_acc[16], v_acc[16];

            wgmma_fence();
            {
                uint64_t da  = make_wgmma_desc(addr_x0, 1024, 1);
                uint64_t dbg = make_wgmma_desc(addr_w1g0 + m0 * 128, 1024, 1);
                uint64_t dbv = make_wgmma_desc(addr_w1v0 + m0 * 128, 1024, 1);
                wgmma_m64n32k16_ss<0>(g_acc, da, dbg);
                wgmma_m64n32k16_ss<0>(v_acc, da, dbv);
            }
            #pragma unroll
            for (int ks = 1; ks < 4; ++ks) {
                uint64_t da  = make_wgmma_desc(addr_x0 + ks * 32, 1024, 1);
                uint64_t dbg = make_wgmma_desc(addr_w1g0 + m0 * 128 + ks * 32, 1024, 1);
                uint64_t dbv = make_wgmma_desc(addr_w1v0 + m0 * 128 + ks * 32, 1024, 1);
                wgmma_m64n32k16_ss<1>(g_acc, da, dbg);
                wgmma_m64n32k16_ss<1>(v_acc, da, dbv);
            }
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                uint64_t da  = make_wgmma_desc(addr_x1 + ks * 32, 512, 2);
                uint64_t dbg = make_wgmma_desc(addr_w1g1 + m0 * 64 + ks * 32, 512, 2);
                uint64_t dbv = make_wgmma_desc(addr_w1v1 + m0 * 64 + ks * 32, 512, 2);
                wgmma_m64n32k16_ss<1>(g_acc, da, dbg);
                wgmma_m64n32k16_ss<1>(v_acc, da, dbv);
            }
            wgmma_commit();
            wgmma_wait<0>();

            uint32_t va[2][4];
            #pragma unroll
            for (int kb = 0; kb < 2; ++kb) {
                int nbL = 2 * kb, nbR = 2 * kb + 1;
                int cL0 = m0 + nbL * 8 + 2 * t4, cL1 = cL0 + 1;
                int cR0 = m0 + nbR * 8 + 2 * t4, cR1 = cR0 + 1;
                va[kb][0] = pack_bf2(
                    fast_silu(rs0 * (g_acc[4*nbL+0] - mu0 * __ldg(s1 + cL0)) + __ldg(bf1 + cL0)) *
                              (rs0 * (v_acc[4*nbL+0] - mu0 * __ldg(s1 + M + cL0)) + __ldg(bf1 + M + cL0)),
                    fast_silu(rs0 * (g_acc[4*nbL+1] - mu0 * __ldg(s1 + cL1)) + __ldg(bf1 + cL1)) *
                              (rs0 * (v_acc[4*nbL+1] - mu0 * __ldg(s1 + M + cL1)) + __ldg(bf1 + M + cL1)));
                va[kb][1] = pack_bf2(
                    fast_silu(rs1 * (g_acc[4*nbL+2] - mu1 * __ldg(s1 + cL0)) + __ldg(bf1 + cL0)) *
                              (rs1 * (v_acc[4*nbL+2] - mu1 * __ldg(s1 + M + cL0)) + __ldg(bf1 + M + cL0)),
                    fast_silu(rs1 * (g_acc[4*nbL+3] - mu1 * __ldg(s1 + cL1)) + __ldg(bf1 + cL1)) *
                              (rs1 * (v_acc[4*nbL+3] - mu1 * __ldg(s1 + M + cL1)) + __ldg(bf1 + M + cL1)));
                va[kb][2] = pack_bf2(
                    fast_silu(rs0 * (g_acc[4*nbR+0] - mu0 * __ldg(s1 + cR0)) + __ldg(bf1 + cR0)) *
                              (rs0 * (v_acc[4*nbR+0] - mu0 * __ldg(s1 + M + cR0)) + __ldg(bf1 + M + cR0)),
                    fast_silu(rs0 * (g_acc[4*nbR+1] - mu0 * __ldg(s1 + cR1)) + __ldg(bf1 + cR1)) *
                              (rs0 * (v_acc[4*nbR+1] - mu0 * __ldg(s1 + M + cR1)) + __ldg(bf1 + M + cR1)));
                va[kb][3] = pack_bf2(
                    fast_silu(rs1 * (g_acc[4*nbR+2] - mu1 * __ldg(s1 + cR0)) + __ldg(bf1 + cR0)) *
                              (rs1 * (v_acc[4*nbR+2] - mu1 * __ldg(s1 + M + cR0)) + __ldg(bf1 + M + cR0)),
                    fast_silu(rs1 * (g_acc[4*nbR+3] - mu1 * __ldg(s1 + cR1)) + __ldg(bf1 + cR1)) *
                              (rs1 * (v_acc[4*nbR+3] - mu1 * __ldg(s1 + M + cR1)) + __ldg(bf1 + M + cR1)));
            }

            const uint32_t w2_base = addr_w264 + ch_m * (96 * 64);
            wgmma_fence();
            if (ch_m == 0) wgmma_m64n96k16_rs<0>(out_acc, va[0][0], va[0][1], va[0][2], va[0][3], make_wgmma_desc(w2_base, 512, 2));
            else           wgmma_m64n96k16_rs<1>(out_acc, va[0][0], va[0][1], va[0][2], va[0][3], make_wgmma_desc(w2_base, 512, 2));
            wgmma_m64n96k16_rs<1>(out_acc, va[1][0], va[1][1], va[1][2], va[1][3], make_wgmma_desc(w2_base + 32, 512, 2));
            wgmma_commit();
            wgmma_wait<0>();
        }

        // Tail chunk (m = 128..143)
        {
            const int m0 = 128;
            float g_acc[8], v_acc[8];
            wgmma_fence();
            {
                uint64_t da  = make_wgmma_desc(addr_x0, 1024, 1);
                uint64_t dbg = make_wgmma_desc(addr_w1g0 + m0 * 128, 1024, 1);
                uint64_t dbv = make_wgmma_desc(addr_w1v0 + m0 * 128, 1024, 1);
                wgmma_m64n16k16_ss<0>(g_acc, da, dbg);
                wgmma_m64n16k16_ss<0>(v_acc, da, dbv);
            }
            #pragma unroll
            for (int ks = 1; ks < 4; ++ks) {
                uint64_t da  = make_wgmma_desc(addr_x0 + ks * 32, 1024, 1);
                uint64_t dbg = make_wgmma_desc(addr_w1g0 + m0 * 128 + ks * 32, 1024, 1);
                uint64_t dbv = make_wgmma_desc(addr_w1v0 + m0 * 128 + ks * 32, 1024, 1);
                wgmma_m64n16k16_ss<1>(g_acc, da, dbg);
                wgmma_m64n16k16_ss<1>(v_acc, da, dbv);
            }
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                uint64_t da  = make_wgmma_desc(addr_x1 + ks * 32, 512, 2);
                uint64_t dbg = make_wgmma_desc(addr_w1g1 + m0 * 64 + ks * 32, 512, 2);
                uint64_t dbv = make_wgmma_desc(addr_w1v1 + m0 * 64 + ks * 32, 512, 2);
                wgmma_m64n16k16_ss<1>(g_acc, da, dbg);
                wgmma_m64n16k16_ss<1>(v_acc, da, dbv);
            }
            wgmma_commit();
            wgmma_wait<0>();

            int cL0 = m0 + 2 * t4, cL1 = cL0 + 1;
            int cR0 = m0 + 8 + 2 * t4, cR1 = cR0 + 1;
            uint32_t va0 = pack_bf2(
                fast_silu(rs0 * (g_acc[0] - mu0 * __ldg(s1 + cL0)) + __ldg(bf1 + cL0)) *
                          (rs0 * (v_acc[0] - mu0 * __ldg(s1 + M + cL0)) + __ldg(bf1 + M + cL0)),
                fast_silu(rs0 * (g_acc[1] - mu0 * __ldg(s1 + cL1)) + __ldg(bf1 + cL1)) *
                          (rs0 * (v_acc[1] - mu0 * __ldg(s1 + M + cL1)) + __ldg(bf1 + M + cL1)));
            uint32_t va1 = pack_bf2(
                fast_silu(rs1 * (g_acc[2] - mu1 * __ldg(s1 + cL0)) + __ldg(bf1 + cL0)) *
                          (rs1 * (v_acc[2] - mu1 * __ldg(s1 + M + cL0)) + __ldg(bf1 + M + cL0)),
                fast_silu(rs1 * (g_acc[3] - mu1 * __ldg(s1 + cL1)) + __ldg(bf1 + cL1)) *
                          (rs1 * (v_acc[3] - mu1 * __ldg(s1 + M + cL1)) + __ldg(bf1 + M + cL1)));
            uint32_t va2 = pack_bf2(
                fast_silu(rs0 * (g_acc[4] - mu0 * __ldg(s1 + cR0)) + __ldg(bf1 + cR0)) *
                          (rs0 * (v_acc[4] - mu0 * __ldg(s1 + M + cR0)) + __ldg(bf1 + M + cR0)),
                fast_silu(rs0 * (g_acc[5] - mu0 * __ldg(s1 + cR1)) + __ldg(bf1 + cR1)) *
                          (rs0 * (v_acc[5] - mu0 * __ldg(s1 + M + cR1)) + __ldg(bf1 + M + cR1)));
            uint32_t va3 = pack_bf2(
                fast_silu(rs1 * (g_acc[6] - mu1 * __ldg(s1 + cR0)) + __ldg(bf1 + cR0)) *
                          (rs1 * (v_acc[6] - mu1 * __ldg(s1 + M + cR0)) + __ldg(bf1 + M + cR0)),
                fast_silu(rs1 * (g_acc[7] - mu1 * __ldg(s1 + cR1)) + __ldg(bf1 + cR1)) *
                          (rs1 * (v_acc[7] - mu1 * __ldg(s1 + M + cR1)) + __ldg(bf1 + M + cR1)));

            wgmma_fence();
            wgmma_m64n96k16_rs<1>(out_acc, va0, va1, va2, va3, make_wgmma_desc(addr_w232, 256, 3));
            wgmma_commit();
            wgmma_wait<0>();
        }

        const int r0 = row_in_wg + gID;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int n = 0; n < 12; ++n) {
            int col = n * 8 + 2 * t4;
            float b2_0 = __ldg(b2 + col), b2_1 = __ldg(b2 + col + 1);
            uint32_t* p0 = (n < 8)
                ? (reinterpret_cast<uint32_t*>(&s_x0[r0 * 8 + sw128(r0, n)]) + t4)
                : (reinterpret_cast<uint32_t*>(&s_x1[r0 * 4 + sw64(r0, n - 8)]) + t4);
            uint32_t* p1 = (n < 8)
                ? (reinterpret_cast<uint32_t*>(&s_x0[r1 * 8 + sw128(r1, n)]) + t4)
                : (reinterpret_cast<uint32_t*>(&s_x1[r1 * 4 + sw64(r1, n - 8)]) + t4);
            uint32_t u0 = *p0, u1 = *p1;
            float2 f0 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&u0));
            float2 f1 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&u1));
            *p0 = pack_bf2(f0.x + out_acc[4*n+0] + b2_0, f0.y + out_acc[4*n+1] + b2_1);
            *p1 = pack_bf2(f1.x + out_acc[4*n+2] + b2_0, f1.y + out_acc[4*n+3] + b2_1);
        }
        asm volatile("bar.sync %0, 128;" :: "r"(wg + 1) : "memory");

        #pragma unroll
        for (int idx = wtid; idx < 64 * C4; idx += 128) {
            int r = idx / C4;
            int c = idx - r * C4;
            int tok = r_wg0 + r;
            if (tok < t_end) {
                uint4 val = (c < 8) ? s_x0[r * 8 + sw128(r, c)] : s_x1[r * 4 + sw64(r, c - 8)];
                out_v[(img_base + tok) * C4 + c] = val;
            }
        }

        if constexpr (FUSE_RSX) {
            s1_rsx_accumulate(s_x0, s_x1, s_gh, st_next, N, img_base, r_wg0, row_in_wg, t_end, warp, lane, eps_next);
        }
        asm volatile("bar.sync %0, 128;" :: "r"(wg + 1) : "memory");
    }

    if constexpr (FUSE_RSX) {
        __syncthreads();
        if (tid < 96) {
            float s = 0.f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) s += s_gh[w * 96 + tid];
            part[((int64_t)b * CH + ch) * 96 + tid] = s;
        }
    }
}

// ============================================================================
// 1b. STAGE 0 w96 ZERO-TAIL m64n48k16 WGMMA FlashFFN (3 x 48 = 144!)
//     40% fewer WGMMA-SS issues, ZERO tail loop, spill-free s_gh, 2 CTAs/SM!
// ============================================================================
template <bool FUSE_RSX>
__global__ void __launch_bounds__(256, 2) wgmma_flash_ffn_s1_n48_k(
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
    int64_t N, int B, int HW, int TPC, int CH, float eps_next
) {
    constexpr int C = 96, C4 = 12, M = 144, M4 = 18, BM = 128;

    extern __shared__ __align__(128) uint4 smem[];
    uint4* s_W1g_0  = smem;                         // 144 * 8 uint4 (SW128)
    uint4* s_W1g_1  = s_W1g_0 + 144 * 8;            // 144 * 4 uint4 (SW64)
    uint4* s_W1v_0  = s_W1g_1 + 144 * 4;            // 144 * 8 uint4 (SW128)
    uint4* s_W1v_1  = s_W1v_0 + 144 * 8;            // 144 * 4 uint4 (SW64)
    // 3 chunks of 48 cols of W2f: each chunk has (96 * 4) SW64 + (96 * 2) SW32 = 96 * 6 uint4!
    uint4* s_W2f_48 = s_W1v_1 + 144 * 4;            // 3 * (96 * 6) uint4
    uint4* s_x_base = s_W2f_48 + 3 * 96 * 6;        // 2 * (64 * 12) uint4
    float* s_gh     = reinterpret_cast<float*>(s_x_base + 2 * 64 * 12);

    const int tid = threadIdx.x;
    const int wg = tid >> 7;
    const int wtid = tid & 127;
    const int warp_in_wg = wtid >> 5;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gID = lane >> 2;
    const int t4  = lane & 3;

    const int pid = blockIdx.x;
    const int b = pid / CH;
    const int ch = pid - b * CH;
    const int t_start = ch * TPC;
    const int t_end = min(HW, t_start + TPC);
    if (t_start >= t_end) return;

    for (int i = tid; i < M * C4; i += 256) {
        int r = i / C4;
        int c = i - r * C4;
        uint4 vg = __ldg(W1g_v + i);
        uint4 vv = __ldg(W1v_v + i);
        if (c < 8) {
            int sc = sw128(r, c);
            s_W1g_0[r * 8 + sc] = vg;
            s_W1v_0[r * 8 + sc] = vv;
        } else {
            int sc = sw64(r, c - 8);
            s_W1g_1[r * 4 + sc] = vg;
            s_W1v_1[r * 4 + sc] = vv;
        }
    }
    for (int i = tid; i < C * M4; i += 256) {
        int r = i / M4;
        int c = i - r * M4;
        uint4 v2 = __ldg(W2f_v + i);
        int ch_m = c / 6;           // 0, 1, 2
        int c_loc = c - ch_m * 6;   // 0..5
        uint4* dst = s_W2f_48 + ch_m * (96 * 6);
        if (c_loc < 4) dst[r * 4 + sw64(r, c_loc)] = v2;
        else           dst[96 * 4 + r * 2 + sw32(r, c_loc - 4)] = v2;
    }
    if constexpr (FUSE_RSX) {
        for (int i = tid; i < 8 * 96; i += 256) s_gh[i] = 0.f;
    }
    __syncthreads();

    uint4* s_x0 = s_x_base + wg * (64 * 12);
    uint4* s_x1 = s_x0 + 64 * 8;
    const uint32_t addr_x0   = smem_u32addr(s_x0);
    const uint32_t addr_x1   = smem_u32addr(s_x1);
    const uint32_t addr_w1g0 = smem_u32addr(s_W1g_0);
    const uint32_t addr_w1g1 = smem_u32addr(s_W1g_1);
    const uint32_t addr_w1v0 = smem_u32addr(s_W1v_0);
    const uint32_t addr_w1v1 = smem_u32addr(s_W1v_1);
    const uint32_t addr_w248 = smem_u32addr(s_W2f_48);

    const int64_t img_base = (int64_t)b * HW;
    const int row_base_wg = wg * 64;
    const int row_in_wg = warp_in_wg * 16;

    for (int t0 = t_start; t0 < t_end; t0 += BM) {
        const int r_wg0 = t0 + row_base_wg;

        #pragma unroll
        for (int idx = wtid; idx < 64 * C4; idx += 128) {
            int r = idx / C4;
            int c = idx - r * C4;
            int tok = r_wg0 + r;
            uint4 val = (tok < t_end) ? __ldg(x1_v + (img_base + tok) * C4 + c) : make_uint4(0, 0, 0, 0);
            if (c < 8) s_x0[r * 8 + sw128(r, c)] = val;
            else       s_x1[r * 4 + sw64(r, c - 8)] = val;
        }
        asm volatile("bar.sync %0, 128;" :: "r"(wg + 1) : "memory");

        int tok0 = r_wg0 + row_in_wg + gID;
        int tok1 = tok0 + 8;
        float mu0 = (tok0 < t_end) ? __ldg(st1 + img_base + tok0) : 0.f;
        float rs0 = (tok0 < t_end) ? __ldg(st1 + N + img_base + tok0) : 0.f;
        float mu1 = (tok1 < t_end) ? __ldg(st1 + img_base + tok1) : 0.f;
        float rs1 = (tok1 < t_end) ? __ldg(st1 + N + img_base + tok1) : 0.f;

        float out_acc[48];

        // 3 chunks of 48 = 144 (ZERO tail!)
        #pragma unroll 1
        for (int ch_m = 0; ch_m < 3; ++ch_m) {
            const int m0 = ch_m * 48;
            float g_acc[24], v_acc[24];

            wgmma_fence();
            {
                uint64_t da  = make_wgmma_desc(addr_x0, 1024, 1);
                uint64_t dbg = make_wgmma_desc(addr_w1g0 + m0 * 128, 1024, 1);
                uint64_t dbv = make_wgmma_desc(addr_w1v0 + m0 * 128, 1024, 1);
                wgmma_m64n48k16_ss<0>(g_acc, da, dbg);
                wgmma_m64n48k16_ss<0>(v_acc, da, dbv);
            }
            #pragma unroll
            for (int ks = 1; ks < 4; ++ks) {
                uint64_t da  = make_wgmma_desc(addr_x0 + ks * 32, 1024, 1);
                uint64_t dbg = make_wgmma_desc(addr_w1g0 + m0 * 128 + ks * 32, 1024, 1);
                uint64_t dbv = make_wgmma_desc(addr_w1v0 + m0 * 128 + ks * 32, 1024, 1);
                wgmma_m64n48k16_ss<1>(g_acc, da, dbg);
                wgmma_m64n48k16_ss<1>(v_acc, da, dbv);
            }
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                uint64_t da  = make_wgmma_desc(addr_x1 + ks * 32, 512, 2);
                uint64_t dbg = make_wgmma_desc(addr_w1g1 + m0 * 64 + ks * 32, 512, 2);
                uint64_t dbv = make_wgmma_desc(addr_w1v1 + m0 * 64 + ks * 32, 512, 2);
                wgmma_m64n48k16_ss<1>(g_acc, da, dbg);
                wgmma_m64n48k16_ss<1>(v_acc, da, dbv);
            }
            wgmma_commit();
            wgmma_wait<0>();

            uint32_t va[3][4];
            #pragma unroll
            for (int kb = 0; kb < 3; ++kb) {
                int nbL = 2 * kb, nbR = 2 * kb + 1;
                int cL0 = m0 + nbL * 8 + 2 * t4, cL1 = cL0 + 1;
                int cR0 = m0 + nbR * 8 + 2 * t4, cR1 = cR0 + 1;
                va[kb][0] = pack_bf2(
                    fast_silu(rs0 * (g_acc[4*nbL+0] - mu0 * __ldg(s1 + cL0)) + __ldg(bf1 + cL0)) *
                              (rs0 * (v_acc[4*nbL+0] - mu0 * __ldg(s1 + M + cL0)) + __ldg(bf1 + M + cL0)),
                    fast_silu(rs0 * (g_acc[4*nbL+1] - mu0 * __ldg(s1 + cL1)) + __ldg(bf1 + cL1)) *
                              (rs0 * (v_acc[4*nbL+1] - mu0 * __ldg(s1 + M + cL1)) + __ldg(bf1 + M + cL1)));
                va[kb][1] = pack_bf2(
                    fast_silu(rs1 * (g_acc[4*nbL+2] - mu1 * __ldg(s1 + cL0)) + __ldg(bf1 + cL0)) *
                              (rs1 * (v_acc[4*nbL+2] - mu1 * __ldg(s1 + M + cL0)) + __ldg(bf1 + M + cL0)),
                    fast_silu(rs1 * (g_acc[4*nbL+3] - mu1 * __ldg(s1 + cL1)) + __ldg(bf1 + cL1)) *
                              (rs1 * (v_acc[4*nbL+3] - mu1 * __ldg(s1 + M + cL1)) + __ldg(bf1 + M + cL1)));
                va[kb][2] = pack_bf2(
                    fast_silu(rs0 * (g_acc[4*nbR+0] - mu0 * __ldg(s1 + cR0)) + __ldg(bf1 + cR0)) *
                              (rs0 * (v_acc[4*nbR+0] - mu0 * __ldg(s1 + M + cR0)) + __ldg(bf1 + M + cR0)),
                    fast_silu(rs0 * (g_acc[4*nbR+1] - mu0 * __ldg(s1 + cR1)) + __ldg(bf1 + cR1)) *
                              (rs0 * (v_acc[4*nbR+1] - mu0 * __ldg(s1 + M + cR1)) + __ldg(bf1 + M + cR1)));
                va[kb][3] = pack_bf2(
                    fast_silu(rs1 * (g_acc[4*nbR+2] - mu1 * __ldg(s1 + cR0)) + __ldg(bf1 + cR0)) *
                              (rs1 * (v_acc[4*nbR+2] - mu1 * __ldg(s1 + M + cR0)) + __ldg(bf1 + M + cR0)),
                    fast_silu(rs1 * (g_acc[4*nbR+3] - mu1 * __ldg(s1 + cR1)) + __ldg(bf1 + cR1)) *
                              (rs1 * (v_acc[4*nbR+3] - mu1 * __ldg(s1 + M + cR1)) + __ldg(bf1 + M + cR1)));
            }

            const uint32_t w2_base = addr_w248 + ch_m * (96 * 96);
            wgmma_fence();
            if (ch_m == 0) wgmma_m64n96k16_rs<0>(out_acc, va[0][0], va[0][1], va[0][2], va[0][3], make_wgmma_desc(w2_base, 512, 2));
            else           wgmma_m64n96k16_rs<1>(out_acc, va[0][0], va[0][1], va[0][2], va[0][3], make_wgmma_desc(w2_base, 512, 2));
            wgmma_m64n96k16_rs<1>(out_acc, va[1][0], va[1][1], va[1][2], va[1][3], make_wgmma_desc(w2_base + 32, 512, 2));
            wgmma_m64n96k16_rs<1>(out_acc, va[2][0], va[2][1], va[2][2], va[2][3], make_wgmma_desc(w2_base + 96 * 64, 256, 3));
            wgmma_commit();
            wgmma_wait<0>();
        }

        const int r0 = row_in_wg + gID;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int n = 0; n < 12; ++n) {
            int col = n * 8 + 2 * t4;
            float b2_0 = __ldg(b2 + col), b2_1 = __ldg(b2 + col + 1);
            uint32_t* p0 = (n < 8)
                ? (reinterpret_cast<uint32_t*>(&s_x0[r0 * 8 + sw128(r0, n)]) + t4)
                : (reinterpret_cast<uint32_t*>(&s_x1[r0 * 4 + sw64(r0, n - 8)]) + t4);
            uint32_t* p1 = (n < 8)
                ? (reinterpret_cast<uint32_t*>(&s_x0[r1 * 8 + sw128(r1, n)]) + t4)
                : (reinterpret_cast<uint32_t*>(&s_x1[r1 * 4 + sw64(r1, n - 8)]) + t4);
            uint32_t u0 = *p0, u1 = *p1;
            float2 f0 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&u0));
            float2 f1 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&u1));
            *p0 = pack_bf2(f0.x + out_acc[4*n+0] + b2_0, f0.y + out_acc[4*n+1] + b2_1);
            *p1 = pack_bf2(f1.x + out_acc[4*n+2] + b2_0, f1.y + out_acc[4*n+3] + b2_1);
        }
        asm volatile("bar.sync %0, 128;" :: "r"(wg + 1) : "memory");

        #pragma unroll
        for (int idx = wtid; idx < 64 * C4; idx += 128) {
            int r = idx / C4;
            int c = idx - r * C4;
            int tok = r_wg0 + r;
            if (tok < t_end) {
                uint4 val = (c < 8) ? s_x0[r * 8 + sw128(r, c)] : s_x1[r * 4 + sw64(r, c - 8)];
                out_v[(img_base + tok) * C4 + c] = val;
            }
        }

        if constexpr (FUSE_RSX) {
            s1_rsx_accumulate(s_x0, s_x1, s_gh, st_next, N, img_base, r_wg0, row_in_wg, t_end, warp, lane, eps_next);
        }
        asm volatile("bar.sync %0, 128;" :: "r"(wg + 1) : "memory");
    }

    if constexpr (FUSE_RSX) {
        __syncthreads();
        if (tid < 96) {
            float s = 0.f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) s += s_gh[w * 96 + tid];
            part[((int64_t)b * CH + ch) * 96 + tid] = s;
        }
    }
}

// ============================================================================
// 2. STAGE 0 w128 WGMMA FlashFFN (C=128, M=192) — ALL 3 WEIGHTS PINNED IN SMEM!
//    W1g (48 KB SW128) + W1v (48 KB SW128) + W2f (48 KB SW64) + s_x (32 KB) + s_gh (4 KB) = 184 KB!
//    6 x proven m64n32k16_ss (40 regs!) + m64n128k16_rs -> ZERO spills, ZERO HBM weight reloads!
// ============================================================================
template <bool FUSE_RSX>
__global__ void __launch_bounds__(256, 1) wgmma_flash_ffn_w128_s0_k(
    const uint4* __restrict__ x1_v,      // (N, 16) uint4 (= 128 bf16)
    const uint4* __restrict__ W1g_v,     // (192, 16) uint4
    const uint4* __restrict__ W1v_v,     // (192, 16) uint4
    const uint4* __restrict__ W2f_v,     // (128, 24) uint4 (= 192 bf16)
    const float* __restrict__ s1,        // (384,)
    const float* __restrict__ bf1,       // (384,)
    const float* __restrict__ st1,       // (2, N)
    const float* __restrict__ b2,        // (128,)
    uint4* __restrict__ out_v,           // (N, 16) uint4
    float* __restrict__ st_next,
    float* __restrict__ part,
    int64_t N, int B, int HW, int TPC, int CH, float eps_next
) {
    constexpr int C = 128, C4 = 16, M = 192, M4 = 24, BM = 128;

    extern __shared__ __align__(128) uint4 smem[];
    // 2 SW128 slabs each for W1g and W1v: 2 * (192 * 8) uint4 = 49,152 B each
    uint4* s_W1g    = smem;
    uint4* s_W1v    = s_W1g + 2 * 192 * 8;
    // 6 SW64 slabs for W2f: 6 * (128 * 4) uint4 = 49,152 B (matches proven sbo=512, swizzle=2!)
    uint4* s_W2f    = s_W1v + 2 * 192 * 8;
    // 2 warpgroups x 2 SW128 slabs of (64 * 8) uint4 = 32,768 B
    uint4* s_x_base = s_W2f + 6 * 128 * 4;
    float* s_gh     = reinterpret_cast<float*>(s_x_base + 2 * 2 * 64 * 8);

    const int tid = threadIdx.x;
    const int wg = tid >> 7;
    const int wtid = tid & 127;
    const int warp_in_wg = wtid >> 5;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gID = lane >> 2;
    const int t4  = lane & 3;

    const int pid = blockIdx.x;
    const int b = pid / CH;
    const int ch = pid - b * CH;
    const int t_start = ch * TPC;
    const int t_end = min(HW, t_start + TPC);
    if (t_start >= t_end) return;

    for (int i = tid; i < M * C4; i += 256) {
        int r = i >> 4;
        int c = i & 15;
        int slab = c >> 3;
        int sc = sw128(r, c & 7);
        s_W1g[slab * (192 * 8) + r * 8 + sc] = __ldg(W1g_v + i);
        s_W1v[slab * (192 * 8) + r * 8 + sc] = __ldg(W1v_v + i);
    }
    for (int i = tid; i < C * M4; i += 256) {
        int r = i / M4;
        int c = i - r * M4;
        int slab = c >> 2;  // 0..5
        s_W2f[slab * (128 * 4) + r * 4 + sw64(r, c & 3)] = __ldg(W2f_v + i);
    }
    if constexpr (FUSE_RSX) {
        for (int i = tid; i < 8 * 128; i += 256) s_gh[i] = 0.f;
    }
    __syncthreads();

    uint4* s_x_wg = s_x_base + wg * (2 * 64 * 8);
    const uint32_t addr_x_wg = smem_u32addr(s_x_wg);
    const uint32_t addr_w1g  = smem_u32addr(s_W1g);
    const uint32_t addr_w1v  = smem_u32addr(s_W1v);
    const uint32_t addr_w2f  = smem_u32addr(s_W2f);

    const int64_t img_base = (int64_t)b * HW;
    const int row_base_wg = wg * 64;
    const int row_in_wg = warp_in_wg * 16;

    for (int t0 = t_start; t0 < t_end; t0 += BM) {
        const int r_wg0 = t0 + row_base_wg;

        #pragma unroll
        for (int idx = wtid; idx < 64 * C4; idx += 128) {
            int r = idx >> 4;
            int c = idx & 15;
            int slab = c >> 3;
            int tok = r_wg0 + r;
            uint4 val = (tok < t_end) ? __ldg(x1_v + (img_base + tok) * C4 + c) : make_uint4(0, 0, 0, 0);
            s_x_wg[slab * (64 * 8) + r * 8 + sw128(r, c & 7)] = val;
        }
        asm volatile("bar.sync %0, 128;" :: "r"(wg + 1) : "memory");

        int tok0 = r_wg0 + row_in_wg + gID;
        int tok1 = tok0 + 8;
        float mu0 = (tok0 < t_end) ? __ldg(st1 + img_base + tok0) : 0.f;
        float rs0 = (tok0 < t_end) ? __ldg(st1 + N + img_base + tok0) : 0.f;
        float mu1 = (tok1 < t_end) ? __ldg(st1 + img_base + tok1) : 0.f;
        float rs1 = (tok1 < t_end) ? __ldg(st1 + N + img_base + tok1) : 0.f;

        float out_acc[64];
        #pragma unroll
        for (int i = 0; i < 64; ++i) out_acc[i] = 0.f;

        // 6 chunks of 32 = 192 (40 regs instead of 80 -> zero register spills!)
        #pragma unroll 1
        for (int ch_m = 0; ch_m < 6; ++ch_m) {
            const int m0 = ch_m * 32;
            float g_acc[16], v_acc[16];

            wgmma_fence();
            {
                const uint32_t ax_s  = addr_x_wg;
                const uint32_t awg_s = addr_w1g + m0 * 128;
                const uint32_t awv_s = addr_w1v + m0 * 128;
                uint64_t da  = make_wgmma_desc(ax_s, 1024, 1);
                uint64_t dbg = make_wgmma_desc(awg_s, 1024, 1);
                uint64_t dbv = make_wgmma_desc(awv_s, 1024, 1);
                wgmma_m64n32k16_ss<0>(g_acc, da, dbg);
                wgmma_m64n32k16_ss<0>(v_acc, da, dbv);
                #pragma unroll
                for (int ks = 1; ks < 4; ++ks) {
                    uint64_t da_k  = make_wgmma_desc(ax_s  + ks * 32, 1024, 1);
                    uint64_t dbg_k = make_wgmma_desc(awg_s + ks * 32, 1024, 1);
                    uint64_t dbv_k = make_wgmma_desc(awv_s + ks * 32, 1024, 1);
                    wgmma_m64n32k16_ss<1>(g_acc, da_k, dbg_k);
                    wgmma_m64n32k16_ss<1>(v_acc, da_k, dbv_k);
                }
            }
            {
                const uint32_t ax_s  = addr_x_wg + 64 * 128;
                const uint32_t awg_s = addr_w1g  + 192 * 128 + m0 * 128;
                const uint32_t awv_s = addr_w1v  + 192 * 128 + m0 * 128;
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    uint64_t da_k  = make_wgmma_desc(ax_s  + ks * 32, 1024, 1);
                    uint64_t dbg_k = make_wgmma_desc(awg_s + ks * 32, 1024, 1);
                    uint64_t dbv_k = make_wgmma_desc(awv_s + ks * 32, 1024, 1);
                    wgmma_m64n32k16_ss<1>(g_acc, da_k, dbg_k);
                    wgmma_m64n32k16_ss<1>(v_acc, da_k, dbv_k);
                }
            }
            wgmma_commit();
            wgmma_wait<0>();

            uint32_t va[2][4];
            #pragma unroll
            for (int kb = 0; kb < 2; ++kb) {
                int nbL = 2 * kb, nbR = 2 * kb + 1;
                int cL0 = m0 + nbL * 8 + 2 * t4, cL1 = cL0 + 1;
                int cR0 = m0 + nbR * 8 + 2 * t4, cR1 = cR0 + 1;
                va[kb][0] = pack_bf2(
                    fast_silu(rs0 * (g_acc[4*nbL+0] - mu0 * __ldg(s1 + cL0)) + __ldg(bf1 + cL0)) *
                              (rs0 * (v_acc[4*nbL+0] - mu0 * __ldg(s1 + M + cL0)) + __ldg(bf1 + M + cL0)),
                    fast_silu(rs0 * (g_acc[4*nbL+1] - mu0 * __ldg(s1 + cL1)) + __ldg(bf1 + cL1)) *
                              (rs0 * (v_acc[4*nbL+1] - mu0 * __ldg(s1 + M + cL1)) + __ldg(bf1 + M + cL1)));
                va[kb][1] = pack_bf2(
                    fast_silu(rs1 * (g_acc[4*nbL+2] - mu1 * __ldg(s1 + cL0)) + __ldg(bf1 + cL0)) *
                              (rs1 * (v_acc[4*nbL+2] - mu1 * __ldg(s1 + M + cL0)) + __ldg(bf1 + M + cL0)),
                    fast_silu(rs1 * (g_acc[4*nbL+3] - mu1 * __ldg(s1 + cL1)) + __ldg(bf1 + cL1)) *
                              (rs1 * (v_acc[4*nbL+3] - mu1 * __ldg(s1 + M + cL1)) + __ldg(bf1 + M + cL1)));
                va[kb][2] = pack_bf2(
                    fast_silu(rs0 * (g_acc[4*nbR+0] - mu0 * __ldg(s1 + cR0)) + __ldg(bf1 + cR0)) *
                              (rs0 * (v_acc[4*nbR+0] - mu0 * __ldg(s1 + M + cR0)) + __ldg(bf1 + M + cR0)),
                    fast_silu(rs0 * (g_acc[4*nbR+1] - mu0 * __ldg(s1 + cR1)) + __ldg(bf1 + cR1)) *
                              (rs0 * (v_acc[4*nbR+1] - mu0 * __ldg(s1 + M + cR1)) + __ldg(bf1 + M + cR1)));
                va[kb][3] = pack_bf2(
                    fast_silu(rs1 * (g_acc[4*nbR+2] - mu1 * __ldg(s1 + cR0)) + __ldg(bf1 + cR0)) *
                              (rs1 * (v_acc[4*nbR+2] - mu1 * __ldg(s1 + M + cR0)) + __ldg(bf1 + M + cR0)),
                    fast_silu(rs1 * (g_acc[4*nbR+3] - mu1 * __ldg(s1 + cR1)) + __ldg(bf1 + cR1)) *
                              (rs1 * (v_acc[4*nbR+3] - mu1 * __ldg(s1 + M + cR1)) + __ldg(bf1 + M + cR1)));
            }

            const uint32_t w2_base = addr_w2f + ch_m * (128 * 64);
            wgmma_fence();
            wgmma_m64n128k16_rs<1>(out_acc, va[0][0], va[0][1], va[0][2], va[0][3], make_wgmma_desc(w2_base, 512, 2));
            wgmma_m64n128k16_rs<1>(out_acc, va[1][0], va[1][1], va[1][2], va[1][3], make_wgmma_desc(w2_base + 32, 512, 2));
            wgmma_commit();
            wgmma_wait<0>();
        }

        const int r0 = row_in_wg + gID;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int n = 0; n < 16; ++n) {
            int slab = n >> 3;
            int c16  = n & 7;
            int col = n * 8 + 2 * t4;
            float b2_0 = __ldg(b2 + col), b2_1 = __ldg(b2 + col + 1);
            uint32_t* p0 = reinterpret_cast<uint32_t*>(&s_x_wg[slab * (64 * 8) + r0 * 8 + sw128(r0, c16)]) + t4;
            uint32_t* p1 = reinterpret_cast<uint32_t*>(&s_x_wg[slab * (64 * 8) + r1 * 8 + sw128(r1, c16)]) + t4;
            uint32_t u0 = *p0, u1 = *p1;
            float2 f0 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&u0));
            float2 f1 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&u1));
            *p0 = pack_bf2(f0.x + out_acc[4*n+0] + b2_0, f0.y + out_acc[4*n+1] + b2_1);
            *p1 = pack_bf2(f1.x + out_acc[4*n+2] + b2_0, f1.y + out_acc[4*n+3] + b2_1);
        }
        asm volatile("bar.sync %0, 128;" :: "r"(wg + 1) : "memory");

        #pragma unroll
        for (int idx = wtid; idx < 64 * C4; idx += 128) {
            int r = idx >> 4;
            int c = idx & 15;
            int slab = c >> 3;
            int tok = r_wg0 + r;
            if (tok < t_end) {
                out_v[(img_base + tok) * C4 + c] = s_x_wg[slab * (64 * 8) + r * 8 + sw128(r, c & 7)];
            }
        }

        if constexpr (FUSE_RSX) {
            const int half = lane >> 4;
            const int l16  = lane & 15;
            const int c_a  = l16 >> 2;   // 0..3
            const int e2   = l16 & 3;    // 0..3 (bfloat162)
            float g0 = 0.f, g1 = 0.f, g2 = 0.f, g3 = 0.f;
            float g4 = 0.f, g5 = 0.f, g6 = 0.f, g7 = 0.f;
            #pragma unroll 4
            for (int rl = 0; rl < 16; rl += 2) {
                int r = row_in_wg + rl + half;
                int tok = r_wg0 + r;
                if (tok < t_end) {
                    const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&s_x_wg[0 * (64 * 8) + r * 8 + sw128(r, c_a)]);
                    const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&s_x_wg[0 * (64 * 8) + r * 8 + sw128(r, c_a + 4)]);
                    const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&s_x_wg[1 * (64 * 8) + r * 8 + sw128(r, c_a)]);
                    const __nv_bfloat162* p3 = reinterpret_cast<const __nv_bfloat162*>(&s_x_wg[1 * (64 * 8) + r * 8 + sw128(r, c_a + 4)]);
                    float2 v0 = __bfloat1622float2(p0[e2]);
                    float2 v1 = __bfloat1622float2(p1[e2]);
                    float2 v2 = __bfloat1622float2(p2[e2]);
                    float2 v3 = __bfloat1622float2(p3[e2]);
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
                wg_gh[2 * lane]          += g0;
                wg_gh[2 * lane + 1]      += g1;
                wg_gh[32 + 2 * lane]     += g2;
                wg_gh[32 + 2 * lane + 1] += g3;
                wg_gh[64 + 2 * lane]     += g4;
                wg_gh[64 + 2 * lane + 1] += g5;
                wg_gh[96 + 2 * lane]     += g6;
                wg_gh[96 + 2 * lane + 1] += g7;
            }
        }
        asm volatile("bar.sync %0, 128;" :: "r"(wg + 1) : "memory");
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
// 3. STAGE 1 w96 WGMMA FlashFFN (C=192, M=288) — 3 warpgroups (BM=192, 384 thr!)
//    1.5x weight reuse from SMEM/L2 + 1.5x active warpgroups/SM + spill-free s_gh!
// ============================================================================
template <bool FUSE_RSX>
__global__ void __launch_bounds__(384, 1) wgmma_flash_ffn_s2_k(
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
    constexpr int C = 192, C4 = 24, M = 288, M4 = 36, BM = 192;
    constexpr int W_CHUNK_U4 = 32 * 24 * 2 + 192 * 4;  // 2304 uint4 (36,864 B)

    extern __shared__ __align__(128) uint4 smem[];
    uint4* s_W_buf[2] = { smem, smem + W_CHUNK_U4 };
    uint4* s_x_base   = smem + 2 * W_CHUNK_U4;          // 3 warpgroups x (64 * 24) uint4 = 73,728 B
    float* s_gh       = reinterpret_cast<float*>(s_x_base + 3 * 64 * 24); // 12 * 192 * 4 = 9,216 B

    const int tid = threadIdx.x;        // 0..383
    const int wg = tid >> 7;            // 0..2
    const int wtid = tid & 127;
    const int warp_in_wg = wtid >> 5;
    const int warp = tid >> 5;          // 0..11
    const int lane = tid & 31;
    const int gID = lane >> 2;
    const int t4  = lane & 3;

    const int pid = blockIdx.x;
    const int b = pid / CH;
    const int ch = pid - b * CH;
    const int t_start = ch * TPC;
    const int t_end = min(HW, t_start + TPC);
    if (t_start >= t_end) return;

    if constexpr (FUSE_RSX) {
        for (int i = tid; i < 12 * 192; i += 384) s_gh[i] = 0.f;
    }

    auto load_w_chunk = [&](int m_chunk, int buf_idx) {
        const int m0 = m_chunk * 32;
        const int m4_0 = m_chunk * 4;
        uint4* s_w1g = s_W_buf[buf_idx];
        uint4* s_w1v = s_w1g + 32 * 24;
        uint4* s_w2f = s_w1v + 32 * 24;
        #pragma unroll
        for (int i = tid; i < 32 * C4; i += 384) {
            int r = i / C4;
            int c = i - r * C4;
            int slab = c >> 3;
            int sc = sw128(r, c & 7);
            s_w1g[slab * (32 * 8) + r * 8 + sc] = __ldg(W1g_v + (m0 + r) * C4 + c);
            s_w1v[slab * (32 * 8) + r * 8 + sc] = __ldg(W1v_v + (m0 + r) * C4 + c);
        }
        #pragma unroll
        for (int i = tid; i < C * 4; i += 384) {
            int r = i >> 2;
            int c = i & 3;
            s_w2f[r * 4 + sw64(r, c)] = __ldg(W2f_v + r * M4 + m4_0 + c);
        }
    };

    uint4* s_x_wg = s_x_base + wg * (64 * 24);
    const uint32_t addr_x_wg = smem_u32addr(s_x_wg);
    const int64_t img_base = (int64_t)b * HW;
    const int row_base_wg = wg * 64;
    const int row_in_wg = warp_in_wg * 16;

    for (int t0 = t_start; t0 < t_end; t0 += BM) {
        const int r_wg0 = t0 + row_base_wg;

        #pragma unroll
        for (int idx = wtid; idx < 64 * C4; idx += 128) {
            int r = idx / C4;
            int c = idx - r * C4;
            int slab = c >> 3;
            int tok = r_wg0 + r;
            uint4 val = (tok < t_end) ? __ldg(x1_v + (img_base + tok) * C4 + c) : make_uint4(0, 0, 0, 0);
            s_x_wg[slab * (64 * 8) + r * 8 + sw128(r, c & 7)] = val;
        }
        load_w_chunk(0, 0);
        __syncthreads();

        int tok0 = r_wg0 + row_in_wg + gID;
        int tok1 = tok0 + 8;
        float mu0 = (tok0 < t_end) ? __ldg(st1 + img_base + tok0) : 0.f;
        float rs0 = (tok0 < t_end) ? __ldg(st1 + N + img_base + tok0) : 0.f;
        float mu1 = (tok1 < t_end) ? __ldg(st1 + img_base + tok1) : 0.f;
        float rs1 = (tok1 < t_end) ? __ldg(st1 + N + img_base + tok1) : 0.f;

        float out_lo[48], out_hi[48];

        #pragma unroll 1
        for (int ch_m = 0; ch_m < 9; ++ch_m) {
            const int cur = ch_m & 1;
            const int nxt = cur ^ 1;
            const int m0 = ch_m * 32;
            const uint32_t addr_w1g = smem_u32addr(s_W_buf[cur]);
            const uint32_t addr_w1v = addr_w1g + 32 * 24 * 16;
            const uint32_t addr_w2f = addr_w1v + 32 * 24 * 16;

            float g_acc[16], v_acc[16];

            wgmma_fence();
            #pragma unroll
            for (int slab = 0; slab < 3; ++slab) {
                const uint32_t ax_s  = addr_x_wg + slab * (64 * 128);
                const uint32_t awg_s = addr_w1g  + slab * (32 * 128);
                const uint32_t awv_s = addr_w1v  + slab * (32 * 128);
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    uint64_t da  = make_wgmma_desc(ax_s  + ks * 32, 1024, 1);
                    uint64_t dbg = make_wgmma_desc(awg_s + ks * 32, 1024, 1);
                    uint64_t dbv = make_wgmma_desc(awv_s + ks * 32, 1024, 1);
                    if (slab == 0 && ks == 0) {
                        wgmma_m64n32k16_ss<0>(g_acc, da, dbg);
                        wgmma_m64n32k16_ss<0>(v_acc, da, dbv);
                    } else {
                        wgmma_m64n32k16_ss<1>(g_acc, da, dbg);
                        wgmma_m64n32k16_ss<1>(v_acc, da, dbv);
                    }
                }
            }
            wgmma_commit();
            if (ch_m + 1 < 9) load_w_chunk(ch_m + 1, nxt);
            wgmma_wait<0>();

            uint32_t va[2][4];
            #pragma unroll
            for (int kb = 0; kb < 2; ++kb) {
                int nbL = 2 * kb, nbR = 2 * kb + 1;
                int cL0 = m0 + nbL * 8 + 2 * t4, cL1 = cL0 + 1;
                int cR0 = m0 + nbR * 8 + 2 * t4, cR1 = cR0 + 1;
                va[kb][0] = pack_bf2(
                    fast_silu(rs0 * (g_acc[4*nbL+0] - mu0 * __ldg(s1 + cL0)) + __ldg(bf1 + cL0)) *
                              (rs0 * (v_acc[4*nbL+0] - mu0 * __ldg(s1 + M + cL0)) + __ldg(bf1 + M + cL0)),
                    fast_silu(rs0 * (g_acc[4*nbL+1] - mu0 * __ldg(s1 + cL1)) + __ldg(bf1 + cL1)) *
                              (rs0 * (v_acc[4*nbL+1] - mu0 * __ldg(s1 + M + cL1)) + __ldg(bf1 + M + cL1)));
                va[kb][1] = pack_bf2(
                    fast_silu(rs1 * (g_acc[4*nbL+2] - mu1 * __ldg(s1 + cL0)) + __ldg(bf1 + cL0)) *
                              (rs1 * (v_acc[4*nbL+2] - mu1 * __ldg(s1 + M + cL0)) + __ldg(bf1 + M + cL0)),
                    fast_silu(rs1 * (g_acc[4*nbL+3] - mu1 * __ldg(s1 + cL1)) + __ldg(bf1 + cL1)) *
                              (rs1 * (v_acc[4*nbL+3] - mu1 * __ldg(s1 + M + cL1)) + __ldg(bf1 + M + cL1)));
                va[kb][2] = pack_bf2(
                    fast_silu(rs0 * (g_acc[4*nbR+0] - mu0 * __ldg(s1 + cR0)) + __ldg(bf1 + cR0)) *
                              (rs0 * (v_acc[4*nbR+0] - mu0 * __ldg(s1 + M + cR0)) + __ldg(bf1 + M + cR0)),
                    fast_silu(rs0 * (g_acc[4*nbR+1] - mu0 * __ldg(s1 + cR1)) + __ldg(bf1 + cR1)) *
                              (rs0 * (v_acc[4*nbR+1] - mu0 * __ldg(s1 + M + cR1)) + __ldg(bf1 + M + cR1)));
                va[kb][3] = pack_bf2(
                    fast_silu(rs1 * (g_acc[4*nbR+2] - mu1 * __ldg(s1 + cR0)) + __ldg(bf1 + cR0)) *
                              (rs1 * (v_acc[4*nbR+2] - mu1 * __ldg(s1 + M + cR0)) + __ldg(bf1 + M + cR0)),
                    fast_silu(rs1 * (g_acc[4*nbR+3] - mu1 * __ldg(s1 + cR1)) + __ldg(bf1 + cR1)) *
                              (rs1 * (v_acc[4*nbR+3] - mu1 * __ldg(s1 + M + cR1)) + __ldg(bf1 + M + cR1)));
            }

            wgmma_fence();
            if (ch_m == 0) {
                wgmma_m64n96k16_rs<0>(out_lo, va[0][0], va[0][1], va[0][2], va[0][3], make_wgmma_desc(addr_w2f, 512, 2));
                wgmma_m64n96k16_rs<0>(out_hi, va[0][0], va[0][1], va[0][2], va[0][3], make_wgmma_desc(addr_w2f + 96 * 64, 512, 2));
            } else {
                wgmma_m64n96k16_rs<1>(out_lo, va[0][0], va[0][1], va[0][2], va[0][3], make_wgmma_desc(addr_w2f, 512, 2));
                wgmma_m64n96k16_rs<1>(out_hi, va[0][0], va[0][1], va[0][2], va[0][3], make_wgmma_desc(addr_w2f + 96 * 64, 512, 2));
            }
            wgmma_m64n96k16_rs<1>(out_lo, va[1][0], va[1][1], va[1][2], va[1][3], make_wgmma_desc(addr_w2f + 32, 512, 2));
            wgmma_m64n96k16_rs<1>(out_hi, va[1][0], va[1][1], va[1][2], va[1][3], make_wgmma_desc(addr_w2f + 96 * 64 + 32, 512, 2));
            wgmma_commit();
            wgmma_wait<0>();
            __syncthreads();
        }

        const int r0 = row_in_wg + gID;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int n = 0; n < 12; ++n) {
            int slab_l = n >> 3, c16_l = n & 7;
            uint32_t* pl0 = reinterpret_cast<uint32_t*>(&s_x_wg[slab_l * (64 * 8) + r0 * 8 + sw128(r0, c16_l)]) + t4;
            uint32_t* pl1 = reinterpret_cast<uint32_t*>(&s_x_wg[slab_l * (64 * 8) + r1 * 8 + sw128(r1, c16_l)]) + t4;
            int cl = n * 8 + 2 * t4;
            float b_l0 = __ldg(b2 + cl), b_l1 = __ldg(b2 + cl + 1);
            uint32_t ul0 = *pl0, ul1 = *pl1;
            float2 fl0 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&ul0));
            float2 fl1 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&ul1));
            *pl0 = pack_bf2(fl0.x + out_lo[4*n+0] + b_l0, fl0.y + out_lo[4*n+1] + b_l1);
            *pl1 = pack_bf2(fl1.x + out_lo[4*n+2] + b_l0, fl1.y + out_lo[4*n+3] + b_l1);

            int nh = 12 + n;
            int slab_h = nh >> 3, c16_h = nh & 7;
            uint32_t* ph0 = reinterpret_cast<uint32_t*>(&s_x_wg[slab_h * (64 * 8) + r0 * 8 + sw128(r0, c16_h)]) + t4;
            uint32_t* ph1 = reinterpret_cast<uint32_t*>(&s_x_wg[slab_h * (64 * 8) + r1 * 8 + sw128(r1, c16_h)]) + t4;
            int ch_c = 96 + n * 8 + 2 * t4;
            float b_h0 = __ldg(b2 + ch_c), b_h1 = __ldg(b2 + ch_c + 1);
            uint32_t uh0 = *ph0, uh1 = *ph1;
            float2 fh0 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&uh0));
            float2 fh1 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&uh1));
            *ph0 = pack_bf2(fh0.x + out_hi[4*n+0] + b_h0, fh0.y + out_hi[4*n+1] + b_h1);
            *ph1 = pack_bf2(fh1.x + out_hi[4*n+2] + b_h0, fh1.y + out_hi[4*n+3] + b_h1);
        }
        asm volatile("bar.sync %0, 128;" :: "r"(wg + 1) : "memory");

        #pragma unroll
        for (int idx = wtid; idx < 64 * C4; idx += 128) {
            int r = idx / C4;
            int c = idx - r * C4;
            int slab = c >> 3;
            int tok = r_wg0 + r;
            if (tok < t_end) {
                out_v[(img_base + tok) * C4 + c] = s_x_wg[slab * (64 * 8) + r * 8 + sw128(r, c & 7)];
            }
        }

        if constexpr (FUSE_RSX) {
            const int c_a = lane >> 2;  // 0..7
            const int e2  = lane & 3;   // 0..3 (bfloat162)
            float g[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            #pragma unroll 2
            for (int rl = 0; rl < 16; ++rl) {
                int r = row_in_wg + rl;
                int tok = r_wg0 + r;
                if (tok < t_end) {
                    float2 v[3];
                    float sum = 0.f;
                    #pragma unroll
                    for (int s = 0; s < 3; ++s) {
                        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&s_x_wg[s * (64 * 8) + r * 8 + sw128(r, c_a)]);
                        v[s] = __bfloat1622float2(p[e2]);
                        sum += v[s].x + v[s].y;
                    }
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, off);
                    float mean = sum * (1.0f / 192.0f);
                    float vs = 0.f;
                    #pragma unroll
                    for (int s = 0; s < 3; ++s) {
                        v[s].x -= mean; v[s].y -= mean;
                        vs += v[s].x * v[s].x + v[s].y * v[s].y;
                    }
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) vs += __shfl_xor_sync(0xffffffff, vs, off);
                    float rstd = rsqrtf(vs * (1.0f / 192.0f) + eps_next);
                    if (lane == 0) {
                        int64_t row_i = img_base + tok;
                        st_next[row_i] = mean;
                        st_next[N + row_i] = rstd;
                    }
                    #pragma unroll
                    for (int s = 0; s < 3; ++s) {
                        g[2 * s]     += v[s].x * rstd;
                        g[2 * s + 1] += v[s].y * rstd;
                    }
                }
            }
            float* wg_gh = s_gh + warp * 192;
            #pragma unroll
            for (int s = 0; s < 3; ++s) {
                wg_gh[s * 64 + 2 * lane]     += g[2 * s];
                wg_gh[s * 64 + 2 * lane + 1] += g[2 * s + 1];
            }
        }
        __syncthreads();
    }

    if constexpr (FUSE_RSX) {
        if (tid < 192) {
            float s = 0.f;
            #pragma unroll
            for (int w = 0; w < 12; ++w) s += s_gh[w * 192 + tid];
            part[((int64_t)b * CH + ch) * 192 + tid] = s;
        }
    }
}

static void ensure_smem(const void* fn, int bytes) {
    cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
}

std::vector<torch::Tensor> wgmma_flash_ffn_infer(
    torch::Tensor x1, torch::Tensor W1g, torch::Tensor W1v, torch::Tensor W2f,
    torch::Tensor s1, torch::Tensor bf1, torch::Tensor st1, torch::Tensor b2,
    torch::Tensor out, int64_t B, int64_t HW, double eps_next, bool fuse_rsx, int64_t variant
) {
    const int64_t N = x1.size(0);
    const int C = (int)x1.size(1);
    TORCH_CHECK(C == 96 || C == 128 || C == 192, "wgmma_flash_ffn_infer supports C=96, 128, or 192");
    auto stream = at::cuda::getCurrentCUDAStream();

    if (C == 96) {
        constexpr int BM = 128;
        const int tiles_per_img = (int)((HW + BM - 1) / BM);
        const int s1_target = 528;
        int CH = std::max(1, std::min(tiles_per_img, (s1_target + (int)B - 1) / (int)B));
        int TPC = ((tiles_per_img + CH - 1) / CH) * BM;
        CH = (int)((HW + TPC - 1) / TPC);
        int grid = (int)(B * CH);
        constexpr int base_smem = (144 * 12 * 2 + 96 * 18 + 128 * 12) * (int)sizeof(uint4); // 107,520 B
        const int smem_bytes = base_smem + (fuse_rsx ? (8 * 96 * (int)sizeof(float)) : 0);

        if (fuse_rsx) {
            auto st_n = torch::empty({2, N}, torch::TensorOptions().dtype(torch::kFloat32).device(x1.device()));
            auto part = torch::empty({B, CH, 96}, torch::TensorOptions().dtype(torch::kFloat32).device(x1.device()));
            if (variant == 1) {
                ensure_smem((const void*)wgmma_flash_ffn_s1_n48_k<true>, smem_bytes);
                wgmma_flash_ffn_s1_n48_k<true><<<grid, 256, smem_bytes, stream>>>(
                    reinterpret_cast<const uint4*>(x1.data_ptr<at::BFloat16>()),
                    reinterpret_cast<const uint4*>(W1g.data_ptr<at::BFloat16>()),
                    reinterpret_cast<const uint4*>(W1v.data_ptr<at::BFloat16>()),
                    reinterpret_cast<const uint4*>(W2f.data_ptr<at::BFloat16>()),
                    s1.data_ptr<float>(), bf1.data_ptr<float>(), st1.data_ptr<float>(), b2.data_ptr<float>(),
                    reinterpret_cast<uint4*>(out.data_ptr<at::BFloat16>()),
                    st_n.data_ptr<float>(), part.data_ptr<float>(),
                    N, (int)B, (int)HW, TPC, CH, (float)eps_next);
            } else {
                ensure_smem((const void*)wgmma_flash_ffn_s1_k<true>, smem_bytes);
                wgmma_flash_ffn_s1_k<true><<<grid, 256, smem_bytes, stream>>>(
                    reinterpret_cast<const uint4*>(x1.data_ptr<at::BFloat16>()),
                    reinterpret_cast<const uint4*>(W1g.data_ptr<at::BFloat16>()),
                    reinterpret_cast<const uint4*>(W1v.data_ptr<at::BFloat16>()),
                    reinterpret_cast<const uint4*>(W2f.data_ptr<at::BFloat16>()),
                    s1.data_ptr<float>(), bf1.data_ptr<float>(), st1.data_ptr<float>(), b2.data_ptr<float>(),
                    reinterpret_cast<uint4*>(out.data_ptr<at::BFloat16>()),
                    st_n.data_ptr<float>(), part.data_ptr<float>(),
                    N, (int)B, (int)HW, TPC, CH, (float)eps_next);
            }
            auto gh = (CH == 1) ? part.select(1, 0) : part.sum(1);
            return {out, st_n, gh};
        } else {
            if (variant == 1) {
                ensure_smem((const void*)wgmma_flash_ffn_s1_n48_k<false>, smem_bytes);
                wgmma_flash_ffn_s1_n48_k<false><<<grid, 256, smem_bytes, stream>>>(
                    reinterpret_cast<const uint4*>(x1.data_ptr<at::BFloat16>()),
                    reinterpret_cast<const uint4*>(W1g.data_ptr<at::BFloat16>()),
                    reinterpret_cast<const uint4*>(W1v.data_ptr<at::BFloat16>()),
                    reinterpret_cast<const uint4*>(W2f.data_ptr<at::BFloat16>()),
                    s1.data_ptr<float>(), bf1.data_ptr<float>(), st1.data_ptr<float>(), b2.data_ptr<float>(),
                    reinterpret_cast<uint4*>(out.data_ptr<at::BFloat16>()),
                    nullptr, nullptr, N, (int)B, (int)HW, TPC, CH, 0.f);
            } else {
                ensure_smem((const void*)wgmma_flash_ffn_s1_k<false>, smem_bytes);
                wgmma_flash_ffn_s1_k<false><<<grid, 256, smem_bytes, stream>>>(
                    reinterpret_cast<const uint4*>(x1.data_ptr<at::BFloat16>()),
                    reinterpret_cast<const uint4*>(W1g.data_ptr<at::BFloat16>()),
                    reinterpret_cast<const uint4*>(W1v.data_ptr<at::BFloat16>()),
                    reinterpret_cast<const uint4*>(W2f.data_ptr<at::BFloat16>()),
                    s1.data_ptr<float>(), bf1.data_ptr<float>(), st1.data_ptr<float>(), b2.data_ptr<float>(),
                    reinterpret_cast<uint4*>(out.data_ptr<at::BFloat16>()),
                    nullptr, nullptr, N, (int)B, (int)HW, TPC, CH, 0.f);
            }
            return {out};
        }
    } else if (C == 128) {
        constexpr int BM = 128;
        const int tiles_per_img = (int)((HW + BM - 1) / BM);
        const int target_ctas = 264;
        int CH = std::max(1, std::min(tiles_per_img, (target_ctas + (int)B - 1) / (int)B));
        int TPC = ((tiles_per_img + CH - 1) / CH) * BM;
        CH = (int)((HW + TPC - 1) / TPC);
        constexpr int base_smem = (2 * 192 * 8 * 2 + 6 * 128 * 4 + 2 * 2 * 64 * 8) * (int)sizeof(uint4); // 180,224 B
        const int smem_bytes = base_smem + (fuse_rsx ? (8 * 128 * (int)sizeof(float)) : 0);
        if (fuse_rsx) {
            auto st_n = torch::empty({2, N}, torch::TensorOptions().dtype(torch::kFloat32).device(x1.device()));
            auto part = torch::empty({B, CH, 128}, torch::TensorOptions().dtype(torch::kFloat32).device(x1.device()));
            ensure_smem((const void*)wgmma_flash_ffn_w128_s0_k<true>, smem_bytes);
            wgmma_flash_ffn_w128_s0_k<true><<<(int)(B * CH), 256, smem_bytes, stream>>>(
                reinterpret_cast<const uint4*>(x1.data_ptr<at::BFloat16>()),
                reinterpret_cast<const uint4*>(W1g.data_ptr<at::BFloat16>()),
                reinterpret_cast<const uint4*>(W1v.data_ptr<at::BFloat16>()),
                reinterpret_cast<const uint4*>(W2f.data_ptr<at::BFloat16>()),
                s1.data_ptr<float>(), bf1.data_ptr<float>(), st1.data_ptr<float>(), b2.data_ptr<float>(),
                reinterpret_cast<uint4*>(out.data_ptr<at::BFloat16>()),
                st_n.data_ptr<float>(), part.data_ptr<float>(),
                N, (int)B, (int)HW, TPC, CH, (float)eps_next);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            auto gh = (CH == 1) ? part.select(1, 0) : part.sum(1);
            return {out, st_n, gh};
        } else {
            ensure_smem((const void*)wgmma_flash_ffn_w128_s0_k<false>, smem_bytes);
            wgmma_flash_ffn_w128_s0_k<false><<<(int)(B * CH), 256, smem_bytes, stream>>>(
                reinterpret_cast<const uint4*>(x1.data_ptr<at::BFloat16>()),
                reinterpret_cast<const uint4*>(W1g.data_ptr<at::BFloat16>()),
                reinterpret_cast<const uint4*>(W1v.data_ptr<at::BFloat16>()),
                reinterpret_cast<const uint4*>(W2f.data_ptr<at::BFloat16>()),
                s1.data_ptr<float>(), bf1.data_ptr<float>(), st1.data_ptr<float>(), b2.data_ptr<float>(),
                reinterpret_cast<uint4*>(out.data_ptr<at::BFloat16>()),
                nullptr, nullptr, N, (int)B, (int)HW, TPC, CH, 0.f);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return {out};
        }
    } else {
        constexpr int BM = 192;
        const int tiles_per_img = (int)((HW + BM - 1) / BM);
        const int target_ctas = 264;
        int CH = std::max(1, std::min(tiles_per_img, (target_ctas + (int)B - 1) / (int)B));
        int TPC = ((tiles_per_img + CH - 1) / CH) * BM;
        CH = (int)((HW + TPC - 1) / TPC);
        constexpr int W_CHUNK_U4 = 32 * 24 * 2 + 192 * 4;
        constexpr int base_smem = (2 * W_CHUNK_U4 + 3 * 64 * 24) * (int)sizeof(uint4); // 147,456 B
        const int smem_bytes = base_smem + (fuse_rsx ? (12 * 192 * (int)sizeof(float)) : 0);
        if (fuse_rsx) {
            auto st_n = torch::empty({2, N}, torch::TensorOptions().dtype(torch::kFloat32).device(x1.device()));
            auto part = torch::empty({B, CH, 192}, torch::TensorOptions().dtype(torch::kFloat32).device(x1.device()));
            ensure_smem((const void*)wgmma_flash_ffn_s2_k<true>, smem_bytes);
            wgmma_flash_ffn_s2_k<true><<<(int)(B * CH), 384, smem_bytes, stream>>>(
                reinterpret_cast<const uint4*>(x1.data_ptr<at::BFloat16>()),
                reinterpret_cast<const uint4*>(W1g.data_ptr<at::BFloat16>()),
                reinterpret_cast<const uint4*>(W1v.data_ptr<at::BFloat16>()),
                reinterpret_cast<const uint4*>(W2f.data_ptr<at::BFloat16>()),
                s1.data_ptr<float>(), bf1.data_ptr<float>(), st1.data_ptr<float>(), b2.data_ptr<float>(),
                reinterpret_cast<uint4*>(out.data_ptr<at::BFloat16>()),
                st_n.data_ptr<float>(), part.data_ptr<float>(),
                N, (int)HW, TPC, CH, (float)eps_next);
            auto gh = (CH == 1) ? part.select(1, 0) : part.sum(1);
            return {out, st_n, gh};
        } else {
            ensure_smem((const void*)wgmma_flash_ffn_s2_k<false>, smem_bytes);
            wgmma_flash_ffn_s2_k<false><<<(int)(B * CH), 384, smem_bytes, stream>>>(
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
    m.def("wgmma_flash_ffn_infer", &wgmma_flash_ffn_infer,
          "Hopper sm_90a Native WGMMA FlashFFN v2 for C=96, 128, 192 inference",
          py::arg("x1"), py::arg("W1g"), py::arg("W1v"), py::arg("W2f"),
          py::arg("s1"), py::arg("bf1"), py::arg("st1"), py::arg("b2"),
          py::arg("out"), py::arg("B"), py::arg("HW"), py::arg("eps_next"),
          py::arg("fuse_rsx"), py::arg("variant") = 0);
}
