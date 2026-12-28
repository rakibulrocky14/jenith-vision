// Hopper (sm_90a) & Blackwell (sm_100a) cuBLASLt fused epilogue GEMMs + 128-bit uint4 SwiGLU kernels.
// 100% CUDA-graph capture safe; dynamic SM count; multi-heuristic algo autotuning outside capture.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <unordered_map>
#include <algorithm>
#include <vector>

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

static bool is_capturing(cudaStream_t stream) {
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &st) == cudaSuccess) {
        return st != cudaStreamCaptureStatusNone;
    }
    return false;
}

// ============================================================================
// 1. cuBLASLt Fused Residual + Bias GEMM: out = bf16(x + v @ Wt [+ bias])
//    mode: 0 = bf16 bias, 1 = fp32 bias, 2 = wg_lt_fp32, 3 = residual no bias
// ============================================================================

struct GemmKey {
    int64_t M, N, K;
    int mode;
    bool operator==(const GemmKey& o) const {
        return M == o.M && N == o.N && K == o.K && mode == o.mode;
    }
};

struct GemmKeyHash {
    size_t operator()(const GemmKey& k) const {
        size_t h = std::hash<int64_t>()(k.M);
        h ^= std::hash<int64_t>()(k.N) + 0x9e3779b9 + (h << 6) + (h >> 2);
        h ^= std::hash<int64_t>()(k.K) + 0x9e3779b9 + (h << 6) + (h >> 2);
        h ^= std::hash<int>()(k.mode) + 0x9e3779b9 + (h << 6) + (h >> 2);
        return h;
    }
};

static std::unordered_map<GemmKey, cublasLtMatmulAlgo_t, GemmKeyHash> g_algo_cache;
static torch::Tensor g_workspace;
static constexpr size_t WORKSPACE_BYTES = 64 * 1024 * 1024;

static void ensure_workspace(const torch::Device& dev) {
    if (!g_workspace.defined() || g_workspace.device() != dev) {
        g_workspace = torch::empty({(int64_t)WORKSPACE_BYTES},
                                   torch::TensorOptions().dtype(torch::kUInt8).device(dev));
    }
}

static bool pick_best_algo(
    cublasLtHandle_t handle, cublasLtMatmulDesc_t opDesc,
    cublasLtMatrixLayout_t Adesc, cublasLtMatrixLayout_t Bdesc,
    cublasLtMatrixLayout_t Cdesc, cublasLtMatrixLayout_t Ddesc,
    const void* alpha, const void* A, const void* B,
    const void* beta, const void* C, void* D,
    bool allow_autotune, bool is_inplace_beta_nz, const torch::Tensor& D_tensor,
    cudaStream_t stream, const GemmKey& key, cublasLtMatmulAlgo_t& out_algo
) {
    auto it = g_algo_cache.find(key);
    if (it != g_algo_cache.end()) {
        out_algo = it->second;
        return true;
    }
    cublasLtMatmulPreference_t pref = nullptr;
    cublasLtMatmulPreferenceCreate(&pref);
    size_t ws = WORKSPACE_BYTES;
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));
    constexpr int MAX_H = 8;
    cublasLtMatmulHeuristicResult_t heurs[MAX_H];
    int returned = 0;
    cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(
        handle, opDesc, Adesc, Bdesc, Cdesc, Ddesc, pref, MAX_H, heurs, &returned
    );
    cublasLtMatmulPreferenceDestroy(pref);
    if (st != CUBLAS_STATUS_SUCCESS || returned <= 0) return false;

    if (returned == 1 || !allow_autotune || is_capturing(stream)) {
        out_algo = heurs[0].algo;
        g_algo_cache[key] = out_algo;
        return true;
    }

    // If C==D and beta!=0 (e.g. in-place f2x_lt), benchmark into a temporary scratch D_bench so C is never corrupted!
    torch::Tensor scratch;
    void* D_bench = D;
    if (is_inplace_beta_nz) {
        scratch = torch::empty_like(D_tensor);
        D_bench = scratch.data_ptr();
    }

    // Quick micro-benchmark top heuristics (3 reps each) to pick true fastest kernel on sm_90/sm_100!
    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);
    float best_ms = 1e30f;
    int best_idx = 0;
    for (int i = 0; i < returned; ++i) {
        if (heurs[i].state != CUBLAS_STATUS_SUCCESS) continue;
        cublasStatus_t s0 = cublasLtMatmul(
            handle, opDesc, alpha, A, Adesc, B, Bdesc, beta, C, Cdesc, D_bench, Ddesc,
            &heurs[i].algo, g_workspace.data_ptr<uint8_t>(), WORKSPACE_BYTES, stream
        );
        if (s0 != CUBLAS_STATUS_SUCCESS) continue;
        cudaEventRecord(ev0, stream);
        for (int r = 0; r < 3; ++r) {
            cublasLtMatmul(
                handle, opDesc, alpha, A, Adesc, B, Bdesc, beta, C, Cdesc, D_bench, Ddesc,
                &heurs[i].algo, g_workspace.data_ptr<uint8_t>(), WORKSPACE_BYTES, stream
            );
        }
        cudaEventRecord(ev1, stream);
        cudaEventSynchronize(ev1);
        float ms = 0.f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        if (ms < best_ms) {
            best_ms = ms;
            best_idx = i;
        }
    }
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    out_algo = heurs[best_idx].algo;
    g_algo_cache[key] = out_algo;
    return true;
}

torch::Tensor f2x_lt(
    torch::Tensor v,      // (N, K) bf16 contiguous
    torch::Tensor Wt,     // (K, M) bf16 contiguous
    torch::Tensor x,      // (N, M) bf16 contiguous
    torch::Tensor b,      // (M,) fp32 or bf16 contiguous
    torch::Tensor out     // (N, M) bf16 contiguous (may alias x)
) {
    const int64_t N = v.size(0);
    const int64_t K = v.size(1);
    const int64_t M = Wt.size(1);
    TORCH_CHECK(v.is_contiguous() && Wt.is_contiguous() && x.is_contiguous() && out.is_contiguous(),
                "f2x_lt expects contiguous tensors");
    ensure_workspace(v.device());
    cublasLtHandle_t handle = at::cuda::getCurrentCUDABlasLtHandle();
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    bool use_f32_bias = (b.scalar_type() == torch::kFloat32);
    cublasLtMatmulDesc_t opDesc = nullptr;
    cublasLtMatrixLayout_t Adesc = nullptr, Bdesc = nullptr, Cdesc = nullptr, Ddesc = nullptr;

    cublasLtMatmulDescCreate(&opDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    cublasOperation_t opN = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSA, &opN, sizeof(opN));
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));

    cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS;
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue));

    const void* bias_ptr = use_f32_bias ? (const void*)b.data_ptr<float>()
                                        : (const void*)b.data_ptr<at::BFloat16>();
    cudaDataType_t bias_dt = use_f32_bias ? CUDA_R_32F : CUDA_R_16BF;
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias_ptr, sizeof(bias_ptr));
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bias_dt, sizeof(bias_dt));

    cublasLtMatrixLayoutCreate(&Adesc, CUDA_R_16BF, M, K, M);
    cublasLtMatrixLayoutCreate(&Bdesc, CUDA_R_16BF, K, N, K);
    cublasLtMatrixLayoutCreate(&Cdesc, CUDA_R_16BF, M, N, M);
    cublasLtMatrixLayoutCreate(&Ddesc, CUDA_R_16BF, M, N, M);

    const float alpha = 1.0f, beta = 1.0f;
    GemmKey key{M, N, K, use_f32_bias ? 1 : 0};
    cublasLtMatmulAlgo_t algo;
    bool ok = pick_best_algo(
        handle, opDesc, Adesc, Bdesc, Cdesc, Ddesc,
        &alpha, Wt.data_ptr<at::BFloat16>(), v.data_ptr<at::BFloat16>(),
        &beta, x.data_ptr<at::BFloat16>(), out.data_ptr<at::BFloat16>(),
        true, x.data_ptr() == out.data_ptr(), out,
        stream, key, algo
    );
    TORCH_CHECK(ok, "cublasLtMatmulAlgoGetHeuristic found no algorithm for f2x_lt");

    cublasStatus_t status = cublasLtMatmul(
        handle, opDesc, &alpha,
        Wt.data_ptr<at::BFloat16>(), Adesc,
        v.data_ptr<at::BFloat16>(), Bdesc,
        &beta,
        x.data_ptr<at::BFloat16>(), Cdesc,
        out.data_ptr<at::BFloat16>(), Ddesc,
        &algo, g_workspace.data_ptr<uint8_t>(), WORKSPACE_BYTES, stream
    );

    cublasLtMatrixLayoutDestroy(Adesc);
    cublasLtMatrixLayoutDestroy(Bdesc);
    cublasLtMatrixLayoutDestroy(Cdesc);
    cublasLtMatrixLayoutDestroy(Ddesc);
    cublasLtMatmulDescDestroy(opDesc);
    TORCH_CHECK(status == CUBLAS_STATUS_SUCCESS, "cublasLtMatmul failed with status ", (int)status);
    return out;
}

// out = bf16(x + v @ Wt) with NO bias (for DropPath training f2t fallback paired with vectorized bias add)
torch::Tensor f2x_lt_nobias(
    torch::Tensor v, torch::Tensor Wt, torch::Tensor x, torch::Tensor out
) {
    const int64_t N = v.size(0), K = v.size(1), M = Wt.size(1);
    ensure_workspace(v.device());
    cublasLtHandle_t handle = at::cuda::getCurrentCUDABlasLtHandle();
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    cublasLtMatmulDesc_t opDesc = nullptr;
    cublasLtMatrixLayout_t Adesc = nullptr, Bdesc = nullptr, Cdesc = nullptr, Ddesc = nullptr;
    cublasLtMatmulDescCreate(&opDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    cublasOperation_t opN = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSA, &opN, sizeof(opN));
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));

    cublasLtMatrixLayoutCreate(&Adesc, CUDA_R_16BF, M, K, M);
    cublasLtMatrixLayoutCreate(&Bdesc, CUDA_R_16BF, K, N, K);
    cublasLtMatrixLayoutCreate(&Cdesc, CUDA_R_16BF, M, N, M);
    cublasLtMatrixLayoutCreate(&Ddesc, CUDA_R_16BF, M, N, M);

    const float alpha = 1.0f, beta = 1.0f;
    GemmKey key{M, N, K, 3};
    cublasLtMatmulAlgo_t algo;
    bool ok = pick_best_algo(
        handle, opDesc, Adesc, Bdesc, Cdesc, Ddesc,
        &alpha, Wt.data_ptr<at::BFloat16>(), v.data_ptr<at::BFloat16>(),
        &beta, x.data_ptr<at::BFloat16>(), out.data_ptr<at::BFloat16>(),
        true, x.data_ptr() == out.data_ptr(), out,
        stream, key, algo
    );
    TORCH_CHECK(ok, "no algo for f2x_lt_nobias");

    cublasStatus_t status = cublasLtMatmul(
        handle, opDesc, &alpha,
        Wt.data_ptr<at::BFloat16>(), Adesc,
        v.data_ptr<at::BFloat16>(), Bdesc,
        &beta,
        x.data_ptr<at::BFloat16>(), Cdesc,
        out.data_ptr<at::BFloat16>(), Ddesc,
        &algo, g_workspace.data_ptr<uint8_t>(), WORKSPACE_BYTES, stream
    );
    cublasLtMatrixLayoutDestroy(Adesc);
    cublasLtMatrixLayoutDestroy(Bdesc);
    cublasLtMatrixLayoutDestroy(Cdesc);
    cublasLtMatrixLayoutDestroy(Ddesc);
    cublasLtMatmulDescDestroy(opDesc);
    TORCH_CHECK(status == CUBLAS_STATUS_SUCCESS, "cublasLtMatmul failed in f2x_lt_nobias ", (int)status);
    return out;
}

// Vectorized uint4 x_adj[n, c] = bf16(x[n, c] + r2[n // HW] * b[c]) (pre-adds DropPath bias to x before f2x_lt_nobias!)
// Wait: adding r2*b to x into out FIRST then calling f2x_lt_nobias(v, Wt, out, out) avoids reading out twice!
// Better: fused kernel add_rb_out_k: out[n, c] = bf16(x[n, c] + r2[n // HW] * b[c]), OR out += r2 * b after!
// Adding AFTER (out = bf16(out + r2*b)) vs BEFORE (tmp = bf16(x + r2*b)):
// Wait: in exact math, f2t_k does `bf16(x + (acc + r2 * b))`, so adding r2*b AFTER cuBLASLt matches rounding to 1 ulp!
__global__ void add_drop_bias_inplace_k(
    uint4* __restrict__ out_v,
    const float* __restrict__ b,
    const float* __restrict__ r2,
    int64_t N, int M8, int HW, int W8, int R_STEP, int RPP
) {
    const int tid = threadIdx.x;
    const int local_row = tid / W8;
    const int local_c8 = tid - local_row * W8;
    const bool active_t = (local_row < R_STEP);
    const int c8 = blockIdx.x * W8 + local_c8;
    const bool vc = active_t && (c8 < M8);
    if (!vc) return;

    const int col = c8 * 8;
    float bv[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) bv[k] = __ldg(b + col + k);

    const int64_t r_start = (int64_t)blockIdx.y * RPP;
    const int64_t r_end = min(N, r_start + RPP);
    for (int64_t row = r_start + local_row; row < r_end; row += R_STEP) {
        const float rv = __ldg(r2 + (int)(row / HW));
        const int64_t idx = row * M8 + c8;
        uint4 v = out_v[idx];
        __nv_bfloat162* pv = reinterpret_cast<__nv_bfloat162*>(&v);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = __bfloat1622float2(pv[i]);
            pv[i] = __float22bfloat162_rn(make_float2(fmaf(rv, bv[2 * i], f.x), fmaf(rv, bv[2 * i + 1], f.y)));
        }
        out_v[idx] = v;
    }
}

static inline void plan_2d_u4(int64_t N, int M8, int& ncx, int& W8, int& R_STEP, int& P_ROW, int& RPP) {
    ncx = (M8 + 31) / 32;
    W8 = (M8 + ncx - 1) / ncx;       // 17..32 (or M8 if M8<=32) -> 94-100% active threads!
    R_STEP = 256 / W8;               // 8..14 rows in parallel per CTA
    const int target_ctas = get_num_sms() * 12;
    P_ROW = std::max(1, std::min<int>((int)((N + R_STEP - 1) / R_STEP), std::max(1, target_ctas / ncx)));
    RPP = (int)((N + P_ROW - 1) / P_ROW);
}

torch::Tensor f2t_lt_drop(torch::Tensor v, torch::Tensor Wt, torch::Tensor x, torch::Tensor b,
                          c10::optional<torch::Tensor> r2_opt, int64_t HW) {
    auto out = torch::empty_like(x);
    if (!r2_opt.has_value() || !r2_opt->defined()) {
        return f2x_lt(v, Wt, x, b, out);
    }
    f2x_lt_nobias(v, Wt, x, out);
    const int64_t N = x.size(0);
    const int M = (int)x.size(1);
    TORCH_CHECK(M % 8 == 0, "f2t_lt_drop requires M % 8 == 0");
    const int M8 = M / 8;
    int ncx, W8, R_STEP, P_ROW, RPP;
    plan_2d_u4(N, M8, ncx, W8, R_STEP, P_ROW, RPP);
    auto stream = at::cuda::getCurrentCUDAStream();
    add_drop_bias_inplace_k<<<dim3(ncx, P_ROW), 256, 0, stream>>>(
        reinterpret_cast<uint4*>(out.data_ptr<at::BFloat16>()),
        b.data_ptr<float>(), r2_opt->data_ptr<float>(), N, M8, (int)HW, W8, R_STEP, RPP
    );
    return out;
}

// ============================================================================
// 2. Vectorized bf16x8 (uint4, 128-bit) SwiGLU Forward Kernels
//    a) glu2_fwd_vec: separate zg (N,M), zv (N,M) -> v (N,M)
//    b) glu1_packed_fwd_vec: packed z (N,2M) -> v (N,M) [for ffn1r_lt]
//    c) f1x_glu_vec: packed z (N,2M) + folded LN2 stats st(2,N), s1(2M), bf1(2M) -> v (N,M) [for f1x_lt]
// ============================================================================

__device__ __forceinline__ float fast_rcp(float y) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(y));
    return r;
}

__device__ __forceinline__ float fast_silu(float x) {
    return x * fast_rcp(1.0f + __expf(-x));
}

template <bool SPLIT_Z, bool HAS_R>
__global__ void glu_fwd_2d_u4_k(
    const uint4* __restrict__ zg,
    const uint4* __restrict__ zv,
    const float* __restrict__ b1,
    const float* __restrict__ r2,
    uint4* __restrict__ out_v,
    int64_t N, int M, int M8, int HW, int W8, int R_STEP, int RPP
) {
    const int tid = threadIdx.x;
    const int local_row = tid / W8;
    const int local_c8 = tid - local_row * W8;
    if (local_row >= R_STEP) return;
    const int c8 = blockIdx.x * W8 + local_c8;
    if (c8 >= M8) return;

    const int col = c8 * 8;
    float ba[8], bb[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        ba[k] = __ldg(b1 + col + k);
        bb[k] = __ldg(b1 + M + col + k);
    }

    const int64_t z_stride = SPLIT_Z ? (int64_t)M8 : (int64_t)(2 * M8);
    const int64_t r_start = (int64_t)blockIdx.y * RPP;
    const int64_t r_end = min(N, r_start + RPP);
    for (int64_t row = r_start + local_row; row < r_end; row += R_STEP) {
        float rv = 1.0f;
        if constexpr (HAS_R) rv = __ldg(r2 + (int)(row / HW));
        const int64_t off_z = row * z_stride + c8;
        uint4 ag = __ldg(zg + off_z);
        uint4 av = SPLIT_Z ? __ldg(zv + off_z) : __ldg(zg + off_z + M8);
        const __nv_bfloat162* pg = reinterpret_cast<const __nv_bfloat162*>(&ag);
        const __nv_bfloat162* pv = reinterpret_cast<const __nv_bfloat162*>(&av);
        uint4 ov;
        __nv_bfloat162* po = reinterpret_cast<__nv_bfloat162*>(&ov);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 fg = __bfloat1622float2(pg[i]);
            float2 fv = __bfloat1622float2(pv[i]);
            int k0 = 2 * i, k1 = 2 * i + 1;
            float o0 = fast_silu(fg.x + ba[k0]) * (fv.x + bb[k0]);
            float o1 = fast_silu(fg.y + ba[k1]) * (fv.y + bb[k1]);
            if constexpr (HAS_R) { o0 *= rv; o1 *= rv; }
            po[i] = __float22bfloat162_rn(make_float2(o0, o1));
        }
        out_v[row * M8 + c8] = ov;
    }
}

__global__ void f1x_glu_vec_k(
    const uint4* __restrict__ z,       // (N, 2*M8) bf16 = x1 @ W1'^T
    const float* __restrict__ s1,      // (2*M,) fp32
    const float* __restrict__ bf1,     // (2*M,) fp32
    const float* __restrict__ st1,     // (2, N) fp32
    uint4* __restrict__ out_v,         // (N, M8) bf16
    int64_t N, int M, int M8, int W8, int R_STEP, int RPP
) {
    const int tid = threadIdx.x;
    const int local_row = tid / W8;
    const int local_c8 = tid - local_row * W8;
    if (local_row >= R_STEP) return;
    const int c8 = blockIdx.x * W8 + local_c8;
    if (c8 >= M8) return;

    const int col = c8 * 8;
    float sA[8], sB[8], bfA[8], bfB[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        sA[k]  = __ldg(s1 + col + k);
        sB[k]  = __ldg(s1 + M + col + k);
        bfA[k] = __ldg(bf1 + col + k);
        bfB[k] = __ldg(bf1 + M + col + k);
    }

    const int64_t r_start = (int64_t)blockIdx.y * RPP;
    const int64_t r_end = min(N, r_start + RPP);
    for (int64_t row = r_start + local_row; row < r_end; row += R_STEP) {
        const float mu = __ldg(st1 + row);
        const float rs = __ldg(st1 + N + row);
        const int64_t z_off = row * (2 * M8) + c8;
        uint4 ag = __ldg(z + z_off);
        uint4 av = __ldg(z + z_off + M8);
        const __nv_bfloat162* pg = reinterpret_cast<const __nv_bfloat162*>(&ag);
        const __nv_bfloat162* pv = reinterpret_cast<const __nv_bfloat162*>(&av);
        uint4 ov;
        __nv_bfloat162* po = reinterpret_cast<__nv_bfloat162*>(&ov);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 fg = __bfloat1622float2(pg[i]);
            float2 fv = __bfloat1622float2(pv[i]);
            int k0 = 2 * i, k1 = 2 * i + 1;
            float ga0 = fmaf(rs, fmaf(-mu, sA[k0], fg.x), bfA[k0]);
            float ga1 = fmaf(rs, fmaf(-mu, sA[k1], fg.y), bfA[k1]);
            float gb0 = fmaf(rs, fmaf(-mu, sB[k0], fv.x), bfB[k0]);
            float gb1 = fmaf(rs, fmaf(-mu, sB[k1], fv.y), bfB[k1]);
            po[i] = __float22bfloat162_rn(make_float2(fast_silu(ga0) * gb0, fast_silu(ga1) * gb1));
        }
        out_v[row * M8 + c8] = ov;
    }
}

// ============================================================================
// 3. Vectorized 128-bit (uint4) 0%-Idle-Lane SwiGLU Backward + 1-launch bias reduction!
//    Packs R_STEP = 256 / W8 rows x W8 column-groups (94-100% active threads for ALL M!)
// ============================================================================

template <bool SPLIT_Z, bool HAS_R>
__global__ void glu_bwd_u4_k(
    const uint4* __restrict__ gv,      // (N, M8)
    const uint4* __restrict__ zg,      // (N, M8) if SPLIT_Z else (N, 2*M8)
    const uint4* __restrict__ zv,      // (N, M8) if SPLIT_Z else nullptr
    const float4* __restrict__ b1,     // (2*M/4) -> 2 float4 per M8
    const float* __restrict__ r2,
    uint4* __restrict__ out_gzg,       // (N, M8) if SPLIT_Z else (N, 2*M8)
    uint4* __restrict__ out_gzv,       // (N, M8) if SPLIT_Z else nullptr
    float* __restrict__ part_b,        // (P_ROW, 2 * M) fp32
    int64_t N, int M, int M8, int HW, int W8, int R_STEP, int RPP
) {
    const int tid = threadIdx.x;
    const int local_row = tid / W8;
    const int local_c8 = tid - local_row * W8;
    const bool active_t = (local_row < R_STEP);
    const int c8 = blockIdx.x * W8 + local_c8;
    const int p_idx = blockIdx.y;
    const bool vc = active_t && (c8 < M8);

    float4 ba0 = make_float4(0,0,0,0), ba1 = make_float4(0,0,0,0);
    float4 bb0 = make_float4(0,0,0,0), bb1 = make_float4(0,0,0,0);
    const int M4 = M >> 2;
    if (vc) {
        ba0 = __ldg(b1 + 2 * c8);
        ba1 = __ldg(b1 + 2 * c8 + 1);
        bb0 = __ldg(b1 + M4 + 2 * c8);
        bb1 = __ldg(b1 + M4 + 2 * c8 + 1);
    }

    float acc_a[8] = {0,0,0,0,0,0,0,0};
    float acc_b[8] = {0,0,0,0,0,0,0,0};
    const float ba[8] = {ba0.x, ba0.y, ba0.z, ba0.w, ba1.x, ba1.y, ba1.z, ba1.w};
    const float bb[8] = {bb0.x, bb0.y, bb0.z, bb0.w, bb1.x, bb1.y, bb1.z, bb1.w};

    const int64_t r_start = (int64_t)p_idx * RPP;
    const int64_t r_end = min(N, r_start + RPP);
    const int64_t z_stride = SPLIT_Z ? (int64_t)M8 : (int64_t)(2 * M8);

    if (vc) {
        for (int64_t r = r_start + local_row; r < r_end; r += R_STEP) {
            const int64_t off_g = r * M8 + c8;
            const int64_t off_z = r * z_stride + c8;
            uint4 gv4 = __ldg(gv + off_g);
            uint4 za4 = __ldg(zg + off_z);
            uint4 zb4 = SPLIT_Z ? __ldg(zv + off_z) : __ldg(zg + off_z + M8);
            float rv = 1.0f;
            if constexpr (HAS_R) rv = __ldg(r2 + (int)(r / HW));

            const __nv_bfloat162* pg = reinterpret_cast<const __nv_bfloat162*>(&gv4);
            const __nv_bfloat162* pa = reinterpret_cast<const __nv_bfloat162*>(&za4);
            const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&zb4);
            uint4 oa4, ob4;
            __nv_bfloat162* poa = reinterpret_cast<__nv_bfloat162*>(&oa4);
            __nv_bfloat162* pob = reinterpret_cast<__nv_bfloat162*>(&ob4);

            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 g = __bfloat1622float2(pg[i]);
                if constexpr (HAS_R) { g.x *= rv; g.y *= rv; }
                float2 fa = __bfloat1622float2(pa[i]);
                float2 fb = __bfloat1622float2(pb[i]);
                int k0 = 2 * i, k1 = 2 * i + 1;
                float za0 = fa.x + ba[k0], za1 = fa.y + ba[k1];
                float zb0 = fb.x + bb[k0], zb1 = fb.y + bb[k1];
                float sg0 = fast_rcp(1.0f + __expf(-za0));
                float sg1 = fast_rcp(1.0f + __expf(-za1));
                float dza0 = g.x * zb0 * (sg0 * (1.0f + za0 * (1.0f - sg0)));
                float dza1 = g.y * zb1 * (sg1 * (1.0f + za1 * (1.0f - sg1)));
                float dzb0 = g.x * (za0 * sg0);
                float dzb1 = g.y * (za1 * sg1);
                poa[i] = __float22bfloat162_rn(make_float2(dza0, dza1));
                pob[i] = __float22bfloat162_rn(make_float2(dzb0, dzb1));
                acc_a[k0] += dza0; acc_a[k1] += dza1;
                acc_b[k0] += dzb0; acc_b[k1] += dzb1;
            }
            out_gzg[off_z] = oa4;
            if constexpr (SPLIT_Z) out_gzv[off_z] = ob4;
            else                   out_gzg[off_z + M8] = ob4;
        }
    }

    // Reduce R_STEP rows x W8*8 cols in dynamic SMEM: 2 * R_STEP * W8 * 8 floats (<= 16 KB!)
    extern __shared__ float smem_f[];
    const int n_cols = W8 * 8;
    float* s_a = smem_f;
    float* s_b = smem_f + R_STEP * n_cols;
    if (active_t) {
        const int base = local_row * n_cols + local_c8 * 8;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            s_a[base + k] = acc_a[k];
            s_b[base + k] = acc_b[k];
        }
    }
    __syncthreads();

    // All 256 threads cooperate: thread `tid` reduces column `tid` (since n_cols <= 256!)
    if (tid < n_cols) {
        const int col = blockIdx.x * W8 * 8 + tid;
        if (col < M) {
            float sa = 0.f, sb = 0.f;
            for (int r = 0; r < R_STEP; ++r) {
                sa += s_a[r * n_cols + tid];
                sb += s_b[r * n_cols + tid];
            }
            const int64_t pb = (int64_t)p_idx * 2 * M + col;
            part_b[pb] = sa;
            part_b[pb + M] = sb;
        }
    }
}

// Fast 2D warp-parallel 1-launch column reduction: out[col] = sum_{r=0..R-1} part[r * C + col]
__global__ void reduce_rows_f32_k(const float* __restrict__ part, float* __restrict__ out, int R, int C) {
    __shared__ float sm[16][32];
    const int tx = threadIdx.x;   // 0..31
    const int ty = threadIdx.y;   // 0..15
    const int col = blockIdx.x * 32 + tx;
    float s = 0.f;
    if (col < C) {
        for (int r = ty; r < R; r += 16) s += __ldg(part + (int64_t)r * C + col);
    }
    sm[ty][tx] = s;
    __syncthreads();
    if (ty == 0 && col < C) {
        float acc = 0.f;
        #pragma unroll
        for (int k = 0; k < 16; ++k) acc += sm[k][tx];
        out[col] = acc;
    }
}

torch::Tensor glu2_fwd_vec(torch::Tensor zg, torch::Tensor zv, torch::Tensor b1,
                           c10::optional<torch::Tensor> r2_opt, int64_t HW) {
    const int64_t N = zg.size(0);
    const int M = (int)zg.size(1);
    TORCH_CHECK(M % 8 == 0, "M must be multiple of 8");
    auto out = torch::empty_like(zg);
    const int M8 = M / 8;
    int ncx, W8, R_STEP, P_ROW, RPP;
    plan_2d_u4(N, M8, ncx, W8, R_STEP, P_ROW, RPP);
    auto stream = at::cuda::getCurrentCUDAStream();
    if (r2_opt.has_value() && r2_opt->defined()) {
        glu_fwd_2d_u4_k<true, true><<<dim3(ncx, P_ROW), 256, 0, stream>>>(
            reinterpret_cast<const uint4*>(zg.data_ptr<at::BFloat16>()),
            reinterpret_cast<const uint4*>(zv.data_ptr<at::BFloat16>()),
            b1.data_ptr<float>(), r2_opt->data_ptr<float>(),
            reinterpret_cast<uint4*>(out.data_ptr<at::BFloat16>()), N, M, M8, (int)HW, W8, R_STEP, RPP);
    } else {
        glu_fwd_2d_u4_k<true, false><<<dim3(ncx, P_ROW), 256, 0, stream>>>(
            reinterpret_cast<const uint4*>(zg.data_ptr<at::BFloat16>()),
            reinterpret_cast<const uint4*>(zv.data_ptr<at::BFloat16>()),
            b1.data_ptr<float>(), nullptr,
            reinterpret_cast<uint4*>(out.data_ptr<at::BFloat16>()), N, M, M8, (int)HW, W8, R_STEP, RPP);
    }
    return out;
}

torch::Tensor glu1_packed_fwd_vec(torch::Tensor z, torch::Tensor b1,
                                  c10::optional<torch::Tensor> r2_opt, int64_t HW) {
    const int64_t N = z.size(0);
    const int M = (int)(z.size(1) / 2);
    TORCH_CHECK(M % 8 == 0, "M must be multiple of 8");
    auto out = torch::empty({N, M}, z.options());
    const int M8 = M / 8;
    int ncx, W8, R_STEP, P_ROW, RPP;
    plan_2d_u4(N, M8, ncx, W8, R_STEP, P_ROW, RPP);
    auto stream = at::cuda::getCurrentCUDAStream();
    if (r2_opt.has_value() && r2_opt->defined()) {
        glu_fwd_2d_u4_k<false, true><<<dim3(ncx, P_ROW), 256, 0, stream>>>(
            reinterpret_cast<const uint4*>(z.data_ptr<at::BFloat16>()),
            nullptr, b1.data_ptr<float>(), r2_opt->data_ptr<float>(),
            reinterpret_cast<uint4*>(out.data_ptr<at::BFloat16>()), N, M, M8, (int)HW, W8, R_STEP, RPP);
    } else {
        glu_fwd_2d_u4_k<false, false><<<dim3(ncx, P_ROW), 256, 0, stream>>>(
            reinterpret_cast<const uint4*>(z.data_ptr<at::BFloat16>()),
            nullptr, b1.data_ptr<float>(), nullptr,
            reinterpret_cast<uint4*>(out.data_ptr<at::BFloat16>()), N, M, M8, (int)HW, W8, R_STEP, RPP);
    }
    return out;
}

torch::Tensor f1x_glu_vec(torch::Tensor z, torch::Tensor s1, torch::Tensor bf1, torch::Tensor st1) {
    const int64_t N = z.size(0);
    const int M = (int)(z.size(1) / 2);
    TORCH_CHECK(M % 8 == 0, "M must be multiple of 8");
    auto out = torch::empty({N, M}, z.options());
    const int M8 = M / 8;
    int ncx, W8, R_STEP, P_ROW, RPP;
    plan_2d_u4(N, M8, ncx, W8, R_STEP, P_ROW, RPP);
    auto stream = at::cuda::getCurrentCUDAStream();
    f1x_glu_vec_k<<<dim3(ncx, P_ROW), 256, 0, stream>>>(
        reinterpret_cast<const uint4*>(z.data_ptr<at::BFloat16>()),
        s1.data_ptr<float>(), bf1.data_ptr<float>(), st1.data_ptr<float>(),
        reinterpret_cast<uint4*>(out.data_ptr<at::BFloat16>()), N, M, M8, W8, R_STEP, RPP);
    return out;
}

std::vector<torch::Tensor> glu2_bwd_vec(torch::Tensor gv, torch::Tensor zg, torch::Tensor zv,
                                        torch::Tensor b1, c10::optional<torch::Tensor> r2_opt, int64_t HW) {
    const int64_t N = gv.size(0);
    const int M = (int)gv.size(1);
    TORCH_CHECK(M % 8 == 0, "M must be multiple of 8");
    const int M8 = M / 8;
    int ncx, W8, R_STEP, P_ROW, RPP;
    plan_2d_u4(N, M8, ncx, W8, R_STEP, P_ROW, RPP);
    // Cap P_ROW so partial buffer stays tiny (<= sms * 6 total CTAs)
    P_ROW = std::max(1, std::min<int>(P_ROW, std::max(1, (get_num_sms() * 6) / ncx)));
    RPP = (int)((N + P_ROW - 1) / P_ROW);

    auto gzg = torch::empty_like(zg);
    auto gzv = torch::empty_like(zv);
    auto part_b = torch::empty({P_ROW, 2 * M}, torch::TensorOptions().dtype(torch::kFloat32).device(gv.device()));
    auto stream = at::cuda::getCurrentCUDAStream();
    const int smem = 2 * R_STEP * W8 * 8 * (int)sizeof(float);
    dim3 grid(ncx, P_ROW);

    if (r2_opt.has_value() && r2_opt->defined()) {
        glu_bwd_u4_k<true, true><<<grid, 256, smem, stream>>>(
            reinterpret_cast<const uint4*>(gv.data_ptr<at::BFloat16>()),
            reinterpret_cast<const uint4*>(zg.data_ptr<at::BFloat16>()),
            reinterpret_cast<const uint4*>(zv.data_ptr<at::BFloat16>()),
            reinterpret_cast<const float4*>(b1.data_ptr<float>()),
            r2_opt->data_ptr<float>(),
            reinterpret_cast<uint4*>(gzg.data_ptr<at::BFloat16>()),
            reinterpret_cast<uint4*>(gzv.data_ptr<at::BFloat16>()),
            part_b.data_ptr<float>(), N, M, M8, (int)HW, W8, R_STEP, RPP);
    } else {
        glu_bwd_u4_k<true, false><<<grid, 256, smem, stream>>>(
            reinterpret_cast<const uint4*>(gv.data_ptr<at::BFloat16>()),
            reinterpret_cast<const uint4*>(zg.data_ptr<at::BFloat16>()),
            reinterpret_cast<const uint4*>(zv.data_ptr<at::BFloat16>()),
            reinterpret_cast<const float4*>(b1.data_ptr<float>()),
            nullptr,
            reinterpret_cast<uint4*>(gzg.data_ptr<at::BFloat16>()),
            reinterpret_cast<uint4*>(gzv.data_ptr<at::BFloat16>()),
            part_b.data_ptr<float>(), N, M, M8, (int)HW, W8, R_STEP, RPP);
    }
    torch::Tensor gb1;
    if (P_ROW > 1) {
        gb1 = torch::empty({2 * M}, part_b.options());
        dim3 rblk(32, 16);
        reduce_rows_f32_k<<<(2 * M + 31) / 32, rblk, 0, stream>>>(part_b.data_ptr<float>(), gb1.data_ptr<float>(), P_ROW, 2 * M);
    } else {
        gb1 = part_b[0];
    }
    return {gzg, gzv, gb1};
}

std::vector<torch::Tensor> glu_bwd_packed(torch::Tensor gv, torch::Tensor z,
                                          torch::Tensor b1, c10::optional<torch::Tensor> r2_opt, int64_t HW) {
    const int64_t N = gv.size(0);
    const int M = (int)gv.size(1);
    TORCH_CHECK(M % 8 == 0, "M must be multiple of 8");
    const int M8 = M / 8;
    int ncx, W8, R_STEP, P_ROW, RPP;
    plan_2d_u4(N, M8, ncx, W8, R_STEP, P_ROW, RPP);
    P_ROW = std::max(1, std::min<int>(P_ROW, std::max(1, (get_num_sms() * 6) / ncx)));
    RPP = (int)((N + P_ROW - 1) / P_ROW);

    auto gz = torch::empty_like(z);
    auto part_b = torch::empty({P_ROW, 2 * M}, torch::TensorOptions().dtype(torch::kFloat32).device(gv.device()));
    auto stream = at::cuda::getCurrentCUDAStream();
    const int smem = 2 * R_STEP * W8 * 8 * (int)sizeof(float);
    dim3 grid(ncx, P_ROW);

    if (r2_opt.has_value() && r2_opt->defined()) {
        glu_bwd_u4_k<false, true><<<grid, 256, smem, stream>>>(
            reinterpret_cast<const uint4*>(gv.data_ptr<at::BFloat16>()),
            reinterpret_cast<const uint4*>(z.data_ptr<at::BFloat16>()),
            nullptr,
            reinterpret_cast<const float4*>(b1.data_ptr<float>()),
            r2_opt->data_ptr<float>(),
            reinterpret_cast<uint4*>(gz.data_ptr<at::BFloat16>()),
            nullptr,
            part_b.data_ptr<float>(), N, M, M8, (int)HW, W8, R_STEP, RPP);
    } else {
        glu_bwd_u4_k<false, false><<<grid, 256, smem, stream>>>(
            reinterpret_cast<const uint4*>(gv.data_ptr<at::BFloat16>()),
            reinterpret_cast<const uint4*>(z.data_ptr<at::BFloat16>()),
            nullptr,
            reinterpret_cast<const float4*>(b1.data_ptr<float>()),
            nullptr,
            reinterpret_cast<uint4*>(gz.data_ptr<at::BFloat16>()),
            nullptr,
            part_b.data_ptr<float>(), N, M, M8, (int)HW, W8, R_STEP, RPP);
    }
    torch::Tensor gb1;
    if (P_ROW > 1) {
        gb1 = torch::empty({2 * M}, part_b.options());
        dim3 rblk(32, 16);
        reduce_rows_f32_k<<<(2 * M + 31) / 32, rblk, 0, stream>>>(part_b.data_ptr<float>(), gb1.data_ptr<float>(), P_ROW, 2 * M);
    } else {
        gb1 = part_b[0];
    }
    return {gz, gb1};
}

// ============================================================================
// 4. cuBLASLt Weight-Gradient GEMM: out(K1, K2) fp32 = a(N, K1)^T @ b(N, K2) (bf16 -> fp32)
// ============================================================================
torch::Tensor wg_lt_fp32_into(torch::Tensor a, torch::Tensor b, torch::Tensor out) {
    const int64_t N = a.size(0), K1 = a.size(1), K2 = b.size(1);
    TORCH_CHECK(a.is_contiguous() && b.is_contiguous() && out.is_contiguous()
                && a.scalar_type() == torch::kBFloat16 && b.scalar_type() == torch::kBFloat16
                && out.scalar_type() == torch::kFloat32 && b.size(0) == N
                && out.size(0) == K1 && out.size(1) == K2,
                "wg_lt_fp32_into bad tensor shapes/dtypes");
    ensure_workspace(a.device());
    cublasLtHandle_t handle = at::cuda::getCurrentCUDABlasLtHandle();
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    cublasLtMatmulDesc_t opDesc = nullptr;
    cublasLtMatrixLayout_t Adesc = nullptr, Bdesc = nullptr, Cdesc = nullptr;
    cublasLtMatmulDescCreate(&opDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    cublasOperation_t opN = CUBLAS_OP_N, opT = CUBLAS_OP_T;
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSA, &opN, sizeof(opN));
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSB, &opT, sizeof(opT));

    cublasLtMatrixLayoutCreate(&Adesc, CUDA_R_16BF, K2, N, K2);
    cublasLtMatrixLayoutCreate(&Bdesc, CUDA_R_16BF, K1, N, K1);
    cublasLtMatrixLayoutCreate(&Cdesc, CUDA_R_32F, K2, K1, K2);

    const float alpha = 1.0f, beta = 0.0f;
    GemmKey key{K2, K1, N, 2};
    cublasLtMatmulAlgo_t algo;
    bool have = pick_best_algo(
        handle, opDesc, Adesc, Bdesc, Cdesc, Cdesc,
        &alpha, b.data_ptr<at::BFloat16>(), a.data_ptr<at::BFloat16>(),
        &beta, out.data_ptr<float>(), out.data_ptr<float>(),
        true, false, out,
        stream, key, algo
    );
    TORCH_CHECK(have, "no algo for wg_lt_fp32");

    cublasStatus_t st = cublasLtMatmul(
        handle, opDesc, &alpha,
        b.data_ptr<at::BFloat16>(), Adesc,
        a.data_ptr<at::BFloat16>(), Bdesc,
        &beta,
        out.data_ptr<float>(), Cdesc,
        out.data_ptr<float>(), Cdesc,
        &algo, g_workspace.data_ptr<uint8_t>(), WORKSPACE_BYTES, stream);

    cublasLtMatrixLayoutDestroy(Adesc);
    cublasLtMatrixLayoutDestroy(Bdesc);
    cublasLtMatrixLayoutDestroy(Cdesc);
    cublasLtMatmulDescDestroy(opDesc);
    TORCH_CHECK(st == CUBLAS_STATUS_SUCCESS, "cublasLtMatmul failed in wg_lt_fp32: ", (int)st);
    return out;
}

torch::Tensor wg_lt_fp32(torch::Tensor a, torch::Tensor b) {
    auto out = torch::empty({a.size(1), b.size(1)},
                            torch::TensorOptions().dtype(torch::kFloat32).device(a.device()));
    return wg_lt_fp32_into(a, b, out);
}

} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("f2x_lt", &f2x_lt, "cuBLASLt fused x + v @ Wt + bias");
    m.def("f2x_lt_nobias", &f2x_lt_nobias, "cuBLASLt fused x + v @ Wt");
    m.def("f2t_lt_drop", &f2t_lt_drop, "cuBLASLt fused x + v @ Wt + r2*bias");
    m.def("glu2_fwd_vec", &glu2_fwd_vec, "Vectorized uint4 SwiGLU forward (split)");
    m.def("glu1_packed_fwd_vec", &glu1_packed_fwd_vec, "Vectorized uint4 SwiGLU forward (packed)");
    m.def("f1x_glu_vec", &f1x_glu_vec, "Vectorized uint4 folded-LN2 + SwiGLU forward");
    m.def("glu2_bwd_vec", &glu2_bwd_vec, "Vectorized uint4 SwiGLU backward (split)");
    m.def("glu_bwd_packed", &glu_bwd_packed, "Vectorized uint4 SwiGLU backward (packed)");
    m.def("wg_lt_fp32", &wg_lt_fp32, "cuBLASLt bf16^T @ bf16 -> fp32 weight gradient");
    m.def("wg_lt_fp32_into", &wg_lt_fp32_into, "cuBLASLt bf16^T @ bf16 -> fp32 into preallocated out");
}
