// Hopper (sm_90a WGMMA+TMA) & Blackwell (sm_100a 1-SM/2-SM tcgen05+TMEM+TMA) CUTLASS 4.x Fused EVT Kernels
// Zero-overhead built-in CUTLASS EVT visitors (Sm90RowBroadcast, Sm90ColBroadcast, Sm90Compute, Sm90SrcFetch):
//   * F2xInferEVT      : x + v @ W2f^T + b2 (exact fp32 bias, TMA C+D)
//   * F2tDropEVT       : x + v @ W2f^T + r2 * b2 (exact fp32 bias, fused DropPath, TMA C+D)
//   * FFN2HalfInferEVT : silu(zg + bA) * (b @ W1v^T + bB) (eliminates zv HBM round-trip & glu_fwd!)
//   * F1xFoldedInferEVT: silu(rs*(zg - mu*sA) + bfA) * (rs*(x1@W1v^T - mu*sB) + bfB) (eliminates zv & f1x_glu!)
// Multi-tile support (tile_id: -1=auto, 0=Small 1-SM, 1=Med 2-SM 256x128 / Pingpong, 2=Wide 2-SM 256x256 / Coop).

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>
#include <algorithm>

#include "cute/tensor.hpp"
#include "cutlass/cutlass.h"
#include "cutlass/bfloat16.h"
#include "cutlass/functional.h"
#include "cutlass/numeric_conversion.h"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/epilogue/fusion/sm90_visitor_tma_warpspecialized.hpp"
#include "cutlass/epilogue/fusion/sm90_visitor_load_tma_warpspecialized.hpp"
#include "cutlass/epilogue/fusion/sm90_visitor_compute_tma_warpspecialized.hpp"
#include "cutlass/epilogue/fusion/sm90_callbacks_tma_warpspecialized.hpp"
#if defined(JENITH_ARCH_SM100)
#include "cutlass/epilogue/fusion/sm100_callbacks_tma_warpspecialized.hpp"
#endif
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/util/packed_stride.hpp"

using namespace cute;

namespace jenith_cutlass {

static torch::Tensor g_ws;
static void* get_workspace(size_t bytes, const torch::Device& dev) {
    if (bytes == 0) return nullptr;
    size_t want = std::max<size_t>(bytes, 32 * 1024 * 1024);
    if (!g_ws.defined() || g_ws.device() != dev || (size_t)g_ws.numel() < want) {
        g_ws = torch::empty({(int64_t)want}, torch::TensorOptions().dtype(torch::kUInt8).device(dev));
    }
    return g_ws.data_ptr();
}

static cutlass::KernelHardwareInfo get_hw_info() {
    static cutlass::KernelHardwareInfo hw{};
    static bool init = false;
    if (!init) {
        int dev = 0;
        cudaGetDevice(&dev);
        hw.device_id = dev;
        hw.sm_count = cutlass::KernelHardwareInfo::query_device_multiprocessor_count(dev);
        init = true;
    }
    return hw;
}

__device__ __forceinline__ float fast_silu_dev(float x) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(1.0f + __expf(-x)));
    return x * r;
}

CUTLASS_HOST_DEVICE float fast_silu_hd(float x) {
#if defined(__CUDA_ARCH__)
    return fast_silu_dev(x);
#else
    return x / (1.0f + std::exp(-x));
#endif
}

// Fast 1D expansion of DropPath scale r2 (B,) -> r2_tok (B*HW,) fp32 (~2 us!)
__global__ void expand_r2_k(const float* __restrict__ r2, float* __restrict__ out, int B, int HW) {
    int b = blockIdx.y;
    float rv = __ldg(r2 + b);
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < HW) {
        out[(int64_t)b * HW + idx] = rv;
    }
}

static torch::Tensor maybe_expand_r2(const c10::optional<torch::Tensor>& r2_opt, int M, int HW, cudaStream_t stream) {
    if (!r2_opt.has_value() || !r2_opt->defined()) return torch::Tensor();
    const auto& r2 = *r2_opt;
    if ((int)r2.numel() == M) return r2;
    int B = (int)r2.numel();
    TORCH_CHECK(B * HW == M, "r2 numel * HW != M");
    auto out = torch::empty({M}, r2.options());
    dim3 grid((HW + 255) / 256, B);
    expand_r2_k<<<grid, 256, 0, stream>>>(r2.data_ptr<float>(), out.data_ptr<float>(), B, HW);
    return out;
}

// ============================================================================
// Pure Register-Only Compute Functors for Sm90Compute (ZERO coordinate math!)
// ============================================================================

// 1. Infer / No-DropPath: (acc, x, b2) -> x + acc + b2
template <class T> struct F2xInferFn {
    CUTLASS_HOST_DEVICE T operator()(T acc, T x, T b2) const {
        return T(float(x) + float(acc) + float(b2));
    }
};
template <int N> struct F2xInferFn<cutlass::Array<float, N>> {
    CUTLASS_HOST_DEVICE cutlass::Array<float, N> operator()(
        cutlass::Array<float, N> const& acc,
        cutlass::Array<float, N> const& x,
        cutlass::Array<float, N> const& b2
    ) const {
        cutlass::Array<float, N> out;
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < N; ++i) {
            out[i] = x[i] + acc[i] + b2[i];
        }
        return out;
    }
};

// 2. Train with DropPath: (acc, x, b2, r2) -> x + acc + r2 * b2
template <class T> struct F2tDropFn {
    CUTLASS_HOST_DEVICE T operator()(T acc, T x, T b2, T r2) const {
        return T(float(x) + float(acc) + float(r2) * float(b2));
    }
};
template <int N> struct F2tDropFn<cutlass::Array<float, N>> {
    CUTLASS_HOST_DEVICE cutlass::Array<float, N> operator()(
        cutlass::Array<float, N> const& acc,
        cutlass::Array<float, N> const& x,
        cutlass::Array<float, N> const& b2,
        cutlass::Array<float, N> const& r2
    ) const {
        cutlass::Array<float, N> out;
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < N; ++i) {
            out[i] = x[i] + acc[i] + r2[i] * b2[i];
        }
        return out;
    }
};

// 3. FFN2 Half Infer: (acc_v, zg, bA, bB) -> silu(zg + bA) * (acc_v + bB)
template <class T> struct FFN2HalfFn {
    CUTLASS_HOST_DEVICE T operator()(T acc_v, T zg, T bA, T bB) const {
        float g = float(zg) + float(bA);
        float u = float(acc_v) + float(bB);
        return T(fast_silu_hd(g) * u);
    }
};
template <int N> struct FFN2HalfFn<cutlass::Array<float, N>> {
    CUTLASS_HOST_DEVICE cutlass::Array<float, N> operator()(
        cutlass::Array<float, N> const& acc_v,
        cutlass::Array<float, N> const& zg,
        cutlass::Array<float, N> const& bA,
        cutlass::Array<float, N> const& bB
    ) const {
        cutlass::Array<float, N> out;
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < N; ++i) {
            float g = zg[i] + bA[i];
            float u = acc_v[i] + bB[i];
            out[i] = fast_silu_hd(g) * u;
        }
        return out;
    }
};

// 4. F1x Folded Infer building blocks (each <= 4 args, pure register math!)
//    a) AffSubFn(z, mu, s) -> z - mu * s
template <class T> struct AffSubFn {
    CUTLASS_HOST_DEVICE T operator()(T z, T mu, T s) const {
        return T(float(z) - float(mu) * float(s));
    }
};
template <int N> struct AffSubFn<cutlass::Array<float, N>> {
    CUTLASS_HOST_DEVICE cutlass::Array<float, N> operator()(
        cutlass::Array<float, N> const& z,
        cutlass::Array<float, N> const& mu,
        cutlass::Array<float, N> const& s
    ) const {
        cutlass::Array<float, N> out;
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < N; ++i) {
            out[i] = z[i] - mu[i] * s[i];
        }
        return out;
    }
};

//    b) ScaleAddSiLUFn(pre, rs, bf) -> silu(rs * pre + bf)
template <class T> struct ScaleAddSiLUFn {
    CUTLASS_HOST_DEVICE T operator()(T pre, T rs, T bf) const {
        float g = float(rs) * float(pre) + float(bf);
        return T(fast_silu_hd(g));
    }
};
template <int N> struct ScaleAddSiLUFn<cutlass::Array<float, N>> {
    CUTLASS_HOST_DEVICE cutlass::Array<float, N> operator()(
        cutlass::Array<float, N> const& pre,
        cutlass::Array<float, N> const& rs,
        cutlass::Array<float, N> const& bf
    ) const {
        cutlass::Array<float, N> out;
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < N; ++i) {
            float g = rs[i] * pre[i] + bf[i];
            out[i] = fast_silu_hd(g);
        }
        return out;
    }
};

//    c) ValScaleMulFn(gate_silu, val_pre, rs, bf) -> gate_silu * (rs * val_pre + bf)
template <class T> struct ValScaleMulFn {
    CUTLASS_HOST_DEVICE T operator()(T gate_silu, T val_pre, T rs, T bf) const {
        float u = float(rs) * float(val_pre) + float(bf);
        return T(float(gate_silu) * u);
    }
};
template <int N> struct ValScaleMulFn<cutlass::Array<float, N>> {
    CUTLASS_HOST_DEVICE cutlass::Array<float, N> operator()(
        cutlass::Array<float, N> const& gate_silu,
        cutlass::Array<float, N> const& val_pre,
        cutlass::Array<float, N> const& rs,
        cutlass::Array<float, N> const& bf
    ) const {
        cutlass::Array<float, N> out;
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < N; ++i) {
            float u = rs[i] * val_pre[i] + bf[i];
            out[i] = gate_silu[i] * u;
        }
        return out;
    }
};

// ============================================================================
// Arch-Specific Tile & Schedule Definitions (Hopper Sm90 vs Blackwell Sm100)
//   tile_id 0 = Small (1-SM 128x128 on Sm100 / Pingpong 1x1x1 on Sm90)
//   tile_id 1 = Med   (2-SM 256x128 on Sm100 / Pingpong 2x1x1 on Sm90)
//   tile_id 2 = Wide  (2-SM 256x256 on Sm100 / Coop 128x256 on Sm90)
// ============================================================================
#if defined(JENITH_ARCH_SM100)
using ArchTag = cutlass::arch::Sm100;

using TileSmall    = Shape<_128, _128, _64>;
using CtaSmall     = Shape<_128, _128, _64>;
using ClusterSmall = Shape<_1, _1, _1>;
using MainSmall    = cutlass::gemm::collective::KernelScheduleAuto;
using EpiSmall     = cutlass::epilogue::collective::EpilogueScheduleAuto;

using TileMed      = Shape<_256, _128, _64>;
using CtaMed       = Shape<_128, _128, _64>;
using ClusterMed   = Shape<_2, _1, _1>;
using MainMed      = cutlass::gemm::collective::KernelScheduleAuto;
using EpiMed       = cutlass::epilogue::collective::EpilogueScheduleAuto;

using TileWide     = Shape<_256, _256, _64>;
using CtaWide      = Shape<_128, _256, _64>;
using ClusterWide  = Shape<_2, _1, _1>;
using MainWide     = cutlass::gemm::collective::KernelScheduleAuto;
using EpiWide      = cutlass::epilogue::collective::EpilogueScheduleAuto;
#else
using ArchTag = cutlass::arch::Sm90;

using TileSmall    = Shape<_128, _128, _64>;
using CtaSmall     = Shape<_128, _128, _64>;
using ClusterSmall = Shape<_1, _1, _1>;
using MainSmall    = cutlass::gemm::KernelTmaWarpSpecializedPingpong;
using EpiSmall     = cutlass::epilogue::TmaWarpSpecialized;

using TileMed      = Shape<_128, _128, _64>;
using CtaMed       = Shape<_128, _128, _64>;
using ClusterMed   = Shape<_2, _1, _1>;
using MainMed      = cutlass::gemm::KernelTmaWarpSpecializedPingpong;
using EpiMed       = cutlass::epilogue::TmaWarpSpecialized;

using TileWide     = Shape<_128, _256, _64>;
using CtaWide      = Shape<_128, _256, _64>;
using ClusterWide  = Shape<_2, _1, _1>;
using MainWide     = cutlass::gemm::KernelTmaWarpSpecializedCooperative;
using EpiWide      = cutlass::epilogue::TmaWarpSpecializedCooperative;
#endif

constexpr auto kRS = cutlass::FloatRoundStyle::round_to_nearest;

template <class CtaTile>
using RowBcast = cutlass::epilogue::fusion::Sm90RowBroadcast<
    0, CtaTile, float, float, Stride<_0, _1, _0>, 4, false>;

template <class CtaTile>
using ColBcast = cutlass::epilogue::fusion::Sm90ColBroadcast<
    0, CtaTile, float, float, Stride<_1, _0, _0>, 1, false>;

template <class CtaTile>
using F2xInferEVT = cutlass::epilogue::fusion::Sm90EVT<
    cutlass::epilogue::fusion::Sm90Compute<F2xInferFn, cutlass::bfloat16_t, float, kRS>,
    cutlass::epilogue::fusion::Sm90AccFetch,
    cutlass::epilogue::fusion::Sm90SrcFetch<cutlass::bfloat16_t>,
    RowBcast<CtaTile>
>;

template <class CtaTile>
using F2tDropEVT = cutlass::epilogue::fusion::Sm90EVT<
    cutlass::epilogue::fusion::Sm90Compute<F2tDropFn, cutlass::bfloat16_t, float, kRS>,
    cutlass::epilogue::fusion::Sm90AccFetch,
    cutlass::epilogue::fusion::Sm90SrcFetch<cutlass::bfloat16_t>,
    RowBcast<CtaTile>,
    ColBcast<CtaTile>
>;

template <class CtaTile>
using FFN2HalfInferEVT = cutlass::epilogue::fusion::Sm90EVT<
    cutlass::epilogue::fusion::Sm90Compute<FFN2HalfFn, cutlass::bfloat16_t, float, kRS>,
    cutlass::epilogue::fusion::Sm90AccFetch,
    cutlass::epilogue::fusion::Sm90SrcFetch<cutlass::bfloat16_t>,
    RowBcast<CtaTile>,
    RowBcast<CtaTile>
>;

template <class CtaTile>
using F1xGatePreEVT = cutlass::epilogue::fusion::Sm90EVT<
    cutlass::epilogue::fusion::Sm90Compute<AffSubFn, float, float, kRS>,
    cutlass::epilogue::fusion::Sm90SrcFetch<cutlass::bfloat16_t>,
    ColBcast<CtaTile>,
    RowBcast<CtaTile>
>;

template <class CtaTile>
using F1xGateSiLUEVT = cutlass::epilogue::fusion::Sm90EVT<
    cutlass::epilogue::fusion::Sm90Compute<ScaleAddSiLUFn, float, float, kRS>,
    F1xGatePreEVT<CtaTile>,
    ColBcast<CtaTile>,
    RowBcast<CtaTile>
>;

template <class CtaTile>
using F1xValPreEVT = cutlass::epilogue::fusion::Sm90EVT<
    cutlass::epilogue::fusion::Sm90Compute<AffSubFn, float, float, kRS>,
    cutlass::epilogue::fusion::Sm90AccFetch,
    ColBcast<CtaTile>,
    RowBcast<CtaTile>
>;

template <class CtaTile>
using F1xFoldedInferEVT = cutlass::epilogue::fusion::Sm90EVT<
    cutlass::epilogue::fusion::Sm90Compute<ValScaleMulFn, cutlass::bfloat16_t, float, kRS>,
    F1xGateSiLUEVT<CtaTile>,
    F1xValPreEVT<CtaTile>,
    ColBcast<CtaTile>,
    RowBcast<CtaTile>
>;

template <class CustomEVT, class MmaTileMNK, class ClusterShapeMNK, class MainSched, class EpiSched>
struct JenithEVTSpec {
    using ElementA = cutlass::bfloat16_t;
    using ElementB = cutlass::bfloat16_t;
    using ElementC = cutlass::bfloat16_t;
    using ElementD = cutlass::bfloat16_t;
    using ElementAccumulator = float;
    using ElementCompute = float;
    using LayoutA = cutlass::layout::RowMajor;
    using LayoutB = cutlass::layout::ColumnMajor;
    using LayoutC = cutlass::layout::RowMajor;
    using LayoutD = cutlass::layout::RowMajor;
    static constexpr int Align = 8;

    using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
        ArchTag, cutlass::arch::OpClassTensorOp,
        MmaTileMNK, ClusterShapeMNK,
        cutlass::epilogue::collective::EpilogueTileAuto,
        ElementAccumulator, ElementCompute,
        ElementC, LayoutC, Align,
        ElementD, LayoutD, Align,
        EpiSched,
        CustomEVT
    >::CollectiveOp;

    using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
        ArchTag, cutlass::arch::OpClassTensorOp,
        ElementA, LayoutA, Align,
        ElementB, LayoutB, Align,
        ElementAccumulator,
        MmaTileMNK, ClusterShapeMNK,
        cutlass::gemm::collective::StageCountAutoCarveout<
            static_cast<int>(sizeof(typename CollectiveEpilogue::SharedStorage))>,
        MainSched
    >::CollectiveOp;

    using GemmKernel = cutlass::gemm::kernel::GemmUniversal<
        Shape<int, int, int, int>,
        CollectiveMainloop,
        CollectiveEpilogue
    >;
    using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
};

// Instantiate 3 tiles for each EVT
using GemmF2xS = typename JenithEVTSpec<F2xInferEVT<CtaSmall>,       TileSmall, ClusterSmall, MainSmall, EpiSmall>::Gemm;
using GemmF2xM = typename JenithEVTSpec<F2xInferEVT<CtaMed>,         TileMed,   ClusterMed,   MainMed,   EpiMed>::Gemm;
using GemmF2xW = typename JenithEVTSpec<F2xInferEVT<CtaWide>,        TileWide,  ClusterWide,  MainWide,  EpiWide>::Gemm;

using GemmF2tS = typename JenithEVTSpec<F2tDropEVT<CtaSmall>,        TileSmall, ClusterSmall, MainSmall, EpiSmall>::Gemm;
using GemmF2tM = typename JenithEVTSpec<F2tDropEVT<CtaMed>,          TileMed,   ClusterMed,   MainMed,   EpiMed>::Gemm;
using GemmF2tW = typename JenithEVTSpec<F2tDropEVT<CtaWide>,         TileWide,  ClusterWide,  MainWide,  EpiWide>::Gemm;

using GemmFFN2S = typename JenithEVTSpec<FFN2HalfInferEVT<CtaSmall>, TileSmall, ClusterSmall, MainSmall, EpiSmall>::Gemm;
using GemmFFN2M = typename JenithEVTSpec<FFN2HalfInferEVT<CtaMed>,   TileMed,   ClusterMed,   MainMed,   EpiMed>::Gemm;
using GemmFFN2W = typename JenithEVTSpec<FFN2HalfInferEVT<CtaWide>,  TileWide,  ClusterWide,  MainWide,  EpiWide>::Gemm;

using GemmF1xS = typename JenithEVTSpec<F1xFoldedInferEVT<CtaSmall>, TileSmall, ClusterSmall, MainSmall, EpiSmall>::Gemm;
using GemmF1xM = typename JenithEVTSpec<F1xFoldedInferEVT<CtaMed>,   TileMed,   ClusterMed,   MainMed,   EpiMed>::Gemm;
using GemmF1xW = typename JenithEVTSpec<F1xFoldedInferEVT<CtaWide>,  TileWide,  ClusterWide,  MainWide,  EpiWide>::Gemm;

template <class Gemm, class ThreadArgs>
void launch_gemm(
    int M, int N, int K,
    const void* A_ptr, const void* B_ptr, const void* C_ptr, void* D_ptr,
    const ThreadArgs& thread_args,
    const torch::Device& dev, cudaStream_t stream
) {
    using StrideA = typename Gemm::GemmKernel::StrideA;
    using StrideB = typename Gemm::GemmKernel::StrideB;
    using StrideC = typename Gemm::GemmKernel::StrideC;
    using StrideD = typename Gemm::GemmKernel::StrideD;

    auto stride_A = cutlass::make_cute_packed_stride(StrideA{}, cute::make_shape(M, K, 1));
    auto stride_B = cutlass::make_cute_packed_stride(StrideB{}, cute::make_shape(N, K, 1));
    auto stride_C = cutlass::make_cute_packed_stride(StrideC{}, cute::make_shape(M, N, 1));
    auto stride_D = cutlass::make_cute_packed_stride(StrideD{}, cute::make_shape(M, N, 1));

    typename Gemm::Arguments args{
        cutlass::gemm::GemmUniversalMode::kGemm,
        {M, N, K, 1},
        {reinterpret_cast<const cutlass::bfloat16_t*>(A_ptr), stride_A,
         reinterpret_cast<const cutlass::bfloat16_t*>(B_ptr), stride_B},
        {thread_args,
         reinterpret_cast<const cutlass::bfloat16_t*>(C_ptr), stride_C,
         reinterpret_cast<cutlass::bfloat16_t*>(D_ptr), stride_D},
        get_hw_info()
    };

    Gemm gemm_op;
    cutlass::Status st = gemm_op.can_implement(args);
    TORCH_CHECK(st == cutlass::Status::kSuccess, "CUTLASS can_implement failed: ", cutlass::cutlassGetStatusString(st));
    size_t ws_bytes = Gemm::get_workspace_size(args);
    void* ws = get_workspace(ws_bytes, dev);
    st = gemm_op.initialize(args, ws, stream);
    TORCH_CHECK(st == cutlass::Status::kSuccess, "CUTLASS initialize failed: ", cutlass::cutlassGetStatusString(st));
    st = gemm_op.run(stream);
    TORCH_CHECK(st == cutlass::Status::kSuccess, "CUTLASS run failed: ", cutlass::cutlassGetStatusString(st));
}

static inline int pick_tile_f2t(int M, int N, int tile_id) {
    if (tile_id >= 0 && tile_id <= 2) return tile_id;
#if defined(JENITH_ARCH_SM100)
    if (N >= 768 && M >= 4096) return 2;   // 2-SM 256x256 wins on S3 (768) & w256 S2 (1024)
    if (M < 2048) return 0;
    return 1;                              // 2-SM 256x128 wins on S0..S2 (96..512)
#else
    if (N >= 768 && M >= 4096) return 2;   // Coop 128x256 wins on N >= 768
    if (N <= 192 && M >= 8192) return 1;   // Pingpong 2x1 wins on S0/S1
    return 0;                              // Pingpong 1x1 wins on S2 (384..512)
#endif
}

static inline int pick_tile_ffn2(int M, int N, int tile_id) {
    if (tile_id >= 0 && tile_id <= 2) return tile_id;
#if defined(JENITH_ARCH_SM100)
    if (N >= 3072) return (M >= 24000) ? 2 : 1; // w256_S3 (4096): t1; huge M: t2
    if (N >= 1536 && M >= 20000) return 2;      // w96_S3 b1024, w256_S2, w384_S2: 2-SM 256x256!
    return 0;                                   // w96_S2, w128_S2, w176_S2, small S3: 1-SM 128x128!
#else
    if (N >= 1024) return 2;                    // w96_S3, w176_S2, w256_S2/S3, w384_S2: Coop 128x256!
    if (N <= 576 && M >= 8192) return 1;        // w96_S2: Pingpong 2x1!
    return 0;                                   // w128_S2 (768): Pingpong 1x1!
#endif
}

static inline int pick_tile_f1x(int M, int N, int tile_id) {
    if (tile_id >= 0 && tile_id <= 2) return tile_id;
#if defined(JENITH_ARCH_SM100)
    if (M < 2048 || N >= 384) return 0;
    return 1;
#else
    if ((N <= 192 && M >= 500000) || N >= 1024) return 2;
    return 0;
#endif
}

torch::Tensor cutlass_f2t_drop(
    torch::Tensor v,
    torch::Tensor W2f,
    torch::Tensor x,
    torch::Tensor b2,
    c10::optional<torch::Tensor> r2_opt,
    int64_t HW,
    bool inplace,
    int64_t tile_id
) {
    TORCH_CHECK(v.is_cuda() && v.scalar_type() == torch::kBFloat16 && v.is_contiguous());
    TORCH_CHECK(W2f.is_cuda() && W2f.scalar_type() == torch::kBFloat16 && W2f.is_contiguous());
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kBFloat16 && x.is_contiguous());
    const int M = (int)v.size(0);
    const int K = (int)v.size(1);
    const int N = (int)W2f.size(0);
    TORCH_CHECK(W2f.size(1) == K && x.size(0) == M && x.size(1) == N);
    TORCH_CHECK((K % 8 == 0) && (N % 8 == 0), "cutlass_f2t_drop requires K, N % 8 == 0");

    auto stream = at::cuda::getCurrentCUDAStream();
    auto out = inplace ? x : torch::empty_like(x);
    const float* b2_ptr = b2.data_ptr<float>();
    const bool has_r = r2_opt.has_value() && r2_opt->defined();
    const int tid = pick_tile_f2t(M, N, (int)tile_id);

    if (!has_r) {
        if (tid == 2) {
            typename F2xInferEVT<CtaWide>::Arguments ta{{}, {}, {b2_ptr, 0.0f, {}}, {}};
            launch_gemm<GemmF2xW>(M, N, K, v.data_ptr(), W2f.data_ptr(), x.data_ptr(), out.data_ptr(), ta, v.device(), stream);
        } else if (tid == 0) {
            typename F2xInferEVT<CtaSmall>::Arguments ta{{}, {}, {b2_ptr, 0.0f, {}}, {}};
            launch_gemm<GemmF2xS>(M, N, K, v.data_ptr(), W2f.data_ptr(), x.data_ptr(), out.data_ptr(), ta, v.device(), stream);
        } else {
            typename F2xInferEVT<CtaMed>::Arguments ta{{}, {}, {b2_ptr, 0.0f, {}}, {}};
            launch_gemm<GemmF2xM>(M, N, K, v.data_ptr(), W2f.data_ptr(), x.data_ptr(), out.data_ptr(), ta, v.device(), stream);
        }
        return out;
    }

    auto r2_tok = maybe_expand_r2(r2_opt, M, (int)HW, stream);
    const float* r2_ptr = r2_tok.data_ptr<float>();
    if (tid == 2) {
        typename F2tDropEVT<CtaWide>::Arguments ta{{}, {}, {b2_ptr, 0.0f, {}}, {r2_ptr, 1.0f, {}}, {}};
        launch_gemm<GemmF2tW>(M, N, K, v.data_ptr(), W2f.data_ptr(), x.data_ptr(), out.data_ptr(), ta, v.device(), stream);
    } else if (tid == 0) {
        typename F2tDropEVT<CtaSmall>::Arguments ta{{}, {}, {b2_ptr, 0.0f, {}}, {r2_ptr, 1.0f, {}}, {}};
        launch_gemm<GemmF2tS>(M, N, K, v.data_ptr(), W2f.data_ptr(), x.data_ptr(), out.data_ptr(), ta, v.device(), stream);
    } else {
        typename F2tDropEVT<CtaMed>::Arguments ta{{}, {}, {b2_ptr, 0.0f, {}}, {r2_ptr, 1.0f, {}}, {}};
        launch_gemm<GemmF2tM>(M, N, K, v.data_ptr(), W2f.data_ptr(), x.data_ptr(), out.data_ptr(), ta, v.device(), stream);
    }
    return out;
}

torch::Tensor cutlass_ffn2_half_infer(
    torch::Tensor b_in,   // (N, K) bf16
    torch::Tensor W1v,    // (M, K) bf16 (RowMajor -> B col-major N_gemm=M, K_gemm=K)
    torch::Tensor zg,     // (N, M) bf16 = a @ W1g^T (TMA-C load!)
    torch::Tensor b1,     // (2*M,) fp32
    int64_t tile_id
) {
    TORCH_CHECK(b_in.is_cuda() && b_in.scalar_type() == torch::kBFloat16 && b_in.is_contiguous());
    TORCH_CHECK(W1v.is_cuda() && W1v.scalar_type() == torch::kBFloat16 && W1v.is_contiguous());
    TORCH_CHECK(zg.is_cuda() && zg.scalar_type() == torch::kBFloat16 && zg.is_contiguous());
    const int M_g = (int)b_in.size(0);
    const int K_g = (int)b_in.size(1);
    const int N_g = (int)W1v.size(0);
    TORCH_CHECK(W1v.size(1) == K_g && zg.size(0) == M_g && zg.size(1) == N_g);
    TORCH_CHECK((K_g % 8 == 0) && (N_g % 8 == 0), "cutlass_ffn2_half_infer requires K, M % 8 == 0");

    auto stream = at::cuda::getCurrentCUDAStream();
    auto out = torch::empty_like(zg);
    const float* bA_ptr = b1.data_ptr<float>();
    const float* bB_ptr = bA_ptr + N_g;
    const int tid = pick_tile_ffn2(M_g, N_g, (int)tile_id);

    if (tid == 2) {
        typename FFN2HalfInferEVT<CtaWide>::Arguments ta{{}, {}, {bA_ptr, 0.0f, {}}, {bB_ptr, 0.0f, {}}, {}};
        launch_gemm<GemmFFN2W>(M_g, N_g, K_g, b_in.data_ptr(), W1v.data_ptr(), zg.data_ptr(), out.data_ptr(), ta, b_in.device(), stream);
    } else if (tid == 0) {
        typename FFN2HalfInferEVT<CtaSmall>::Arguments ta{{}, {}, {bA_ptr, 0.0f, {}}, {bB_ptr, 0.0f, {}}, {}};
        launch_gemm<GemmFFN2S>(M_g, N_g, K_g, b_in.data_ptr(), W1v.data_ptr(), zg.data_ptr(), out.data_ptr(), ta, b_in.device(), stream);
    } else {
        typename FFN2HalfInferEVT<CtaMed>::Arguments ta{{}, {}, {bA_ptr, 0.0f, {}}, {bB_ptr, 0.0f, {}}, {}};
        launch_gemm<GemmFFN2M>(M_g, N_g, K_g, b_in.data_ptr(), W1v.data_ptr(), zg.data_ptr(), out.data_ptr(), ta, b_in.device(), stream);
    }
    return out;
}

torch::Tensor cutlass_f1x_folded_infer(
    torch::Tensor x1,     // (N, C) bf16
    torch::Tensor W1v,    // (M, C) bf16
    torch::Tensor zg,     // (N, M) bf16 = x1 @ W1g^T (TMA-C load!)
    torch::Tensor s1,     // (2*M,) fp32
    torch::Tensor bf1,    // (2*M,) fp32
    torch::Tensor st1,    // (2, N) fp32
    int64_t tile_id
) {
    TORCH_CHECK(x1.is_cuda() && x1.scalar_type() == torch::kBFloat16 && x1.is_contiguous());
    TORCH_CHECK(W1v.is_cuda() && W1v.scalar_type() == torch::kBFloat16 && W1v.is_contiguous());
    TORCH_CHECK(zg.is_cuda() && zg.scalar_type() == torch::kBFloat16 && zg.is_contiguous());
    const int M_g = (int)x1.size(0);
    const int K_g = (int)x1.size(1);
    const int N_g = (int)W1v.size(0);
    TORCH_CHECK(W1v.size(1) == K_g && zg.size(0) == M_g && zg.size(1) == N_g);
    TORCH_CHECK((K_g % 8 == 0) && (N_g % 8 == 0), "cutlass_f1x_folded_infer requires C, M % 8 == 0");

    auto stream = at::cuda::getCurrentCUDAStream();
    auto out = torch::empty_like(zg);
    const float* sA_ptr  = s1.data_ptr<float>();
    const float* sB_ptr  = sA_ptr + N_g;
    const float* bfA_ptr = bf1.data_ptr<float>();
    const float* bfB_ptr = bfA_ptr + N_g;
    const float* mu_ptr  = st1.data_ptr<float>();
    const float* rs_ptr  = mu_ptr + M_g;
    const int tid = pick_tile_f1x(M_g, N_g, (int)tile_id);

    auto run_evt = [&](auto gemm_tag) {
        using Spec = decltype(gemm_tag);
        using CT = typename Spec::CT;
        using Gemm = typename Spec::Gemm;
        typename F1xGatePreEVT<CT>::Arguments gp{{}, {mu_ptr, 0.0f, {}}, {sA_ptr, 0.0f, {}}, {}};
        typename F1xGateSiLUEVT<CT>::Arguments gs{gp, {rs_ptr, 1.0f, {}}, {bfA_ptr, 0.0f, {}}, {}};
        typename F1xValPreEVT<CT>::Arguments vp{{}, {mu_ptr, 0.0f, {}}, {sB_ptr, 0.0f, {}}, {}};
        typename F1xFoldedInferEVT<CT>::Arguments ta{gs, vp, {rs_ptr, 1.0f, {}}, {bfB_ptr, 0.0f, {}}, {}};
        launch_gemm<Gemm>(M_g, N_g, K_g, x1.data_ptr(), W1v.data_ptr(), zg.data_ptr(), out.data_ptr(), ta, x1.device(), stream);
    };
    struct TagS { using CT = CtaSmall; using Gemm = GemmF1xS; };
    struct TagM { using CT = CtaMed;   using Gemm = GemmF1xM; };
    struct TagW { using CT = CtaWide;  using Gemm = GemmF1xW; };

    if (tid == 2)      run_evt(TagW{});
    else if (tid == 0) run_evt(TagS{});
    else               run_evt(TagM{});
    return out;
}

} // namespace jenith_cutlass

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("cutlass_f2t_drop", &jenith_cutlass::cutlass_f2t_drop,
          "CUTLASS sm90/sm100 fused x + v@W2f^T + [r2*]b2 (fp32 bias)",
          py::arg("v"), py::arg("W2f"), py::arg("x"), py::arg("b2"),
          py::arg("r2_opt"), py::arg("HW"), py::arg("inplace"), py::arg("tile_id") = -1);
    m.def("cutlass_ffn2_half_infer", &jenith_cutlass::cutlass_ffn2_half_infer,
          "CUTLASS sm90/sm100 fused silu(zg+bA)*(b@W1v^T+bB) with pure TMA C/D",
          py::arg("b_in"), py::arg("W1v"), py::arg("zg"), py::arg("b1"), py::arg("tile_id") = -1);
    m.def("cutlass_f1x_folded_infer", &jenith_cutlass::cutlass_f1x_folded_infer,
          "CUTLASS sm90/sm100 fused folded-LN2 F1x SwiGLU with pure TMA C/D",
          py::arg("x1"), py::arg("W1v"), py::arg("zg"), py::arg("s1"), py::arg("bf1"), py::arg("st1"),
          py::arg("tile_id") = -1);
}
