"""Hopper (sm_90a) & Blackwell (sm_100a) cuBLASLt fused epilogue products + 128-bit uint4 SwiGLU kernels."""
import torch

from . import hb_ext


def _load_ext():
    return hb_ext.load_cuda("jenith_cublaslt_f2", "cuda/cublaslt_f2.cu", extra_ldflags=["-lcublasLt"], extra_cflags=["-prec-div=false"])


def _to_bf16_bias(b):
    if b.dtype == torch.bfloat16 and b.is_contiguous():
        return b
    return b.to(torch.bfloat16).contiguous()


def f2x_lt(v, Wt, x, b, out=None):
    """cuBLASLt fused out = bf16(x + v @ Wt + b). Never caches by data_ptr (allocator reuses pointers)."""
    ext = _load_ext()
    if ext is None:
        raise RuntimeError(f"cublaslt_f2 unavailable: {hb_ext.error_of('jenith_cublaslt_f2')}")
    out = x if out is None else out
    return ext.f2x_lt(v, Wt, x, _to_bf16_bias(b), out)


def f2t_lt_drop(v, Wt, x, b, r, HW):
    """cuBLASLt fused out = bf16(x + v @ Wt + [r *] b) for training (with or without DropPath)."""
    ext = _load_ext()
    if ext is None:
        raise RuntimeError(f"cublaslt_f2 unavailable: {hb_ext.error_of('jenith_cublaslt_f2')}")
    if r is None:
        return f2x_lt(v, Wt, x, b, out=torch.empty_like(x))
    return ext.f2t_lt_drop(v, Wt, x, b.float().contiguous(), r.float().contiguous(), int(HW))


def ffn1r_lt(h2, Wt, b1, r, HW):
    """cuBLAS GEMM (z = h2 @ Wt) + 128-bit uint4 packed SwiGLU forward (training S1/S2, exact bf16 z)."""
    ext = _load_ext()
    z = torch.mm(h2, Wt)
    v = ext.glu1_packed_fwd_vec(z, b1.float().contiguous(), r.float().contiguous() if r is not None else None, int(HW))
    return v, z


def ffn1_h2_lt(h2, Wt, b1):
    """cuBLAS GEMM (z = h2 @ Wt) + 128-bit uint4 packed SwiGLU forward (inference S0/S1 on Blackwell)."""
    ext = _load_ext()
    z = torch.mm(h2, Wt)
    return ext.glu1_packed_fwd_vec(z, b1.float().contiguous(), None, 1)


def ffn2_lt(a, b, Wt, b1, save_z=False):
    """2x cuBLAS GEMM + 128-bit uint4 SwiGLU forward (inference)."""
    ext = _load_ext()
    M = Wt.shape[1] // 2
    zg = torch.mm(b, Wt[:, :M])
    zv = torch.mm(a, Wt[:, M:])
    v = ext.glu2_fwd_vec(zg, zv, b1.float().contiguous(), None, 1)
    if save_z:
        return v, zg, zv
    return v, None, None


def ffn2r_lt(a, b, Wt, b1, r, HW):
    """2x cuBLAS GEMM + 128-bit uint4 SwiGLU forward (training S3/S4)."""
    ext = _load_ext()
    M = Wt.shape[1] // 2
    zg = torch.mm(b, Wt[:, :M])
    zv = torch.mm(a, Wt[:, M:])
    v = ext.glu2_fwd_vec(zg, zv, b1.float().contiguous(), r.float().contiguous() if r is not None else None, int(HW))
    return v, zg, zv


def gvglu_r_lt(gy, W2f, z, b1, r, HW):
    """cuBLAS GEMM (G2 @ W2f) + 128-bit uint4 packed-z SwiGLU backward + 1-launch bias reduction."""
    ext = _load_ext()
    gv = torch.mm(gy, W2f)
    gz, gb1 = ext.glu_bwd_packed(
        gv, z, b1.float().contiguous(),
        r.float().contiguous() if r is not None else None, int(HW)
    )
    return gz, gb1


def gvglu2_r_lt(gy, W2f, zg, zv, b1, r, HW):
    """cuBLAS GEMM (G2 @ W2f) + 128-bit uint4 split-z SwiGLU backward + 1-launch bias reduction."""
    ext = _load_ext()
    gv = torch.mm(gy, W2f)
    gzg, gzv, gb1 = ext.glu2_bwd_vec(
        gv, zg, zv, b1.float().contiguous(),
        r.float().contiguous() if r is not None else None, int(HW)
    )
    return gzg, gzv, gb1


def wg_lt_fp32(a, b):
    """cuBLASLt weight gradient a^T @ b (bf16 -> fp32)."""
    ext = _load_ext()
    if ext is None:
        raise RuntimeError(f"cublaslt_f2 unavailable: {hb_ext.error_of('jenith_cublaslt_f2')}")
    return ext.wg_lt_fp32(a.contiguous(), b.contiguous())


def wg_lt_fp32_into(a, b, out):
    """cuBLASLt weight gradient a^T @ b (bf16 -> fp32) directly into preallocated contiguous out."""
    ext = _load_ext()
    if ext is None:
        raise RuntimeError(f"cublaslt_f2 unavailable: {hb_ext.error_of('jenith_cublaslt_f2')}")
    return ext.wg_lt_fp32_into(a.contiguous(), b.contiguous(), out)
