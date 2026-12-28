# `jenith_vision.kernels` — Architecture & Dispatch Map

You never need to import individual kernel files directly. One call routes your model through the fastest verified path for your GPU (and falls back cleanly to stock PyTorch on CPU/MPS):

```python
from jenith_vision import from_pretrained, kernels

model = from_pretrained("jenith_tiny").cuda().eval()
model = kernels.optimize(model)

# All three entry points run on the fused kernels:
logits = model(x)                                        # Classification
feats = model.forward_features(x)                        # Final (B, H, W, C) map
final, pyramid = model.forward_intermediates(x)          # Multi-scale FPN pyramid (NCHW/NHWC)
```

---

## 1. Execution & Dispatch Flow

```text
kernels.optimize(model)   [auto.py]
   │
   ├── No CUDA / no Triton / unsupported config ──► Stock PyTorch forward (zero errors)
   │
   └── CUDA + Triton available:
         ├── Patch model: forward, forward_features, forward_intermediates  [patch4.py + infer5.py]
         ├── Training (grad enabled)   ──► Stage-level fused autograd       [fused5.py -> fused4.py]
         ├── Eval / BF16 autocast      ──► Lean folded-weight inference     [infer5.py]
         │                                 (optional CUDA graphs: auto_graph=True)
         └── Per-op kernel selection:
               ├── Hopper (sm_90a) / Blackwell (sm_100a) exact-width CUDA/CUTLASS [h100*.py, hb_*.py, cuda/*.cu]
               └── Portable Triton kernels (Ada / Ampere / consumer Blackwell / general widths) [triton_ops*.py]
```

---

## 2. Fast-Path Width & Shape Rules (For Custom Models)

| Execution Tier | Supported Configs & Channel Widths | What Happens Outside This Set |
| :--- | :--- | :--- |
| **Portable Triton Fused Path** *(RTX 5070 / Ada / Ampere / Hopper / Blackwell)* | Any custom channel widths, provided: `patch_mlp=False`, `head_pool="gap_gmp"`, `stencil_backend="depthwise"`, `gate_groups=0`, `fast_branch_dtype=True`, `H, W` divisible by `patch_size * 2^(num_stages - 1)`, and `min(stage_H, stage_W) > max_dilation`. | Falls back cleanly to stock PyTorch (no crash). |
| **Hopper (`sm_90a`) & Blackwell (`sm_100a`) CUDA/CUTLASS Megakernels** | Exact-width C++ templates cover stage widths **`96, 128, 176, 192, 256, 320, 352, 384, 512, 640, 704, 768, 1024, 1280, 1408, 1536, 2048, 2560, 3072`** (all `jenith_tiny`–`jenith_xlarge` presets). | Automatically falls back per-op to the portable Triton kernels on CUDA (still fused, just slightly slower than the exact-width C++ templates). |
| **CPU / Apple Silicon MPS** | `kernels.optimize(model)` detects non-CUDA and leaves stock PyTorch active. (`patch_jenith34(model, backend="emu")` runs the pure-PyTorch reference emulator for parity testing.) | Standard PyTorch execution. |

**Rule of thumb when designing custom models:** choose stage widths from the `96 / 128 / 176 / 256 / 384` family (doubling per stage) and keep `patch_mlp=False`, `gate_groups=0`, `stencil_backend="depthwise"`, `head_pool="gap_gmp"` to hit peak Hopper/Blackwell throughput automatically.

---

## 3. File Map (Grouped by Role)

The directory preserves the incremental kernel rounds (`1`–`5`) so every historical benchmark and ablation remains reproducible. Only a small set of files are active entry points:

| Role | Files | What They Do |
| :--- | :--- | :--- |
| **Public Entry Point** | `auto.py`, `__init__.py` | `optimize()`, `detect()`, `calibrate()`, `self_check()`, and lazy exports. |
| **Active Fast Paths (Round 4 & 5)** | `patch4.py`, `fused4.py`, `fused5.py`, `infer5.py` | Patches `forward`, `forward_features`, and `forward_intermediates`. `fused5.py` runs stage-level training autograd; `infer5.py` runs folded-weight BF16 inference with automatic int32 batch chunking. |
| **CUDA Graphs & Training Step** | `graph.py` | `TrainStep`, `AutoGraph`, `GraphedInference`, `GraphedTrainStep` for zero-Python-overhead graph replay. |
| **Hopper & Blackwell CUDA / CUTLASS** | `hb_ext.py`, `hb_stencil.py`, `hb_cutlass.py`, `h100.py`, `h100_*.py`, `cuda/*.cu` | JIT-compiled `sm_90a`/`sm_100a` CUDA & CUTLASS 4.x extensions (rolling SMEM ring stencils, fused cascade megakernels, WGMMA FlashFFN, cuBLASLt epilogues). |
| **Portable Triton Kernels** | `triton_ops.py`–`triton_ops5t.py`, `triton_gemm.py`, `triton_gemm4.py` | Portable Triton kernels for stencils, cascade reads, LayerNorm+residual epilogues, SwiGLU, and fused GEMMs across CUDA GPUs. |
| **Tuned GPU Tables** | `tuned/nvidia_geforce_rtx_5070.json`, `tuned/nvidia_h100_80gb_hbm3.json`, `tuned/nvidia_b200.json` | Measured tile sizes and path selections per GPU width (`calibrate=True` generates tables for new GPUs). |
| **CPU Reference Emulators & Legacy Patches** | `emu.py`–`emu4.py`, `fused.py`–`fused3.py`, `patch.py`, `patch3.py` | Pure-PyTorch kernel specifications used for CPU numerical parity tests (`backend="emu"`) and compact 3-stage (`jenith_v33`) models. |

---

## 4. Useful Controls & Environment Variables

- `kernels.set_fused(model, False)` — temporarily switch back to stock PyTorch without unpatching.
- `kernels.unpatch_jenith(model)` — cleanly remove all patched methods (`forward`, `forward_features`, `forward_intermediates`) and internal state.
- `kernels.optimize(model, self_check=True)` (or `JENITH_SELF_CHECK=1`) — verifies forward and backward numerical parity against stock PyTorch before returning.
- `kernels.optimize(model, calibrate=True)` (or `JENITH_CALIBRATE=1`) — benchmarks inference paths on a new GPU and caches the winners.
- `TORCH_EXTENSIONS_DIR` — overrides CUDA JIT build cache (defaults to `~/.cache/jenith_vision/torch_ext/`).
- `CUTLASS_DIR` — points to a CUTLASS 4.x checkout (default `/opt/cutlass`) to enable EVT templates automatically.
