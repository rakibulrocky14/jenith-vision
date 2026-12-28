# Jenith Vision

[![PyPI](https://img.shields.io/pypi/v/jenith-vision.svg)](https://pypi.org/project/jenith-vision/)
[![Paper DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25307065.svg)](https://doi.org/10.5281/zenodo.25307065)
[![Hugging Face Weights](https://img.shields.io/badge/%F0%9F%A4%97%20Weights-rocky1410%2Fjenith--vision-yellow)](https://huggingface.co/rocky1410/jenith-vision)
[![CI](https://github.com/rakibulrocky14/jenith-vision/actions/workflows/ci.yml/badge.svg)](https://github.com/rakibulrocky14/jenith-vision/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0006--7050--9808-A6CE39.svg)](https://orcid.org/0009-0006-7050-9808)

Official implementation of **[Jenith: Seeing Without Paying Attention](https://doi.org/10.5281/zenodo.25307065)** — an **attention-free, SSM-free stencil-cascade vision backbone** (`JenithVisionNet`, flagship `jenith_tiny`) paired with `JenithOpt` and fused Triton/CUDA/CUTLASS kernels.

> **Scope note:** "Attention-free, SSM-free" applies strictly to **Jenith Vision** (this package). We do **not** claim "convolution-free": a learned per-channel 9-tap stencil is mathematically a 3×3 depthwise convolution, and the `PixelUnshuffle + Linear` stem equals a 4×4 stride-4 convolution. There are zero dense (cross-channel) spatial convolutions, zero attention layers, and zero Mamba/SSM/RNN layers.

<p align="center">
  <img src="https://raw.githubusercontent.com/rakibulrocky14/jenith-vision/main/assets/architecture.svg" alt="Jenith Vision Architecture Schematic" width="100%">
</p>

## Quickstart

### 1. One-Line Pretrained Inference (Hugging Face or PyTorch Hub)

```python
import torch
from jenith_vision import from_pretrained, kernels

# Downloads verified 80.20% EMA ImageNet-1K weights from rocky1410/jenith-vision
model = from_pretrained("jenith_tiny").eval()

# Optional: enable fused Triton/CUDA/CUTLASS kernels on CUDA (clean PyTorch fallback on CPU)
model = kernels.optimize(model)

x = torch.randn(2, 3, 224, 224)
with torch.no_grad():
    logits = model(x)  # (2, 1000)
```

Or load directly via **PyTorch Hub** without installing `jenith-vision` (requires `pip install huggingface_hub safetensors`):

```python
import torch

model = torch.hub.load("rakibulrocky14/jenith-vision", "jenith_tiny", pretrained=True).eval()
```

### 2. Multi-Scale Backbone & Transfer Learning

```python
from jenith_vision import JenithOpt, from_pretrained, kernels

# Load pretrained backbone and swap the classifier for a downstream 10-class task
model = from_pretrained("jenith_tiny", num_classes=10)
model = kernels.optimize(model)  # accelerates forward(), forward_features(), and forward_intermediates()

# Extract FPN-ready NCHW feature pyramids: (96, 56²), (192, 28²), (384, 14²), (768, 7²)
final_nhwc, pyramid = model.forward_intermediates(x, output_fmt="NCHW")
embedding = model.forward_head(final_nhwc, pre_logits=True)

# Fine-tune with JenithOpt
opt = JenithOpt(model, lr=1e-3, weight_decay=0.05)
```

### 3. Build Custom Models & Reuse Standalone Blocks

You can customize widths/depths with `JenithVisionConfig`, or drop standalone Jenith blocks directly into your own PyTorch networks:

```python
from jenith_vision import JenithVisionConfig, JenithVisionNet
from jenith_vision.blocks import CascadeBlock, JenithVisionBlock
from jenith_vision.stencils import PatchEmbed, PatchMerge

# Custom 4-stage network (uses widths compatible with Hopper/Blackwell fast paths)
cfg = JenithVisionConfig(dims=[96, 192, 384, 768], depths=[2, 4, 8, 2], num_classes=20)
custom_net = JenithVisionNet(cfg)

# Or compose standalone blocks on (B, H, W, C) token grids
blk = CascadeBlock(dim=384, expansion=1.5, cas_dils=(1, 2))
```

> **Custom-width fast-path note:** On CUDA GPUs, `kernels.optimize(model)` accelerates any width on the portable Triton path (as long as `patch_mlp=False`, `head_pool="gap_gmp"`, `stencil_backend="depthwise"`, `gate_groups=0`, `fast_branch_dtype=True`, and spatial dims divide evenly by `patch_size * 2^(num_stages - 1)`). To also hit the exact-width **Hopper (`sm_90a`) / Blackwell (`sm_100a`) CUDA/CUTLASS megakernels**, pick stage widths from `{96, 128, 176, 192, 256, 320, 352, 384, 512, 640, 704, 768, 1024, 1280, 1408, 1536, 2048, 2560, 3072}` — other widths fall back cleanly per-op to Triton (or to stock PyTorch on CPU/MPS). See [jenith_vision/kernels/README.md](jenith_vision/kernels/README.md) for the full kernel dispatch map.

## Architecture Overview

`JenithVisionNet` (`jenith_tiny`, **28.47M params**, **3.37 GMACs @ 224 px**) uses four hierarchical stages (`96 / 192 / 384 / 768` channels, depths `3 / 5 / 12 / 3` on patch-4 tokens):

- **Stem & Merges:** Lossless `PixelUnshuffle` + `Linear` + `LayerNorm` (no conv stem).
- **Spatial Mixing:** Learned per-channel 9-tap stencils (`stencil9`, depthwise execution backend) with alternating dilations `(1, 2)` in high-resolution stages and slim global FiLM modulation.
- **Cross-Scale Stencil Cascade (`CascadeBlock`):** In the `14×14` and `7×7` stages, a two-level dilated stencil cascade (`dilations=(1, 2)`, B3-spline init) feeds the SwiGLU gate and value projections with separate per-channel weights (`cas_a`, `cas_b`).
- **Classifier Head:** `GAP + GMP` combined with a Newton-Schulz matrix-square-root second-order covariance pooling head (`cov_dim=64`).
- **Optimizer (`JenithOpt`):** Per-type steepest-descent update rule applying unit-balanced Newton-Schulz orthogonalized momentum to dense per-token matrices and fused AdamW to norms, biases, stencils, FiLM, and heads.

### Package Structure

| Module | Contents |
|---|---|
| `jenith_vision/stencils.py` | `stencil9`, `b3_taps`, `PatchEmbed`, `PatchMerge`, `StagePosition`, `DropPath` |
| `jenith_vision/blocks.py` | Standalone `JenithBaseBlock`, `JenithVisionBlock`, and `CascadeBlock` modules |
| `jenith_vision/configs.py` | `JenithVisionConfig` dataclass and canonical preset tables |
| `jenith_vision/model.py` | `JenithBaseNet`, `JenithVisionNet`, `build_jenith_vision`, `count_macs`, `check_rules` |
| `jenith_vision/hub.py` | `from_pretrained()`, `list_pretrained()`, `get_imagenet_transforms()` |
| `jenith_vision/optim.py` | `JenithOpt` unit-balanced orthogonalized optimizer |
| `jenith_vision/kernels/` | Fused Triton/CUDA/CUTLASS backend — see [kernels/README.md](jenith_vision/kernels/README.md) |

## Verified Results Summary

All numbers are from verified, reproducible runs (see [BENCHMARKS.md](BENCHMARKS.md) for the complete experimental ledger, scaling tables, and caveats).

<p align="center">
  <img src="https://raw.githubusercontent.com/rakibulrocky14/jenith-vision/main/assets/benchmarks.png" alt="Jenith Vision Convergence and Fused GPU Throughput" width="100%">
</p>

### ImageNet-1K (50-Epoch Fixed-Budget Protocol, Identical Recipe)

| Model | Params | GMACs | Raw Top-1 | EMA Top-1 | Optimizer | Hardware |
|---|---:|---:|---:|---:|---|---|
| ConvNeXt-T (matched baseline) | 28.6M | 4.46 | 79.38% | 79.27% | AdamW | RTX 5070 |
| **Jenith-Tiny (`jenith_tiny`)** | **28.5M** | **3.37** | **80.16%** | **80.20%** | `JenithOpt` | RTX 5070 (12.2h) |
| **Jenith-Tiny (`jenith_tiny`)** | **28.5M** | **3.37** | **79.24%** | **79.16%** | AdamW | RTX 5080 (6.09h) |
| Jenith-Tiny (fixed 224 px, no mix-off) | 28.5M | 3.37 | 79.93% | 79.88% | `JenithOpt` | RTX 5070 (14.8h) |
| Jenith-3Stage (`jenith_v33`) | 19.4M | 2.11 | 78.05% | 78.00% | `JenithOpt` | H100 |

- **Exact optimizer isolation (1 seed):** Under identical AdamW, `jenith_tiny` ties ConvNeXt-T within noise (`79.24 / 79.16` vs `79.38 / 79.27`, −0.13 / −0.11) at **−24% MACs**; `JenithOpt` contributes **+0.92 raw / +1.04 EMA** to reach **80.16 / 80.20%**.
- **10% ImageNet-1K (50 epochs, 1 seed):** `jenith_tiny` reaches **59.69 / 59.66%** vs ConvNeXt-T **45.98 / 45.53%** (best of two regularization settings each; 55.92 / 56.02 vs 43.90 / 43.76 under standard recipe).
- **CIFAR-100 (`jenith_cifar`, 8.77M, 50 epochs, 2–4 seeds):** **78.84–79.00%** from scratch (vs ConvNeXt-Pico 78.05%, ResNet-18 79.13%); **87.95%** after 16-epoch ImageNet-32 pretraining (4 seeds).

### Throughput (224 px, BF16)

| Hardware | Jenith-Tiny (fused kernels) | ConvNeXt-T (`torch.compile`) | ResNet-50 (`torch.compile`) | DeiT-S (`torch.compile`) |
|---|---:|---:|---:|---:|
| **RTX 5070** (train / infer img/s) | **1,424 / 5,363** | 968 / 3,396 | 1,054 / 3,851 | 946* / 2,990* |
| **H100** (`b256` train / `b2048` infer) | **6,081 / 27,287** | 4,039 / 15,870 | 5,767 / 22,590 | 8,092 / 27,704 |
| **B200** (`b256` train / `b2048` infer) | **8,708 / 38,458** | 5,827 / 23,761 | 9,255 / 32,400 | 12,951 / 40,696 |

*\*RTX 5070 DeiT row is width-matched 27.8M DeiT (`946 / 2,990` at 224 px). **Honest stock-PyTorch caveat:** Without custom fused kernels (`jenith_vision.kernels`), stock `torch.compile` + CUDA-graph `jenith_tiny` runs at `~0.48–0.52×` training and `~0.44–0.45×` inference of the fastest 28M baseline on RTX 5070; the speed advantage relies on the fused Triton/CUDA/CUTLASS kernels.*

## Model Family & Pretrained Checkpoints

### Architecture Presets

| Preset | Legacy Alias | Widths | Depths | Params | GMACs @ 224 |
|---|---|---|---:|---:|---:|
| `jenith_nano` | `w32` | `32 / 64 / 128 / 256` | `3 / 5 / 12 / 3` | 5.57M | 0.39 |
| `jenith_micro` | `w64` | `64 / 128 / 256 / 512` | `3 / 5 / 12 / 3` | 14.37M | 1.51 |
| **`jenith_tiny`** *(flagship)* | **`qH_cas`** / `w96` | `96 / 192 / 384 / 768` | `3 / 5 / 12 / 3` | **28.47M** | **3.37** |
| `jenith_small` | `w128` | `128 / 256 / 512 / 1024` | `3 / 5 / 12 / 3` | 47.89M | 5.95 |
| `jenith_base` | `w176` | `176 / 352 / 704 / 1408` | `3 / 5 / 12 / 3` | 86.96M | 11.21 |
| `jenith_large` | `w256` | `256 / 512 / 1024 / 2048` | `3 / 5 / 12 / 3` | 178.64M | 23.63 |
| `jenith_xlarge` | `w384` | `384 / 768 / 1536 / 3072` | `3 / 5 / 12 / 3` | 394.36M | 53.03 |
| `jenith_cifar` | `cifar_qH_cas` | `56 / 112 / 224 / 448` (`32 px`) | `3 / 5 / 12 / 3` | 8.76M | 0.38 (@ 32) |
| `jenith_v33` | `v33` / `m2_gBs` | `176 / 384 / 512` (`patch=8`) | `4 / 9 / 4` | 19.41M | 2.11 |

### Hosted Hugging Face Checkpoints (`rocky1410/jenith-vision`)

All 7 verified `.safetensors` checkpoints load directly with `strict=True` via `from_pretrained(preset, variant=...)`:

| Preset | Variant | Checkpoint File | IN-1K Top-1 | Optimizer | Description |
|---|---|---|---:|---|---|
| **`jenith_tiny`** | **`ema`** | `jenith_tiny_in1k_ema.safetensors` | **80.20%** | `JenithOpt` | Flagship 50-epoch EMA weights |
| `jenith_tiny` | `raw` | `jenith_tiny_in1k_raw.safetensors` | 80.16% | `JenithOpt` | Flagship 50-epoch raw weights |
| `jenith_tiny` | `adamw_ema` | `jenith_tiny_in1k_adamw_ema.safetensors` | 79.16% | AdamW | Optimizer-isolation control (EMA) |
| `jenith_tiny` | `adamw_raw` | `jenith_tiny_in1k_adamw_raw.safetensors` | 79.24% | AdamW | Optimizer-isolation control (raw) |
| `jenith_tiny` | `fixed224_ema` | `jenith_tiny_in1k_fixed224_ema.safetensors` | 79.88% | `JenithOpt` | Fixed 224 px ablation (no mix-off) |
| `jenith_tiny` | `10pct_ema` | `jenith_tiny_in1k_10pct_ema.safetensors` | 59.66% | `JenithOpt` | 10% ImageNet-1K low-data run |
| `jenith_v33` | `ema` | `jenith_v33_in1k_ema.safetensors` | 78.00% | `JenithOpt` | Compact 3-stage variant (19.41M, 2.11 GMACs) |

## Installation

```bash
# Install from PyPI (includes huggingface-hub & safetensors for pretrained weights)
pip install jenith-vision

# Optional: include Triton GPU fused kernels (Linux/CUDA)
pip install "jenith-vision[kernels]"

# Or clone locally for development / benchmarks
git clone https://github.com/rakibulrocky14/jenith-vision.git
cd jenith-vision
pip install -e ".[kernels,dev]"
```

On NVIDIA Hopper (`sm_90a`) and Blackwell (`sm_100a`), CUDA extensions compile on first use into `~/.cache/jenith_vision/torch_ext/` (override via `$TORCH_EXTENSIONS_DIR`). CUTLASS 4.x EVT kernels are enabled automatically when `$CUTLASS_DIR` (default `/opt/cutlass`) is present; otherwise the stack falls back seamlessly to cuBLASLt/Triton.

## Examples & Training

Runnable scripts live in [examples/](examples/):

```bash
# Classify any local image with pretrained jenith_tiny (Top-5 predictions + latency)
python examples/classify_image.py path/to/image.jpg --optimize

# Extract multi-scale NCHW feature pyramids and run a transfer-learning step
python examples/extract_features.py

# Benchmark stock PyTorch vs fused kernels on your GPU/CPU
python examples/benchmark_throughput.py --preset jenith_tiny --batch-size 128

# Reproduce ImageNet-1K training from scratch
python -m jenith_vision.train_in1k \
  --config jenith_tiny \
  --optimizer jenith \
  --data-path /path/to/imagenet1k \
  --out runs/jenith_tiny
```

### Running Tests

```bash
# Works directly after cloning (no editable install required), or after pip install -e ".[dev]"
pytest -v
```

## Contributing & Changelog

See [CONTRIBUTING.md](CONTRIBUTING.md) for architecture invariants and PR guidelines, and [CHANGELOG.md](CHANGELOG.md) for release history.

## Citation

If you find Jenith Vision, `JenithOpt`, or the fused kernels useful in your research, please cite:

```bibtex
@article{rocky2026jenith,
  title   = {Jenith: Seeing Without Paying Attention},
  author  = {Rocky, Md Rakibul Islam},
  year    = {2026},
  month   = {12},
  doi     = {10.5281/zenodo.25307065},
  url     = {https://doi.org/10.5281/zenodo.25307065},
  note    = {Zenodo preprint, Version 1 (concept DOI: 10.5281/zenodo.25307064)}
}
```

## License

Released under the [Apache 2.0 License](LICENSE).
