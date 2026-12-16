# Jenith Vision

[![Paper DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25307065.svg)](https://doi.org/10.5281/zenodo.25307065)
[![Hugging Face Weights](https://img.shields.io/badge/%F0%9F%A4%97%20Weights-rocky1410%2Fjenith--vision-yellow)](https://huggingface.co/rocky1410/jenith-vision)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0006--7050--9808-A6CE39.svg)](https://orcid.org/0009-0006-7050-9808)

Official implementation of **[Jenith: Seeing Without Paying Attention](https://doi.org/10.5281/zenodo.25307065)** — an **attention-free, SSM-free stencil-cascade vision backbone** (`JenithVisionNet`, flagship V3.4 `jenith_tiny`) paired with `JenithOpt` and fused Triton/CUDA/CUTLASS kernels.

> **Scope note:** "Attention-free, SSM-free" applies strictly to **Jenith Vision** (this package). We do **not** claim "convolution-free": a learned per-channel 9-tap stencil is mathematically a 3×3 depthwise convolution, and the `PixelUnshuffle + Linear` stem equals a 4×4 stride-4 convolution. There are zero dense (cross-channel) spatial convolutions, zero attention layers, and zero Mamba/SSM/RNN layers.

## Architecture Overview

`JenithVisionNet` (`jenith_tiny`, **28.47M params**, **3.37 GMACs @ 224 px**) uses four hierarchical stages (`96 / 192 / 384 / 768` channels, depths `3 / 5 / 12 / 3` on patch-4 tokens):

- **Stem & Merges:** Lossless `PixelUnshuffle` + `Linear` + `LayerNorm` (no conv stem).
- **Spatial Mixing:** Learned per-channel 9-tap stencils (`stencil9`, depthwise execution backend) with alternating dilations `(1, 2)` in high-resolution stages and slim global FiLM modulation.
- **Cross-Scale Stencil Cascade (`CascadeBlock`):** In the `14×14` and `7×7` stages, a two-level dilated stencil cascade (`dilations=(1, 2)`, B3-spline init) feeds the SwiGLU gate and value projections with separate per-channel weights (`cas_a`, `cas_b`).
- **Classifier Head:** `GAP + GMP` combined with a Newton-Schulz matrix-square-root second-order covariance pooling head (`cov_dim=64`).
- **Optimizer (`JenithOpt`):** Per-type steepest-descent update rule applying unit-balanced Newton-Schulz orthogonalized momentum to dense per-token matrices and fused AdamW to norms, biases, stencils, FiLM, and heads.

## Model Family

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

## Verified Results Summary

All numbers are from verified, reproducible runs (see [BENCHMARKS.md](BENCHMARKS.md) for the full experimental ledger and caveats).

### ImageNet-1K (50-Epoch Fixed-Budget Protocol, Identical Recipe)

| Model | Params | GMACs | Raw Top-1 | EMA Top-1 | Optimizer | Hardware |
|---|---:|---:|---:|---:|---|---|
| ConvNeXt-T (matched baseline) | 28.6M | 4.46 | 79.38% | 79.27% | AdamW | RTX 5070 |
| **Jenith Vision V3.4 (`jenith_tiny`)** | **28.5M** | **3.37** | **80.16%** | **80.20%** | `JenithOpt` | RTX 5070 (12.2h) |
| **Jenith Vision V3.4 (`jenith_tiny`)** | **28.5M** | **3.37** | **79.24%** | **79.16%** | AdamW | RTX 5080 (6.09h) |
| Jenith Vision V3.4 (fixed 224 px, no mix-off) | 28.5M | 3.37 | 79.93% | 79.88% | `JenithOpt` | RTX 5070 (14.8h) |
| Jenith Vision V3.3 (`jenith_v33`) | 19.4M | 2.11 | 78.05% | 78.00% | `JenithOpt` | H100 |

- **Exact optimizer isolation (1 seed):** Under identical AdamW, `jenith_tiny` ties ConvNeXt-T within noise (`79.24 / 79.16` vs `79.38 / 79.27`, −0.13 / −0.11) at **−24% MACs**; `JenithOpt` contributes **+0.92 raw / +1.04 EMA** to reach **80.16 / 80.20%**.
- **10% ImageNet-1K (50 epochs, 1 seed):** `jenith_tiny` reaches **59.69 / 59.66%** vs ConvNeXt-T **45.98 / 45.53%** (best of two regularization settings each; 55.92 / 56.02 vs 43.90 / 43.76 under standard recipe).
- **CIFAR-100 (`jenith_cifar`, 8.77M, 50 epochs, 2–4 seeds):** **78.84–79.00%** from scratch (vs ConvNeXt-Pico 78.05%, ResNet-18 79.13%); **87.95%** after 16-epoch ImageNet-32 pretraining (4 seeds).

### Throughput (224 px, BF16)

| Hardware | Jenith V3.4 (`jenith_tiny`, fused kernels) | ConvNeXt-T (`torch.compile`) | ResNet-50 (`torch.compile`) | DeiT-S (`torch.compile`) |
|---|---:|---:|---:|---:|
| **RTX 5070** (train / infer img/s) | **1,424 / 5,363** | 968 / 3,396 | 1,054 / 3,851 | 946* / 2,990* |
| **H100** (`b256` train / `b2048` infer) | **6,081 / 27,287** | 4,039 / 15,870 | 5,767 / 22,590 | 8,092 / 27,704 |
| **B200** (`b256` train / `b2048` infer) | **8,708 / 38,458** | 5,827 / 23,761 | 9,255 / 32,400 | 12,951 / 40,696 |

*\*RTX 5070 DeiT row is width-matched 27.8M DeiT (`946 / 2,990` at 224 px). **Honest stock-PyTorch caveat:** Without custom fused kernels (`jenith_vision.kernels`), stock `torch.compile` + CUDA-graph `jenith_tiny` runs at `~0.48–0.52×` training and `~0.44–0.45×` inference of the fastest 28M baseline on RTX 5070; the speed advantage relies on the fused Triton/CUDA/CUTLASS kernels.*

## Installation

```bash
pip install -e .

# Optional: include Triton for fused GPU kernels on Linux/CUDA, or dev tools for pytest
pip install -e ".[kernels,dev]"
```

On NVIDIA Hopper (`sm_90a`) and Blackwell (`sm_100a`), CUDA extensions compile on first use into `~/.cache/jenith_vision/torch_ext/` (override via `$TORCH_EXTENSIONS_DIR`). CUTLASS 4.x EVT kernels are enabled automatically when `$CUTLASS_DIR` (default `/opt/cutlass`) is present; otherwise the stack falls back seamlessly to cuBLASLt/Triton.

## Quickstart

```python
import torch
from jenith_vision import (
    JenithVisionConfig,
    JenithVisionNet,
    build_jenith_vision,
    check_architecture_rules,
    count_macs,
    kernels,
)

# Build flagship V3.4 jenith_tiny (28.5M, 3.37 GMACs; alias: "qH_cas")
cfg = JenithVisionConfig.from_preset("jenith_tiny", num_classes=1000)
model = JenithVisionNet(cfg).eval()

assert not check_architecture_rules(model)[0]  # zero Conv*, Attention, or RNN/SSM modules
print(f"GMACs@224: {count_macs(model) / 1e9:.3f}")

# Optional: enable fused Triton/CUDA/CUTLASS kernels on CUDA (falls back cleanly to PyTorch on CPU)
model = kernels.optimize(model)

x = torch.randn(2, 3, 224, 224)
with torch.no_grad():
    logits = model(x)
print(logits.shape)  # (2, 1000)
```

### Loading Pretrained Checkpoints

Verified ImageNet-1K `.safetensors` checkpoints (`80.20%` EMA `JenithOpt`, `79.24%` raw `AdamW` control, fixed-224 ablation, 10%-data model, and 3-stage `jenith_v33`) are hosted on Hugging Face at **[rocky1410/jenith-vision](https://huggingface.co/rocky1410/jenith-vision)** and load directly with `strict=True`:

```python
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from jenith_vision import build_jenith_vision

weights = hf_hub_download("rocky1410/jenith-vision", "jenith_tiny_in1k_ema.safetensors")
model = build_jenith_vision("jenith_tiny", num_classes=1000).eval()
model.load_state_dict(load_file(weights), strict=True)
```

### Training on ImageNet-1K

```bash
python -m jenith_vision.train_in1k \
  --config jenith_tiny \
  --optimizer jenith \
  --data-path /path/to/imagenet1k \
  --out runs/jenith_tiny
```

### Running Tests

```bash
pytest
```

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
