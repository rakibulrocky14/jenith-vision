# Changelog

All notable changes to **Jenith Vision** are documented here.

## [1.1.0] - 2026-12-28

Developer ergonomics, modular package internals, and fused backbone feature extraction.

### Added
- **Fused `forward_features()` & `forward_intermediates()`:** `kernels.optimize(model)` (both `fused4`/`fused5` training and `infer5` inference) now accelerates multi-scale feature extraction (`forward_intermediates` in `NCHW` or `NHWC`) and `forward_features()` — not only classification `forward()`.
- **Standalone Modular Architecture Files:** Split `model.py` into clean, readable modules — `jenith_vision/stencils.py`, `jenith_vision/blocks.py` (with direct `CascadeBlock(dim=...)` construction), and `jenith_vision/configs.py` — while preserving 100% backwards-compatible re-exports from `jenith_vision.model` and bit-exact `state_dict` keys.
- **Kernel Dispatch & Fast-Path Width Docs:** Added `jenith_vision/kernels/README.md` mapping the entire kernel stack by role and documenting exact fast-path channel widths for Triton vs Hopper/Blackwell CUDA megakernels, plus matching documentation in `README.md`.

### Fixed
- **Fused `num_classes=0` Embedding Mode:** Fixed `fused4.py` and `infer5.py` to infer parameter dtype from `patch_embed.proj.weight` rather than `head_fc.weight` so `reset_classifier(0)` backbones run cleanly on fused kernels and `count_macs()`.
- **PyPI README Visuals:** Switched README image URLs to absolute raw GitHub URLs so architecture and benchmark graphics render on PyPI as well as GitHub.

## [1.0.0] - 2026-12-28

First official public release of **Jenith Vision** (`pip install jenith-vision`).

### Added
- **Architecture & Optimizer:** `JenithVisionNet` (flagship `jenith_tiny`, 28.47M params, 3.37 GMACs, **80.20%** ImageNet-1K 50-epoch EMA), full preset family (`jenith_nano` through `jenith_xlarge`, `jenith_cifar`, `jenith_v33`), and `JenithOpt`.
- **Fused GPU Kernels (`jenith_vision.kernels`):** Custom Triton, CUDA, and CUTLASS kernels (`kernels.optimize(model)`) with clean PyTorch fallback on CPU/MPS.
- **Backbone & Feature Pyramid API (`JenithBaseNet`):** `feature_info`, `num_features`, `forward_features()`, `forward_intermediates(output_fmt="NCHW"|"NHWC")`, `forward_head(pre_logits=...)`, and `reset_classifier(num_classes)` with bit-exact checkpoint compatibility.
- **One-Line Pretrained Weights (`jenith_vision.hub`):** `from_pretrained()`, `load_pretrained_weights()`, `list_pretrained()`, `get_imagenet_transforms()`, and `pretrained=True` support on `build_jenith_vision()` / `build_v33()`, covering all 7 verified `.safetensors` checkpoints on Hugging Face (`rocky1410/jenith-vision`).
- **PyTorch Hub Support (`hubconf.py`):** `torch.hub.load("rakibulrocky14/jenith-vision", "jenith_tiny", pretrained=True)` for all canonical presets.
- **Turnkey Examples & Visuals:** `examples/classify_image.py`, `examples/extract_features.py`, `examples/benchmark_throughput.py`, `assets/architecture.svg`, and `assets/benchmarks.png`.
- **Packaging, CI & Community:** Standard `jenith_vision/` PEP 517 layout (fresh-clone `pytest` works out of the box), `huggingface-hub` and `safetensors` included in core dependencies, GitHub Actions CI (Python 3.10–3.12), PyPI Trusted Publishing, `CITATION.cff`, `BENCHMARKS.md`, and `CONTRIBUTING.md`.
