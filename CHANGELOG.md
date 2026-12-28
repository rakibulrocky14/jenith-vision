# Changelog

All notable changes to **Jenith Vision** are documented here.

## [Unreleased]

### Changed
- **Standard Package Layout:** Moved package modules (`__init__.py`, `model.py`, `optim.py`, `hub.py`, `data.py`, `train_in1k.py`, `kernels/`) into a dedicated `jenith_vision/` package directory so `pytest`, examples, and PEP 517 builds work out of the box on a fresh clone.
- **Core Dependencies:** Added `huggingface-hub>=0.23.0` and `safetensors>=0.4.0` directly to `pyproject.toml` and `requirements.txt` so pretrained checkpoint loading works immediately after install.

### Added
- **Backbone & Feature Pyramid API (`JenithBaseNet`):** Added `feature_info`, `num_features`, `forward_features()`, `forward_intermediates(output_fmt="NCHW"|"NHWC")`, `forward_head(pre_logits=...)`, and `reset_classifier(num_classes)` with zero `state_dict` changes (`strict=True` checkpoint compatibility preserved bit-for-bit).
- **One-Line Pretrained Weights (`jenith_vision.hub`):** Added `from_pretrained()`, `load_pretrained_weights()`, `list_pretrained()`, `get_imagenet_transforms()`, and `pretrained=True` support on `build_jenith_vision()` / `build_v33()`, covering all 7 verified `.safetensors` checkpoints on `rocky1410/jenith-vision`.
- **PyTorch Hub Support (`hubconf.py`):** Enabled `torch.hub.load("rakibulrocky14/jenith-vision", "jenith_tiny", pretrained=True)` for all canonical presets.
- **Turnkey Examples (`examples/`):** Added `classify_image.py`, `extract_features.py`, and `benchmark_throughput.py`.
- **Visual Documentation (`assets/`):** Added `assets/architecture.svg` and `assets/benchmarks.png` embedded in `README.md`.
- **CI, PyPI Publishing & Community Files:** Added GitHub Actions CI (`.github/workflows/ci.yml` on Python 3.10–3.12 including fresh-clone `pytest` + wheel check), PyPI Trusted Publishing workflow (`.github/workflows/publish.yml`), issue templates, and `CONTRIBUTING.md`.

## [3.4.0] - 2026-12-17

### Added
- Initial public release of **Jenith Vision** (`JenithVisionNet`, flagship `jenith_tiny`, 28.47M params, 3.37 GMACs, 80.20% ImageNet-1K 50-epoch EMA), `JenithOpt`, fused Triton/CUDA/CUTLASS kernels, Zenodo preprint DOI (`10.5281/zenodo.25307065`), Hugging Face weights (`rocky1410/jenith-vision`), `CITATION.cff`, and `BENCHMARKS.md`.
