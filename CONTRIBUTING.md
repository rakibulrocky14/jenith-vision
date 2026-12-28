# Contributing to Jenith Vision

Thank you for your interest in contributing to **Jenith Vision**!

## Development Setup

```bash
git clone https://github.com/rakibulrocky14/jenith-vision.git
cd jenith-vision
pip install -e ".[dev]"
pytest -v
```

For Linux/CUDA kernel development:

```bash
pip install -e ".[kernels,dev]"
```

## Architecture & Compatibility Invariants

When submitting pull requests, please preserve these core guarantees:

1. **Architecture Rules:** `check_architecture_rules(model)[0]` must remain empty (`[]`) — zero `nn.Conv*` modules, zero attention layers, and zero Mamba/SSM/RNN layers.
2. **Checkpoint Compatibility:** Do not rename or alter module parameter/buffer keys in `JenithVisionNet` or `JenithVisionNet33`; all published `.safetensors` checkpoints on Hugging Face (`rocky1410/jenith-vision`) must continue to load with `strict=True`.
3. **Numerical Parity:** Any new fused Triton/CUDA/CUTLASS kernel must match the pure-PyTorch reference forward and backward pass within floating-point tolerance (`tests/test_smoke.py` demonstrates the emulation parity test).
4. **Honest Reporting:** Benchmark additions should record exact hardware, batch size, precision, seed count, and whether stock PyTorch or fused kernels were used.

## Pull Request Checklist

- [ ] `pytest -v` passes cleanly on CPU.
- [ ] New features include unit tests under `tests/`.
- [ ] Public API changes are exported in `__init__.py` and documented in `README.md`.
