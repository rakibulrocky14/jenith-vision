"""PyTorch Hub entrypoints for Jenith Vision.

Requires ``torch``, ``huggingface_hub``, and ``safetensors``
(``pip install huggingface_hub safetensors``).

Example:
    >>> import torch
    >>> model = torch.hub.load("rakibulrocky14/jenith-vision", "jenith_tiny", pretrained=True)
"""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_DIR = str(Path(__file__).resolve().parent)
if _REPO_DIR not in sys.path:
    sys.path.insert(0, _REPO_DIR)

from jenith_vision import build_jenith_vision  # noqa: E402

dependencies = ["torch", "huggingface_hub", "safetensors"]


def _make_entrypoint(preset: str):
    def _builder(pretrained: bool = False, num_classes: int = 1000, variant: str = "ema", **kwargs):
        return build_jenith_vision(
            preset,
            num_classes=num_classes,
            pretrained=pretrained,
            pretrained_variant=variant,
            **kwargs,
        )

    _builder.__name__ = preset
    _builder.__doc__ = f"Build Jenith Vision preset ``{preset}`` (set ``pretrained=True`` for HF weights)."
    return _builder


jenith_nano = _make_entrypoint("jenith_nano")
jenith_micro = _make_entrypoint("jenith_micro")
jenith_tiny = _make_entrypoint("jenith_tiny")
jenith_small = _make_entrypoint("jenith_small")
jenith_base = _make_entrypoint("jenith_base")
jenith_large = _make_entrypoint("jenith_large")
jenith_xlarge = _make_entrypoint("jenith_xlarge")
jenith_cifar = _make_entrypoint("jenith_cifar")
jenith_v33 = _make_entrypoint("jenith_v33")
