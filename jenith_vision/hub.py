"""Pretrained checkpoint registry and Hugging Face Hub loader for Jenith Vision."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn

from .model import LEGACY_PRESET_ALIASES, build_jenith_vision

DEFAULT_HF_REPO = "rocky1410/jenith-vision"
IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class PretrainedCheckpointSpec:
    """Metadata for a verified Hugging Face checkpoint hosted at ``rocky1410/jenith-vision``."""

    preset: str
    variant: str
    filename: str
    repo_id: str
    top1_in1k: float
    optimizer: str
    img_size: int = 224
    num_classes: int = 1000
    notes: str = ""


PRETRAINED_CHECKPOINTS: Dict[Tuple[str, str], PretrainedCheckpointSpec] = {
    ("jenith_tiny", "ema"): PretrainedCheckpointSpec(
        preset="jenith_tiny",
        variant="ema",
        filename="jenith_tiny_in1k_ema.safetensors",
        repo_id=DEFAULT_HF_REPO,
        top1_in1k=80.20,
        optimizer="JenithOpt",
        notes="Flagship 50-epoch ImageNet-1K EMA weights (28.47M, 3.37 GMACs).",
    ),
    ("jenith_tiny", "raw"): PretrainedCheckpointSpec(
        preset="jenith_tiny",
        variant="raw",
        filename="jenith_tiny_in1k_raw.safetensors",
        repo_id=DEFAULT_HF_REPO,
        top1_in1k=80.16,
        optimizer="JenithOpt",
        notes="Flagship 50-epoch ImageNet-1K raw (non-EMA) weights.",
    ),
    ("jenith_tiny", "adamw_ema"): PretrainedCheckpointSpec(
        preset="jenith_tiny",
        variant="adamw_ema",
        filename="jenith_tiny_in1k_adamw_ema.safetensors",
        repo_id=DEFAULT_HF_REPO,
        top1_in1k=79.16,
        optimizer="AdamW",
        notes="Controlled AdamW optimizer-isolation baseline (EMA).",
    ),
    ("jenith_tiny", "adamw_raw"): PretrainedCheckpointSpec(
        preset="jenith_tiny",
        variant="adamw_raw",
        filename="jenith_tiny_in1k_adamw_raw.safetensors",
        repo_id=DEFAULT_HF_REPO,
        top1_in1k=79.24,
        optimizer="AdamW",
        notes="Controlled AdamW optimizer-isolation baseline (raw).",
    ),
    ("jenith_tiny", "fixed224_ema"): PretrainedCheckpointSpec(
        preset="jenith_tiny",
        variant="fixed224_ema",
        filename="jenith_tiny_in1k_fixed224_ema.safetensors",
        repo_id=DEFAULT_HF_REPO,
        top1_in1k=79.88,
        optimizer="JenithOpt",
        notes="Fixed 224 px ablation (no progressive resizing, no mix-off).",
    ),
    ("jenith_tiny", "10pct_ema"): PretrainedCheckpointSpec(
        preset="jenith_tiny",
        variant="10pct_ema",
        filename="jenith_tiny_in1k_10pct_ema.safetensors",
        repo_id=DEFAULT_HF_REPO,
        top1_in1k=59.66,
        optimizer="JenithOpt",
        notes="Data-efficiency 10% ImageNet-1K subset checkpoint (50 epochs).",
    ),
    ("jenith_v33", "ema"): PretrainedCheckpointSpec(
        preset="jenith_v33",
        variant="ema",
        filename="jenith_v33_in1k_ema.safetensors",
        repo_id=DEFAULT_HF_REPO,
        top1_in1k=78.00,
        optimizer="JenithOpt",
        notes="3-stage Jenith Vision V3.3 (19.41M, 2.11 GMACs) ImageNet-1K EMA weights.",
    ),
}


def list_pretrained(preset: Optional[str] = None) -> List[PretrainedCheckpointSpec]:
    """List verified pretrained checkpoints available on Hugging Face."""
    canonical = LEGACY_PRESET_ALIASES.get(preset, preset) if preset is not None else None
    specs = list(PRETRAINED_CHECKPOINTS.values())
    if canonical is not None:
        specs = [s for s in specs if s.preset == canonical]
    return specs


def resolve_checkpoint_spec(name: str = "jenith_tiny", variant: str = "ema") -> PretrainedCheckpointSpec:
    """Resolve a preset (or legacy alias) + variant to its checkpoint spec."""
    canonical = LEGACY_PRESET_ALIASES.get(name, name)
    key = (canonical, variant)
    if key not in PRETRAINED_CHECKPOINTS:
        avail = sorted(f"{k[0]}:{k[1]}" for k in PRETRAINED_CHECKPOINTS)
        raise KeyError(
            f"No pretrained checkpoint for ({name!r}, variant={variant!r}). "
            f"Available checkpoints: {', '.join(avail)}"
        )
    return PRETRAINED_CHECKPOINTS[key]


def download_checkpoint(
    name: str = "jenith_tiny",
    variant: str = "ema",
    *,
    repo_id: Optional[str] = None,
    revision: Optional[str] = None,
    cache_dir: Optional[Union[str, Path]] = None,
) -> str:
    """Download a verified ``.safetensors`` checkpoint from Hugging Face Hub."""
    spec = resolve_checkpoint_spec(name, variant)
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise ImportError(
            "Loading pretrained weights requires `huggingface-hub` and `safetensors`. "
            "Install them with: pip install huggingface-hub safetensors"
        ) from exc

    return hf_hub_download(
        repo_id=repo_id or spec.repo_id,
        filename=spec.filename,
        revision=revision,
        cache_dir=str(cache_dir) if cache_dir is not None else None,
    )


def load_pretrained_weights(
    model: nn.Module,
    name: str = "jenith_tiny",
    variant: str = "ema",
    *,
    weights_path: Optional[Union[str, Path]] = None,
    repo_id: Optional[str] = None,
    revision: Optional[str] = None,
    cache_dir: Optional[Union[str, Path]] = None,
    map_location: Union[str, torch.device] = "cpu",
    strict: bool = True,
):
    """Load verified ``.safetensors`` (or ``.pt``) weights into an instantiated model."""
    path = str(weights_path) if weights_path is not None else download_checkpoint(
        name=name, variant=variant, repo_id=repo_id, revision=revision, cache_dir=cache_dir
    )
    if path.endswith(".safetensors"):
        try:
            from safetensors.torch import load_file
        except ImportError as exc:
            raise ImportError(
                "Loading `.safetensors` checkpoints requires `safetensors`. "
                "Install it with: pip install safetensors"
            ) from exc
        device_str = str(map_location) if isinstance(map_location, torch.device) else map_location
        state_dict = load_file(path, device=device_str)
    else:
        ckpt = torch.load(path, map_location=map_location, weights_only=True)
        state_dict = ckpt.get("model", ckpt.get("state_dict", ckpt)) if isinstance(ckpt, dict) else ckpt

    return model.load_state_dict(state_dict, strict=strict)


def from_pretrained(
    name: str = "jenith_tiny",
    variant: str = "ema",
    *,
    num_classes: int = 1000,
    optimize_kernels: bool = False,
    weights_path: Optional[Union[str, Path]] = None,
    repo_id: Optional[str] = None,
    revision: Optional[str] = None,
    cache_dir: Optional[Union[str, Path]] = None,
    map_location: Union[str, torch.device] = "cpu",
    **overrides,
):
    """Build a Jenith Vision model and load its verified Hugging Face weights in one call.

    Example:
        >>> from jenith_vision import from_pretrained
        >>> model = from_pretrained("jenith_tiny").eval()
    """
    spec = resolve_checkpoint_spec(name, variant)
    model = build_jenith_vision(spec.preset, num_classes=spec.num_classes, **overrides)
    load_pretrained_weights(
        model,
        name=spec.preset,
        variant=spec.variant,
        weights_path=weights_path,
        repo_id=repo_id,
        revision=revision,
        cache_dir=cache_dir,
        map_location=map_location,
        strict=True,
    )
    if int(num_classes) != spec.num_classes:
        model.reset_classifier(int(num_classes))
    if optimize_kernels:
        from . import kernels

        model = kernels.optimize(model)
    return model


def get_imagenet_transforms(img_size: int = 224, crop_pct: float = 0.875):
    """Standard ImageNet-1K validation transform matching our published 80.20% evaluation."""
    from torchvision import transforms

    resize_size = int(round(img_size / crop_pct))
    return transforms.Compose([
        transforms.Resize(resize_size, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
