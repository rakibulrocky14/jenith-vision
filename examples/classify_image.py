"""Classify an image with pretrained Jenith Vision (80.20% ImageNet-1K EMA).

Usage:
    python examples/classify_image.py path/to/photo.jpg
    python examples/classify_image.py path/to/photo.jpg --preset jenith_tiny --variant ema --optimize
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from PIL import Image
import torch
import torch.nn.functional as F

from jenith_vision import from_pretrained, get_imagenet_transforms


def _imagenet_categories() -> list[str] | None:
    try:
        from torchvision.models import ResNet50_Weights

        return list(ResNet50_Weights.IMAGENET1K_V1.meta["categories"])
    except Exception:
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ImageNet-1K inference with pretrained Jenith Vision.")
    parser.add_argument("image", type=Path, help="Path to an RGB image file.")
    parser.add_argument("--preset", default="jenith_tiny", help="Model preset (jenith_tiny or jenith_v33).")
    parser.add_argument("--variant", default="ema", help="Checkpoint variant (ema, raw, adamw_ema, fixed224_ema, 10pct_ema).")
    parser.add_argument("--weights", type=Path, default=None, help="Optional local .safetensors or .pt checkpoint path.")
    parser.add_argument("--img-size", type=int, default=224, help="Input image resolution.")
    parser.add_argument("--topk", type=int, default=5, help="Number of top predictions to print.")
    parser.add_argument("--optimize", action="store_true", help="Enable fused Triton/CUDA/CUTLASS kernels on CUDA.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    model = from_pretrained(
        args.preset,
        variant=args.variant,
        weights_path=args.weights,
        optimize_kernels=False,
        map_location="cpu",
    ).to(device).eval()

    if args.optimize and device.type == "cuda":
        from jenith_vision import kernels

        model = kernels.optimize(model)

    img = Image.open(args.image).convert("RGB")
    x = get_imagenet_transforms(args.img_size)(img).unsqueeze(0).to(device)

    with torch.no_grad():
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1e3

    probs = F.softmax(logits.float(), dim=-1)[0]
    vals, idxs = probs.topk(args.topk)
    cats = _imagenet_categories()

    print(f"Model: {args.preset} ({args.variant}) | Device: {device} | Latency: {elapsed_ms:.2f} ms")
    for rank, (p, idx) in enumerate(zip(vals.tolist(), idxs.tolist()), start=1):
        label = cats[idx] if cats is not None and idx < len(cats) else f"class_{idx}"
        print(f"  {rank}. {label:28s} (id={idx:3d})  {p * 100:6.2f}%")


if __name__ == "__main__":
    main()
