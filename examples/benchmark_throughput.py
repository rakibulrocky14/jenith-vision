"""Benchmark Jenith Vision throughput (stock PyTorch vs fused Triton/CUDA/CUTLASS kernels).

Usage:
    python examples/benchmark_throughput.py --preset jenith_tiny --img-size 224 --batch-size 128
"""

from __future__ import annotations

import argparse
import time

import torch
import torch.nn.functional as F

from jenith_vision import build_jenith_vision, count_macs, kernels


def _bench_infer(model: torch.nn.Module, x: torch.Tensor, iters: int, warmup: int, use_bf16: bool) -> float:
    model.eval()
    dev = x.device
    with torch.no_grad():
        for _ in range(warmup):
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                _ = model(x)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                _ = model(x)
        if dev.type == "cuda":
            torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / iters
    return x.shape[0] / dt


def _bench_train(model: torch.nn.Module, x: torch.Tensor, iters: int, warmup: int, use_bf16: bool) -> float:
    model.train()
    dev = x.device
    y = torch.randint(0, 1000, (x.shape[0],), device=dev)
    for _ in range(warmup):
        model.zero_grad(set_to_none=True)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=use_bf16):
            loss = F.cross_entropy(model(x), y)
        loss.backward()
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        model.zero_grad(set_to_none=True)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=use_bf16):
            loss = F.cross_entropy(model(x), y)
        loss.backward()
    if dev.type == "cuda":
        torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / iters
    return x.shape[0] / dt


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Jenith Vision training and inference throughput.")
    parser.add_argument("--preset", default="jenith_tiny")
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    dev = torch.device(args.device)
    use_bf16 = dev.type == "cuda"
    model = build_jenith_vision(args.preset, num_classes=1000, img_size=args.img_size).to(dev)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    gmacs = count_macs(model, img_size=args.img_size) / 1e9
    x = torch.randn(args.batch_size, 3, args.img_size, args.img_size, device=dev)

    print(f"Preset: {args.preset} | {n_params:.2f}M params | {gmacs:.2f} GMACs@{args.img_size} | B={args.batch_size} | {dev}")

    stock_inf = _bench_infer(model, x, args.iters, args.warmup, use_bf16)
    stock_trn = _bench_train(model, x, args.iters, args.warmup, use_bf16)
    print(f"  Stock PyTorch : infer = {stock_inf:8.1f} img/s | train (fwd+bwd) = {stock_trn:8.1f} img/s")

    if dev.type == "cuda":
        model = kernels.optimize(model, verbose=False)
        fused_inf = _bench_infer(model, x, args.iters, args.warmup, use_bf16)
        fused_trn = _bench_train(model, x, args.iters, args.warmup, use_bf16)
        print(
            f"  Fused Kernels : infer = {fused_inf:8.1f} img/s ({fused_inf / stock_inf:.2f}x) | "
            f"train (fwd+bwd) = {fused_trn:8.1f} img/s ({fused_trn / stock_trn:.2f}x)"
        )


if __name__ == "__main__":
    main()
