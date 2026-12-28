# Jenith Vision — Benchmarks & Experimental Ledger

Verified accuracy, throughput, scaling, and diagnostic results for **Jenith Vision** (`jenith_vision`).

> **Preset naming note:** Canonical presets (`jenith_nano` / `jenith_micro` / `jenith_tiny` / `jenith_small` / `jenith_base` / `jenith_large` / `jenith_xlarge`, `jenith_cifar`, `jenith_v33`) map directly to the earlier experiment codes (`w32` / `w64` / `qH_cas` / `w128` / `w176` / `w256` / `w384`, `cifar_qH_cas`, `m2_gBs`).
>
> **Status legend:** **SOLID** = measured under a controlled, reproducible setup · **CAVEAT** = measured with a noted confound or single seed · **OPEN** = additional seeds or baselines still planned.

---

## 1. ImageNet-1K Protocol

- **Task:** ImageNet-1K classification, **50 epochs**, identical training recipe across compared models.
- **Recipe:**
  - Progressive resolution: `128 px` (10 ep) → `160 px` (16 ep) → `192 px` (10 ep) → `224 px` (14 ep).
  - Optimizer: peak LR `3e-3`, weight decay `0.05` (2-D matrices only), 5-epoch linear warmup, cosine decay to `1e-5`, effective batch size `512` (`128 × 4`).
  - Augmentation & regularization: RandAugment `(2, 9)`, Random Erasing `0.25`, Mixup `0.8` / CutMix `1.0` (switched off for the final 5 epochs), label smoothing `0.1`, dropout `0.1`, DropPath `0.1`, EMA.
  - Evaluation: Resize `256` → CenterCrop `224` on the full 50,000-image validation set.
- **Architecture constraints:** Zero dense (cross-channel) spatial convolutions, zero attention layers, and zero Mamba/SSM/RNN layers. Spatial mixing uses per-channel 9-tap stencils (mathematically 3×3 depthwise convolutions) and dilated stencil cascades, with a `PixelUnshuffle + Linear` stem and merges, FiLM global modulation, SwiGLU channel mixers, LayerScale, and a second-order covariance pooling head (`cov_dim=64`). We explicitly do **not** claim "convolution-free".

---

## 2. Main ImageNet-1K Results (50 Epochs)

| Model | Params | GMACs | Raw Top-1 | EMA Top-1 | Optimizer | Hardware | Status / Notes |
|---|---:|---:|---:|---:|---|---|---|
| ConvNeXt-T (matched baseline) | 28.6M | 4.46 | 79.38% | 79.27% | AdamW | RTX 5070 | SOLID (1 seed) |
| Jenith V3.1 | 21.6M | 2.76 | 77.52% | 77.34% | AdamW | RTX 5070 | SOLID (1 seed; historical baseline) |
| Jenith V3.2b (cov64) | 21.7M | ~2.80 | 77.73% | 77.70% | `JenithOpt` | H100 | CAVEAT: packed 288 px YCbCr data (~0.3–0.9 pt pipeline cost) |
| Jenith V3.3 (`jenith_v33`) | 19.4M | 2.11 | 78.05% | 78.00% | `JenithOpt` | H100 | CAVEAT: 1 seed; packed 352 px data (~0.15 pt sharper than V3.2b) |
| **Jenith-Tiny (`jenith_tiny`)** | **28.5M** | **3.37** | **80.16%** | **80.20%** | **`JenithOpt`** | RTX 5070 (12.2h) | CAVEAT: 1 seed; identical box, torchvision pipeline & recipe as ConvNeXt-T |
| **Jenith-Tiny (`jenith_tiny`)** | **28.5M** | **3.37** | **79.24%** | **79.16%** | **AdamW** | RTX 5080 (6.09h) | SOLID (1 seed; ref fwd 79.25 / 79.18): exact optimizer isolation |
| Jenith-Tiny (fixed 224 px, no mix-off) | 28.5M | 3.37 | 79.93% | 79.88% | `JenithOpt` | RTX 5070 (14.8h) | CAVEAT: 1 seed; recipe ablation (−0.23 / −0.32 vs progressive + mix-off) |

### Key Takeaways from the Controlled Ablations

1. **Exact optimizer isolation (`JenithOpt` vs `AdamW`, 50 epochs, seed 42):**
   - Under identical fused `AdamW` (`lr=3e-3, wd=0.05`, `--draft 0` torchvision PIL pipeline), `jenith_tiny` scores **79.24 raw / 79.16 EMA** (plain PyTorch reference forward: **79.25 / 79.18**), tying ConvNeXt-T (**79.38 / 79.27**, −0.13 / −0.11) within single-seed noise at **−24% MACs** (`3.37` vs `4.46` GMACs) and ~1.5× fused training speed.
   - Switching `AdamW` → unit-balanced `JenithOpt` adds **+0.92 raw / +1.04 EMA** (clean-train `88.08%` → `90.52%`, train loss `1.9250` → `1.8097`) to reach **80.16 / 80.20%** (plain PyTorch reference forward: **80.18 / 80.20%**).
2. **Learning trajectory (Raw / EMA top-1 across epochs):**

| Epoch | ConvNeXt-T (`AdamW`) | `jenith_tiny` (`AdamW`) | `jenith_tiny` (`JenithOpt`) | `jenith_v33` (`JenithOpt`) |
|---:|---:|---:|---:|---:|
| 10 | 49.1 / 51.6 | 57.1 / 61.0 | **59.5 / 63.8** | 56.3 / 61.0 |
| 26 | 66.5 / 71.9 | 68.2 / 72.1 | **70.2 / 73.6** | 67.2 / 71.2 |
| 36 | 74.2 / 76.4 | 74.4 / 76.3 | **76.0 / 77.8** | 73.2 / 75.2 |
| 46 | 78.9 / 78.9 | 78.8 / 78.8 | **79.7 / 79.9** | 77.6 / 77.6 |
| 50 | 79.38 / 79.27 | 79.24 / 79.16 | **80.16 / 80.20** | 78.05 / 78.00 |

   *Note:* Epoch-10 accuracy inside a 50-epoch cosine schedule is not equivalent to a standalone 10-epoch schedule. Even under identical AdamW, `jenith_tiny` leads ConvNeXt-T by **+7.98 raw / +9.37 EMA** at epoch 10 before both converge around `79.2–79.4%`.

3. **Recipe ablation (fixed 224 px, Mixup/CutMix kept on to epoch 50):**
   - Training at fixed `224 px` for all 50 epochs without disabling Mixup/CutMix finishes at **79.93 raw / 79.88 EMA** (−0.23 / −0.32 vs `80.16 / 80.20`, taking 14.80 h vs 12.22 h, +21% wall time).
   - Progressive resizing costs ~0 accuracy at epoch 45 (−0.11 / −0.08) while saving 21% wall time; final 5-epoch mix-off contributes ~+0.1 raw / +0.25 EMA.

---

## 3. Data Efficiency — 10% ImageNet-1K (50 Epochs)

Stratified 10% subset (`128,118` images, seed 0), evaluated on the full 50k validation set under the same 50-epoch protocol (`12,500` optimizer steps) on RTX 5070. Two regularization settings tested for **both** models (1 seed each):
- **(A) Standard:** DropPath `0.1`, weight decay `0.05`.
- **(B) Low-data:** DropPath `0.3`, weight decay `0.5` (preserving the `1/(lr·wd)` decay timescale).

| Model | Setting (A) Raw / EMA | Setting (B) Raw / EMA | Best (% of full-data top-1) | Status |
|---|---:|---:|---:|---|
| **Jenith-Tiny (`jenith_tiny`, `JenithOpt`)** | 55.92% / 56.02% | **59.69% / 59.66%** | **59.69%** (74% of 80.20%) | CAVEAT (1 seed, fixed-epoch) |
| ConvNeXt-T (`AdamW`) | 43.90% / 43.76% | 45.98% / 45.53% | 45.98% (57% of 79.27%) | CAVEAT (1 seed, fixed-epoch) |
| ConvNeXt-T (paper recipe scaled to B=512) | 25.05% / 24.94% | — | 25.05% (severe underfit) | SOLID (refutes recipe bias) |

- Best-of-two margin: **+13.7 raw / +14.1 EMA** (same-setting margins: `+12.0 / +12.3` under A, `+13.7 / +14.1` under B).
- **Caveat:** Fixed epochs on 10% data implies 10× fewer optimizer steps (`12.5k`), where ConvNeXt-T is still climbing `~1.4 pts/epoch` at epoch 50; a longer schedule would likely narrow the gap.

---

## 4. CIFAR-100 & ImageNet-32 Pretraining (`jenith_cifar`)

32×32 adaptation (`jenith_cifar`, `patch_size=1`, widths `56/112/224/448`, depths `3/5/12/3`, **8.76M params**, **379M MACs**), measured on NVIDIA L4 (`sm_89`, BF16).

### From Scratch (50 Epochs)

| Model | Params | 2-Seed EMA | 4-Seed EMA (range) | Equal-Time 300s (1 seed) | Status |
|---|---:|---:|---:|---:|---|
| ResNet-18 | 11.2M | **79.13%** | — | **78.54%** | SOLID (50 ep) / CAVEAT (equal time) |
| **Jenith-CIFAR (`jenith_cifar`, fused)** | 8.76M | 78.84% | **79.00%** (78.50–79.82%) | 73.09% (stock: 63.08%) | SOLID (4 seeds) |
| ConvNeXt-Pico | 8.58M | 78.05% | — | 71.67% | SOLID (2 seeds) |
| Jenith V3.3-scaled | ~8.7M | 77.25% | — | — | SOLID (2 seeds) |

- Fused-kernel equivalence on L4: FP32 worst parameter-gradient error `2.5e-6`; seed-42 50-epoch control: stock `torch.compile` `78.90%` vs fused `78.80%`; step time `39.2 ms` (`3,264 img/s`) vs stock `70.7 ms` (`1.80×` step, `2.1–2.3×` end-to-end).

### ImageNet-32 Pretraining (16 Epochs) → CIFAR-100 Fine-Tuning (50 Epochs, LR `1.6e-4`)

| Setting | Result (CIFAR-100 EMA) | Status |
|---|---:|---|
| `jenith_cifar` from scratch (4 seeds) | 79.00% | SOLID |
| **`jenith_cifar` pretrained 16 ep + fine-tune (4 seeds)** | **87.95%** (+8.95) | SOLID |
| `jenith_cifar` pretrained 40 ep + fine-tune (1 seed) | 88.81% | CAVEAT (1 seed) |
| 10% / 20% CIFAR-100: pretrained vs scratch (2 seeds) | 79.53% vs 38.44% / 82.91% vs 53.09% | SOLID (2 seeds) |
| Equal GPU time: scratch 450 ep vs pretrained+FT | 82.78% vs 87.95% (−5.2) | CAVEAT (1 seed) |
| **Seed-42 matched comparison:** `jenith_cifar` vs ConvNeXt-Pico | **87.96%** (+9.16; IN32 60.50%) vs **87.13%** (+8.94; IN32 59.00%) | CAVEAT (1 seed; FT LR tuned on Jenith) |

Both models gain equally from ImageNet-32 pretraining (`+9.16` vs `+8.94`); `jenith_cifar` preserves its `+0.83` lead and is `+1.50` ahead on ImageNet-32 validation itself.

---

## 5. GPU Throughput & Scaling (BF16, Custom Kernels vs Baselines)

### Standard 28M Class at 224 px (`img/s`)

| Hardware | `jenith_tiny` (fused) | `jenith_tiny` (stock `torch.compile`) | ConvNeXt-T (`compile`) | ResNet-50 (`compile`) | DeiT-S (`compile`) |
|---|---:|---:|---:|---:|---:|
| **RTX 5070** (train `128×4` / infer) | **1,424 / 5,363** | 519 / 1,687 | 968 / 3,396 | 1,054* / 3,851* | 946* / 2,990* |
| **H100 80GB** (`b256` train / `b2048` infer) | **6,081 / 27,287** | — | 4,039 / 15,870 | 5,767 / 22,590 | 8,092 / 27,704 |
| **B200 180GB** (`b256` train / `b2048` infer) | **8,708 / 38,458** | — | 5,827 / 23,761 | 9,255 / 32,400 | 12,951 / 40,696 |

*\*RTX 5070 ResNet-50 and DeiT rows are parameter-matched 27.8M variants. ResNet-34 (21.8M) is faster than `jenith_tiny` on RTX 5070 (`1,903 / 6,159`).*

- **Honest stock-PyTorch caveat:** Without `jenith_vision.kernels`, stock `torch.compile` + CUDA-graph `jenith_tiny` runs at `~0.48–0.52×` training and `~0.44–0.45×` inference of the fastest 28M baseline on RTX 5070 (`2.3–2.6×` speedup comes from custom fused Triton/CUDA/CUTLASS kernels).
- **Exact parity (SOLID):** On 10,000 real ImageNet-1K validation images using the trained `jenith_tiny` checkpoint: H100 fused raw `80.03%` vs ref `80.01%`, EMA `80.09%` vs `80.09%` (`0.00 pp`); B200 raw `80.04%`, EMA `80.11%` (`+0.02 pp`). All 11 width/resolution scaling configs (`jenith_tiny..jenith_xlarge` at `224–1024 px`) pass `453/453` parameter-gradient checks with 0 NaNs and 0 fallbacks.

### Width & High-Resolution Scaling (Untrained Speed Benchmarks)

- **Large-batch H100 / B200 (`jenith_tiny`, 224 px):** H100 `b1024` train **6,655 img/s** (`134.4 TF/s`); B200 `b2048` train **10,738 img/s** (`216.9 TF/s`).
- **Width scaling to 394M (`jenith_xlarge`, 224 px):**
  - H100: **374.8 TF/s** inference (`48.1%` of sustained 779.5 TF/s cuBLAS ceiling), matching ViT-Base and beating ConvNeXt-Large.
  - B200: **606.7 TF/s** inference / **481.8 TF/s** training (`36.7%` of sustained 1,652 TF/s cuBLAS ceiling), beating ConvNeXt-Large and Swin-Large.
- **High-resolution `O(H×W)` scaling (`224 → 2048 px`):**
  - On RTX 5070 (12 GB), `jenith_tiny` trains up to `2048 px` (batch 2) and is `1.29–1.39×` faster than ConvNeXt-T, Swin-T, deepened ResNet-50, and 27.8M ViT at every resolution (Swin-T OOMs at `1536 px+`).
  - On H100, `jenith_tiny` overtakes ViT from `512 px` (`1,102` vs `992 img/s` train; `69` vs `14` at `2048 px`) and matches ResNet-50 from `768 px`.
  - On B200 at `768 px`: `jenith_base` runs `9.12× / 4.85×` Swin-B (`−41%` VRAM); `jenith_large` runs `2.04×` ViT-L and `1.43× / 1.73×` ConvNeXt-L; `jenith_xlarge` (394M) beats ViT-Large (304M) on both inference (`+15.6%`) and training (`+4.8%`).
- **Apple Silicon M5 inference (standalone Metal 4 NAX engine, separate backend):**
  - `jenith_tiny` reaches **1,305.5 img/s** synced / **1,349.6–1,362.6 img/s** pipelined at `224 px` (`B=64`, `9.1–9.2 TF/s` = `67.7–68.3%` of measured 13.43 TF/s M5 GPU peak, `10.2×` stock MPS; `2.75 ms` B=1 latency), verified on 2,000 real ImageNet-1K images (`81.35–81.40%` vs `81.45%` FP32 ref, `Δ ≥ −0.10 pp`).

---

## 6. Diagnostic Findings & Acuity Stress Test

- **Neuron utilization (Jenith Vision):** Unit-balanced `JenithOpt` eliminates hidden-unit collapse completely (`0 / 10,336` collapsed hidden units vs `811` without unit balancing). Under 50-epoch training, `<0.2%` of hidden units are wasted.
- **Visual acuity stress test (Apple M5 FP32, frozen trained checkpoints on 2,000 ImageNet-1K photos + synthetic spot / line / Landolt C / Vernier probes):**
  - **Jenith-3Stage (`jenith_v33`) → Jenith-Tiny (`jenith_tiny`):** Major detail gains across the board — Landolt C on photos `+4.8` pts, line detection `+3.2`, small objects `+1.8` to `+4.5` at 20–50% scale, no regression anywhere.
  - **Jenith-Tiny vs ConvNeXt-T:** Ties or leads on shaped targets (Landolt C on photos `−0.3` [tie]; grey Landolt `+3.9`), while trailing slightly at extreme fine-detail limits on cluttered photos (spot `−2.1`, Vernier `−3.1`, small objects `−2.1` to `−4.2`), traced to feature smoothing in the stride-16 cascade stage.

---

## 7. Known Limitations & Confounds

1. **Single seed for 50-epoch ImageNet-1K runs:** Headline ImageNet-1K numbers (`80.16 / 80.20` JenithOpt, `79.24 / 79.16` AdamW, `79.38 / 79.27` ConvNeXt-T) are 1-seed runs (multi-seed verification is complete on CIFAR-100 with 2–4 seeds).
2. **Optimizer attribution:** Under identical `AdamW`, `jenith_tiny` ties ConvNeXt-T within noise at `−24%` MACs; `JenithOpt` provides the `+0.92 / +1.04` gain past `80%`. Both numbers are reported together.
3. **50-epoch budget only:** All ImageNet-1K comparisons measure fixed-budget 50-epoch efficiency, not 300-epoch peak accuracy; ResNet-50 and DeiT-S have not yet been trained under this exact 50-epoch recipe.
4. **Custom-kernel dependence for speed:** Speed advantages over compiled baselines require `jenith_vision.kernels`; stock PyTorch `torch.compile` is `~0.5×` baseline speed.
5. **No content-addressed global recall:** Stencil weights are fixed and local (global context comes from depth, downsampling, FiLM, and covariance pooling), making this a pure vision backbone rather than an associative-recall sequence model.
6. **Extreme fine-detail acuity:** Trails ConvNeXt-T by `1–4` points on cluttered micro-targets, localized to the stride-16 cascade stage.
