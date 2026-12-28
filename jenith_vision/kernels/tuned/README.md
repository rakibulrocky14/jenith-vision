# GPU Kernel Tuning Tables

Each `<gpu_name_slug>.json` stores tile and launch parameters for the Triton kernels in `jenith_vision.kernels` on that GPU model.

**Correctness guarantee:** Tuning tables affect execution speed only — every tile configuration computes the exact same mathematical operation.

## Key Format

| Key | Meaning |
|---|---|
| `"<kernel>\|<width>"` | Launch parameters for a token kernel at channel width `<width>` (`BT`/`BC` tile sizes, `warps`, `min_tok`, `target`) |
| `"<gemm_kernel>\|<width>"` (`ffn1`, `ffn1z`, `gvglu`, `ffn2`, `ffn2z`, `gvglu2`, `f1x`) | GEMM tile sizes (`BM`, `BN`, `BK`), `warps`, `stages`, and `use` (`false` delegates to cuBLAS + separate epilogue) |
| `"mm\|K*100000+M"`, `"wg\|K1*100000+K2"`, `"f2x\|K*100000+M"` | Tile configs for plain matmuls, weight-gradient matmuls, and fused residual-epilogue matmuls |
| `"train_path\|<width>"` | `{"round": 4 or 5}` — selects per-block vs stage-level training path (defaults to stage-level round 5) |
| `"infer_path\|<width>"`, `"infer_graph\|<width>"` | Measured inference path and CUDA-graph toggle written by `jenith_vision.kernels.optimize(model, calibrate=True)` |

## Dispatch Order (`triton_ops._load_tuned`)

1. Custom table at `$JENITH_TUNED` (or legacy `$ZK_TUNED`) if set.
2. Exact GPU model file (`<gpu_name_slug>.json`) in this directory.
3. Architecture family fallback (`FAMILY_TABLE`: `sm_90` → H100, `sm_100` → B200, `sm_120` → RTX 5070; disable with `$JENITH_TUNED_FALLBACK=0`).
4. Built-in defaults.

Inspect the active table source via `jenith_vision.kernels.detect()["table"]`.

## Included Tables

- `nvidia_geforce_rtx_5070.json` — Consumer Blackwell (`sm_120`, 12 GB)
- `nvidia_h100_80gb_hbm3.json` — Hopper (`sm_90`, 80 GB)
- `nvidia_b200.json` — Data-centre Blackwell (`sm_100`, 180 GB)
