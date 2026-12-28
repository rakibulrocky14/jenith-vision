"""Multi-scale feature pyramid extraction & transfer learning with Jenith Vision.

Shows how to:
  1. Extract FPN-ready NCHW feature pyramids from all 4 stages via `forward_intermediates()`.
  2. Extract global pooled embeddings via `forward_features()` + `forward_head(pre_logits=True)`.
  3. Swap the classifier head via `reset_classifier()` and fine-tune with `JenithOpt`.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from jenith_vision import JenithOpt, build_jenith_vision


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_jenith_vision("jenith_tiny", num_classes=1000).to(device).eval()

    x = torch.randn(2, 3, 224, 224, device=device)

    # 1. Multi-scale NCHW feature pyramid (FPN / detection / segmentation ready)
    with torch.no_grad():
        final_nhwc, pyramid = model.forward_intermediates(x, output_fmt="NCHW")
        embedding = model.forward_head(final_nhwc, pre_logits=True)

    print("Backbone feature metadata:", model.feature_info)
    for stage_idx, feat in enumerate(pyramid):
        print(f"  Stage {stage_idx} NCHW shape: {tuple(feat.shape)}")
    print(f"  Global pre-logits embedding shape: {tuple(embedding.shape)}")

    # 2. Transfer learning: replace classification head for a 10-class task
    model.reset_classifier(num_classes=10, dropout=0.1)
    model.train()
    opt = JenithOpt(model, lr=1e-3, weight_decay=0.05, fused=(device.type == "cuda"))

    targets = torch.randint(0, 10, (2,), device=device)
    logits = model(x)
    loss = F.cross_entropy(logits, targets)
    loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    print(f"Transfer step OK -> logits={tuple(logits.shape)}, loss={loss.item():.4f}")


if __name__ == "__main__":
    main()
