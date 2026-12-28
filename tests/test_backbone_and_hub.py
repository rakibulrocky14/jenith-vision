"""Tests for backbone feature extraction, classifier reset, hub registry, and hubconf."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from jenith_vision import (
    PRETRAINED_CHECKPOINTS,
    JenithOpt,
    JenithVisionConfig,
    JenithVisionNet,
    build_jenith_vision,
    from_pretrained,
    get_imagenet_transforms,
    list_pretrained,
    resolve_checkpoint_spec,
)


def _tiny_model(num_classes: int = 10, cov_dim: int = 16) -> JenithVisionNet:
    cfg = JenithVisionConfig(
        num_classes=num_classes,
        img_size=32,
        num_stages=4,
        dims=[16, 24, 32, 48],
        depths=[1, 1, 2, 1],
        patch_size=2,
        expansion=[1.5, 1.5, 1.5, 2.0],
        stencil_steps=[1, 1, 1, 1],
        dilations=[(1,), (1,), (1,), (1,)],
        dilation_cycle=[[(1,), (2,)], [(1,), (2,)], None, None],
        cov_dim=cov_dim,
        dropout=0.0,
        drop_path=0.0,
        cascade=[None, None, [(1, 2)], [(1, 2)]],
    )
    return JenithVisionNet(cfg)


def test_forward_features_and_head_bit_exact():
    torch.manual_seed(7)
    model = _tiny_model(num_classes=10, cov_dim=16).eval()
    x = torch.randn(2, 3, 32, 32)

    with torch.no_grad():
        logits_direct = model(x)
        feats = model.forward_features(x)
        logits_split = model.forward_head(feats)
        pre_logits = model.forward_head(feats, pre_logits=True)

    assert feats.shape == (2, 2, 2, 48)
    assert pre_logits.shape == (2, 96)  # GAP + GMP -> 2 * 48
    assert torch.equal(logits_direct, logits_split)


def test_forward_intermediates_nchw_and_nhwc():
    torch.manual_seed(11)
    model = build_jenith_vision("jenith_nano", num_classes=100).eval()
    x = torch.randn(1, 3, 224, 224)

    info = model.feature_info
    assert [s["num_chs"] for s in info] == [32, 64, 128, 256]
    assert [s["reduction"] for s in info] == [4, 8, 16, 32]
    assert model.num_features == 256

    with torch.no_grad():
        final_nhwc, pyramid_nchw = model.forward_intermediates(x, output_fmt="NCHW")
        pyramid_nhwc = model.forward_intermediates(x, output_fmt="NHWC", intermediates_only=True)
        last_two = model.forward_intermediates(x, indices=[-2, -1], output_fmt="NCHW", intermediates_only=True)

    expected_hw = [(56, 56), (28, 28), (14, 14), (7, 7)]
    assert len(pyramid_nchw) == 4
    for feat_nchw, feat_nhwc, meta, (eh, ew) in zip(pyramid_nchw, pyramid_nhwc, info, expected_hw):
        assert feat_nchw.shape == (1, meta["num_chs"], eh, ew)
        assert feat_nhwc.shape == (1, eh, ew, meta["num_chs"])
        assert torch.equal(feat_nchw, feat_nhwc.permute(0, 3, 1, 2))
    assert torch.equal(final_nhwc, pyramid_nhwc[-1])
    assert len(last_two) == 2
    assert last_two[0].shape == (1, 128, 14, 14)
    assert last_two[1].shape == (1, 256, 7, 7)


def test_reset_classifier_transfer_and_embedding_mode():
    torch.manual_seed(3)
    model = _tiny_model(num_classes=100, cov_dim=16)
    stem_before = model.patch_embed.proj.weight.detach().clone()

    # Replace 100-class head with 7-class head
    model.reset_classifier(num_classes=7, dropout=0.05)
    assert model.num_classes == 7
    assert model.head_fc.out_features == 7
    assert model.head_fc_cov.out_features == 7
    assert torch.equal(stem_before, model.patch_embed.proj.weight)

    x = torch.randn(2, 3, 32, 32)
    y = torch.tensor([0, 6])
    opt = JenithOpt(model, lr=1e-3, weight_decay=0.05, fused=False)
    logits = model(x)
    assert logits.shape == (2, 7)
    loss = F.cross_entropy(logits, y)
    loss.backward()
    opt.step()

    # num_classes=0 -> identity head returning global pooled embedding
    model.eval()
    model.reset_classifier(num_classes=0)
    with torch.no_grad():
        emb = model(x)
    assert emb.shape == (2, 96)


def test_pretrained_registry_and_local_checkpoint_roundtrip(tmp_path):
    specs = list_pretrained()
    assert len(specs) == 7
    assert ("jenith_tiny", "ema") in PRETRAINED_CHECKPOINTS
    assert ("jenith_v33", "ema") in PRETRAINED_CHECKPOINTS

    # Legacy alias resolves cleanly
    assert resolve_checkpoint_spec("qH_cas", "ema").filename == "jenith_tiny_in1k_ema.safetensors"
    with pytest.raises(KeyError):
        resolve_checkpoint_spec("jenith_tiny", "nonexistent_variant")

    # Round-trip save + load via from_pretrained(..., weights_path=...) with strict=True
    src = build_jenith_vision("jenith_tiny", num_classes=1000).eval()
    ckpt_path = tmp_path / "jenith_tiny_test.pt"
    torch.save(src.state_dict(), ckpt_path)

    loaded = from_pretrained("jenith_tiny", weights_path=ckpt_path).eval()
    for k, v in src.state_dict().items():
        assert torch.equal(v, loaded.state_dict()[k]), f"mismatch on {k}"

    # Verify num_classes override loads 1000-class weights then swaps classifier cleanly
    loaded_10 = from_pretrained("jenith_tiny", num_classes=10, weights_path=ckpt_path).eval()
    assert loaded_10.head_fc.out_features == 10
    assert torch.equal(src.patch_embed.proj.weight, loaded_10.patch_embed.proj.weight)


def test_imagenet_transforms_and_hubconf():
    from PIL import Image

    tf = get_imagenet_transforms(224)
    img = Image.new("RGB", (300, 260), color=(128, 64, 32))
    tensor = tf(img)
    assert tensor.shape == (3, 224, 224)
    assert torch.isfinite(tensor).all()

    hub_path = Path(__file__).resolve().parent.parent / "hubconf.py"
    spec = importlib.util.spec_from_file_location("_test_jenith_hubconf", hub_path)
    assert spec is not None and spec.loader is not None
    hub = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hub)

    m = hub.jenith_nano(pretrained=False, num_classes=10).eval()
    with torch.no_grad():
        out = m(torch.randn(1, 3, 224, 224))
    assert out.shape == (1, 10)


def test_fused_forward_features_and_intermediates_parity():
    import copy

    from jenith_vision import count_macs
    from jenith_vision.kernels import patch_jenith34, set_fused, unpatch_jenith

    torch.manual_seed(42)
    ref = _tiny_model(num_classes=10, cov_dim=16).eval()
    fused = copy.deepcopy(ref).eval()
    patch_jenith34(fused, backend="emu")

    # Need H, W large enough at deepest stage for dilation=2 reflect padding (min stage H, W >= 3)
    x = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        ref_feats = ref.forward_features(x)
        fused_feats = fused.forward_features(x)
        assert torch.allclose(fused_feats, ref_feats, atol=1e-5, rtol=1e-4)

        ref_final, ref_pyr = ref.forward_intermediates(x, output_fmt="NCHW")
        fused_final, fused_pyr = fused.forward_intermediates(x, output_fmt="NCHW")
        assert torch.allclose(fused_final, ref_final, atol=1e-5, rtol=1e-4)
        assert len(fused_pyr) == len(ref_pyr) == 4
        for rf, ff in zip(ref_pyr, fused_pyr):
            assert ff.shape == rf.shape
            assert torch.allclose(ff, rf, atol=1e-5, rtol=1e-4)

        ref_sub = ref.forward_intermediates(x, indices=[-2, -1], output_fmt="NHWC", intermediates_only=True)
        fused_sub = fused.forward_intermediates(x, indices=[-2, -1], output_fmt="NHWC", intermediates_only=True)
        assert len(fused_sub) == 2
        for rf, ff in zip(ref_sub, fused_sub):
            assert torch.allclose(ff, rf, atol=1e-5, rtol=1e-4)

    # Verify training + backward gradients through fused forward_intermediates match stock PyTorch
    ref.train()
    fused.train()
    ref.zero_grad(set_to_none=True)
    fused.zero_grad(set_to_none=True)
    ref_out = ref.forward_intermediates(x, output_fmt="NCHW", intermediates_only=True)
    fused_out = fused.forward_intermediates(x, output_fmt="NCHW", intermediates_only=True)
    sum(t.square().mean() for t in ref_out).backward()
    sum(t.square().mean() for t in fused_out).backward()
    for (name, pr), (_, pf) in zip(ref.named_parameters(), fused.named_parameters()):
        if pr.grad is None:
            assert pf.grad is None, f"unexpected grad on {name}"
        else:
            assert pf.grad is not None, f"missing grad on {name}"
            assert torch.allclose(pf.grad, pr.grad, atol=1e-4, rtol=1e-3), f"grad mismatch on {name}"

    # Verify num_classes=0 embedding mode works on fused forward, forward_intermediates, and count_macs
    ref.eval()
    fused.eval()
    ref.reset_classifier(0)
    fused.reset_classifier(0)
    assert count_macs(fused, img_size=64) > 0
    with torch.no_grad():
        assert torch.allclose(fused(x), ref(x), atol=1e-5, rtol=1e-4)
        assert torch.allclose(fused.forward_features(x), ref.forward_features(x), atol=1e-5, rtol=1e-4)

    # set_fused(False) and unpatch_jenith restore clean class methods
    set_fused(fused, False)
    with torch.no_grad():
        assert torch.equal(fused.forward_features(x), ref.forward_features(x))
    unpatch_jenith(fused)
    for attr in ("_zk", "forward", "forward_features", "forward_intermediates"):
        assert attr not in fused.__dict__


def test_standalone_blocks_and_modular_imports():
    from jenith_vision.blocks import CascadeBlock, JenithBaseBlock, JenithVisionBlock
    from jenith_vision.configs import JENITH_VISION_CONFIGS, JenithVisionConfig
    from jenith_vision.stencils import PatchEmbed, PatchMerge, StagePosition, stencil9

    assert "jenith_tiny" in JENITH_VISION_CONFIGS
    assert JenithVisionConfig.from_preset("jenith_tiny").dims == [96, 192, 384, 768]

    torch.manual_seed(0)
    stem = PatchEmbed(in_chans=3, embed_dim=32, patch_size=4)
    pos = StagePosition(8, 8, 32)
    b1 = JenithVisionBlock(dim=32, expansion=1.5, steps=1, dilations=(1,))
    b2 = CascadeBlock(dim=32, expansion=1.5, steps=1, dilations=(1,), cas_dils=(1, 2))
    merge = PatchMerge(32, 64)

    x = torch.randn(2, 3, 32, 32)
    h = b2(b1(pos(stem(x))))
    assert h.shape == (2, 8, 8, 32)
    y = merge(h)
    assert y.shape == (2, 4, 4, 64)
    assert isinstance(b1, JenithBaseBlock)
    y.square().mean().backward()
    assert b2.cstencil.grad is not None and torch.isfinite(b2.cstencil.grad).all()
    assert stencil9(h.detach(), b2.cstencil[0].detach(), 1).shape == h.shape
