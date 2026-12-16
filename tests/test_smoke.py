"""Smoke and numerical-equivalence tests for `jenith_vision`."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from jenith_vision import (
    ABLATION_CONFIGS,
    JENITH_VISION_CONFIGS,
    LEGACY_PRESET_ALIASES,
    V34_CONFIGS,
    JenithOpt,
    JenithVisionConfig,
    JenithVisionNet,
    build_jenith_vision,
    build_optimizer,
    build_v33,
    check_architecture_rules,
    check_rules,
    count_macs,
    kernels,
)


def _tiny_test_model(cascade: bool = True) -> JenithVisionNet:
    cfg = JenithVisionConfig(
        num_classes=10,
        img_size=32,
        num_stages=4,
        dims=[16, 24, 32, 48],
        depths=[1, 1, 2, 1],
        patch_size=2,
        expansion=[1.5, 1.5, 1.5, 2.0],
        stencil_steps=[1, 1, 1, 1],
        dilations=[(1,), (1,), (1,), (1,)],
        dilation_cycle=[[(1,), (2,)], [(1,), (2,)], None, None],
        cov_dim=16,
        dropout=0.0,
        drop_path=0.0,
        cascade=[None, None, [(1, 2)], [(1, 2)]] if cascade else None,
    )
    return JenithVisionNet(cfg)


def test_canonical_and_legacy_presets_match():
    assert set(JENITH_VISION_CONFIGS) == {
        "jenith_nano",
        "jenith_micro",
        "jenith_tiny",
        "jenith_small",
        "jenith_base",
        "jenith_large",
        "jenith_xlarge",
        "jenith_cifar",
        "jenith_v33",
    }
    for alias, target in LEGACY_PRESET_ALIASES.items():
        assert target in JENITH_VISION_CONFIGS
        assert JenithVisionConfig.from_preset(alias) == JenithVisionConfig.from_preset(target)
        assert V34_CONFIGS[alias] == JENITH_VISION_CONFIGS[target]
    assert "q_cas" in ABLATION_CONFIGS
    assert JenithVisionConfig.from_preset("q_cas").dims == [96, 192, 384, 768]


def test_jenith_env_var_precedence_and_zk_fallback(monkeypatch):
    from jenith_vision.kernels import h100

    monkeypatch.delenv("JENITH_H100", raising=False)
    monkeypatch.delenv("ZK_H100", raising=False)
    assert h100.enabled() is True

    monkeypatch.setenv("ZK_H100", "0")
    assert h100.enabled() is False

    monkeypatch.setenv("JENITH_H100", "1")
    assert h100.enabled() is True

    monkeypatch.setenv("JENITH_H100", "0")
    assert h100.enabled() is False


def test_flagship_params_macs_and_rules():
    m = build_jenith_vision("jenith_tiny", num_classes=1000).eval()
    n_params = sum(p.numel() for p in m.parameters())
    gmacs = count_macs(m, img_size=224) / 1e9
    assert 28.4e6 < n_params < 28.6e6
    assert 3.35 < gmacs < 3.40
    found, _ = check_architecture_rules(m)
    assert not found
    assert check_rules(m)[0] == []


def test_v33_and_cifar_presets():
    m_cifar = build_jenith_vision("jenith_cifar", num_classes=100).eval()
    assert not check_architecture_rules(m_cifar)[0]
    with torch.no_grad():
        out = m_cifar(torch.randn(2, 3, 32, 32))
    assert out.shape == (2, 100)

    m_v33 = build_v33("m2_gBs", num_classes=1000).eval()
    assert not check_architecture_rules(m_v33)[0]
    n_params = sum(p.numel() for p in m_v33.parameters())
    assert 19.3e6 < n_params < 19.6e6


def test_forward_backward_and_jenith_opt():
    torch.manual_seed(0)
    model = _tiny_test_model(cascade=True)
    opt = JenithOpt(model, lr=1e-3, weight_decay=0.05, unit_balance=1.0, fused=False)
    x = torch.randn(2, 3, 32, 32)
    y = torch.tensor([1, 4])

    logits = model(x)
    assert logits.shape == (2, 10)
    loss = F.cross_entropy(logits, y)
    assert torch.isfinite(loss)
    loss.backward()
    for name, p in model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None, f"missing grad for {name}"
            assert torch.isfinite(p.grad).all(), f"non-finite grad for {name}"

    opt.step()
    sd = opt.state_dict()
    opt.load_state_dict(sd)
    opt.zero_grad()

    opt2, info = build_optimizer(model, {"name": "jenith", "kw": {"unit_balance": 1.0, "fused": False}}, lr=1e-3, wd=0.05, cuda=False)
    assert info["name"] == "jenith"
    assert isinstance(opt2, JenithOpt)


def test_fused_emu_numerical_equivalence():
    torch.manual_seed(42)
    model = _tiny_test_model(cascade=True).eval()
    x = torch.randn(2, 3, 32, 32)
    y = torch.tensor([2, 7])

    # Reference forward + backward
    model.zero_grad(set_to_none=True)
    ref_out = model(x)
    F.cross_entropy(ref_out, y).backward()
    ref_grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}

    # Patched emulation path (identical mathematics, pure PyTorch)
    kernels.patch_jenith34(model, backend="emu", m2="torch", strict=True)
    assert kernels.is_fused(model)
    model.zero_grad(set_to_none=True)
    emu_out = model(x)
    F.cross_entropy(emu_out, y).backward()
    emu_grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}

    assert torch.allclose(ref_out, emu_out, atol=1e-5, rtol=1e-4)
    assert set(ref_grads) == set(emu_grads)
    for name in ref_grads:
        max_diff = (ref_grads[name] - emu_grads[name]).abs().max().item()
        assert max_diff < 5e-4, f"grad mismatch on {name}: {max_diff}"

    # Toggle off and unpatch cleanly
    kernels.set_fused(model, False)
    assert not kernels.is_fused(model)
    with torch.no_grad():
        assert torch.allclose(ref_out, model(x), atol=1e-6)
    kernels.unpatch_jenith(model)
    assert not kernels.is_fused(model)


def test_optimize_cpu_fallback():
    model = _tiny_test_model(cascade=True).eval()
    out_model = kernels.optimize(model, verbose=False)
    assert out_model is model
    with torch.no_grad():
        logits = model(torch.randn(1, 3, 32, 32))
    assert logits.shape == (1, 10)
    assert torch.isfinite(logits).all()
