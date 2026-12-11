"""Tests for exact analytical invertibility of coupling blocks, Haar downsample, and ConditionalIUNet."""

import torch
from seismic_pi_inn.config import KLEConfig, ModelConfig
from seismic_pi_inn.models.coupling import (
    ConditionalAffineCoupling2d,
    HaarDownsample2d,
    Invertible1x1Conv2d,
)
from seismic_pi_inn.models.iunet import ConditionalIUNet


def test_invertible_1x1_conv_roundtrip():
    layer = Invertible1x1Conv2d(channels=8)
    x = torch.randn(3, 8, 4, 4)
    y, ld_fwd = layer(x)
    x_rec, ld_inv = layer.inverse(y)
    assert torch.allclose(x, x_rec, atol=1e-5)
    assert torch.allclose(ld_fwd + ld_inv, torch.zeros(3), atol=1e-5)


def test_haar_downsample_roundtrip():
    layer = HaarDownsample2d(channels=4)
    x = torch.randn(3, 4, 4, 4)
    y, _ = layer(x)
    assert y.shape == (3, 16, 2, 2)
    x_rec, _ = layer.inverse(y)
    assert torch.allclose(x, x_rec, atol=1e-5)
    # Orthonormal energy preservation
    assert torch.allclose(x.pow(2).sum(), y.pow(2).sum(), atol=1e-4)


def test_conditional_affine_coupling_roundtrip():
    block = ConditionalAffineCoupling2d(channels=8, cond_dim=16, hidden_channels=16)
    x = torch.randn(4, 8, 4, 4)
    cond = torch.randn(4, 16)
    y, ld_fwd = block(x, cond)
    x_rec, ld_inv = block.inverse(y, cond)
    assert torch.allclose(x, x_rec, atol=1e-5)
    assert torch.allclose(ld_fwd + ld_inv, torch.zeros(4), atol=1e-5)


def test_full_iunet_roundtrip():
    kle_cfg = KLEConfig(d_f=64)
    model_cfg = ModelConfig(
        d_z=8,
        init_channels=4,
        init_height=4,
        init_width=4,
        num_levels=2,
        blocks_per_level=4,
        hidden_channels=16,
        cond_dim=32,
    )
    iunet = ConditionalIUNet(kle_cfg, model_cfg)
    kappa = torch.randn(5, 64)
    cond = torch.randn(5, 32)

    lambda_u, z, ld_fwd = iunet(kappa, cond)
    assert lambda_u.shape == (5, 56)
    assert z.shape == (5, 8)

    kappa_rec, ld_inv = iunet.inverse(lambda_u, z, cond)
    assert torch.allclose(kappa, kappa_rec, atol=1e-4)
    assert torch.allclose(ld_fwd + ld_inv, torch.zeros(5), atol=1e-4)
