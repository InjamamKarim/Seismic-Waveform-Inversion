"""Tests for exact invertibility of BoundedLogit, ActNorm, Cayley 1x1, Haar, RQ-NSF, and SpatialConditionalINN."""

import torch
from seismic_pi_inn.config import ModelConfig, PhysicsConfig
from seismic_pi_inn.models.coupling import (
    ActNorm2d,
    BoundedLogitBijection,
    HaarDownsample2d,
    Invertible1x1Conv2d,
    RationalQuadraticSplineCoupling2d,
)
from seismic_pi_inn.models.spatial_cinn import SpatialConditionalINN


def test_bounded_logit_bijection_roundtrip():
    bij = BoundedLogitBijection(1500.0, 3500.0)
    c = 1800.0 + 1200.0 * torch.rand(3, 16, 16)
    y, ld_fwd = bij(c)
    c_rec, ld_inv = bij.inverse(y)
    assert torch.allclose(c, c_rec, atol=1e-3)
    assert torch.allclose(ld_fwd + ld_inv, torch.zeros(3), atol=1e-3)


def test_actnorm_and_cayley_and_haar_roundtrip():
    x = torch.randn(4, 4, 8, 8)
    act = ActNorm2d(4)
    y, ld1 = act(x)
    x_rec, ld2 = act.inverse(y)
    assert torch.allclose(x, x_rec, atol=1e-5)
    assert torch.allclose(ld1 + ld2, torch.zeros(4), atol=1e-4)

    conv = Invertible1x1Conv2d(4)
    y, ld1 = conv(x)
    x_rec, ld2 = conv.inverse(y)
    assert torch.allclose(x, x_rec, atol=1e-5)

    haar = HaarDownsample2d(4)
    y, _ = haar(x)
    x_rec, _ = haar.inverse(y)
    assert torch.allclose(x, x_rec, atol=1e-5)


def test_rq_spline_coupling_roundtrip():
    blk = RationalQuadraticSplineCoupling2d(channels=4, cond_dim=16, spatial_cond_channels=8, hidden_channels=16, num_bins=6)
    x = torch.randn(3, 4, 8, 8)
    cond = torch.randn(3, 16)
    sp = torch.randn(3, 8, 16, 16)
    y, ld_fwd = blk(x, cond, sp)
    x_rec, ld_inv = blk.inverse(y, cond, sp)
    assert torch.allclose(x, x_rec, atol=1e-4)
    assert torch.allclose(ld_fwd + ld_inv, torch.zeros(3), atol=1e-3)


def test_spatial_cinn_full_roundtrip_and_log_prob():
    phys = PhysicsConfig(nx=16, nz=16, n_shots=2, n_receivers=8, nt=32)
    mcfg = ModelConfig(cond_dim=16, cinn_num_levels=2, cinn_blocks_per_level=2, cinn_hidden_channels=16, cinn_num_bins=6)
    cinn = SpatialConditionalINN(phys, mcfg)
    vel = 1800.0 + 1000.0 * torch.rand(2, 16, 16)
    p_obs = torch.randn(2, 2, 8, 32)
    rtm = torch.randn(2, 1, 16, 16)
    sig = torch.full((2,), 0.02)

    g, s = cinn.encode_condition(p_obs, rtm, sig)
    z, ld_fwd = cinn.forward_from_cond(vel, g, s)
    assert z.shape == (2, 256)
    vel_rec, ld_inv = cinn.inverse_from_cond(z, g, s)
    assert torch.allclose(vel, vel_rec, atol=1e-2)
    assert torch.allclose(ld_fwd + ld_inv, torch.zeros(2), atol=1e-2)

    lp = cinn.log_prob(vel, p_obs, rtm, sig)
    assert lp.shape == (2,) and torch.isfinite(lp).all()
