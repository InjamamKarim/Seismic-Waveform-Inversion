"""Tests for Karhunen-Loeve Expansion (KLE) reduced basis."""

import torch
from seismic_pi_inn.basis.kle import KLEBasis
from seismic_pi_inn.config import KLEConfig, PhysicsConfig
from seismic_pi_inn.physics.velocity_models import generate_velocity_models


def test_kle_orthonormality():
    phys = PhysicsConfig(nx=16, nz=16)
    kle_cfg = KLEConfig(d_f=32)
    kle = KLEBasis(phys, kle_cfg)

    phi_flat = kle.phi.reshape(kle_cfg.d_f, -1)
    gram = phi_flat @ phi_flat.t()
    eye = torch.eye(kle_cfg.d_f)
    assert torch.allclose(gram, eye, atol=1e-4)


def test_kle_encode_decode_roundtrip_and_grad():
    phys = PhysicsConfig(nx=16, nz=16)
    kle_cfg = KLEConfig(d_f=64)
    kle = KLEBasis(phys, kle_cfg)

    kappa = torch.randn(4, 64, requires_grad=True)
    vel = kle.decode(kappa, clamp=False)
    assert vel.shape == (4, 16, 16)

    kappa_rec = kle.encode(vel)
    assert torch.allclose(kappa, kappa_rec, atol=1e-4)

    vel_loss = vel.pow(2).mean()
    vel_loss.backward()
    assert kappa.grad is not None and torch.isfinite(kappa.grad).all()


def test_kle_approximates_synthetic_velocity():
    phys = PhysicsConfig(nx=32, nz=32)
    kle_cfg = KLEConfig(d_f=64)
    kle = KLEBasis(phys, kle_cfg)

    v = generate_velocity_models(4, phys, seed=7)
    kappa = kle.encode(v)
    v_rec = kle.decode(kappa, clamp=True)
    rel_err = (v_rec - v).norm() / v.norm()
    assert rel_err < 0.08
