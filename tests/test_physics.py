"""Tests for 2D acoustic wave FDTD solver and PDE residual."""

import torch
from seismic_pi_inn.config import PhysicsConfig
from seismic_pi_inn.physics.velocity_models import generate_velocity_models
from seismic_pi_inn.physics.wave_equation import AcousticWave2D


def test_wave_solver_stability_and_shapes():
    cfg = PhysicsConfig(nx=32, nz=32, nt=64, dt=0.0015, n_receivers=12)
    solver = AcousticWave2D(cfg)
    vel = generate_velocity_models(2, cfg, seed=11)

    p, u = solver(vel, return_wavefield=True, wavefield_stride=4)
    assert p.shape == (2, 12, 64)
    assert u.shape == (2, 16, 32, 32)
    assert torch.isfinite(p).all()
    assert torch.isfinite(u).all()
    assert p.abs().max() > 0.0


def test_wave_solver_differentiable_wrt_velocity():
    cfg = PhysicsConfig(nx=24, nz=24, nt=32, dt=0.0015, n_receivers=8, source_x=12)
    solver = AcousticWave2D(cfg)
    vel = torch.full((1, 24, 24), 2200.0, requires_grad=True)
    p, _ = solver(vel, return_wavefield=False)
    loss = p.pow(2).mean()
    loss.backward()
    assert vel.grad is not None
    assert torch.isfinite(vel.grad).all()
    assert vel.grad.abs().max() > 0.0


def test_pde_residual_finite_on_wavefield():
    cfg = PhysicsConfig(nx=32, nz=32, nt=48, dt=0.0015, n_receivers=8)
    solver = AcousticWave2D(cfg)
    vel = torch.full((1, 32, 32), 2000.0)
    _, u = solver(vel, return_wavefield=True, wavefield_stride=1)
    # With stride=1, interior unforced wavefield satisfies discrete PDE to machine precision!
    res = solver.pde_residual(u, vel, wavefield_stride=1)
    # Exclude source cell vicinity by checking median residual is near zero
    assert torch.median(res.abs()) < 1e-5
