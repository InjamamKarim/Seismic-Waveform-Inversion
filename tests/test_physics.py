"""Tests for multi-shot 4th-order FDTD wave solver, free-surface BC, checkpointed adjoint, and RTM."""

import torch
from seismic_pi_inn.config import PhysicsConfig
from seismic_pi_inn.losses.physics_losses import wasserstein1d_waveform_misfit
from seismic_pi_inn.physics.velocity_models import generate_ood_velocity_models, generate_velocity_models
from seismic_pi_inn.physics.wave_equation import AcousticWave2D


def test_multishot_4th_order_wave_solver_and_free_surface():
    cfg = PhysicsConfig(nx=24, nz=24, nt=48, dt=0.0012, n_shots=3, n_receivers=8, fd_order=4, free_surface_top=True)
    solver = AcousticWave2D(cfg)
    # Top edge must NOT be damped when free_surface_top=True
    assert torch.allclose(solver.sponge[0, 0, 0, 6:-6], torch.ones(12))

    vel = generate_velocity_models(2, cfg, seed=11)
    p = solver(vel, use_checkpoint=False)
    assert p.shape == (2, 3, 8, 48)
    assert torch.isfinite(p).all()
    assert p.abs().max() > 0.0


def test_checkpointed_adjoint_and_rtm_image():
    cfg = PhysicsConfig(nx=24, nz=24, nt=36, dt=0.0012, n_shots=2, n_receivers=8, checkpoint_chunk=12)
    solver = AcousticWave2D(cfg)
    vel = generate_ood_velocity_models(1, cfg, seed=5)
    with torch.no_grad():
        p_obs = solver(vel)

    vel_req = vel.clone().requires_grad_(True)
    p_pred = solver(vel_req, use_checkpoint=True)
    loss = wasserstein1d_waveform_misfit(p_obs, p_pred)
    loss.backward()
    assert vel_req.grad is not None and torch.isfinite(vel_req.grad).all()

    rtm = solver.compute_rtm_image(p_obs)
    assert rtm.shape == (1, 1, 24, 24)
    assert torch.isfinite(rtm).all()
