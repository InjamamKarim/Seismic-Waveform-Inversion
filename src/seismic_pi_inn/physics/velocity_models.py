"""Synthetic 2D subsurface velocity model generators."""

import torch
from seismic_pi_inn.config import PhysicsConfig


def generate_velocity_models(
    n_samples: int,
    cfg: PhysicsConfig,
    seed: int = 42,
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    """Generate diverse 2D subsurface velocity fields [n_samples, nz, nx].

    Combines:
      1. Depth-dependent background velocity gradient
      2. Smoothly dipping sedimentary layers
      3. Localized Gaussian velocity anomalies (salt/gas lenses)
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)
    nz, nx = cfg.nz, cfg.nx

    z_norm = torch.linspace(0.0, 1.0, nz).view(1, nz, 1)
    x_norm = torch.linspace(0.0, 1.0, nx).view(1, 1, nx)

    # Background linear velocity gradient with depth (1800 -> 3000 m/s)
    v_top = 1800.0 + 300.0 * torch.rand(n_samples, 1, 1, generator=gen)
    v_grad = 800.0 + 500.0 * torch.rand(n_samples, 1, 1, generator=gen)
    vel = v_top + v_grad * z_norm

    # Add 2-3 smooth dipping layers
    n_layers = 3
    for _ in range(n_layers):
        z_iface = 0.2 + 0.65 * torch.rand(n_samples, 1, 1, generator=gen)
        dip = (torch.rand(n_samples, 1, 1, generator=gen) - 0.5) * 0.25
        sharpness = 12.0 + 10.0 * torch.rand(n_samples, 1, 1, generator=gen)
        dv = (torch.rand(n_samples, 1, 1, generator=gen) - 0.35) * 450.0
        layer_profile = torch.sigmoid(sharpness * (z_norm - (z_iface + dip * (x_norm - 0.5))))
        vel = vel + dv * layer_profile

    # Add 1-3 smooth 2D Gaussian anomalies (lenses / pockets)
    for _ in range(2):
        cx = 0.2 + 0.6 * torch.rand(n_samples, 1, 1, generator=gen)
        cz = 0.25 + 0.55 * torch.rand(n_samples, 1, 1, generator=gen)
        sx = 0.08 + 0.12 * torch.rand(n_samples, 1, 1, generator=gen)
        sz = 0.06 + 0.10 * torch.rand(n_samples, 1, 1, generator=gen)
        amp = (torch.rand(n_samples, 1, 1, generator=gen) - 0.5) * 700.0
        gauss = torch.exp(-0.5 * (((x_norm - cx) / sx) ** 2 + ((z_norm - cz) / sz) ** 2))
        vel = vel + amp * gauss

    vel = torch.clamp(vel, min=cfg.c_min, max=cfg.c_max)
    return vel.to(device)
