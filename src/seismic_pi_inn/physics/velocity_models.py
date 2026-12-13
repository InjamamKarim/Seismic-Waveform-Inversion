"""Realistic 2D subsurface velocity model generators (faults, folds, salt) & OpenFWI loader."""

from pathlib import Path
from typing import Optional
import numpy as np
import torch
import torch.nn.functional as F

from seismic_pi_inn.config import PhysicsConfig


def generate_velocity_models(
    n_samples: int,
    cfg: PhysicsConfig,
    seed: int = 42,
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    """Generate diverse non-Gaussian 2D geological velocity fields [n_samples, nz, nx].

    Combines:
      1. Depth-dependent compaction gradient
      2. Curved/folded sedimentary strata with sharp interfaces
      3. Normal/reverse geological faults (discontinuous vertical throw)
      4. Localized high-velocity salt bodies or low-velocity gas pockets
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)
    nz, nx = cfg.nz, cfg.nx

    z_norm = torch.linspace(0.0, 1.0, nz).view(1, nz, 1)
    x_norm = torch.linspace(0.0, 1.0, nx).view(1, 1, nx)

    # 1. Background compaction velocity gradient
    v_top = 1650.0 + 350.0 * torch.rand(n_samples, 1, 1, generator=gen)
    v_grad = 700.0 + 600.0 * torch.rand(n_samples, 1, 1, generator=gen)
    vel = v_top + v_grad * z_norm

    # 2. Fault plane coordinates (random dip & vertical throw applied to layer horizons)
    has_fault = (torch.rand(n_samples, 1, 1, generator=gen) > 0.35).float()
    fault_x0 = 0.25 + 0.50 * torch.rand(n_samples, 1, 1, generator=gen)
    fault_slope = (torch.rand(n_samples, 1, 1, generator=gen) - 0.5) * 0.6
    fault_throw = (torch.rand(n_samples, 1, 1, generator=gen) - 0.5) * 0.18 * has_fault
    fault_side = torch.sigmoid(40.0 * (x_norm - (fault_x0 + fault_slope * (z_norm - 0.5))))
    z_faulted = z_norm + fault_throw * fault_side

    # 3. 3-4 folded sedimentary layers with sharp transitions
    fold_amp = (torch.rand(n_samples, 1, 1, generator=gen) - 0.5) * 0.14
    fold_freq = (0.5 + 1.5 * torch.rand(n_samples, 1, 1, generator=gen)) * torch.pi
    fold_phase = 2.0 * torch.pi * torch.rand(n_samples, 1, 1, generator=gen)
    fold_shift = fold_amp * torch.sin(fold_freq * x_norm + fold_phase)

    for layer_idx in range(3):
        z_iface = 0.18 + 0.22 * layer_idx + 0.12 * torch.rand(n_samples, 1, 1, generator=gen)
        dip = (torch.rand(n_samples, 1, 1, generator=gen) - 0.5) * 0.20
        sharpness = 22.0 + 25.0 * torch.rand(n_samples, 1, 1, generator=gen)
        dv = (torch.rand(n_samples, 1, 1, generator=gen) - 0.25) * 550.0
        horizon = z_iface + dip * (x_norm - 0.5) + fold_shift
        vel = vel + dv * torch.sigmoid(sharpness * (z_faulted - horizon))

    # 4. Localized salt dome or gas pocket (50% probability)
    has_body = (torch.rand(n_samples, 1, 1, generator=gen) > 0.45).float()
    cx = 0.25 + 0.50 * torch.rand(n_samples, 1, 1, generator=gen)
    cz = 0.35 + 0.45 * torch.rand(n_samples, 1, 1, generator=gen)
    rx = 0.08 + 0.10 * torch.rand(n_samples, 1, 1, generator=gen)
    rz = 0.06 + 0.09 * torch.rand(n_samples, 1, 1, generator=gen)
    amp = (torch.rand(n_samples, 1, 1, generator=gen) - 0.35) * 900.0 * has_body
    r2 = ((x_norm - cx) / rx) ** 2 + ((z_norm - cz) / rz) ** 2
    vel = vel + amp * torch.exp(-0.5 * (r2 ** 1.5))

    vel = torch.clamp(vel, min=cfg.c_min + 25.0, max=cfg.c_max - 25.0)
    return vel.to(device)


def generate_ood_velocity_models(
    n_samples: int,
    cfg: PhysicsConfig,
    seed: int = 999,
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    """Generate challenging Out-of-Distribution (OOD) Marmousi-like velocity patches.

    Features steep anticlines, thrust-faulted high-velocity wedges, and sharp low-velocity
    reservoir pockets not present in the standard training distribution.
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)
    nz, nx = cfg.nz, cfg.nx

    z_norm = torch.linspace(0.0, 1.0, nz).view(1, nz, 1)
    x_norm = torch.linspace(0.0, 1.0, nx).view(1, 1, nx)

    # Steep anticline background
    anticline = -0.18 * torch.exp(-((x_norm - 0.5) / 0.25) ** 2)
    vel = 1750.0 + 1350.0 * (z_norm + anticline)

    # Thrust-faulted high-velocity wedge
    for k in range(2):
        x0 = 0.30 + 0.40 * torch.rand(n_samples, 1, 1, generator=gen)
        z0 = 0.35 + 0.30 * torch.rand(n_samples, 1, 1, generator=gen)
        wedge = torch.sigmoid(35.0 * (z_norm - z0 + 0.45 * (x_norm - x0)))
        wedge = wedge * torch.sigmoid(35.0 * (z0 + 0.22 - z_norm))
        vel = vel + (450.0 + 250.0 * k) * wedge

    # Sharp low-velocity gas reservoir trapped beneath anticline
    cx = 0.45 + 0.10 * torch.rand(n_samples, 1, 1, generator=gen)
    cz = 0.42 + 0.12 * torch.rand(n_samples, 1, 1, generator=gen)
    r2 = ((x_norm - cx) / 0.14) ** 2 + ((z_norm - cz) / 0.06) ** 2
    vel = vel - 550.0 * torch.sigmoid(8.0 * (1.0 - r2))

    vel = torch.clamp(vel, min=cfg.c_min + 25.0, max=cfg.c_max - 25.0)
    return vel.to(device)


def load_openfwi_or_synthetic(
    n_samples: int,
    cfg: PhysicsConfig,
    data_dir: Optional[str] = None,
    seed: int = 42,
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    """Load OpenFWI velocity .npy files if available, otherwise generate synthetic models."""
    if data_dir:
        dpath = Path(data_dir)
        npy_files = sorted(dpath.glob("*.npy"))
        if npy_files:
            chunks = []
            collected = 0
            for fp in npy_files:
                arr = np.load(fp)
                if arr.ndim == 4 and arr.shape[1] == 1:
                    arr = arr[:, 0]
                t = torch.from_numpy(arr.astype(np.float32))
                if t.shape[-2:] != (cfg.nz, cfg.nx):
                    t = F.interpolate(
                        t.unsqueeze(1), size=(cfg.nz, cfg.nx), mode="bilinear", align_corners=False
                    ).squeeze(1)
                chunks.append(t)
                collected += t.shape[0]
                if collected >= n_samples:
                    break
            vel = torch.cat(chunks, dim=0)[:n_samples]
            vel = torch.clamp(vel, min=cfg.c_min + 25.0, max=cfg.c_max - 25.0)
            return vel.to(device)
    return generate_velocity_models(n_samples, cfg, seed=seed, device=device)
