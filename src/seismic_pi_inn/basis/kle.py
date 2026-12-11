"""Karhunen-Loeve Expansion (KLE) reduced basis for 2D velocity fields."""

import math
import torch
import torch.nn as nn

from seismic_pi_inn.config import KLEConfig, PhysicsConfig


class KLEBasis(nn.Module):
    """Orthonormal Karhunen-Loeve Expansion (KLE) basis from a 2D Matern covariance kernel.

    Represents a 2D velocity field f(x) as:
        f(x) = f_0(x) + sum_{i=1}^{d_f} kappa_i * sqrt(lambda_i) * phi_i(x)
    where phi_i are orthonormal eigenfunctions and kappa ~ N(0, I) under the prior.
    """

    def __init__(self, phys_cfg: PhysicsConfig, kle_cfg: KLEConfig) -> None:
        super().__init__()
        self.nz = phys_cfg.nz
        self.nx = phys_cfg.nx
        self.d_f = kle_cfg.d_f
        self.c_min = phys_cfg.c_min
        self.c_max = phys_cfg.c_max

        # Spatial coordinates in meters
        z = torch.arange(self.nz, dtype=torch.float64) * phys_cfg.dz
        x = torch.arange(self.nx, dtype=torch.float64) * phys_cfg.dx
        zz, xx = torch.meshgrid(z, x, indexing="ij")
        coords = torch.stack([zz.reshape(-1), xx.reshape(-1)], dim=-1)  # [N, 2]

        # Pairwise Euclidean distance
        dists = torch.cdist(coords, coords)  # [N, N]
        ell = float(kle_cfg.length_scale)
        var = float(kle_cfg.variance)

        # Matern-3/2 covariance kernel
        r = math.sqrt(3.0) * dists / ell
        cov = var * (1.0 + r) * torch.exp(-r)
        # Small jitter for numerical stability
        cov = cov + 1e-6 * torch.eye(cov.shape[0], dtype=torch.float64)

        # Symmetric eigendecomposition (ascending order -> reverse for top d_f)
        eigvals, eigvecs = torch.linalg.eigh(cov)
        idx = torch.argsort(eigvals, descending=True)[: self.d_f]
        top_eigvals = torch.clamp(eigvals[idx], min=1e-8)
        top_eigvecs = eigvecs[:, idx]  # [N, d_f]

        # Scale so typical velocity perturbations are ~400 m/s
        # Basis matrix B: [d_f, nz, nx]
        phi = top_eigvecs.t().reshape(self.d_f, self.nz, self.nx).to(torch.float32)
        sqrt_lam = torch.sqrt(top_eigvals).to(torch.float32)
        # Normalize sqrt_lam so std(f) ~ 400 m/s for kappa ~ N(0, I)
        mode_scale = 400.0 / math.sqrt(float(top_eigvals.sum()) / (self.nz * self.nx))
        sqrt_lam = sqrt_lam * mode_scale

        # Linear depth-increasing prior mean f_0(z, x)
        z_norm = torch.linspace(0.0, 1.0, self.nz, dtype=torch.float32).view(self.nz, 1)
        mean_field = (kle_cfg.mean_velocity - 400.0 + 800.0 * z_norm).expand(self.nz, self.nx).clone()

        self.register_buffer("mean_field", mean_field)  # [nz, nx]
        self.register_buffer("phi", phi)  # [d_f, nz, nx], orthonormal
        self.register_buffer("sqrt_lam", sqrt_lam)  # [d_f]

    def encode(self, velocity: torch.Tensor) -> torch.Tensor:
        """Project 2D velocity field [B, nz, nx] onto KLE coefficients kappa [B, d_f]."""
        if velocity.dim() == 4:
            velocity = velocity.squeeze(1)
        centered = velocity - self.mean_field.unsqueeze(0)
        # Inner product with orthonormal modes phi
        proj = torch.einsum("bzw,dzw->bd", centered, self.phi)
        return proj / self.sqrt_lam.unsqueeze(0)

    def decode(self, kappa: torch.Tensor, clamp: bool = True) -> torch.Tensor:
        """Reconstruct 2D velocity field [B, nz, nx] from KLE coefficients kappa [B, d_f]."""
        scaled = kappa * self.sqrt_lam.unsqueeze(0)
        vel = self.mean_field.unsqueeze(0) + torch.einsum("bd,dzw->bzw", scaled, self.phi)
        if clamp:
            vel = torch.clamp(vel, min=self.c_min, max=self.c_max)
        return vel
