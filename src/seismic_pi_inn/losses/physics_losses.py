"""Physics-informed loss functions for label-free PI-cINN training."""

from typing import Tuple
import torch
import torch.nn.functional as F


def data_consistency_loss(p_obs: torch.Tensor, p_pred: torch.Tensor) -> torch.Tensor:
    """Normalized L2 data misfit ||p_obs - p_pred||_2^2."""
    return F.mse_loss(p_pred, p_obs)


def _multiscale_rbf_kernel(x: torch.Tensor, y: torch.Tensor, sigmas: Tuple[float, ...] = (0.2, 0.5, 1.0, 2.0, 5.0)) -> torch.Tensor:
    """Compute multi-scale RBF kernel matrix K(x, y)."""
    # x: [N, D], y: [M, D]
    dist_sq = torch.cdist(x, y, p=2) ** 2
    k = torch.zeros_like(dist_sq)
    for sigma in sigmas:
        k = k + torch.exp(-dist_sq / (2.0 * sigma * sigma + 1e-8))
    return k / len(sigmas)


def compute_mmd(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Unbiased-style empirical Maximum Mean Discrepancy (MMD^2) between samples x and y."""
    k_xx = _multiscale_rbf_kernel(x, x)
    k_yy = _multiscale_rbf_kernel(y, y)
    k_xy = _multiscale_rbf_kernel(x, y)
    mmd = k_xx.mean() + k_yy.mean() - 2.0 * k_xy.mean()
    return torch.clamp(mmd, min=0.0)


def mmd_independence_loss(lambda_u: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """Enforce statistical independence between lambda_u and z via MMD((lambda_u, z), lambda_u x z)."""
    b = lambda_u.shape[0]
    if b < 2:
        return torch.zeros((), device=lambda_u.device, dtype=lambda_u.dtype)

    # Standardize lambda_u per batch so kernel bandwidths match z ~ N(0, I)
    lu_std = (lambda_u - lambda_u.mean(dim=0, keepdim=True)) / (lambda_u.std(dim=0, keepdim=True) + 1e-6)
    perm = torch.randperm(b, device=z.device)
    joint = torch.cat([lu_std, z], dim=1)
    marginal_prod = torch.cat([lu_std, z[perm]], dim=1)
    return compute_mmd(joint, marginal_prod)


def gaussian_prior_mmd_loss(z: torch.Tensor) -> torch.Tensor:
    """Enforce z ~ N(0, I) via MMD against standard normal draws plus moment matching."""
    z_ref = torch.randn_like(z)
    mmd = compute_mmd(z, z_ref)
    mean_pen = (z.mean(dim=0) ** 2).mean()
    var_pen = ((z.var(dim=0, unbiased=False) - 1.0) ** 2).mean()
    return mmd + 0.1 * (mean_pen + var_pen)


def pde_residual_loss(
    wave_solver,
    u_hat: torch.Tensor,
    velocity: torch.Tensor,
    wavefield_stride: int = 4,
) -> torch.Tensor:
    """Compute mean-squared interior 2D wave-equation PDE residual ||R(u; f)||_2^2."""
    res = wave_solver.pde_residual(u_hat, velocity, wavefield_stride=wavefield_stride)
    return torch.mean(res ** 2)
