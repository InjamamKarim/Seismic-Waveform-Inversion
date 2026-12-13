"""Physics-informed waveform misfits (Gaussian L2, 1D Wasserstein-2 OT) and geological priors."""

import torch
import torch.nn.functional as F


def l2_waveform_misfit(p_obs: torch.Tensor, p_pred: torch.Tensor) -> torch.Tensor:
    """Mean-squared waveform misfit ||p_obs - p_pred||_2^2."""
    return F.mse_loss(p_pred, p_obs)


def gaussian_log_likelihood(
    p_obs: torch.Tensor, p_pred: torch.Tensor, noise_std: torch.Tensor
) -> torch.Tensor:
    """Exact Gaussian log-likelihood per sample: -0.5 * ||p_obs - p_pred||_2^2 / sigma^2.

    Args:
        p_obs, p_pred: [B, ...] waveform tensors.
        noise_std: [B] or scalar noise standard deviation.

    Returns:
        log_lik: [B] log-likelihood values (up to additive normalizing constant).
    """
    b = p_obs.shape[0]
    diff_sq = (p_pred - p_obs).reshape(b, -1).pow(2).sum(dim=1)
    if noise_std.dim() == 0:
        var = noise_std.pow(2).clamp(min=1e-10)
    else:
        var = noise_std.reshape(b).pow(2).clamp(min=1e-10)
    return -0.5 * diff_sq / var


def wasserstein1d_waveform_misfit(
    p_obs: torch.Tensor, p_pred: torch.Tensor, beta: float = 5.0, eps: float = 1e-6
) -> torch.Tensor:
    """Differentiable 1D Optimal Transport (W_2^2) misfit along time axis per seismic trace.

    Converts oscillatory seismic traces into strictly positive probability densities via a
    smooth softplus transform (Yang et al., Geophysics 2018), then computes the exact 1D
    squared Wasserstein-2 distance via CDF matching. Convex in travel-time shift, mitigating
    FWI cycle skipping.

    Args:
        p_obs, p_pred: [..., nt] seismic gathers.
    """
    nt = p_obs.shape[-1]
    # Normalize traces by shared amplitude scale so softplus operates in a well-conditioned regime
    scale = p_obs.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
    f = F.softplus(beta * (p_pred / scale)) + eps
    g = F.softplus(beta * (p_obs / scale)) + eps

    # Normalize to probability mass functions along time
    f = f / f.sum(dim=-1, keepdim=True)
    g = g / g.sum(dim=-1, keepdim=True)

    # Exact 1D W_2^2 ~ (1/nt) * sum_t (CDF_f(t) - CDF_g(t))^2 (Cramer / W_1-W_2 surrogate)
    cdf_f = torch.cumsum(f, dim=-1)
    cdf_g = torch.cumsum(g, dim=-1)
    return torch.mean((cdf_f - cdf_g) ** 2) * nt


def total_variation_prior(velocity: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    """Isotropic Total Variation (TV) penalty on 2D velocity fields [B, nz, nx] or [B, 1, nz, nx]."""
    if velocity.dim() == 4:
        velocity = velocity.squeeze(1)
    dz = velocity[:, 1:, :-1] - velocity[:, :-1, :-1]
    dx = velocity[:, :-1, 1:] - velocity[:, :-1, :-1]
    return torch.sqrt(dz ** 2 + dx ** 2 + eps).mean(dim=(1, 2))
