"""Physics-informed and independence loss functions."""

from seismic_pi_inn.losses.physics_losses import (
    data_consistency_loss,
    gaussian_prior_mmd_loss,
    mmd_independence_loss,
    pde_residual_loss,
)

__all__ = [
    "data_consistency_loss",
    "gaussian_prior_mmd_loss",
    "mmd_independence_loss",
    "pde_residual_loss",
]
