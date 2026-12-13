"""Physics-informed waveform misfits and priors."""

from seismic_pi_inn.losses.physics_losses import (
    gaussian_log_likelihood,
    l2_waveform_misfit,
    total_variation_prior,
    wasserstein1d_waveform_misfit,
)

__all__ = [
    "gaussian_log_likelihood",
    "l2_waveform_misfit",
    "total_variation_prior",
    "wasserstein1d_waveform_misfit",
]
