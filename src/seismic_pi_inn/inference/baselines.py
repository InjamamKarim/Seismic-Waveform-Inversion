"""Classical deterministic Adjoint-State Full Waveform Inversion (FWI) baseline."""

import torch
import torch.nn.functional as F

from seismic_pi_inn.losses.physics_losses import total_variation_prior, wasserstein1d_waveform_misfit
from seismic_pi_inn.models.coupling import BoundedLogitBijection


def classical_adjoint_fwi(
    p_obs: torch.Tensor,
    wave_solver,
    c_min: float,
    c_max: float,
    v_top: float = 1800.0,
    v_bottom: float = 3000.0,
    n_steps: int = 25,
    lr: float = 0.08,
    tv_weight: float = 1e-3,
    misfit_type: str = "l2",
) -> torch.Tensor:
    """Classical deterministic Adjoint-State FWI with smooth bounded parameterization & TV prior.

    Starts from the 1D linear depth-gradient background c_0 and optimizes velocity directly
    using exact checkpointed FDTD adjoint gradients.
    """
    b = p_obs.shape[0]
    device = p_obs.device
    bijection = BoundedLogitBijection(c_min, c_max, scale=1.0).to(device)

    c_init = wave_solver.make_background_velocity(b, v_top=v_top, v_bottom=v_bottom, device=device)
    with torch.no_grad():
        y_init, _ = bijection(c_init)

    y = y_init.clone().detach().requires_grad_(True)
    opt = torch.optim.Adam([y], lr=lr)

    for _ in range(n_steps):
        opt.zero_grad()
        c_curr, _ = bijection.inverse(y)
        p_sim = wave_solver(c_curr, use_checkpoint=True)
        if misfit_type == "w2":
            data_loss = wasserstein1d_waveform_misfit(p_obs, p_sim)
        else:
            data_loss = F.mse_loss(p_sim, p_obs)
        tv_loss = total_variation_prior(c_curr).mean()
        loss = data_loss + tv_weight * tv_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_([y], 2.0)
        opt.step()

    with torch.no_grad():
        c_final, _ = bijection.inverse(y)
    return c_final.detach()
