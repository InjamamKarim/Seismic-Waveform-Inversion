"""Track 1 exact-physics Bayesian inference: SNIS importance weighting (with ESS) & Reverse-KL adaptation."""

from typing import Dict
import torch
import torch.nn as nn

from seismic_pi_inn.losses.physics_losses import (
    gaussian_log_likelihood,
    total_variation_prior,
)
from seismic_pi_inn.models.spatial_cinn import SpatialConditionalINN


@torch.no_grad()
def snis_reweight(
    samples: torch.Tensor,
    log_q: torch.Tensor,
    p_obs: torch.Tensor,
    noise_std: torch.Tensor,
    wave_solver,
    tv_weight: float = 1e-3,
    batch_chunk: int = 16,
) -> Dict[str, torch.Tensor]:
    """Self-Normalized Importance Sampling (SNIS) using exact FDTD likelihood and flow log_q.

    Computes asymptotically exact posterior weights:
        log w_i = log pi_FDTD(p_obs | f_i) + log pi_TV(f_i) - log q_theta(f_i | p_obs)
    and self-diagnosing Effective Sample Size:
        ESS = 1 / sum_i (w_i^2)  in [1, N].

    Args:
        samples: [B, N, nz, nx] velocity samples drawn from SpatialConditionalINN.
        log_q: [B, N] exact proposal log-densities from SpatialConditionalINN.
        p_obs: [B, n_shots, n_receivers, nt] observed noisy seismograms.
        noise_std: [B] observation noise standard deviations (in physical waveform units).
        wave_solver: Exact AcousticWave2D solver.

    Returns:
        Dict with weighted mean, std, normalized weights [B, N], and ESS [B].
    """
    b, n, nz, nx = samples.shape
    flat_vel = samples.reshape(b * n, nz, nx)
    p_target = p_obs.unsqueeze(1).expand(b, n, -1, -1, -1).reshape(
        b * n, p_obs.shape[1], p_obs.shape[2], p_obs.shape[3]
    )
    sig_rep = noise_std.reshape(b, 1).expand(b, n).reshape(b * n)

    log_lik_chunks = []
    for i in range(0, b * n, batch_chunk):
        v_c = flat_vel[i : i + batch_chunk]
        p_sim = wave_solver(v_c, use_checkpoint=False)
        ll = gaussian_log_likelihood(p_target[i : i + batch_chunk], p_sim, sig_rep[i : i + batch_chunk])
        log_lik_chunks.append(ll)

    log_lik = torch.cat(log_lik_chunks, dim=0).view(b, n)
    log_prior = -tv_weight * total_variation_prior(flat_vel).view(b, n)

    # Tempered/stabilized importance weights to prevent numerical overflow
    log_w = log_lik + log_prior - log_q
    log_w = log_w - log_w.max(dim=1, keepdim=True).values
    w = torch.softmax(log_w, dim=1)  # [B, N]

    ess = 1.0 / (w.pow(2).sum(dim=1).clamp(min=1e-12))  # [B]
    w_view = w.view(b, n, 1, 1)
    mean = (w_view * samples).sum(dim=1)
    var = (w_view * (samples - mean.unsqueeze(1)).pow(2)).sum(dim=1)
    std = torch.sqrt(var.clamp(min=1e-8))

    return {
        "samples": samples,
        "weights": w,
        "ess": ess,
        "mean": mean,
        "std": std,
    }


def reverse_kl_adapt(
    cinn: SpatialConditionalINN,
    p_obs: torch.Tensor,
    rtm: torch.Tensor,
    noise_std: torch.Tensor,
    wave_solver,
    n_samples: int = 16,
    n_steps: int = 6,
    lr: float = 2e-2,
    tv_weight: float = 1e-3,
) -> Dict[str, torch.Tensor]:
    """Test-Time Reverse-KL Variational Adaptation on unlabeled / OOD observations.

    Learns a per-observation variational affine reparameterization z' = mu + exp(log_s) * z
    in the flow's latent space by minimizing the exact Reverse-KL divergence:
        KL(q_phi || pi) = E_z [ -log pi_FDTD(p_obs | f(z')) - log pi_TV(f(z'))
                                - log|det df/dz'| - sum(log_s) ]
    Crucially, the exact Jacobian log-determinant + sum(log_s) entropy term prevents posterior
    collapse while exact checkpointed FDTD gradients adapt the posterior to OOD geology!
    """
    cinn.eval()
    for p in cinn.parameters():
        p.requires_grad_(False)

    b = p_obs.shape[0]
    device = p_obs.device

    with torch.no_grad():
        g_cond, s_cond = cinn.encode_condition(p_obs, rtm, noise_std)

    # Lightweight variational parameters in latent space z in R^{nz*nx}
    mu = nn.Parameter(torch.zeros(b, cinn.dim, device=device))
    log_s = nn.Parameter(torch.zeros(b, cinn.dim, device=device))
    opt = torch.optim.Adam([mu, log_s], lr=lr)

    n_mc = min(4, n_samples)
    g_mc = g_cond.unsqueeze(1).expand(b, n_mc, -1).reshape(b * n_mc, -1)
    s_mc = s_cond.unsqueeze(1).expand(b, n_mc, -1, -1, -1).reshape(
        b * n_mc, s_cond.shape[1], s_cond.shape[2], s_cond.shape[3]
    )
    p_mc = p_obs.unsqueeze(1).expand(b, n_mc, -1, -1, -1).reshape(
        b * n_mc, p_obs.shape[1], p_obs.shape[2], p_obs.shape[3]
    )
    sig_mc = noise_std.reshape(b, 1).expand(b, n_mc).reshape(b * n_mc)

    for _ in range(n_steps):
        opt.zero_grad()
        eps = torch.randn(b, n_mc, cinn.dim, device=device)
        scale = torch.exp(log_s.clamp(-2.0, 1.5)).unsqueeze(1)
        z_prime = (mu.unsqueeze(1) + scale * eps).reshape(b * n_mc, cinn.dim)

        vel, log_det_inv = cinn.inverse_from_cond(z_prime, g_mc, s_mc)
        p_sim = wave_solver(vel, use_checkpoint=True)

        log_lik = gaussian_log_likelihood(p_mc, p_sim, sig_mc)
        log_prior = -tv_weight * total_variation_prior(vel)
        # Exact variational entropy: H(q_phi) = const + sum(log_s) + E[log|det df/dz'|]
        entropy = log_det_inv + log_s.clamp(-2.0, 1.5).sum(dim=1, keepdim=True).expand(b, n_mc).reshape(b * n_mc)

        # Normalize by dimension so LR is well-conditioned
        rkl_loss = -(log_lik + log_prior + entropy).mean() / cinn.dim
        rkl_loss.backward()
        nn.utils.clip_grad_norm_([mu, log_s], 2.0)
        opt.step()

    # Draw final adapted posterior ensemble
    with torch.no_grad():
        g_rep = g_cond.unsqueeze(1).expand(b, n_samples, -1).reshape(b * n_samples, -1)
        s_rep = s_cond.unsqueeze(1).expand(b, n_samples, -1, -1, -1).reshape(
            b * n_samples, s_cond.shape[1], s_cond.shape[2], s_cond.shape[3]
        )
        eps = torch.randn(b, n_samples, cinn.dim, device=device)
        z_final = (mu.unsqueeze(1) + torch.exp(log_s.clamp(-2.0, 1.5)).unsqueeze(1) * eps).reshape(
            b * n_samples, cinn.dim
        )
        vel, _ = cinn.inverse_from_cond(z_final, g_rep, s_rep)
        samples = vel.view(b, n_samples, cinn.nz, cinn.nx)

    for p in cinn.parameters():
        p.requires_grad_(True)

    return {
        "samples": samples,
        "mean": samples.mean(dim=1),
        "std": samples.std(dim=1, unbiased=False),
    }
