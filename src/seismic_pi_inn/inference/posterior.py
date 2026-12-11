"""Amortized Bayesian posterior sampling and post-hoc PDE/surrogate refinement."""

from typing import Dict
import torch
import torch.nn.functional as F

from seismic_pi_inn.basis.kle import KLEBasis
from seismic_pi_inn.config import InferenceConfig
from seismic_pi_inn.models.conditioning import ConditioningNetwork, WaveformEncoder
from seismic_pi_inn.models.iunet import ConditionalIUNet
from seismic_pi_inn.models.surrogate import FNOForwardSurrogate


class PosteriorSampler:
    """Generates amortized posterior velocity ensembles {f^(i)} given observed waveforms p_new."""

    def __init__(
        self,
        iunet: ConditionalIUNet,
        cond_net: ConditioningNetwork,
        wave_encoder: WaveformEncoder,
        kle: KLEBasis,
        fno_surrogate: FNOForwardSurrogate,
        p_scale: float,
        inf_cfg: InferenceConfig,
    ) -> None:
        self.iunet = iunet
        self.cond_net = cond_net
        self.wave_encoder = wave_encoder
        self.kle = kle
        self.fno_surrogate = fno_surrogate
        self.p_scale = p_scale
        self.cfg = inf_cfg

    def sample(
        self,
        p_new: torch.Tensor,
        n_samples: int = None,
        refine: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """Draw N posterior velocity field samples for each waveform in p_new [B, N_r, N_t]."""
        if n_samples is None:
            n_samples = self.cfg.n_posterior_samples

        self.iunet.eval()
        self.cond_net.eval()
        self.wave_encoder.eval()
        self.fno_surrogate.eval()

        b = p_new.shape[0]
        device = p_new.device
        p_norm = p_new / self.p_scale

        with torch.no_grad():
            cond = self.cond_net(p_norm)  # [B, cond_dim]
            lu = self.wave_encoder(p_norm)  # [B, d_u]

            cond_rep = cond.unsqueeze(1).expand(b, n_samples, -1).reshape(b * n_samples, -1)
            lu_rep = lu.unsqueeze(1).expand(b, n_samples, -1).reshape(b * n_samples, -1)
            z = torch.randn(b * n_samples, self.iunet.d_z, device=device)

            kappa, _ = self.iunet.inverse(lu_rep, z, cond_rep)

        if refine and self.cfg.refinement_steps > 0:
            kappa = self._refine_latent(kappa, p_norm, b, n_samples)

        with torch.no_grad():
            vel = self.kle.decode(kappa, clamp=True)  # [B*N, nz, nx]
            nz, nx = vel.shape[-2], vel.shape[-1]
            vel_samples = vel.view(b, n_samples, nz, nx)
            kappa_samples = kappa.view(b, n_samples, -1)

            mean = vel_samples.mean(dim=1)
            std = vel_samples.std(dim=1, unbiased=False)

            # Parameter correlation across posterior samples [B, d_f, d_f]
            k_centered = kappa_samples - kappa_samples.mean(dim=1, keepdim=True)
            cov = torch.einsum("bni,bnj->bij", k_centered, k_centered) / max(1, n_samples - 1)
            k_std = torch.sqrt(torch.diagonal(cov, dim1=-2, dim2=-1).clamp(min=1e-8))
            corr = cov / (k_std.unsqueeze(-1) * k_std.unsqueeze(-2) + 1e-8)

        return {
            "samples": vel_samples,
            "mean": mean,
            "std": std,
            "kappa_samples": kappa_samples,
            "param_corr": corr,
        }

    def _refine_latent(
        self,
        kappa_init: torch.Tensor,
        p_norm: torch.Tensor,
        batch_size: int,
        n_samples: int,
    ) -> torch.Tensor:
        """Optional post-hoc gradient refinement on latent kappa using the differentiable surrogate."""
        kappa = kappa_init.clone().detach().requires_grad_(True)
        p_target = p_norm.unsqueeze(1).expand(batch_size, n_samples, -1, -1).reshape(
            batch_size * n_samples, p_norm.shape[1], p_norm.shape[2]
        )
        opt = torch.optim.Adam([kappa], lr=self.cfg.refinement_lr)

        for _ in range(self.cfg.refinement_steps):
            opt.zero_grad()
            f_pred = self.kle.decode(kappa, clamp=True)
            p_pred = self.fno_surrogate(f_pred)
            loss = F.mse_loss(p_pred, p_target) + 0.005 * torch.mean(kappa ** 2)
            loss.backward()
            opt.step()

        return kappa.detach()


def evaluate_posterior(
    posterior: Dict[str, torch.Tensor],
    f_true: torch.Tensor,
) -> Dict[str, float]:
    """Compute accuracy and uncertainty calibration metrics against ground-truth velocity f_true."""
    mean = posterior["mean"]
    std = posterior["std"]
    err = mean - f_true

    rmse = float(torch.sqrt(torch.mean(err ** 2)).item())
    mae = float(torch.mean(torch.abs(err)).item())
    rel_l2 = float((torch.norm(err.flatten(1), dim=1) / (torch.norm(f_true.flatten(1), dim=1) + 1e-8)).mean().item())
    mean_std = float(std.mean().item())

    # 95% credible interval coverage
    within_95 = (torch.abs(err) <= 1.96 * std.clamp(min=1e-6)).float()
    coverage_95 = float(within_95.mean().item())

    return {
        "rmse_mps": rmse,
        "mae_mps": mae,
        "rel_l2": rel_l2,
        "mean_posterior_std_mps": mean_std,
        "coverage_95": coverage_95,
    }
