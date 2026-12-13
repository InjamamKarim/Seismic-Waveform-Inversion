"""NeurIPS-grade Uncertainty Quantification (UQ) & Accuracy evaluation suite."""

from typing import Dict, List, Optional
import numpy as np
import torch


def compute_crps(samples: torch.Tensor, target: torch.Tensor) -> float:
    """Continuous Ranked Probability Score (CRPS) via empirical ensemble estimator.

    CRPS(F, y) = E_F|X - y| - 0.5 * E_{F, F}|X - X'|
    Strictly proper scoring rule measuring both sharpness and calibration.

    Args:
        samples: [B, N, nz, nx] posterior ensemble.
        target: [B, nz, nx] ground-truth velocity field.
    """
    term1 = torch.abs(samples - target.unsqueeze(1)).mean(dim=1)  # [B, nz, nx]
    # Subsample pairs if N is large to keep O(N^2) fast
    n = samples.shape[1]
    s1 = samples.unsqueeze(2)  # [B, N, 1, nz, nx]
    s2 = samples.unsqueeze(1)  # [B, 1, N, nz, nx]
    term2 = 0.5 * torch.abs(s1 - s2).mean(dim=(1, 2))
    return float((term1 - term2).mean().item())


def compute_calibration_curve(
    samples: torch.Tensor,
    target: torch.Tensor,
    nominal_levels: Optional[List[float]] = None,
) -> Dict[str, object]:
    """Empirical quantile calibration curve and Expected Calibration Error (ECE).

    Checks whether the fraction of true pixels falling inside the empirical central
    alpha-credible interval matches alpha across nominal levels.
    """
    if nominal_levels is None:
        nominal_levels = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]

    empirical = []
    for alpha in nominal_levels:
        lo_q = 0.5 * (1.0 - alpha)
        hi_q = 1.0 - lo_q
        lo = torch.quantile(samples, lo_q, dim=1)
        hi = torch.quantile(samples, hi_q, dim=1)
        cov = ((target >= lo) & (target <= hi)).float().mean().item()
        empirical.append(float(cov))

    ece = float(np.mean(np.abs(np.array(empirical) - np.array(nominal_levels))))
    return {
        "nominal": nominal_levels,
        "empirical": empirical,
        "ece": ece,
        "coverage_90": empirical[nominal_levels.index(0.9)] if 0.9 in nominal_levels else empirical[-1],
    }


def compute_ause(mean: torch.Tensor, std: torch.Tensor, target: torch.Tensor, n_bins: int = 20) -> float:
    """Area Under Sparsification Error (AUSE) curve.

    Measures how well predicted pixel-wise uncertainty `std` ranks actual pixel-wise error |mean - target|.
    Lower is better; 0.0 means predicted uncertainty perfectly ranks true spatial errors.
    """
    err = torch.abs(mean - target).reshape(-1).cpu().numpy()
    unc = std.reshape(-1).cpu().numpy()
    n = len(err)

    idx_unc = np.argsort(-unc)  # descending uncertainty
    idx_oracle = np.argsort(-err)  # descending true error

    fracs = np.linspace(0.0, 0.95, n_bins)
    err_unc = []
    err_oracle = []
    base_mae = float(np.mean(err)) + 1e-8

    for f in fracs:
        k = int(f * n)
        err_unc.append(float(np.mean(err[idx_unc[k:]])) / base_mae)
        err_oracle.append(float(np.mean(err[idx_oracle[k:]])) / base_mae)

    ause = float(np.trapz(np.array(err_unc) - np.array(err_oracle), fracs))
    return max(0.0, ause)


def compute_sbc_uniformity(samples: torch.Tensor, target: torch.Tensor) -> float:
    """Simulation-Based Calibration (SBC) rank statistic deviation from Uniform[0, 1].

    Computes the normalized rank of the ground truth within the posterior ensemble per pixel
    and returns the L1 Wasserstein distance between the empirical rank distribution and U[0, 1].
    Lower is better (0.0 = perfectly calibrated Bayesian posterior).
    """
    ranks = (samples < target.unsqueeze(1)).float().mean(dim=1).reshape(-1).cpu().numpy()
    ranks_sorted = np.sort(ranks)
    u = np.linspace(0.0, 1.0, len(ranks_sorted))
    return float(np.mean(np.abs(ranks_sorted - u)))


def evaluate_posterior_suite(
    samples: torch.Tensor,
    target: torch.Tensor,
    mean_override: Optional[torch.Tensor] = None,
    std_override: Optional[torch.Tensor] = None,
    ess: Optional[torch.Tensor] = None,
) -> Dict[str, object]:
    """Compute full NeurIPS-grade accuracy + UQ evaluation suite."""
    mean = samples.mean(dim=1) if mean_override is None else mean_override
    std = samples.std(dim=1, unbiased=False) if std_override is None else std_override
    err = mean - target

    rmse = float(torch.sqrt(torch.mean(err ** 2)).item())
    mae = float(torch.mean(torch.abs(err)).item())
    rel_l2 = float(
        (torch.norm(err.flatten(1), dim=1) / (torch.norm(target.flatten(1), dim=1) + 1e-8)).mean().item()
    )
    mean_std = float(std.mean().item())
    crps = compute_crps(samples, target)
    cal = compute_calibration_curve(samples, target)
    ause = compute_ause(mean, std, target)
    sbc_w1 = compute_sbc_uniformity(samples, target)

    out: Dict[str, object] = {
        "rmse_mps": rmse,
        "mae_mps": mae,
        "rel_l2": rel_l2,
        "mean_std_mps": mean_std,
        "crps_mps": crps,
        "ece": cal["ece"],
        "coverage_90": cal["coverage_90"],
        "ause": ause,
        "sbc_w1": sbc_w1,
        "calibration_curve": cal,
    }
    if ess is not None:
        out["mean_ess"] = float(ess.mean().item())
    return out
