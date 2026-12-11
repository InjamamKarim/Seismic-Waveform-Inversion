"""End-to-end training, posterior inference, and visualization for Seismic PI-cINN."""

import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

# Allow running directly without pip install -e .
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from seismic_pi_inn.config import load_config
from seismic_pi_inn.inference.posterior import PosteriorSampler, evaluate_posterior
from seismic_pi_inn.training.trainer import PIINNTrainer


def select_device(pref: str) -> torch.device:
    if pref == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(pref)


def save_plots(
    out_dir: Path,
    surr_hist,
    inn_hist,
    f_true: torch.Tensor,
    posterior: dict,
    p_obs: torch.Tensor,
    p_pred_mean: torch.Tensor,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Training curves
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot([h["epoch"] for h in surr_hist], [h["fno_loss"] for h in surr_hist], label="FNO Surrogate MSE")
    axes[0].plot([h["epoch"] for h in surr_hist], [h["decoder_loss"] for h in surr_hist], label="Wavefield Decoder MSE")
    axes[0].set_title("Stage 1: Physics-Only Surrogate Training")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_yscale("log")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot([h["epoch"] for h in inn_hist], [h["data"] for h in inn_hist], label="L_data")
    axes[1].plot([h["epoch"] for h in inn_hist], [h["indep"] for h in inn_hist], label="L_indep (MMD)")
    axes[1].plot([h["epoch"] for h in inn_hist], [h["pde"] for h in inn_hist], label="L_PDE")
    axes[1].set_title("Stage 2: Label-Free PI-cINN Training")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "training_curves.png", dpi=150)
    plt.close(fig)

    # 2. Posterior velocity inversion comparison (first 3 test cases)
    n_show = min(3, f_true.shape[0])
    fig, axes = plt.subplots(n_show, 4, figsize=(14, 3.3 * n_show))
    if n_show == 1:
        axes = axes[None, :]
    for i in range(n_show):
        gt = f_true[i].cpu().numpy()
        mean = posterior["mean"][i].cpu().numpy()
        std = posterior["std"][i].cpu().numpy()
        err = abs(mean - gt)

        vmin, vmax = gt.min(), gt.max()
        im0 = axes[i, 0].imshow(gt, cmap="viridis", vmin=vmin, vmax=vmax)
        axes[i, 0].set_title(f"Sample {i}: True Velocity (m/s)")
        plt.colorbar(im0, ax=axes[i, 0], fraction=0.046)

        im1 = axes[i, 1].imshow(mean, cmap="viridis", vmin=vmin, vmax=vmax)
        axes[i, 1].set_title("Posterior Mean (m/s)")
        plt.colorbar(im1, ax=axes[i, 1], fraction=0.046)

        im2 = axes[i, 2].imshow(std, cmap="magma")
        axes[i, 2].set_title("Posterior Std (Uncertainty)")
        plt.colorbar(im2, ax=axes[i, 2], fraction=0.046)

        im3 = axes[i, 3].imshow(err, cmap="inferno")
        axes[i, 3].set_title("Absolute Error (m/s)")
        plt.colorbar(im3, ax=axes[i, 3], fraction=0.046)

    plt.tight_layout()
    plt.savefig(out_dir / "posterior_inversion.png", dpi=150)
    plt.close(fig)

    # 3. Seismogram fit on sample 0
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    obs0 = p_obs[0].cpu().numpy()
    pred0 = p_pred_mean[0].cpu().numpy()
    vlim = max(abs(obs0).max(), 1e-6)
    axes[0].imshow(obs0.T, aspect="auto", cmap="seismic", vmin=-vlim, vmax=vlim)
    axes[0].set_title("Observed Seismogram p(x_r, t)")
    axes[0].set_xlabel("Receiver Index")
    axes[0].set_ylabel("Time Step")

    axes[1].imshow(pred0.T, aspect="auto", cmap="seismic", vmin=-vlim, vmax=vlim)
    axes[1].set_title("Predicted Seismogram from Posterior Mean")
    axes[1].set_xlabel("Receiver Index")
    axes[1].set_ylabel("Time Step")
    plt.tight_layout()
    plt.savefig(out_dir / "seismogram_fit.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Seismic PI-cINN experiment")
    parser.add_argument("--config", type=str, default=str(ROOT / "configs" / "default.yaml"))
    parser.add_argument("--output-dir", type=str, default=str(ROOT / "outputs"))
    parser.add_argument("--refine", action="store_true", help="Enable post-hoc latent refinement")
    args = parser.parse_args()

    cfg = load_config(args.config)
    torch.manual_seed(cfg.seed)
    device = select_device(cfg.device)
    print(f"Using device: {device}")

    trainer = PIINNTrainer(cfg, device)
    print("Generating synthetic seismic datasets...")
    v_surr, p_unlab, v_test, p_test = trainer.generate_datasets()

    print(f"Stage 1: Training FNO & wavefield surrogates ({cfg.training.surrogate_epochs} epochs)...")
    surr_hist = trainer.train_surrogates(v_surr)
    print(
        f"  Final Stage 1 -> FNO MSE: {surr_hist[-1]['fno_loss']:.4f}, "
        f"Decoder MSE: {surr_hist[-1]['decoder_loss']:.4f}, PDE: {surr_hist[-1]['pde_loss']:.4f}"
    )

    print(f"Stage 2: Training label-free PI-cINN ({cfg.training.inn_epochs} epochs)...")
    inn_hist = trainer.train_inn(p_unlab)
    print(
        f"  Final Stage 2 -> Total: {inn_hist[-1]['total']:.4f}, Data: {inn_hist[-1]['data']:.4f}, "
        f"Indep(MMD): {inn_hist[-1]['indep']:.4f}, PDE: {inn_hist[-1]['pde']:.4f}"
    )

    sampler = PosteriorSampler(
        iunet=trainer.iunet,
        cond_net=trainer.cond_net,
        wave_encoder=trainer.wave_encoder,
        kle=trainer.kle,
        fno_surrogate=trainer.fno_surrogate,
        p_scale=trainer.p_scale,
        inf_cfg=cfg.inference,
    )

    v_test_dev = v_test.to(device)
    p_test_dev = p_test.to(device)

    posterior_raw = sampler.sample(p_test_dev, refine=False)
    metrics_raw = evaluate_posterior(posterior_raw, v_test_dev)
    print("Amortized Posterior Metrics (no refinement):", json.dumps(metrics_raw, indent=2))

    posterior_use = posterior_raw
    metrics_refined = None
    if args.refine:
        n_ref = min(8, p_test_dev.shape[0])
        posterior_ref = sampler.sample(p_test_dev[:n_ref], refine=True)
        metrics_refined = evaluate_posterior(posterior_ref, v_test_dev[:n_ref])
        print(f"Refined Posterior Metrics (first {n_ref} test samples):", json.dumps(metrics_refined, indent=2))
        posterior_use = posterior_ref
        v_plot = v_test_dev[:n_ref]
        p_plot = p_test_dev[:n_ref]
    else:
        v_plot = v_test_dev
        p_plot = p_test_dev

    with torch.no_grad():
        p_pred_mean, _ = trainer.wave_solver(posterior_use["mean"], return_wavefield=False)

    out_dir = Path(args.output_dir)
    save_plots(out_dir, surr_hist, inn_hist, v_plot, posterior_use, p_plot, p_pred_mean)

    results = {
        "surrogate_final": surr_hist[-1],
        "inn_final": inn_hist[-1],
        "metrics_amortized": metrics_raw,
        "metrics_refined": metrics_refined,
    }
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved plots and metrics to {out_dir}")


if __name__ == "__main__":
    main()
