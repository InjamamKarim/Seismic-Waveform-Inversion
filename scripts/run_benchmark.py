"""NeurIPS Dual-Track Benchmark: Track 1 (Spatial cINN + SNIS/Rev-KL) vs Track 2 (Adjoint-Guided CFM) + FWI."""

import argparse
import json
from pathlib import Path
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from seismic_pi_inn.config import load_config
from seismic_pi_inn.evaluation.uq_metrics import evaluate_posterior_suite
from seismic_pi_inn.inference.baselines import classical_adjoint_fwi
from seismic_pi_inn.inference.posterior import reverse_kl_adapt, snis_reweight
from seismic_pi_inn.training.trainer import DualTrackTrainer


def select_device(pref: str) -> torch.device:
    if pref == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(pref)


def save_benchmark_plots(
    out_dir: Path,
    cinn_hist,
    cfm_hist,
    v_true: torch.Tensor,
    fwi_pred: torch.Tensor,
    t1_mean: torch.Tensor,
    t1_std: torch.Tensor,
    t2_mean: torch.Tensor,
    t2_std: torch.Tensor,
    cal_curves: dict,
    prefix: str = "id",
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Training curves (only once on ID)
    if prefix == "id":
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        axes[0].plot([h["epoch"] for h in cinn_hist], [h["train_nll"] for h in cinn_hist], label="Train NLL")
        axes[0].plot([h["epoch"] for h in cinn_hist], [h["val_nll"] for h in cinn_hist], label="Val NLL")
        axes[0].set_title("Track 1: Spatial cINN (Exact Forward-KL NLL)")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Nats / pixel")
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        axes[1].plot([h["epoch"] for h in cfm_hist], [h["train_cfm"] for h in cfm_hist], label="Train CFM")
        axes[1].plot([h["epoch"] for h in cfm_hist], [h["val_cfm"] for h in cfm_hist], label="Val CFM")
        axes[1].set_title("Track 2: Conditional Flow Matching (OT-CFM)")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Velocity MSE")
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(out_dir / "dual_track_training.png", dpi=150)
        plt.close(fig)

    # 2. Side-by-side inversion & uncertainty comparison
    n_show = min(3, v_true.shape[0])
    fig, axes = plt.subplots(n_show, 6, figsize=(19, 3.1 * n_show))
    if n_show == 1:
        axes = axes[None, :]
    for i in range(n_show):
        gt = v_true[i].cpu().numpy()
        vmin, vmax = gt.min(), gt.max()

        panels = [
            (gt, "True Velocity (m/s)", "viridis", vmin, vmax),
            (fwi_pred[i].cpu().numpy(), "Classical Adjoint FWI", "viridis", vmin, vmax),
            (t1_mean[i].cpu().numpy(), "Track 1: cINN+Physics Mean", "viridis", vmin, vmax),
            (t1_std[i].cpu().numpy(), "Track 1: Posterior Std", "magma", None, None),
            (t2_mean[i].cpu().numpy(), "Track 2: Adj-CFM Mean", "viridis", vmin, vmax),
            (t2_std[i].cpu().numpy(), "Track 2: Posterior Std", "magma", None, None),
        ]
        for j, (arr, title, cmap, lo, hi) in enumerate(panels):
            im = axes[i, j].imshow(arr, cmap=cmap, vmin=lo, vmax=hi)
            if i == 0:
                axes[i, j].set_title(title, fontsize=10)
            plt.colorbar(im, ax=axes[i, j], fraction=0.046)
    plt.tight_layout()
    plt.savefig(out_dir / f"comparison_{prefix}.png", dpi=150)
    plt.close(fig)

    # 3. Empirical Calibration Curves
    fig, ax = plt.subplots(figsize=(5.5, 5.0))
    ax.plot([0, 1], [0, 1], "k--", label="Perfect Calibration")
    for label, curve in cal_curves.items():
        ax.plot(curve["nominal"], curve["empirical"], marker="o", label=f"{label} (ECE={curve['ece']:.3f})")
    ax.set_xlabel("Nominal Credible Level")
    ax.set_ylabel("Empirical Coverage")
    ax.set_title(f"Bayesian Posterior Calibration ({prefix.upper()})")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / f"calibration_{prefix}.png", dpi=150)
    plt.close(fig)


def evaluate_split(trainer: DualTrackTrainer, split_data, cfg, split_name: str, out_dir: Path, cinn_hist, cfm_hist):
    v_true, p_obs, rtm, noise_phys = split_data
    device = trainer.device
    v_dev = v_true.to(device)
    p_dev = p_obs.to(device)
    p_norm = p_dev / trainer.p_scale
    rtm_dev = rtm.to(device)
    sig_phys = noise_phys.to(device)
    sig_norm = sig_phys / trainer.p_scale

    inf = cfg.inference
    n_s = inf.n_posterior_samples

    print(f"\n=== Evaluating on {split_name.upper()} split ({v_dev.shape[0]} samples) ===")

    # 1. Track 1: Spatial cINN (Amortized)
    t0 = time.time()
    t1_samples, t1_logq = trainer.cinn.sample(p_norm, rtm_dev, sig_norm, n_samples=n_s)
    t1_amort_time = time.time() - t0
    m_t1_amort = evaluate_posterior_suite(t1_samples, v_dev)
    m_t1_amort["inference_sec"] = t1_amort_time

    # 2. Track 1 + SNIS (Exact FDTD Importance Weighting + ESS)
    t0 = time.time()
    snis = snis_reweight(
        t1_samples, t1_logq, p_dev, sig_phys, trainer.wave_solver, tv_weight=inf.rkl_tv_weight
    )
    t1_snis_time = time.time() - t0
    m_t1_snis = evaluate_posterior_suite(
        t1_samples, v_dev, mean_override=snis["mean"], std_override=snis["std"], ess=snis["ess"]
    )
    m_t1_snis["inference_sec"] = t1_snis_time

    # 3. Track 1 + Reverse-KL Variational Adaptation (subset for speed on CPU)
    n_adapt = min(4, v_dev.shape[0])
    t0 = time.time()
    rkl = reverse_kl_adapt(
        trainer.cinn,
        p_dev[:n_adapt],
        rtm_dev[:n_adapt],
        sig_phys[:n_adapt],
        trainer.wave_solver,
        n_samples=n_s,
        n_steps=inf.rkl_steps,
        lr=inf.rkl_lr,
        tv_weight=inf.rkl_tv_weight,
    )
    t1_rkl_time = time.time() - t0
    m_t1_rkl = evaluate_posterior_suite(rkl["samples"], v_dev[:n_adapt])
    m_t1_rkl["inference_sec"] = t1_rkl_time

    # 4. Track 2: Conditional Flow Matching (Amortized)
    t0 = time.time()
    t2_samples = trainer.cfm.sample(p_norm, rtm_dev, sig_norm, n_samples=n_s)
    t2_amort_time = time.time() - t0
    m_t2_amort = evaluate_posterior_suite(t2_samples, v_dev)
    m_t2_amort["inference_sec"] = t2_amort_time

    # 5. Track 2 + Adjoint-Guided Physics Sampling (W2 Optimal Transport / L2)
    t0 = time.time()
    t2_guided = trainer.cfm.sample_adjoint_guided(
        p_dev[:n_adapt],
        rtm_dev[:n_adapt],
        sig_norm[:n_adapt],
        trainer.wave_solver,
        n_samples=min(12, n_s),
        n_steps=inf.cfm_guidance_steps,
        guidance_scale=inf.cfm_guidance_scale,
        misfit_type=inf.cfm_misfit_type,
    )
    t2_guided_time = time.time() - t0
    m_t2_guided = evaluate_posterior_suite(t2_guided, v_dev[:n_adapt])
    m_t2_guided["inference_sec"] = t2_guided_time

    # 6. Classical Adjoint-State FWI Baseline
    t0 = time.time()
    fwi_pred = classical_adjoint_fwi(
        p_dev[:n_adapt],
        trainer.wave_solver,
        c_min=cfg.physics.c_min,
        c_max=cfg.physics.c_max,
        v_top=cfg.model.rtm_bg_top,
        v_bottom=cfg.model.rtm_bg_bottom,
        n_steps=inf.fwi_steps,
        tv_weight=inf.fwi_tv_weight,
    )
    fwi_time = time.time() - t0
    fwi_err = fwi_pred - v_dev[:n_adapt]
    m_fwi = {
        "rmse_mps": float(torch.sqrt(torch.mean(fwi_err ** 2)).item()),
        "rel_l2": float(
            (torch.norm(fwi_err.flatten(1), dim=1) / (torch.norm(v_dev[:n_adapt].flatten(1), dim=1) + 1e-8)).mean().item()
        ),
        "inference_sec": fwi_time,
    }

    cal_curves = {
        "Track 1: cINN (Amortized)": m_t1_amort["calibration_curve"],
        "Track 1: cINN + Rev-KL": m_t1_rkl["calibration_curve"],
        "Track 2: CFM (Amortized)": m_t2_amort["calibration_curve"],
        "Track 2: Adjoint-CFM": m_t2_guided["calibration_curve"],
    }
    save_benchmark_plots(
        out_dir=out_dir,
        cinn_hist=cinn_hist,
        cfm_hist=cfm_hist,
        v_true=v_dev[:n_adapt],
        fwi_pred=fwi_pred,
        t1_mean=rkl["mean"],
        t1_std=rkl["std"],
        t2_mean=t2_guided.mean(dim=1),
        t2_std=t2_guided.std(dim=1, unbiased=False),
        cal_curves=cal_curves,
        prefix=split_name,
    )

    summary = {
        "classical_fwi": m_fwi,
        "track1_cinn_amortized": {k: v for k, v in m_t1_amort.items() if k != "calibration_curve"},
        "track1_cinn_snis": {k: v for k, v in m_t1_snis.items() if k != "calibration_curve"},
        "track1_cinn_rkl": {k: v for k, v in m_t1_rkl.items() if k != "calibration_curve"},
        "track2_cfm_amortized": {k: v for k, v in m_t2_amort.items() if k != "calibration_curve"},
        "track2_cfm_adjoint_guided": {k: v for k, v in m_t2_guided.items() if k != "calibration_curve"},
    }
    for name, m in summary.items():
        print(f"  {name:28s} | RMSE={m['rmse_mps']:6.1f} m/s | RelL2={m['rel_l2']:.3f}"
              + (f" | CRPS={m['crps_mps']:5.1f} | ECE={m['ece']:.3f} | AUSE={m['ause']:.3f}" if "crps_mps" in m else "")
              + (f" | ESS={m['mean_ess']:.1f}" if "mean_ess" in m else ""))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run NeurIPS Dual-Track Seismic Inversion Benchmark")
    parser.add_argument("--config", type=str, default=str(ROOT / "configs" / "cpu_dev.yaml"))
    parser.add_argument("--output-dir", type=str, default=str(ROOT / "outputs_benchmark"))
    args = parser.parse_args()

    cfg = load_config(args.config)
    torch.manual_seed(cfg.seed)
    device = select_device(cfg.device)
    print(f"Using device: {device} | Config: {args.config}")

    trainer = DualTrackTrainer(cfg, device)
    print("Simulating multi-shot 4th-order FDTD datasets + RTM images (Train / Val / ID-Test / OOD)...")
    splits = trainer.prepare_datasets()

    print(f"\nTraining Track 1: Spatial cINN ({cfg.training.cinn_epochs} epochs)...")
    cinn_hist = trainer.train_track1_cinn(splits["train"], splits["val"])

    print(f"\nTraining Track 2: Conditional Flow Matching ({cfg.training.cfm_epochs} epochs)...")
    cfm_hist = trainer.train_track2_cfm(splits["train"], splits["val"])

    out_dir = Path(args.output_dir)
    id_res = evaluate_split(trainer, splits["test"], cfg, "id", out_dir, cinn_hist, cfm_hist)
    ood_res = evaluate_split(trainer, splits["ood"], cfg, "ood", out_dir, cinn_hist, cfm_hist)

    results = {"id_test": id_res, "ood_marmousi": ood_res}
    with open(out_dir / "benchmark_metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved all NeurIPS dual-track plots and metrics to {out_dir}")


if __name__ == "__main__":
    main()
