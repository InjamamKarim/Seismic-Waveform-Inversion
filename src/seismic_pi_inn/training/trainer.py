"""Two-stage label-free trainer: (1) physics-only surrogate pretraining, (2) PI-cINN training."""

from typing import Dict, List
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from seismic_pi_inn.basis.kle import KLEBasis
from seismic_pi_inn.config import ExperimentConfig
from seismic_pi_inn.losses.physics_losses import (
    data_consistency_loss,
    gaussian_prior_mmd_loss,
    mmd_independence_loss,
    pde_residual_loss,
)
from seismic_pi_inn.models.conditioning import ConditioningNetwork, WaveformEncoder
from seismic_pi_inn.models.iunet import ConditionalIUNet
from seismic_pi_inn.models.surrogate import FNOForwardSurrogate, WavefieldSurrogate
from seismic_pi_inn.physics.velocity_models import generate_velocity_models
from seismic_pi_inn.physics.wave_equation import AcousticWave2D


class PIINNTrainer:
    """Orchestrates physics-only surrogate pretraining and label-free PI-cINN training."""

    def __init__(self, cfg: ExperimentConfig, device: torch.device) -> None:
        self.cfg = cfg
        self.device = device

        self.wave_solver = AcousticWave2D(cfg.physics).to(device)
        self.kle = KLEBasis(cfg.physics, cfg.kle).to(device)

        d_u = cfg.kle.d_f - cfg.model.d_z
        self.iunet = ConditionalIUNet(cfg.kle, cfg.model).to(device)
        self.cond_net = ConditioningNetwork(cfg.model.cond_dim).to(device)
        self.wave_encoder = WaveformEncoder(d_u=d_u).to(device)
        self.fno_surrogate = FNOForwardSurrogate(cfg.physics, cfg.model).to(device)
        self.wavefield_surrogate = WavefieldSurrogate(
            cfg.physics, d_u=d_u, wavefield_stride=cfg.model.wavefield_downsample_t
        ).to(device)

        self.p_scale: float = 1.0

    @torch.no_grad()
    def simulate_waveforms(
        self, velocities: torch.Tensor, batch_size: int = 32, return_wavefield: bool = False
    ):
        """Run exact FDTD wave solver in batches."""
        p_list = []
        u_list = []
        for i in range(0, velocities.shape[0], batch_size):
            v_b = velocities[i : i + batch_size].to(self.device)
            p_b, u_b = self.wave_solver(
                v_b,
                return_wavefield=return_wavefield,
                wavefield_stride=self.cfg.model.wavefield_downsample_t,
            )
            p_list.append(p_b.cpu())
            if return_wavefield and u_b is not None:
                u_list.append(u_b.cpu())
        p_all = torch.cat(p_list, dim=0)
        if return_wavefield:
            u_all = torch.cat(u_list, dim=0)
            return p_all, u_all
        return p_all, None

    def train_surrogates(self, velocities_sim: torch.Tensor) -> List[Dict[str, float]]:
        """Stage 1: Train FNO forward surrogate & solution-latent decoder on physics-only simulations."""
        p_sim, u_sim = self.simulate_waveforms(velocities_sim, batch_size=self.cfg.training.batch_size, return_wavefield=True)
        # Compute global waveform normalization scale
        self.p_scale = float(p_sim.std().clamp(min=1e-8))
        p_norm = p_sim / self.p_scale
        u_norm = u_sim / self.p_scale

        dataset = TensorDataset(velocities_sim.cpu(), p_norm, u_norm)
        loader = DataLoader(dataset, batch_size=self.cfg.training.batch_size, shuffle=True)

        params = (
            list(self.fno_surrogate.parameters())
            + list(self.wave_encoder.parameters())
            + list(self.wavefield_surrogate.parameters())
        )
        optimizer = torch.optim.AdamW(
            params, lr=self.cfg.training.surrogate_lr, weight_decay=self.cfg.training.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, self.cfg.training.surrogate_epochs)
        )

        history: List[Dict[str, float]] = []
        for epoch in range(self.cfg.training.surrogate_epochs):
            self.fno_surrogate.train()
            self.wave_encoder.train()
            self.wavefield_surrogate.train()

            tot_fno, tot_dec, tot_pde = 0.0, 0.0, 0.0
            n_batches = 0
            for v_b, p_b, u_b in loader:
                v_b = v_b.to(self.device)
                p_b = p_b.to(self.device)
                u_b = u_b.to(self.device)

                p_fno = self.fno_surrogate(v_b)
                loss_fno = data_consistency_loss(p_b, p_fno)

                lu = self.wave_encoder(p_b)
                p_hat, u_hat = self.wavefield_surrogate(lu)
                loss_dec = data_consistency_loss(p_b, p_hat) + 0.5 * data_consistency_loss(u_b, u_hat)
                loss_pde = pde_residual_loss(
                    self.wave_solver, u_hat, v_b, wavefield_stride=self.cfg.model.wavefield_downsample_t
                )

                loss = loss_fno + loss_dec + 0.1 * loss_pde
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(params, self.cfg.training.grad_clip)
                optimizer.step()

                tot_fno += float(loss_fno.item())
                tot_dec += float(loss_dec.item())
                tot_pde += float(loss_pde.item())
                n_batches += 1

            scheduler.step()
            history.append(
                {
                    "epoch": epoch + 1,
                    "fno_loss": tot_fno / max(1, n_batches),
                    "decoder_loss": tot_dec / max(1, n_batches),
                    "pde_loss": tot_pde / max(1, n_batches),
                }
            )
        return history

    def train_inn(self, p_obs_unlabeled: torch.Tensor) -> List[Dict[str, float]]:
        """Stage 2: Label-free PI-cINN training using only unlabeled waveforms p_obs and physics."""
        p_norm = (p_obs_unlabeled.cpu() / self.p_scale)
        dataset = TensorDataset(p_norm)
        loader = DataLoader(dataset, batch_size=self.cfg.training.batch_size, shuffle=True, drop_last=False)

        # Freeze FNO forward surrogate during INN training to act as fixed differentiable physics operator
        for p in self.fno_surrogate.parameters():
            p.requires_grad_(False)
        self.fno_surrogate.eval()

        inn_params = (
            list(self.iunet.parameters())
            + list(self.cond_net.parameters())
            + list(self.wave_encoder.parameters())
            + list(self.wavefield_surrogate.parameters())
        )
        optimizer = torch.optim.AdamW(
            inn_params, lr=self.cfg.training.inn_lr, weight_decay=self.cfg.training.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, self.cfg.training.inn_epochs)
        )

        tr = self.cfg.training
        history: List[Dict[str, float]] = []

        for epoch in range(tr.inn_epochs):
            self.iunet.train()
            self.cond_net.train()
            self.wave_encoder.train()
            self.wavefield_surrogate.train()

            stats = {"total": 0.0, "data": 0.0, "indep": 0.0, "pde": 0.0, "prior": 0.0}
            n_batches = 0

            for (p_b,) in loader:
                p_b = p_b.to(self.device)
                b = p_b.shape[0]

                # --- 1. Inverse physics-informed pass on unlabeled observations p_b ---
                cond = self.cond_net(p_b)
                lu_enc = self.wave_encoder(p_b)
                z_sample = torch.randn(b, self.cfg.model.d_z, device=self.device)

                kappa_inv, _ = self.iunet.inverse(lu_enc, z_sample, cond)
                f_inv = self.kle.decode(kappa_inv, clamp=True)
                p_fno_inv = self.fno_surrogate(f_inv)
                loss_data_inv = data_consistency_loss(p_b, p_fno_inv)

                p_dec_enc, u_dec_enc = self.wavefield_surrogate(lu_enc)
                loss_enc_rec = data_consistency_loss(p_b, p_dec_enc)
                loss_pde_inv = pde_residual_loss(
                    self.wave_solver, u_dec_enc, f_inv, wavefield_stride=self.cfg.model.wavefield_downsample_t
                )
                # Mild KLE prior regularization on inverted coefficients
                loss_kle_reg = 0.01 * torch.mean(kappa_inv ** 2)

                # --- 2. Forward PI-INN pass (latent decomposition + independence + PDE) ---
                # Sample prior KLE coefficients and simulate physics via FNO surrogate (no labels!)
                kappa_prior = torch.randn(b, self.cfg.kle.d_f, device=self.device)
                f_prior = self.kle.decode(kappa_prior, clamp=True)
                with torch.no_grad():
                    p_prior = self.fno_surrogate(f_prior)
                cond_prior = self.cond_net(p_prior)

                lu_fwd, z_fwd, _ = self.iunet(kappa_prior, cond_prior)
                p_hat_fwd, u_hat_fwd = self.wavefield_surrogate(lu_fwd)

                loss_data_fwd = data_consistency_loss(p_prior, p_hat_fwd)
                loss_indep = mmd_independence_loss(lu_fwd, z_fwd)
                loss_prior_z = gaussian_prior_mmd_loss(z_fwd)
                loss_pde_fwd = pde_residual_loss(
                    self.wave_solver, u_hat_fwd, f_prior, wavefield_stride=self.cfg.model.wavefield_downsample_t
                )

                loss_data = loss_data_inv + loss_data_fwd + 0.5 * loss_enc_rec
                loss_pde = loss_pde_inv + loss_pde_fwd
                total_loss = (
                    tr.lambda_data * loss_data
                    + tr.lambda_indep * loss_indep
                    + tr.lambda_prior * loss_prior_z
                    + tr.lambda_pde * loss_pde
                    + loss_kle_reg
                )

                optimizer.zero_grad()
                total_loss.backward()
                nn.utils.clip_grad_norm_(inn_params, tr.grad_clip)
                optimizer.step()

                stats["total"] += float(total_loss.item())
                stats["data"] += float(loss_data.item())
                stats["indep"] += float(loss_indep.item())
                stats["pde"] += float(loss_pde.item())
                stats["prior"] += float(loss_prior_z.item())
                n_batches += 1

            scheduler.step()
            row = {"epoch": epoch + 1, **{k: v / max(1, n_batches) for k, v in stats.items()}}
            history.append(row)
            if (epoch + 1) % 5 == 0 or epoch == 0 or (epoch + 1) == tr.inn_epochs:
                print(
                    f"  [INN Epoch {epoch + 1:02d}/{tr.inn_epochs}] "
                    f"total={row['total']:.4f} data={row['data']:.4f} "
                    f"indep={row['indep']:.4f} pde={row['pde']:.4f}",
                    flush=True,
                )

        return history

    def generate_datasets(self):
        """Generate physics-only surrogate set, unlabeled observation set, and held-out test set."""
        tr = self.cfg.training
        n_total = tr.n_surrogate_samples + tr.n_unlabeled_obs + tr.n_test_samples
        vel_all = generate_velocity_models(n_total, self.cfg.physics, seed=self.cfg.seed)

        v_surr = vel_all[: tr.n_surrogate_samples]
        v_unlab = vel_all[tr.n_surrogate_samples : tr.n_surrogate_samples + tr.n_unlabeled_obs]
        v_test = vel_all[tr.n_surrogate_samples + tr.n_unlabeled_obs :]

        p_unlab, _ = self.simulate_waveforms(v_unlab, batch_size=tr.batch_size, return_wavefield=False)
        p_test, _ = self.simulate_waveforms(v_test, batch_size=tr.batch_size, return_wavefield=False)
        return v_surr, p_unlab, v_test, p_test
