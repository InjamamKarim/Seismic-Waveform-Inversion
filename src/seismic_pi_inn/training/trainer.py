"""Unified Dual-Track Trainer for Track 1 (Spatial cINN) and Track 2 (Conditional Flow Matching)."""

from typing import Dict, List, Tuple
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from seismic_pi_inn.config import ExperimentConfig
from seismic_pi_inn.models.flow_matching import ConditionalFlowMatcher
from seismic_pi_inn.models.spatial_cinn import SpatialConditionalINN
from seismic_pi_inn.physics.velocity_models import (
    generate_ood_velocity_models,
    load_openfwi_or_synthetic,
)
from seismic_pi_inn.physics.wave_equation import AcousticWave2D


class DualTrackTrainer:
    """Trains Track 1 (Spatial cINN) and Track 2 (OT-CFM) on identical physics, noise, and RTM data."""

    def __init__(self, cfg: ExperimentConfig, device: torch.device) -> None:
        self.cfg = cfg
        self.device = device
        self.wave_solver = AcousticWave2D(cfg.physics).to(device)
        self.cinn = SpatialConditionalINN(cfg.physics, cfg.model).to(device)
        self.cfm = ConditionalFlowMatcher(cfg.physics, cfg.model).to(device)
        self.p_scale: float = 1.0

    def _simulate_dataset(
        self, velocities: torch.Tensor, seed: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Simulate noisy multi-shot gathers + RTM images for a set of velocities."""
        gen = torch.Generator(device="cpu").manual_seed(seed)
        n = velocities.shape[0]
        bs = self.cfg.training.batch_size
        p_clean_list = []

        with torch.no_grad():
            for i in range(0, n, bs):
                v_b = velocities[i : i + bs].to(self.device)
                p_b = self.wave_solver(v_b, use_checkpoint=False)
                p_clean_list.append(p_b.cpu())
        p_clean = torch.cat(p_clean_list, dim=0)

        # Sample per-example noise level sigma_rel ~ U(noise_std_min, noise_std_max)
        # scaled by global waveform std so SNR is well-defined across grid sizes
        if self.p_scale == 1.0:
            self.p_scale = float(p_clean.std().clamp(min=1e-8))

        sig_min = self.cfg.physics.noise_std_min
        sig_max = self.cfg.physics.noise_std_max
        noise_rel = sig_min + (sig_max - sig_min) * torch.rand(n, generator=gen)
        noise_phys = noise_rel * self.p_scale

        noise = torch.randn(p_clean.shape, generator=gen) * noise_phys.view(n, 1, 1, 1)
        p_noisy = p_clean + noise

        # Compute Reverse-Time Migration (RTM) images in batches
        rtm_list = []
        for i in range(0, n, bs):
            p_b = p_noisy[i : i + bs].to(self.device)
            rtm_b = self.wave_solver.compute_rtm_image(
                p_b,
                v_top=self.cfg.model.rtm_bg_top,
                v_bottom=self.cfg.model.rtm_bg_bottom,
                use_checkpoint=True,
            )
            rtm_list.append(rtm_b.cpu())
        rtm_all = torch.cat(rtm_list, dim=0)

        return velocities.cpu(), p_noisy, rtm_all, noise_phys

    def prepare_datasets(self) -> Dict[str, Tuple[torch.Tensor, ...]]:
        """Generate train, val, in-distribution test, and OOD Marmousi-like test splits."""
        tr = self.cfg.training
        n_id = tr.n_train + tr.n_val + tr.n_test
        vel_id = load_openfwi_or_synthetic(
            n_id, self.cfg.physics, data_dir=tr.data_dir, seed=self.cfg.seed
        )
        vel_ood = generate_ood_velocity_models(tr.n_ood, self.cfg.physics, seed=self.cfg.seed + 777)

        v_tr = vel_id[: tr.n_train]
        v_va = vel_id[tr.n_train : tr.n_train + tr.n_val]
        v_te = vel_id[tr.n_train + tr.n_val :]

        train_set = self._simulate_dataset(v_tr, seed=self.cfg.seed + 1)
        val_set = self._simulate_dataset(v_va, seed=self.cfg.seed + 2)
        test_set = self._simulate_dataset(v_te, seed=self.cfg.seed + 3)
        ood_set = self._simulate_dataset(vel_ood, seed=self.cfg.seed + 4)

        return {"train": train_set, "val": val_set, "test": test_set, "ood": ood_set}

    def train_track1_cinn(
        self, train_data: Tuple[torch.Tensor, ...], val_data: Tuple[torch.Tensor, ...]
    ) -> List[Dict[str, float]]:
        """Train Track 1 (SpatialConditionalINN) via exact Forward-KL Negative Log-Likelihood."""
        v_tr, p_tr, rtm_tr, sig_tr = train_data
        v_va, p_va, rtm_va, sig_va = val_data

        tr_loader = DataLoader(
            TensorDataset(v_tr, p_tr / self.p_scale, rtm_tr, sig_tr / self.p_scale),
            batch_size=self.cfg.training.batch_size,
            shuffle=True,
        )
        va_loader = DataLoader(
            TensorDataset(v_va, p_va / self.p_scale, rtm_va, sig_va / self.p_scale),
            batch_size=self.cfg.training.batch_size,
            shuffle=False,
        )

        opt = torch.optim.AdamW(
            self.cinn.parameters(),
            lr=self.cfg.training.cinn_lr,
            weight_decay=self.cfg.training.weight_decay,
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=max(1, self.cfg.training.cinn_epochs)
        )

        history: List[Dict[str, float]] = []
        for epoch in range(self.cfg.training.cinn_epochs):
            self.cinn.train()
            tr_nll = 0.0
            n_b = 0
            for v_b, p_b, r_b, s_b in tr_loader:
                v_b, p_b, r_b, s_b = (
                    v_b.to(self.device),
                    p_b.to(self.device),
                    r_b.to(self.device),
                    s_b.to(self.device),
                )
                # Exact NLL per dimension (bits/nats per pixel)
                loss = -self.cinn.log_prob(v_b, p_b, r_b, s_b).mean() / self.cinn.dim
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.cinn.parameters(), self.cfg.training.grad_clip)
                opt.step()
                tr_nll += float(loss.item())
                n_b += 1

            sched.step()

            self.cinn.eval()
            va_nll = 0.0
            n_vb = 0
            with torch.no_grad():
                for v_b, p_b, r_b, s_b in va_loader:
                    v_b, p_b, r_b, s_b = (
                        v_b.to(self.device),
                        p_b.to(self.device),
                        r_b.to(self.device),
                        s_b.to(self.device),
                    )
                    va_nll += float((-self.cinn.log_prob(v_b, p_b, r_b, s_b).mean() / self.cinn.dim).item())
                    n_vb += 1

            row = {
                "epoch": epoch + 1,
                "train_nll": tr_nll / max(1, n_b),
                "val_nll": va_nll / max(1, n_vb),
            }
            history.append(row)
            if (epoch + 1) % 5 == 0 or epoch == 0 or (epoch + 1) == self.cfg.training.cinn_epochs:
                print(
                    f"  [Track 1 cINN Epoch {epoch + 1:02d}/{self.cfg.training.cinn_epochs}] "
                    f"train_nll={row['train_nll']:.4f} val_nll={row['val_nll']:.4f}",
                    flush=True,
                )
        return history

    def train_track2_cfm(
        self, train_data: Tuple[torch.Tensor, ...], val_data: Tuple[torch.Tensor, ...]
    ) -> List[Dict[str, float]]:
        """Train Track 2 (ConditionalFlowMatcher) via Optimal-Transport Flow Matching loss."""
        v_tr, p_tr, rtm_tr, sig_tr = train_data
        v_va, p_va, rtm_va, sig_va = val_data

        tr_loader = DataLoader(
            TensorDataset(v_tr, p_tr / self.p_scale, rtm_tr, sig_tr / self.p_scale),
            batch_size=self.cfg.training.batch_size,
            shuffle=True,
        )
        va_loader = DataLoader(
            TensorDataset(v_va, p_va / self.p_scale, rtm_va, sig_va / self.p_scale),
            batch_size=self.cfg.training.batch_size,
            shuffle=False,
        )

        opt = torch.optim.AdamW(
            self.cfm.parameters(),
            lr=self.cfg.training.cfm_lr,
            weight_decay=self.cfg.training.weight_decay,
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=max(1, self.cfg.training.cfm_epochs)
        )

        history: List[Dict[str, float]] = []
        for epoch in range(self.cfg.training.cfm_epochs):
            self.cfm.train()
            tr_loss = 0.0
            n_b = 0
            for v_b, p_b, r_b, s_b in tr_loader:
                v_b, p_b, r_b, s_b = (
                    v_b.to(self.device),
                    p_b.to(self.device),
                    r_b.to(self.device),
                    s_b.to(self.device),
                )
                loss = self.cfm.cfm_loss(v_b, p_b, r_b, s_b)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.cfm.parameters(), self.cfg.training.grad_clip)
                opt.step()
                tr_loss += float(loss.item())
                n_b += 1

            sched.step()

            self.cfm.eval()
            va_loss = 0.0
            n_vb = 0
            with torch.no_grad():
                for v_b, p_b, r_b, s_b in va_loader:
                    v_b, p_b, r_b, s_b = (
                        v_b.to(self.device),
                        p_b.to(self.device),
                        r_b.to(self.device),
                        s_b.to(self.device),
                    )
                    va_loss += float(self.cfm.cfm_loss(v_b, p_b, r_b, s_b).item())
                    n_vb += 1

            row = {
                "epoch": epoch + 1,
                "train_cfm": tr_loss / max(1, n_b),
                "val_cfm": va_loss / max(1, n_vb),
            }
            history.append(row)
            if (epoch + 1) % 5 == 0 or epoch == 0 or (epoch + 1) == self.cfg.training.cfm_epochs:
                print(
                    f"  [Track 2 CFM  Epoch {epoch + 1:02d}/{self.cfg.training.cfm_epochs}] "
                    f"train_cfm={row['train_cfm']:.4f} val_cfm={row['val_cfm']:.4f}",
                    flush=True,
                )
        return history
