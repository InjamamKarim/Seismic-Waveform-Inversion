"""Track 2: Adjoint-Guided Conditional Flow Matching (OT-CFM) for Seismic Waveform Inversion."""

import math
from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from seismic_pi_inn.config import ModelConfig, PhysicsConfig
from seismic_pi_inn.losses.physics_losses import (
    l2_waveform_misfit,
    wasserstein1d_waveform_misfit,
)
from seismic_pi_inn.models.conditioning import PhysicsAlignedConditioner
from seismic_pi_inn.models.coupling import BoundedLogitBijection


class _SinusoidalTimeEmb(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device) / max(1, half - 1))
        args = t.unsqueeze(-1) * freqs.unsqueeze(0)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class _AdaGNResBlock(nn.Module):
    """2D Residual block with Adaptive GroupNorm conditioned on (time + global_cond)."""

    def __init__(self, in_ch: int, out_ch: int, emb_dim: int) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(min(8, in_ch), in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.emb_proj = nn.Linear(emb_dim, 2 * out_ch)
        self.norm2 = nn.GroupNorm(min(8, out_ch), out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.emb_proj(F.silu(emb)).unsqueeze(-1).unsqueeze(-1).chunk(2, dim=1)
        h = self.norm2(h) * (1.0 + scale) + shift
        h = self.conv2(F.silu(h))
        return h + self.skip(x)


class ConditionalVelocityUNet(nn.Module):
    """2D UNet predicting the flow velocity field v_theta(x_t, t | cond, rtm)."""

    def __init__(
        self,
        cond_dim: int,
        spatial_cond_channels: int = 16,
        base_channels: int = 32,
        time_dim: int = 64,
    ) -> None:
        super().__init__()
        self.time_emb = nn.Sequential(
            _SinusoidalTimeEmb(time_dim),
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )
        emb_dim = time_dim + cond_dim
        c = base_channels

        self.in_conv = nn.Conv2d(1 + spatial_cond_channels, c, kernel_size=3, padding=1)
        # Encoder
        self.down1 = _AdaGNResBlock(c, c, emb_dim)
        self.pool1 = nn.Conv2d(c, c * 2, kernel_size=3, stride=2, padding=1)
        self.down2 = _AdaGNResBlock(c * 2, c * 2, emb_dim)
        self.pool2 = nn.Conv2d(c * 2, c * 4, kernel_size=3, stride=2, padding=1)
        # Bottleneck
        self.mid1 = _AdaGNResBlock(c * 4, c * 4, emb_dim)
        self.mid2 = _AdaGNResBlock(c * 4, c * 4, emb_dim)
        # Decoder
        self.up2 = nn.ConvTranspose2d(c * 4, c * 2, kernel_size=2, stride=2)
        self.dec2 = _AdaGNResBlock(c * 4, c * 2, emb_dim)
        self.up1 = nn.ConvTranspose2d(c * 2, c, kernel_size=2, stride=2)
        self.dec1 = _AdaGNResBlock(c * 2, c, emb_dim)

        self.out_norm = nn.GroupNorm(min(8, c), c)
        self.out_conv = nn.Conv2d(c, 1, kernel_size=3, padding=1)

    def forward(
        self, x_t: torch.Tensor, t: torch.Tensor, global_cond: torch.Tensor, spatial_cond: torch.Tensor
    ) -> torch.Tensor:
        emb = torch.cat([self.time_emb(t), global_cond], dim=1)
        h0 = self.in_conv(torch.cat([x_t, spatial_cond], dim=1))
        d1 = self.down1(h0, emb)
        d2 = self.down2(self.pool1(d1), emb)
        m = self.mid2(self.mid1(self.pool2(d2), emb), emb)
        u2 = self.dec2(torch.cat([self.up2(m), d2], dim=1), emb)
        u1 = self.dec1(torch.cat([self.up1(u2), d1], dim=1), emb)
        return self.out_conv(F.silu(self.out_norm(u1)))


class ConditionalFlowMatcher(nn.Module):
    """Track 2: Optimal-Transport Conditional Flow Matching (OT-CFM) + Adjoint Physics Guidance.

    Operates in smooth BoundedLogit space so physical bounds c in (c_min, c_max) are respected
    automatically without hard clamping. Supports:
      1. Fast amortized ODE posterior sampling (Heun's method)
      2. Adjoint-Guided Physics Sampling using exact differentiable FDTD gradients with either
         1D Optimal Transport (W_2^2, cycle-skipping resistant) or Gaussian L2 misfit.
    """

    def __init__(self, phys_cfg: PhysicsConfig, model_cfg: ModelConfig) -> None:
        super().__init__()
        self.nz = phys_cfg.nz
        self.nx = phys_cfg.nx
        self.ode_steps = model_cfg.cfm_ode_steps

        self.conditioner = PhysicsAlignedConditioner(
            n_shots=phys_cfg.n_shots,
            cond_dim=model_cfg.cond_dim,
            spatial_channels=16,
            use_rtm=model_cfg.use_rtm,
        )
        # Scale=1.5 keeps logit-transformed velocities near O(1) variance
        self.bijection = BoundedLogitBijection(phys_cfg.c_min, phys_cfg.c_max, scale=1.5)
        self.velocity_net = ConditionalVelocityUNet(
            cond_dim=model_cfg.cond_dim,
            spatial_cond_channels=16,
            base_channels=model_cfg.cfm_base_channels,
            time_dim=model_cfg.cfm_time_dim,
        )

    def cfm_loss(
        self, velocity: torch.Tensor, p_obs: torch.Tensor, rtm: torch.Tensor, noise_std: torch.Tensor
    ) -> torch.Tensor:
        """Compute OT-CFM training objective E_{t, x_0}[ ||v_theta(x_t, t | c) - (x_1 - x_0)||_2^2 ]."""
        if velocity.dim() == 4:
            velocity = velocity.squeeze(1)
        b = velocity.shape[0]
        device = velocity.device

        x1, _ = self.bijection(velocity)
        x1 = x1.unsqueeze(1)  # [B, 1, nz, nx]
        x0 = torch.randn_like(x1)
        t = torch.rand(b, device=device)
        t_view = t.view(b, 1, 1, 1)

        x_t = (1.0 - t_view) * x0 + t_view * x1
        target_v = x1 - x0

        g_cond, s_cond = self.conditioner(p_obs, rtm, noise_std)
        pred_v = self.velocity_net(x_t, t, g_cond, s_cond)
        return F.mse_loss(pred_v, target_v)

    @torch.no_grad()
    def sample(
        self,
        p_obs: torch.Tensor,
        rtm: torch.Tensor,
        noise_std: torch.Tensor,
        n_samples: int = 32,
        n_steps: int = None,
    ) -> torch.Tensor:
        """Amortized posterior sampling via Heun (RK2) ODE integration: returns [B, N, nz, nx]."""
        if n_steps is None:
            n_steps = self.ode_steps
        b = p_obs.shape[0]
        device = p_obs.device

        g_cond, s_cond = self.conditioner(p_obs, rtm, noise_std)
        g_rep = g_cond.unsqueeze(1).expand(b, n_samples, -1).reshape(b * n_samples, -1)
        s_rep = s_cond.unsqueeze(1).expand(b, n_samples, -1, -1, -1).reshape(
            b * n_samples, s_cond.shape[1], s_cond.shape[2], s_cond.shape[3]
        )

        x = torch.randn(b * n_samples, 1, self.nz, self.nx, device=device)
        dt = 1.0 / n_steps
        for step in range(n_steps):
            t0 = torch.full((b * n_samples,), step * dt, device=device)
            v0 = self.velocity_net(x, t0, g_rep, s_rep)
            x_euler = x + dt * v0
            if step < n_steps - 1:
                t1 = torch.full((b * n_samples,), (step + 1) * dt, device=device)
                v1 = self.velocity_net(x_euler, t1, g_rep, s_rep)
                x = x + 0.5 * dt * (v0 + v1)
            else:
                x = x_euler

        vel, _ = self.bijection.inverse(x.squeeze(1))
        return vel.view(b, n_samples, self.nz, self.nx)

    def sample_adjoint_guided(
        self,
        p_obs: torch.Tensor,
        rtm: torch.Tensor,
        noise_std: torch.Tensor,
        wave_solver,
        n_samples: int = 16,
        n_steps: int = 10,
        guidance_scale: float = 0.4,
        misfit_type: str = "w2",
    ) -> torch.Tensor:
        """Adjoint-Guided Physics Flow Matching (DPS/PiGDM-style guidance with exact FDTD).

        At each ODE step, estimates the clean endpoint x1_hat = x_t + (1 - t) * v_theta(x_t, t),
        simulates exact FDTD waveforms p_hat = F(c_hat), and backpropagates the exact physics
        adjoint gradient d L_misfit(p_obs, p_hat) / d x_t to steer samples onto the physics manifold.
        """
        b = p_obs.shape[0]
        device = p_obs.device

        with torch.no_grad():
            g_cond, s_cond = self.conditioner(p_obs, rtm, noise_std)
            g_rep = g_cond.unsqueeze(1).expand(b, n_samples, -1).reshape(b * n_samples, -1)
            s_rep = s_cond.unsqueeze(1).expand(b, n_samples, -1, -1, -1).reshape(
                b * n_samples, s_cond.shape[1], s_cond.shape[2], s_cond.shape[3]
            )
            p_target = p_obs.unsqueeze(1).expand(b, n_samples, -1, -1, -1).reshape(
                b * n_samples, p_obs.shape[1], p_obs.shape[2], p_obs.shape[3]
            )

        x = torch.randn(b * n_samples, 1, self.nz, self.nx, device=device)
        dt = 1.0 / n_steps

        for step in range(n_steps):
            t_val = step * dt
            t_vec = torch.full((b * n_samples,), t_val, device=device)

            with torch.no_grad():
                v_pred = self.velocity_net(x, t_vec, g_rep, s_rep)

            # Apply exact FDTD adjoint guidance in the second half of the trajectory (t >= 0.3)
            if guidance_scale > 0.0 and t_val >= 0.3:
                x1_est = (x + (1.0 - t_val) * v_pred).detach().requires_grad_(True)
                c_est, _ = self.bijection.inverse(x1_est.squeeze(1))
                p_sim = wave_solver(c_est, use_checkpoint=True)
                if misfit_type == "w2":
                    misfit = wasserstein1d_waveform_misfit(p_target, p_sim)
                else:
                    misfit = l2_waveform_misfit(p_target, p_sim)
                grad = torch.autograd.grad(misfit, x1_est)[0]
                # Normalize gradient per sample for stable step size across SNR & misfit scales
                g_norm = grad.flatten(1).norm(dim=1, keepdim=True).clamp(min=1e-6).view(-1, 1, 1, 1)
                step_dir = grad / g_norm
                x = (x + dt * v_pred - (guidance_scale * dt * t_val) * step_dir).detach()
            else:
                x = (x + dt * v_pred).detach()

        with torch.no_grad():
            vel, _ = self.bijection.inverse(x.squeeze(1))
        return vel.view(b, n_samples, self.nz, self.nx)
