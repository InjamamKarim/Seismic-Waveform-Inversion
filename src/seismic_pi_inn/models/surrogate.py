"""Differentiable forward surrogates: FNO velocity->waveform surrogate and lambda_u->(p, u) decoder."""

from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from seismic_pi_inn.config import ModelConfig, PhysicsConfig


class SpectralConv2d(nn.Module):
    """2D Fourier layer for the Fourier Neural Operator (FNO)."""

    def __init__(self, in_channels: int, out_channels: int, modes1: int, modes2: int) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1
        self.modes2 = modes2

        scale = 1.0 / (in_channels * out_channels)
        self.weights1 = nn.Parameter(
            scale * torch.randn(in_channels, out_channels, modes1, modes2, dtype=torch.cfloat)
        )
        self.weights2 = nn.Parameter(
            scale * torch.randn(in_channels, out_channels, modes1, modes2, dtype=torch.cfloat)
        )

    @staticmethod
    def _compl_mul2d(inp: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        return torch.einsum("bixy,ioxy->boxy", inp, weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        x_ft = torch.fft.rfft2(x, norm="ortho")
        out_ft = torch.zeros(
            b, self.out_channels, h, w // 2 + 1, dtype=torch.cfloat, device=x.device
        )
        m1 = min(self.modes1, h // 2)
        m2 = min(self.modes2, w // 2 + 1)
        out_ft[:, :, :m1, :m2] = self._compl_mul2d(x_ft[:, :, :m1, :m2], self.weights1[:, :, :m1, :m2])
        out_ft[:, :, -m1:, :m2] = self._compl_mul2d(x_ft[:, :, -m1:, :m2], self.weights2[:, :, :m1, :m2])
        return torch.fft.irfft2(out_ft, s=(h, w), norm="ortho")


class FNOForwardSurrogate(nn.Module):
    """2D Fourier Neural Operator surrogate: velocity f(z, x) -> predicted seismograms p(x_r, t)."""

    def __init__(self, phys_cfg: PhysicsConfig, model_cfg: ModelConfig) -> None:
        super().__init__()
        self.phys_cfg = phys_cfg
        w = model_cfg.fno_width
        m = model_cfg.fno_modes

        # Input channels: normalized velocity + 2 spatial coordinate grids (z, x)
        self.lift = nn.Conv2d(3, w, kernel_size=1)
        self.spec1 = SpectralConv2d(w, w, m, m)
        self.conv1 = nn.Conv2d(w, w, kernel_size=1)
        self.spec2 = SpectralConv2d(w, w, m, m)
        self.conv2 = nn.Conv2d(w, w, kernel_size=1)
        self.spec3 = SpectralConv2d(w, w, m, m)
        self.conv3 = nn.Conv2d(w, w, kernel_size=1)

        # Decode spatial FNO features to receiver waveforms [B, n_receivers, nt]
        self.head = nn.Sequential(
            nn.Conv2d(w, w, kernel_size=3, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((4, phys_cfg.n_receivers)),
        )
        self.time_decoder = nn.Sequential(
            nn.Linear(4 * w, 128),
            nn.GELU(),
            nn.Linear(128, phys_cfg.nt),
        )

        # Precompute normalized coordinate grid
        z = torch.linspace(-1.0, 1.0, phys_cfg.nz)
        x = torch.linspace(-1.0, 1.0, phys_cfg.nx)
        zz, xx = torch.meshgrid(z, x, indexing="ij")
        grid = torch.stack([zz, xx], dim=0).unsqueeze(0)  # [1, 2, nz, nx]
        self.register_buffer("grid", grid)

    def forward(self, velocity: torch.Tensor) -> torch.Tensor:
        """Predict normalized seismograms [B, n_receivers, nt] from velocity [B, nz, nx]."""
        if velocity.dim() == 4:
            velocity = velocity.squeeze(1)
        b = velocity.shape[0]
        v_mid = 0.5 * (self.phys_cfg.c_min + self.phys_cfg.c_max)
        v_half = 0.5 * (self.phys_cfg.c_max - self.phys_cfg.c_min)
        v_norm = ((velocity - v_mid) / v_half).unsqueeze(1)

        grid = self.grid.expand(b, -1, -1, -1)
        x = torch.cat([v_norm, grid], dim=1)
        x = self.lift(x)
        x = F.gelu(self.spec1(x) + self.conv1(x))
        x = F.gelu(self.spec2(x) + self.conv2(x))
        x = F.gelu(self.spec3(x) + self.conv3(x))

        # Pool to [B, w, 4, n_receivers] -> [B, n_receivers, 4*w]
        feat = self.head(x).permute(0, 3, 1, 2).reshape(b, self.phys_cfg.n_receivers, -1)
        return self.time_decoder(feat)


class WavefieldSurrogate(nn.Module):
    """Differentiable solution-latent decoder S(lambda_u) -> (p_hat, u_hat).

    Uses a DeepONet-style trunk-branch factorization for the 2D+t wavefield u(t, z, x)
    and a direct neural decoder for receiver waveforms p(x_r, t).
    """

    def __init__(self, phys_cfg: PhysicsConfig, d_u: int, wavefield_stride: int = 4, trunk_dim: int = 48) -> None:
        super().__init__()
        self.phys_cfg = phys_cfg
        self.nt_sub = phys_cfg.nt // wavefield_stride
        self.nz = phys_cfg.nz
        self.nx = phys_cfg.nx

        # Waveform decoder: lambda_u -> [B, n_receivers, nt]
        self.waveform_net = nn.Sequential(
            nn.Linear(d_u, 256),
            nn.SiLU(),
            nn.Linear(256, 512),
            nn.SiLU(),
            nn.Linear(512, phys_cfg.n_receivers * phys_cfg.nt),
        )

        # DeepONet-style branch net for wavefield u: lambda_u -> [B, trunk_dim]
        self.branch_net = nn.Sequential(
            nn.Linear(d_u, 128),
            nn.SiLU(),
            nn.Linear(128, trunk_dim),
        )
        # Learnable spatial-temporal trunk basis [trunk_dim, nt_sub, nz, nx]
        # Factorized into temporal [trunk_dim, nt_sub] and spatial [trunk_dim, nz, nx] for efficiency
        self.trunk_t = nn.Parameter(0.05 * torch.randn(trunk_dim, self.nt_sub))
        self.trunk_zx = nn.Parameter(0.05 * torch.randn(trunk_dim, self.nz, self.nx))

    def forward(self, lambda_u: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Decode solution latent lambda_u [B, d_u] into (p_hat [B, N_r, N_t], u_hat [B, T_sub, nz, nx])."""
        b = lambda_u.shape[0]
        p_hat = self.waveform_net(lambda_u).view(b, self.phys_cfg.n_receivers, self.phys_cfg.nt)
        coeff = self.branch_net(lambda_u)  # [B, K]
        u_hat = torch.einsum("bk,kt,kzx->btzx", coeff, self.trunk_t, self.trunk_zx)
        return p_hat, u_hat
