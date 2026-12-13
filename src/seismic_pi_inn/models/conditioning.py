"""Shared physics-aligned conditioning network fusing multi-shot gathers, RTM images, and noise level."""

from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class PhysicsAlignedConditioner(nn.Module):
    """Shared conditioning backbone for both Track 1 (Spatial cINN) and Track 2 (Flow Matching).

    Fuses:
      1. Multi-shot seismogram gathers p_obs [B, n_shots, n_receivers, nt]
      2. Reverse-Time Migration (RTM) spatial image [B, 1, nz, nx]
      3. Observation noise standard deviation sigma_eta [B]

    Outputs:
      - global_cond: [B, cond_dim] global waveform + noise summary vector
      - spatial_cond: [B, spatial_channels, nz, nx] spatially aligned conditioning feature map
    """

    def __init__(
        self,
        n_shots: int,
        cond_dim: int = 64,
        spatial_channels: int = 16,
        use_rtm: bool = True,
    ) -> None:
        super().__init__()
        self.use_rtm = use_rtm
        self.cond_dim = cond_dim
        self.spatial_channels = spatial_channels

        # 1. Multi-shot seismogram encoder: treats shots as channels [B, n_shots, N_r, N_t]
        self.seis_net = nn.Sequential(
            nn.Conv2d(n_shots, 32, kernel_size=(3, 5), stride=(1, 2), padding=(1, 2)),
            nn.GroupNorm(4, 32),
            nn.SiLU(),
            nn.Conv2d(32, 64, kernel_size=(3, 5), stride=(2, 2), padding=(1, 2)),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv2d(64, 96, kernel_size=(3, 3), stride=(2, 2), padding=(1, 1)),
            nn.GroupNorm(8, 96),
            nn.SiLU(),
            nn.Conv2d(96, 96, kernel_size=(3, 3), stride=(1, 2), padding=(1, 1)),
            nn.SiLU(),
        )

        # 2. Noise level embedding: log(sigma_eta) -> [B, 16]
        self.noise_mlp = nn.Sequential(
            nn.Linear(1, 32),
            nn.SiLU(),
            nn.Linear(32, 16),
        )

        # 3. Spatial RTM encoder: [B, 3, nz, nx] (rtm + z,x coords) -> [B, spatial_channels, nz, nx]
        in_sp = 3 if use_rtm else 2
        self.rtm_net = nn.Sequential(
            nn.Conv2d(in_sp, spatial_channels, kernel_size=3, padding=1),
            nn.GroupNorm(4, spatial_channels),
            nn.SiLU(),
            nn.Conv2d(spatial_channels, spatial_channels, kernel_size=3, padding=1),
            nn.GroupNorm(4, spatial_channels),
            nn.SiLU(),
        )

        # 4. Global fusion MLP
        self.global_proj = nn.Sequential(
            nn.Linear(96 * 2 + 16 + spatial_channels, cond_dim * 2),
            nn.SiLU(),
            nn.Linear(cond_dim * 2, cond_dim),
        )

    def forward(
        self,
        p_obs: torch.Tensor,
        rtm: torch.Tensor,
        noise_std: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute (global_cond [B, cond_dim], spatial_cond [B, C_s, nz, nx])."""
        b, _, nz, nx = rtm.shape
        device = p_obs.device

        # Multi-shot waveform encoding
        s_feat = self.seis_net(p_obs)
        s_avg = F.adaptive_avg_pool2d(s_feat, 1).flatten(1)
        s_max = F.adaptive_max_pool2d(s_feat, 1).flatten(1)

        # Noise embedding
        log_sig = torch.log(noise_std.reshape(b, 1).clamp(min=1e-6))
        n_feat = self.noise_mlp(log_sig)

        # Normalized coordinate grid [B, 2, nz, nx]
        z = torch.linspace(-1.0, 1.0, nz, device=device)
        x = torch.linspace(-1.0, 1.0, nx, device=device)
        zz, xx = torch.meshgrid(z, x, indexing="ij")
        coords = torch.stack([zz, xx], dim=0).unsqueeze(0).expand(b, -1, -1, -1)

        sp_in = torch.cat([rtm, coords], dim=1) if self.use_rtm else coords
        spatial_cond = self.rtm_net(sp_in)
        sp_pool = F.adaptive_avg_pool2d(spatial_cond, 1).flatten(1)

        global_cond = self.global_proj(torch.cat([s_avg, s_max, n_feat, sp_pool], dim=1))
        return global_cond, spatial_cond
