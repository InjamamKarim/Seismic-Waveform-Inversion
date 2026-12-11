"""Conditioning network C_phi(p) and waveform latent encoder E_psi(p)."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class _WaveformBackbone(nn.Module):
    """Multi-scale 2D convolutional feature extractor for receiver-time gathers [B, N_r, N_t]."""

    def __init__(self, out_dim: int, base_channels: int = 32) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, base_channels, kernel_size=(3, 5), stride=(1, 2), padding=(1, 2)),
            nn.GroupNorm(4, base_channels),
            nn.SiLU(),
            nn.Conv2d(base_channels, base_channels * 2, kernel_size=(3, 5), stride=(2, 2), padding=(1, 2)),
            nn.GroupNorm(8, base_channels * 2),
            nn.SiLU(),
            nn.Conv2d(base_channels * 2, base_channels * 4, kernel_size=(3, 3), stride=(2, 2), padding=(1, 1)),
            nn.GroupNorm(8, base_channels * 4),
            nn.SiLU(),
            nn.Conv2d(base_channels * 4, base_channels * 4, kernel_size=(3, 3), stride=(1, 2), padding=(1, 1)),
            nn.SiLU(),
        )
        self.proj = nn.Sequential(
            nn.Linear(base_channels * 4 * 2, out_dim * 2),
            nn.SiLU(),
            nn.Linear(out_dim * 2, out_dim),
        )

    def forward(self, waveforms: torch.Tensor) -> torch.Tensor:
        # waveforms: [B, N_r, N_t]
        x = waveforms.unsqueeze(1)
        feat = self.net(x)
        avg_pool = F.adaptive_avg_pool2d(feat, 1).flatten(1)
        max_pool = F.adaptive_max_pool2d(feat, 1).flatten(1)
        return self.proj(torch.cat([avg_pool, max_pool], dim=1))


class ConditioningNetwork(nn.Module):
    """Conditioning network c = C_phi(p) feeding every coupling block."""

    def __init__(self, cond_dim: int) -> None:
        super().__init__()
        self.backbone = _WaveformBackbone(out_dim=cond_dim)

    def forward(self, waveforms: torch.Tensor) -> torch.Tensor:
        return self.backbone(waveforms)


class WaveformEncoder(nn.Module):
    """Encoder E_psi(p) -> lambda_u used during inference and cycle consistency."""

    def __init__(self, d_u: int) -> None:
        super().__init__()
        self.backbone = _WaveformBackbone(out_dim=d_u)

    def forward(self, waveforms: torch.Tensor) -> torch.Tensor:
        return self.backbone(waveforms)
