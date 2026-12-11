"""Invertible building blocks: conditional affine coupling, orthogonal 1x1 conv, Haar downsample."""

import math
from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class Invertible1x1Conv2d(nn.Module):
    """Exact orthogonal 1x1 convolution via the Cayley transform.

    W = (I + S)^{-1} (I - S) where S = A - A^T is skew-symmetric.
    Guaranteed orthogonal (W^{-1} = W^T, log|det W| = 0).
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.channels = channels
        self.weight_param = nn.Parameter(0.05 * torch.randn(channels, channels))
        self.register_buffer("eye", torch.eye(channels))

    def _orthogonal_matrix(self) -> torch.Tensor:
        skew = self.weight_param - self.weight_param.t()
        return torch.linalg.solve(self.eye + skew, self.eye - skew)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        w = self._orthogonal_matrix()
        y = F.conv2d(x, w.view(self.channels, self.channels, 1, 1))
        log_det = torch.zeros(x.shape[0], device=x.device, dtype=x.dtype)
        return y, log_det

    def inverse(self, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        w_inv = self._orthogonal_matrix().t()
        x = F.conv2d(y, w_inv.view(self.channels, self.channels, 1, 1))
        log_det = torch.zeros(y.shape[0], device=y.device, dtype=y.dtype)
        return x, log_det


class HaarDownsample2d(nn.Module):
    """Exact orthonormal 2D Haar wavelet squeeze: [B, C, H, W] -> [B, 4C, H//2, W//2]."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.channels = channels
        # Orthonormal 2x2 Haar filters
        h = 0.5 * torch.tensor(
            [
                [[1.0, 1.0], [1.0, 1.0]],
                [[1.0, 1.0], [-1.0, -1.0]],
                [[1.0, -1.0], [1.0, -1.0]],
                [[1.0, -1.0], [-1.0, 1.0]],
            ],
            dtype=torch.float32,
        )  # [4, 2, 2]
        # Repeat for each channel as grouped conv: [4*C, 1, 2, 2]
        weight = h.unsqueeze(1).repeat(channels, 1, 1, 1)
        self.register_buffer("weight", weight)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        b, c, h, w = x.shape
        if h % 2 != 0 or w % 2 != 0:
            raise ValueError(f"HaarDownsample2d requires even H, W; got ({h}, {w}).")
        y = F.conv2d(x, self.weight, stride=2, groups=c)
        log_det = torch.zeros(b, device=x.device, dtype=x.dtype)
        return y, log_det

    def inverse(self, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        b, c4, _, _ = y.shape
        c = c4 // 4
        x = F.conv_transpose2d(y, self.weight, stride=2, groups=c)
        log_det = torch.zeros(b, device=y.device, dtype=y.dtype)
        return x, log_det


class ConditionalAffineCoupling2d(nn.Module):
    """RealNVP-style conditional affine coupling block on 2D feature maps.

    Splits channels into (x1, x2):
        y1 = x1
        y2 = x2 * exp(s(x1, c)) + t(x1, c)
    """

    def __init__(
        self,
        channels: int,
        cond_dim: int,
        hidden_channels: int = 32,
        scale_clamp: float = 2.0,
    ) -> None:
        super().__init__()
        if channels < 2:
            raise ValueError(f"ConditionalAffineCoupling2d requires channels >= 2, got {channels}.")
        self.c1 = channels // 2
        self.c2 = channels - self.c1
        self.scale_clamp = scale_clamp

        self.cond_proj = nn.Linear(cond_dim, hidden_channels)
        self.in_conv = nn.Conv2d(self.c1, hidden_channels, kernel_size=3, padding=1)
        self.mid_conv = nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1)
        self.out_conv = nn.Conv2d(hidden_channels, 2 * self.c2, kernel_size=3, padding=1)

        # Initialize output conv near zero so coupling starts near identity
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

    def _scale_and_shift(self, x1: torch.Tensor, cond: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.in_conv(x1)
        c_feat = self.cond_proj(cond).unsqueeze(-1).unsqueeze(-1)
        h = F.silu(h + c_feat)
        h = F.silu(self.mid_conv(h))
        st = self.out_conv(h)
        raw_s, t = torch.split(st, [self.c2, self.c2], dim=1)
        s = self.scale_clamp * torch.tanh(raw_s / math.sqrt(max(1.0, self.scale_clamp)))
        return s, t

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x1, x2 = torch.split(x, [self.c1, self.c2], dim=1)
        s, t = self._scale_and_shift(x1, cond)
        y1 = x1
        y2 = x2 * torch.exp(s) + t
        y = torch.cat([y1, y2], dim=1)
        log_det = s.flatten(1).sum(dim=1)
        return y, log_det

    def inverse(self, y: torch.Tensor, cond: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        y1, y2 = torch.split(y, [self.c1, self.c2], dim=1)
        s, t = self._scale_and_shift(y1, cond)
        x1 = y1
        x2 = (y2 - t) * torch.exp(-s)
        x = torch.cat([x1, x2], dim=1)
        log_det = -s.flatten(1).sum(dim=1)
        return x, log_det
