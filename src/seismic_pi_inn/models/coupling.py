"""Exact invertible building blocks: BoundedLogit, ActNorm, Cayley 1x1 Conv, Haar, Affine & RQ-NSF."""

import math
from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class BoundedLogitBijection(nn.Module):
    """Smooth exact bijection between physical velocity c in (c_min, c_max) and R.

    Forward:  u = (c - c_min) / (c_max - c_min),  y = logit(u) / scale
    Inverse:  u = sigmoid(scale * y),             c = c_min + (c_max - c_min) * u
    Eliminates dead gradients from hard torch.clamp and yields exact analytical log|det J|.
    """

    def __init__(self, c_min: float, c_max: float, scale: float = 1.0, eps: float = 1e-4) -> None:
        super().__init__()
        self.c_min = float(c_min)
        self.c_max = float(c_max)
        self.span = self.c_max - self.c_min
        self.scale = float(scale)
        self.eps = float(eps)

    def forward(self, c: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Map physical velocity c [B, ...] -> unconstrained y [B, ...], returning log|det dy/dc|."""
        u = ((c - self.c_min) / self.span).clamp(self.eps, 1.0 - self.eps)
        y = (torch.log(u) - torch.log1p(-u)) / self.scale
        log_det = (-math.log(self.span * self.scale) - torch.log(u) - torch.log1p(-u)).flatten(1).sum(dim=1)
        return y, log_det

    def inverse(self, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Map unconstrained y [B, ...] -> physical velocity c [B, ...], returning log|det dc/dy|."""
        sy = self.scale * y
        u = torch.sigmoid(sy).clamp(self.eps, 1.0 - self.eps)
        c = self.c_min + self.span * u
        log_det = (math.log(self.span * self.scale) + torch.log(u) + torch.log1p(-u)).flatten(1).sum(dim=1)
        return c, log_det


class ActNorm2d(nn.Module):
    """Invertible channel-wise affine normalization (Glow, Kingma & Dhariwal 2018)."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.channels = channels
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.log_scale = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.register_buffer("initialized", torch.tensor(0, dtype=torch.uint8))

    def _initialize(self, x: torch.Tensor) -> None:
        with torch.no_grad():
            mean = x.mean(dim=(0, 2, 3), keepdim=True)
            std = x.std(dim=(0, 2, 3), keepdim=True).clamp(min=1e-4)
            self.bias.copy_(-mean)
            self.log_scale.copy_(-torch.log(std))
            self.initialized.fill_(1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.training and self.initialized.item() == 0:
            self._initialize(x)
        b, _, h, w = x.shape
        y = (x + self.bias) * torch.exp(self.log_scale)
        log_det = (h * w * self.log_scale.sum()).expand(b)
        return y, log_det

    def inverse(self, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        b, _, h, w = y.shape
        x = y * torch.exp(-self.log_scale) - self.bias
        log_det = (-h * w * self.log_scale.sum()).expand(b)
        return x, log_det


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
        h = 0.5 * torch.tensor(
            [
                [[1.0, 1.0], [1.0, 1.0]],
                [[1.0, 1.0], [-1.0, -1.0]],
                [[1.0, -1.0], [1.0, -1.0]],
                [[1.0, -1.0], [-1.0, 1.0]],
            ],
            dtype=torch.float32,
        )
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


def _unconstrained_rqs(
    inputs: torch.Tensor,
    unnorm_widths: torch.Tensor,
    unnorm_heights: torch.Tensor,
    unnorm_derivatives: torch.Tensor,
    inverse: bool = False,
    tail_bound: float = 5.0,
    min_bin_width: float = 1e-3,
    min_bin_height: float = 1e-3,
    min_derivative: float = 1e-3,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact Rational Quadratic Spline (Durkan et al., NeurIPS 2019) with linear identity tails."""
    inside = (inputs >= -tail_bound) & (inputs <= tail_bound)
    outputs = inputs.clone()
    logabsdet = torch.zeros_like(inputs)

    if not inside.any():
        return outputs, logabsdet

    x = inputs[inside]
    w_raw = unnorm_widths[inside]
    h_raw = unnorm_heights[inside]
    d_raw = unnorm_derivatives[inside]

    num_bins = w_raw.shape[-1]
    widths = F.softmax(w_raw, dim=-1)
    widths = min_bin_width + (1.0 - min_bin_width * num_bins) * widths
    cumwidths = torch.cumsum(widths, dim=-1)
    cumwidths = F.pad(cumwidths, (1, 0), value=0.0)
    cumwidths = 2.0 * tail_bound * cumwidths - tail_bound
    cumwidths[..., 0] = -tail_bound
    cumwidths[..., -1] = tail_bound
    widths = cumwidths[..., 1:] - cumwidths[..., :-1]

    heights = F.softmax(h_raw, dim=-1)
    heights = min_bin_height + (1.0 - min_bin_height * num_bins) * heights
    cumheights = torch.cumsum(heights, dim=-1)
    cumheights = F.pad(cumheights, (1, 0), value=0.0)
    cumheights = 2.0 * tail_bound * cumheights - tail_bound
    cumheights[..., 0] = -tail_bound
    cumheights[..., -1] = tail_bound
    heights = cumheights[..., 1:] - cumheights[..., :-1]

    # Boundary derivatives fixed to 1.0 for C^1 continuity with linear identity tails
    deriv_const = math.log(math.exp(1.0 - min_derivative) - 1.0)
    derivatives = min_derivative + F.softplus(d_raw + deriv_const)
    derivatives = F.pad(derivatives, (1, 1), value=1.0)

    if inverse:
        bin_idx = torch.searchsorted(cumheights.contiguous(), x.unsqueeze(-1).contiguous(), right=True) - 1
    else:
        bin_idx = torch.searchsorted(cumwidths.contiguous(), x.unsqueeze(-1).contiguous(), right=True) - 1
    bin_idx = bin_idx.clamp(0, num_bins - 1)

    in_cumw = cumwidths.gather(-1, bin_idx).squeeze(-1)
    in_w = widths.gather(-1, bin_idx).squeeze(-1)
    in_cumh = cumheights.gather(-1, bin_idx).squeeze(-1)
    in_h = heights.gather(-1, bin_idx).squeeze(-1)
    delta = in_h / in_w

    in_d = derivatives.gather(-1, bin_idx).squeeze(-1)
    in_d_plus1 = derivatives.gather(-1, bin_idx + 1).squeeze(-1)

    if inverse:
        a = (x - in_cumh) * (in_d + in_d_plus1 - 2.0 * delta) + in_h * (delta - in_d)
        b = in_h * in_d - (x - in_cumh) * (in_d + in_d_plus1 - 2.0 * delta)
        c = -delta * (x - in_cumh)
        disc = (b * b - 4.0 * a * c).clamp(min=0.0)
        root = (2.0 * c) / (-b - torch.sqrt(disc) - 1e-12)
        root = root.clamp(0.0, 1.0)
        out_in = root * in_w + in_cumw

        theta_1m = root * (1.0 - root)
        denom = delta + (in_d + in_d_plus1 - 2.0 * delta) * theta_1m
        num = (delta ** 2) * (
            in_d_plus1 * (root ** 2) + 2.0 * delta * theta_1m + in_d * ((1.0 - root) ** 2)
        )
        lad_in = -(torch.log(num.clamp(min=1e-12)) - 2.0 * torch.log(denom.clamp(min=1e-12)))
    else:
        theta = ((x - in_cumw) / in_w).clamp(0.0, 1.0)
        theta_1m = theta * (1.0 - theta)
        num = in_h * (delta * (theta ** 2) + in_d * theta_1m)
        denom = delta + (in_d + in_d_plus1 - 2.0 * delta) * theta_1m
        out_in = in_cumh + num / denom

        deriv_num = (delta ** 2) * (
            in_d_plus1 * (theta ** 2) + 2.0 * delta * theta_1m + in_d * ((1.0 - theta) ** 2)
        )
        lad_in = torch.log(deriv_num.clamp(min=1e-12)) - 2.0 * torch.log(denom.clamp(min=1e-12))

    outputs[inside] = out_in
    logabsdet[inside] = lad_in
    return outputs, logabsdet


class RationalQuadraticSplineCoupling2d(nn.Module):
    """Conditional Rational Quadratic Neural Spline Flow (RQ-NSF) coupling block on 2D maps.

    Conditioned on both global waveform embedding `cond` and spatial RTM feature map `spatial_cond`.
    """

    def __init__(
        self,
        channels: int,
        cond_dim: int,
        spatial_cond_channels: int = 16,
        hidden_channels: int = 32,
        num_bins: int = 8,
        tail_bound: float = 5.0,
    ) -> None:
        super().__init__()
        if channels < 2:
            raise ValueError(f"Requires channels >= 2, got {channels}.")
        self.c1 = channels // 2
        self.c2 = channels - self.c1
        self.num_bins = num_bins
        self.tail_bound = tail_bound
        self.params_per_ch = 3 * num_bins - 1  # K widths + K heights + (K-1) interior derivatives

        self.cond_proj = nn.Linear(cond_dim, hidden_channels)
        self.in_conv = nn.Conv2d(self.c1 + spatial_cond_channels, hidden_channels, kernel_size=3, padding=1)
        self.mid_conv = nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1)
        self.out_conv = nn.Conv2d(hidden_channels, self.c2 * self.params_per_ch, kernel_size=3, padding=1)
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

    def _spline_params(
        self, x1: torch.Tensor, cond: torch.Tensor, spatial_cond: Optional[torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, _, h, w = x1.shape
        if spatial_cond is not None:
            sp = F.interpolate(spatial_cond, size=(h, w), mode="bilinear", align_corners=False)
            inp = torch.cat([x1, sp], dim=1)
        else:
            inp = x1
        feat = self.in_conv(inp)
        c_feat = self.cond_proj(cond).unsqueeze(-1).unsqueeze(-1)
        feat = F.silu(feat + c_feat)
        feat = F.silu(self.mid_conv(feat))
        raw = self.out_conv(feat)  # [B, c2 * (3K-1), H, W]
        raw = raw.view(b, self.c2, self.params_per_ch, h, w).permute(0, 1, 3, 4, 2)  # [B, c2, H, W, 3K-1]
        k = self.num_bins
        widths = raw[..., :k]
        heights = raw[..., k : 2 * k]
        derivs = raw[..., 2 * k :]
        return widths, heights, derivs

    def forward(
        self, x: torch.Tensor, cond: torch.Tensor, spatial_cond: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x1, x2 = torch.split(x, [self.c1, self.c2], dim=1)
        w, h, d = self._spline_params(x1, cond, spatial_cond)
        y2, lad = _unconstrained_rqs(x2, w, h, d, inverse=False, tail_bound=self.tail_bound)
        y = torch.cat([x1, y2], dim=1)
        return y, lad.flatten(1).sum(dim=1)

    def inverse(
        self, y: torch.Tensor, cond: torch.Tensor, spatial_cond: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        y1, y2 = torch.split(y, [self.c1, self.c2], dim=1)
        w, h, d = self._spline_params(y1, cond, spatial_cond)
        x2, lad = _unconstrained_rqs(y2, w, h, d, inverse=True, tail_bound=self.tail_bound)
        x = torch.cat([y1, x2], dim=1)
        return x, lad.flatten(1).sum(dim=1)


class ConditionalAffineCoupling2d(nn.Module):
    """RealNVP-style conditional affine coupling block (kept for backward compatibility)."""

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
        y = torch.cat([x1, x2 * torch.exp(s) + t], dim=1)
        return y, s.flatten(1).sum(dim=1)

    def inverse(self, y: torch.Tensor, cond: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        y1, y2 = torch.split(y, [self.c1, self.c2], dim=1)
        s, t = self._scale_and_shift(y1, cond)
        x = torch.cat([y1, (y2 - t) * torch.exp(-s)], dim=1)
        return x, -s.flatten(1).sum(dim=1)
