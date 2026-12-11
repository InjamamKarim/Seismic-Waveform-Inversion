"""Multi-scale iUNet-style conditional invertible neural network backbone."""

from typing import Tuple
import torch
import torch.nn as nn

from seismic_pi_inn.config import KLEConfig, ModelConfig
from seismic_pi_inn.models.coupling import (
    ConditionalAffineCoupling2d,
    HaarDownsample2d,
    Invertible1x1Conv2d,
)


class ConditionalIUNet(nn.Module):
    """Multi-scale conditional invertible U-Net mapping kappa <-> (lambda_u, z).

    Architecture:
      Input: kappa [B, d_f] -> reshape [B, C0, H0, W0]
      For each level l in 0..L-1:
        blocks_per_level x (Invertible1x1Conv2d + ConditionalAffineCoupling2d)
        HaarDownsample2d (for l < L-1)
      Final Invertible1x1Conv2d -> flatten [B, d_f] -> split (lambda_u [d_u], z [d_z])
    """

    def __init__(self, kle_cfg: KLEConfig, model_cfg: ModelConfig) -> None:
        super().__init__()
        self.d_f = kle_cfg.d_f
        self.d_z = model_cfg.d_z
        self.d_u = self.d_f - self.d_z
        if self.d_u <= 0:
            raise ValueError(f"d_z ({self.d_z}) must be strictly less than d_f ({self.d_f}).")

        c0 = model_cfg.init_channels
        h0 = model_cfg.init_height
        w0 = model_cfg.init_width
        if c0 * h0 * w0 != self.d_f:
            raise ValueError(
                f"init_channels * init_height * init_width ({c0}*{h0}*{w0}={c0*h0*w0}) "
                f"must equal d_f ({self.d_f})."
            )
        self.init_shape = (c0, h0, w0)

        self.levels = nn.ModuleList()
        self.downsamples = nn.ModuleList()

        curr_c = c0
        for lvl in range(model_cfg.num_levels):
            blocks = nn.ModuleList()
            for _ in range(model_cfg.blocks_per_level):
                blocks.append(
                    nn.ModuleDict(
                        {
                            "mix": Invertible1x1Conv2d(curr_c),
                            "coupling": ConditionalAffineCoupling2d(
                                channels=curr_c,
                                cond_dim=model_cfg.cond_dim,
                                hidden_channels=model_cfg.hidden_channels,
                            ),
                        }
                    )
                )
            self.levels.append(blocks)
            if lvl < model_cfg.num_levels - 1:
                self.downsamples.append(HaarDownsample2d(curr_c))
                curr_c *= 4

        self.final_mix = Invertible1x1Conv2d(curr_c)

    def forward(
        self, kappa: torch.Tensor, cond: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass: kappa [B, d_f] -> (lambda_u [B, d_u], z [B, d_z], log_det [B])."""
        b = kappa.shape[0]
        c0, h0, w0 = self.init_shape
        x = kappa.view(b, c0, h0, w0)
        total_log_det = torch.zeros(b, device=kappa.device, dtype=kappa.dtype)

        for lvl, blocks in enumerate(self.levels):
            for blk in blocks:
                x, ld1 = blk["mix"](x)
                x, ld2 = blk["coupling"](x, cond)
                total_log_det = total_log_det + ld1 + ld2
            if lvl < len(self.downsamples):
                x, ld_down = self.downsamples[lvl](x)
                total_log_det = total_log_det + ld_down

        x, ld_fin = self.final_mix(x)
        total_log_det = total_log_det + ld_fin

        flat = x.reshape(b, self.d_f)
        lambda_u = flat[:, : self.d_u]
        z = flat[:, self.d_u :]
        return lambda_u, z, total_log_det

    def inverse(
        self, lambda_u: torch.Tensor, z: torch.Tensor, cond: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact analytical inverse: (lambda_u, z) | cond -> (kappa [B, d_f], log_det [B])."""
        b = lambda_u.shape[0]
        flat = torch.cat([lambda_u, z], dim=1)
        # Compute final spatial shape
        num_down = len(self.downsamples)
        c_fin = self.init_shape[0] * (4 ** num_down)
        h_fin = self.init_shape[1] // (2 ** num_down)
        w_fin = self.init_shape[2] // (2 ** num_down)
        x = flat.view(b, c_fin, h_fin, w_fin)

        total_log_det = torch.zeros(b, device=lambda_u.device, dtype=lambda_u.dtype)
        x, ld_fin = self.final_mix.inverse(x)
        total_log_det = total_log_det + ld_fin

        for lvl in reversed(range(len(self.levels))):
            if lvl < len(self.downsamples):
                x, ld_up = self.downsamples[lvl].inverse(x)
                total_log_det = total_log_det + ld_up
            blocks = self.levels[lvl]
            for blk in reversed(blocks):
                x, ld2 = blk["coupling"].inverse(x, cond)
                x, ld1 = blk["mix"].inverse(x)
                total_log_det = total_log_det + ld1 + ld2

        kappa = x.reshape(b, self.d_f)
        return kappa, total_log_det
