"""Track 1: Full-dimensional Spatial Conditional Normalizing Flow (cINN + RQ-NSF + BoundedLogit)."""

import math
from typing import List, Tuple
import torch
import torch.nn as nn

from seismic_pi_inn.config import ModelConfig, PhysicsConfig
from seismic_pi_inn.models.conditioning import PhysicsAlignedConditioner
from seismic_pi_inn.models.coupling import (
    ActNorm2d,
    BoundedLogitBijection,
    HaarDownsample2d,
    Invertible1x1Conv2d,
    RationalQuadraticSplineCoupling2d,
)


class SpatialConditionalINN(nn.Module):
    """Track 1: Multi-scale 2D Conditional Normalizing Flow directly on velocity fields f(z, x).

    Key mathematical properties:
      - Full-dimensional latent space z in R^{nz * nx} (no rank bottleneck!)
      - Smooth BoundedLogitBijection enforcing c in (c_min, c_max) with exact analytical log|det J|
      - Multi-scale Glow/iUNet architecture: HaarDownsample -> (ActNorm + Cayley 1x1 + RQ-NSF) -> split
      - Exact tractable log_prob(c | p_obs) enabling:
          1. Exact Forward-KL NLL training
          2. Exact Self-Normalized Importance Sampling (SNIS) with Effective Sample Size (ESS)
          3. Exact Test-Time Reverse-KL Variational Adaptation with entropy (-log_det)
    """

    def __init__(self, phys_cfg: PhysicsConfig, model_cfg: ModelConfig) -> None:
        super().__init__()
        self.nz = phys_cfg.nz
        self.nx = phys_cfg.nx
        self.dim = self.nz * self.nx
        self.num_levels = model_cfg.cinn_num_levels

        self.conditioner = PhysicsAlignedConditioner(
            n_shots=phys_cfg.n_shots,
            cond_dim=model_cfg.cond_dim,
            spatial_channels=16,
            use_rtm=model_cfg.use_rtm,
        )
        self.bijection = BoundedLogitBijection(phys_cfg.c_min, phys_cfg.c_max, scale=1.0)

        self.downsamples = nn.ModuleList()
        self.levels = nn.ModuleList()
        self.split_sizes: List[Tuple[int, int, int]] = []

        curr_c = 1
        curr_h, curr_w = self.nz, self.nx
        for lvl in range(self.num_levels):
            self.downsamples.append(HaarDownsample2d(curr_c))
            curr_c *= 4
            curr_h //= 2
            curr_w //= 2

            blocks = nn.ModuleList()
            for _ in range(model_cfg.cinn_blocks_per_level):
                blocks.append(
                    nn.ModuleDict(
                        {
                            "actnorm": ActNorm2d(curr_c),
                            "mix": Invertible1x1Conv2d(curr_c),
                            "coupling": RationalQuadraticSplineCoupling2d(
                                channels=curr_c,
                                cond_dim=model_cfg.cond_dim,
                                spatial_cond_channels=16,
                                hidden_channels=model_cfg.cinn_hidden_channels,
                                num_bins=model_cfg.cinn_num_bins,
                            ),
                        }
                    )
                )
            self.levels.append(blocks)

            # Multi-scale factor-out (Glow): split half the channels into z_l except at the last level
            if lvl < self.num_levels - 1:
                z_c = curr_c // 2
                self.split_sizes.append((z_c, curr_h, curr_w))
                curr_c = curr_c - z_c
            else:
                self.split_sizes.append((curr_c, curr_h, curr_w))

    def encode_condition(
        self, p_obs: torch.Tensor, rtm: torch.Tensor, noise_std: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.conditioner(p_obs, rtm, noise_std)

    def forward_from_cond(
        self, velocity: torch.Tensor, global_cond: torch.Tensor, spatial_cond: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass: velocity [B, nz, nx] -> (z_flat [B, nz*nx], total_log_det [B])."""
        if velocity.dim() == 4:
            velocity = velocity.squeeze(1)
        b = velocity.shape[0]
        x, ld_bij = self.bijection(velocity)
        x = x.unsqueeze(1)  # [B, 1, nz, nx]
        total_ld = ld_bij

        z_parts = []
        for lvl in range(self.num_levels):
            x, ld_d = self.downsamples[lvl](x)
            total_ld = total_ld + ld_d
            for blk in self.levels[lvl]:
                x, ld1 = blk["actnorm"](x)
                x, ld2 = blk["mix"](x)
                x, ld3 = blk["coupling"](x, global_cond, spatial_cond)
                total_ld = total_ld + ld1 + ld2 + ld3
            if lvl < self.num_levels - 1:
                z_c = self.split_sizes[lvl][0]
                z_l, x = torch.split(x, [z_c, x.shape[1] - z_c], dim=1)
                z_parts.append(z_l.reshape(b, -1))
            else:
                z_parts.append(x.reshape(b, -1))

        z_flat = torch.cat(z_parts, dim=1)
        return z_flat, total_ld

    def inverse_from_cond(
        self, z_flat: torch.Tensor, global_cond: torch.Tensor, spatial_cond: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact analytical inverse: z_flat [B, nz*nx] -> (velocity [B, nz, nx], total_log_det_inv [B])."""
        b = z_flat.shape[0]
        # Unpack multi-scale z chunks
        z_chunks = []
        offset = 0
        for c_l, h_l, w_l in self.split_sizes:
            n_el = c_l * h_l * w_l
            z_chunks.append(z_flat[:, offset : offset + n_el].view(b, c_l, h_l, w_l))
            offset += n_el

        total_ld = torch.zeros(b, device=z_flat.device, dtype=z_flat.dtype)
        x = z_chunks[-1]
        for lvl in reversed(range(self.num_levels)):
            if lvl < self.num_levels - 1:
                x = torch.cat([z_chunks[lvl], x], dim=1)
            for blk in reversed(self.levels[lvl]):
                x, ld3 = blk["coupling"].inverse(x, global_cond, spatial_cond)
                x, ld2 = blk["mix"].inverse(x)
                x, ld1 = blk["actnorm"].inverse(x)
                total_ld = total_ld + ld1 + ld2 + ld3
            x, ld_u = self.downsamples[lvl].inverse(x)
            total_ld = total_ld + ld_u

        vel, ld_bij = self.bijection.inverse(x.squeeze(1))
        total_ld = total_ld + ld_bij
        return vel, total_ld

    def log_prob(
        self, velocity: torch.Tensor, p_obs: torch.Tensor, rtm: torch.Tensor, noise_std: torch.Tensor
    ) -> torch.Tensor:
        """Exact conditional log-density log q_theta(velocity | p_obs) [B]."""
        g_cond, s_cond = self.encode_condition(p_obs, rtm, noise_std)
        z, log_det = self.forward_from_cond(velocity, g_cond, s_cond)
        log_pz = -0.5 * (z.pow(2).sum(dim=1) + self.dim * math.log(2.0 * math.pi))
        return log_pz + log_det

    @torch.no_grad()
    def sample(
        self,
        p_obs: torch.Tensor,
        rtm: torch.Tensor,
        noise_std: torch.Tensor,
        n_samples: int = 32,
        temperature: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Draw N amortized posterior samples [B, N, nz, nx] and their exact log-densities [B, N]."""
        b = p_obs.shape[0]
        device = p_obs.device
        g_cond, s_cond = self.encode_condition(p_obs, rtm, noise_std)

        g_rep = g_cond.unsqueeze(1).expand(b, n_samples, -1).reshape(b * n_samples, -1)
        s_rep = s_cond.unsqueeze(1).expand(b, n_samples, -1, -1, -1).reshape(
            b * n_samples, s_cond.shape[1], s_cond.shape[2], s_cond.shape[3]
        )
        z = temperature * torch.randn(b * n_samples, self.dim, device=device)
        vel, log_det_inv = self.inverse_from_cond(z, g_rep, s_rep)

        # Exact log q(vel | p_obs) = log N(z; 0, T^2 I) - log |det d(vel)/dz|
        var = temperature ** 2
        log_pz = -0.5 * ((z.pow(2) / var).sum(dim=1) + self.dim * math.log(2.0 * math.pi * var))
        log_q = log_pz - log_det_inv
        return vel.view(b, n_samples, self.nz, self.nx), log_q.view(b, n_samples)
