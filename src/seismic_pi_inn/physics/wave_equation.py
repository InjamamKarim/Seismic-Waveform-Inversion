"""Differentiable 2D acoustic wave equation FDTD solver and PDE residual."""

from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from seismic_pi_inn.config import PhysicsConfig


def ricker_wavelet(
    nt: int,
    dt: float,
    peak_freq: float,
    delay: Optional[float] = None,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Generate a Ricker (Mexican hat) source wavelet of shape [nt]."""
    if delay is None:
        delay = 1.2 / peak_freq
    t = torch.arange(nt, device=device, dtype=dtype) * dt - delay
    pi2_f2_t2 = (torch.pi * peak_freq * t) ** 2
    return (1.0 - 2.0 * pi2_f2_t2) * torch.exp(-pi2_f2_t2)


class AcousticWave2D(nn.Module):
    """Differentiable 2D finite-difference time-domain (FDTD) acoustic wave solver.

    Solves:
        d^2 u / dt^2 - c(z, x)^2 * laplacian(u) = c(z, x)^2 * s(z, x, t)
    with a sponge absorbing boundary layer and receiver sampling.
    """

    def __init__(self, cfg: PhysicsConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.nx = cfg.nx
        self.nz = cfg.nz
        self.dx = cfg.dx
        self.dz = cfg.dz
        self.nt = cfg.nt
        self.dt = cfg.dt

        # CFL check for 2D 2nd-order FDTD
        courant = cfg.c_max * cfg.dt * ((1.0 / cfg.dx ** 2 + 1.0 / cfg.dz ** 2) ** 0.5)
        if courant > 1.0:
            raise ValueError(
                f"FDTD unstable: Courant number {courant:.3f} > 1.0. "
                f"Reduce dt or c_max, or increase dx/dz."
            )

        # Receiver x-indices evenly spaced across the interior domain
        margin = max(2, cfg.sponge_width)
        rx = torch.linspace(margin, cfg.nx - 1 - margin, cfg.n_receivers).round().long()
        self.register_buffer("receiver_x", rx)
        self.receiver_z = cfg.receiver_depth

        # Source wavelet
        wavelet = ricker_wavelet(cfg.nt, cfg.dt, cfg.peak_freq)
        self.register_buffer("wavelet", wavelet)

        # Sponge damping mask [1, 1, nz, nx]
        sponge = self._build_sponge_mask(cfg.nz, cfg.nx, cfg.sponge_width, cfg.sponge_damp)
        self.register_buffer("sponge", sponge)

        # 2D 5-point Laplacian kernel
        lap_kernel = torch.tensor(
            [
                [0.0, 1.0 / (cfg.dz ** 2), 0.0],
                [1.0 / (cfg.dx ** 2), -2.0 * (1.0 / (cfg.dx ** 2) + 1.0 / (cfg.dz ** 2)), 1.0 / (cfg.dx ** 2)],
                [0.0, 1.0 / (cfg.dz ** 2), 0.0],
            ],
            dtype=torch.float32,
        ).view(1, 1, 3, 3)
        self.register_buffer("lap_kernel", lap_kernel)

    @staticmethod
    def _build_sponge_mask(nz: int, nx: int, width: int, damp: float) -> torch.Tensor:
        mask = torch.ones(nz, nx, dtype=torch.float32)
        if width <= 0:
            return mask.view(1, 1, nz, nx)
        for i in range(width):
            val = float(torch.exp(torch.tensor(-((damp * (width - i)) ** 2))))
            # Left, right, bottom, and top edges
            mask[:, i] *= val
            mask[:, nx - 1 - i] *= val
            mask[nz - 1 - i, :] *= val
            mask[i, :] *= val
        return mask.view(1, 1, nz, nx)

    def laplacian(self, u: torch.Tensor) -> torch.Tensor:
        """Compute 2D spatial Laplacian of u with shape [B, 1, nz, nx] or [B, T, nz, nx]."""
        b, c, h, w = u.shape
        u_flat = u.reshape(b * c, 1, h, w)
        lap = F.conv2d(u_flat, self.lap_kernel, padding=1)
        return lap.reshape(b, c, h, w)

    def forward(
        self,
        velocity: torch.Tensor,
        return_wavefield: bool = False,
        wavefield_stride: int = 4,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Run 2D acoustic wave simulation.

        Args:
            velocity: Subsurface velocity field [B, nz, nx] or [B, 1, nz, nx] in m/s.
            return_wavefield: Whether to return subsampled wavefield snapshots.
            wavefield_stride: Temporal stride for wavefield snapshots.

        Returns:
            seismograms: Recorded waveforms [B, n_receivers, nt].
            wavefield (optional): Subsampled wavefield [B, nt // stride, nz, nx].
        """
        if velocity.dim() == 3:
            c = velocity.unsqueeze(1)
        else:
            c = velocity

        b = c.shape[0]
        device = c.device
        dtype = c.dtype
        c2_dt2 = (c ** 2) * (self.dt ** 2)

        u_prev = torch.zeros(b, 1, self.nz, self.nx, device=device, dtype=dtype)
        u_curr = torch.zeros(b, 1, self.nz, self.nx, device=device, dtype=dtype)

        seismograms = []
        snapshots = [] if return_wavefield else None

        sx, sz = self.cfg.source_x, self.cfg.source_z
        rx = self.receiver_x
        rz = self.receiver_z

        for t_idx in range(self.nt):
            lap_u = self.laplacian(u_curr)
            u_next = 2.0 * u_curr - u_prev + c2_dt2 * lap_u

            # Inject Ricker source at (sz, sx)
            src_amp = self.wavelet[t_idx] * c2_dt2[:, 0, sz, sx] * 1e-3
            u_next[:, 0, sz, sx] = u_next[:, 0, sz, sx] + src_amp

            # Apply sponge absorbing boundaries
            u_next = u_next * self.sponge
            u_curr_damped = u_curr * self.sponge

            # Record at receiver locations
            p_t = u_next[:, 0, rz, rx]  # [B, n_receivers]
            seismograms.append(p_t)

            if return_wavefield and (t_idx % wavefield_stride == 0):
                snapshots.append(u_next[:, 0])

            u_prev = u_curr_damped
            u_curr = u_next

        seismograms_t = torch.stack(seismograms, dim=-1)  # [B, n_receivers, nt]
        if return_wavefield and snapshots is not None:
            wavefield_t = torch.stack(snapshots, dim=1)  # [B, nt_sub, nz, nx]
            return seismograms_t, wavefield_t
        return seismograms_t, None

    def pde_residual(
        self,
        wavefield: torch.Tensor,
        velocity: torch.Tensor,
        wavefield_stride: int = 4,
    ) -> torch.Tensor:
        """Compute interior 2D acoustic wave equation residual R(u; c).

        Args:
            wavefield: Wavefield snapshots [B, T_sub, nz, nx].
            velocity: Subsurface velocity [B, nz, nx] or [B, 1, nz, nx].
            wavefield_stride: Temporal stride between snapshots.

        Returns:
            Normalized PDE residual tensor [B, T_sub - 2, nz - 2*pad, nx - 2*pad].
        """
        if velocity.dim() == 4:
            velocity = velocity.squeeze(1)

        dt_eff = self.dt * wavefield_stride
        u_prev = wavefield[:, :-2]
        u_curr = wavefield[:, 1:-1]
        u_next = wavefield[:, 2:]

        u_tt = (u_next - 2.0 * u_curr + u_prev) / (dt_eff ** 2)
        lap_u = self.laplacian(u_curr)

        c2 = (velocity ** 2).unsqueeze(1)
        residual = u_tt - c2 * lap_u

        # Exclude sponge & source region to evaluate clean interior wave physics
        pad = max(2, self.cfg.sponge_width)
        residual_interior = residual[:, :, pad:-pad, pad:-pad]
        # Normalize by characteristic scale (c_mean^2 / dx^2) for numerical conditioning
        scale = (self.cfg.c_max ** 2) / (self.dx ** 2)
        return residual_interior / scale
