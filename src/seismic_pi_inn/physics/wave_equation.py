"""Differentiable multi-shot 2D acoustic wave FDTD solver (4th-order FD, free surface, RTM)."""

from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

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
    """Differentiable multi-shot 2D FDTD acoustic wave solver.

    Solves:
        d^2 u / dt^2 - c(z, x)^2 * laplacian(u) = c(z, x)^2 * s(z, x, t)
    Features:
      - 4th-order (or 2nd-order) spatial finite-difference Laplacian
      - Free-surface top boundary (sponge damping ONLY on left, right, bottom)
      - Vectorized multi-shot batched simulation: [B, nz, nx] -> [B, n_shots, n_receivers, nt]
      - Gradient checkpointing over time chunks for memory-efficient exact adjoint backprop
      - Built-in Reverse-Time Migration (RTM) / adjoint gradient imaging operator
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
        self.n_shots = cfg.n_shots
        self.fd_order = cfg.fd_order

        # CFL stability check (stricter for 4th-order spatial FD: factor sqrt(3/4) ~ 0.866)
        cfl_limit = 0.866 if cfg.fd_order == 4 else 1.0
        courant = cfg.c_max * cfg.dt * ((1.0 / cfg.dx ** 2 + 1.0 / cfg.dz ** 2) ** 0.5)
        if courant > cfl_limit:
            raise ValueError(
                f"FDTD unstable: Courant number {courant:.3f} > {cfl_limit:.3f} "
                f"(fd_order={cfg.fd_order}). Reduce dt/c_max or increase dx/dz."
            )

        # Evenly spaced sources & receivers strictly inside the un-damped interior
        margin = max(2, cfg.sponge_width)
        sx = torch.linspace(margin, cfg.nx - 1 - margin, cfg.n_shots).round().long()
        rx = torch.linspace(margin, cfg.nx - 1 - margin, cfg.n_receivers).round().long()
        self.register_buffer("source_x", sx)
        self.register_buffer("receiver_x", rx)
        self.source_z = cfg.source_z
        self.receiver_z = cfg.receiver_z

        # Source wavelet
        wavelet = ricker_wavelet(cfg.nt, cfg.dt, cfg.peak_freq)
        self.register_buffer("wavelet", wavelet)

        # Sponge absorbing mask [1, 1, nz, nx]
        sponge = self._build_sponge_mask(
            cfg.nz, cfg.nx, cfg.sponge_width, cfg.sponge_damp, cfg.free_surface_top
        )
        self.register_buffer("sponge", sponge)

        # Spatial Laplacian kernel (4th-order 9-point cross or 2nd-order 5-point)
        if cfg.fd_order == 4:
            inv_dx2 = 1.0 / (cfg.dx ** 2)
            inv_dz2 = 1.0 / (cfg.dz ** 2)
            k = torch.zeros(5, 5, dtype=torch.float32)
            k[2, 0] = -1.0 / 12.0 * inv_dx2
            k[2, 1] = 4.0 / 3.0 * inv_dx2
            k[2, 3] = 4.0 / 3.0 * inv_dx2
            k[2, 4] = -1.0 / 12.0 * inv_dx2
            k[0, 2] = -1.0 / 12.0 * inv_dz2
            k[1, 2] = 4.0 / 3.0 * inv_dz2
            k[3, 2] = 4.0 / 3.0 * inv_dz2
            k[4, 2] = -1.0 / 12.0 * inv_dz2
            k[2, 2] = -2.5 * (inv_dx2 + inv_dz2)
            self.lap_pad = 2
            self.register_buffer("lap_kernel", k.view(1, 1, 5, 5))
        else:
            inv_dx2 = 1.0 / (cfg.dx ** 2)
            inv_dz2 = 1.0 / (cfg.dz ** 2)
            k = torch.tensor(
                [
                    [0.0, inv_dz2, 0.0],
                    [inv_dx2, -2.0 * (inv_dx2 + inv_dz2), inv_dx2],
                    [0.0, inv_dz2, 0.0],
                ],
                dtype=torch.float32,
            )
            self.lap_pad = 1
            self.register_buffer("lap_kernel", k.view(1, 1, 3, 3))

    @staticmethod
    def _build_sponge_mask(
        nz: int, nx: int, width: int, damp: float, free_surface_top: bool = True
    ) -> torch.Tensor:
        mask = torch.ones(nz, nx, dtype=torch.float32)
        if width <= 0:
            return mask.view(1, 1, nz, nx)
        for i in range(width):
            val = float(torch.exp(torch.tensor(-((damp * (width - i)) ** 2))))
            mask[:, i] *= val
            mask[:, nx - 1 - i] *= val
            mask[nz - 1 - i, :] *= val
            if not free_surface_top:
                mask[i, :] *= val
        return mask.view(1, 1, nz, nx)

    def laplacian(self, u: torch.Tensor) -> torch.Tensor:
        """Compute 2D spatial Laplacian of u [N, C, nz, nx]."""
        b, c, h, w = u.shape
        u_flat = u.reshape(b * c, 1, h, w)
        lap = F.conv2d(u_flat, self.lap_kernel, padding=self.lap_pad)
        return lap.reshape(b, c, h, w)

    def _step_chunk(
        self,
        u_prev: torch.Tensor,
        u_curr: torch.Tensor,
        c2_dt2: torch.Tensor,
        src_mask: torch.Tensor,
        t_start: int,
        t_end: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Advance FDTD from t_start to t_end, returning (u_prev, u_curr, chunk_seismograms)."""
        seis_chunk = []
        rz = self.receiver_z
        rx = self.receiver_x
        for t_idx in range(t_start, t_end):
            lap_u = self.laplacian(u_curr)
            u_next = 2.0 * u_curr - u_prev + c2_dt2 * lap_u
            u_next = u_next + (self.wavelet[t_idx] * 1e-3) * c2_dt2 * src_mask
            u_next = u_next * self.sponge
            u_curr_damped = u_curr * self.sponge
            seis_chunk.append(u_next[:, 0, rz, rx])  # [B*S, n_receivers]
            u_prev = u_curr_damped
            u_curr = u_next
        return u_prev, u_curr, torch.stack(seis_chunk, dim=-1)  # [B*S, n_receivers, chunk]

    def forward(
        self,
        velocity: torch.Tensor,
        use_checkpoint: bool = False,
    ) -> torch.Tensor:
        """Run multi-shot 2D acoustic wave simulation.

        Args:
            velocity: Subsurface velocity field [B, nz, nx] or [B, 1, nz, nx] in m/s.
            use_checkpoint: Enable gradient checkpointing over time chunks for adjoint backprop.

        Returns:
            seismograms: Recorded multi-shot gathers [B, n_shots, n_receivers, nt].
        """
        if velocity.dim() == 4:
            velocity = velocity.squeeze(1)
        b = velocity.shape[0]
        s = self.n_shots
        device = velocity.device
        dtype = velocity.dtype

        # Expand velocity across shots: [B*S, 1, nz, nx]
        c = velocity.unsqueeze(1).expand(b, s, self.nz, self.nx).reshape(b * s, 1, self.nz, self.nx)
        c2_dt2 = (c ** 2) * (self.dt ** 2)

        # Build shot-indexed source injection mask [B*S, 1, nz, nx]
        src_mask = torch.zeros(s, 1, self.nz, self.nx, device=device, dtype=dtype)
        for shot_idx in range(s):
            src_mask[shot_idx, 0, self.source_z, self.source_x[shot_idx]] = 1.0
        src_mask = src_mask.unsqueeze(0).expand(b, -1, -1, -1, -1).reshape(b * s, 1, self.nz, self.nx)

        u_prev = torch.zeros(b * s, 1, self.nz, self.nx, device=device, dtype=dtype)
        u_curr = torch.zeros(b * s, 1, self.nz, self.nx, device=device, dtype=dtype)

        chunk = max(1, self.cfg.checkpoint_chunk)
        seis_chunks = []
        for t0 in range(0, self.nt, chunk):
            t1 = min(self.nt, t0 + chunk)
            if use_checkpoint and velocity.requires_grad:
                u_prev, u_curr, sc = checkpoint(
                    self._step_chunk,
                    u_prev,
                    u_curr,
                    c2_dt2,
                    src_mask,
                    t0,
                    t1,
                    use_reentrant=False,
                )
            else:
                u_prev, u_curr, sc = self._step_chunk(u_prev, u_curr, c2_dt2, src_mask, t0, t1)
            seis_chunks.append(sc)

        seis = torch.cat(seis_chunks, dim=-1)  # [B*S, n_receivers, nt]
        return seis.view(b, s, self.cfg.n_receivers, self.nt)

    def make_background_velocity(
        self, batch_size: int, v_top: float = 1800.0, v_bottom: float = 3000.0, device: Optional[torch.device] = None
    ) -> torch.Tensor:
        """Create a smooth 1D depth-gradient background velocity [B, nz, nx] for RTM."""
        if device is None:
            device = self.wavelet.device
        z_norm = torch.linspace(0.0, 1.0, self.nz, device=device).view(1, self.nz, 1)
        bg = v_top + (v_bottom - v_top) * z_norm
        return bg.expand(batch_size, self.nz, self.nx).clone()

    def compute_rtm_image(
        self,
        p_obs: torch.Tensor,
        v_top: float = 1800.0,
        v_bottom: float = 3000.0,
        use_checkpoint: bool = True,
    ) -> torch.Tensor:
        """Compute Reverse-Time Migration (RTM) / adjoint gradient image in (z, x) space.

        Computes g_0 = d/dc [ 0.5 * ||F(c_0) - p_obs||_2^2 ] at smooth background c_0.
        Spatially aligns observed receiver-time waveforms with subsurface (z, x) coordinates.

        Args:
            p_obs: Observed multi-shot seismograms [B, n_shots, n_receivers, nt].

        Returns:
            Normalized RTM image [B, 1, nz, nx].
        """
        b = p_obs.shape[0]
        device = p_obs.device
        with torch.enable_grad():
            c_bg = self.make_background_velocity(b, v_top=v_top, v_bottom=v_bottom, device=device)
            c_bg.requires_grad_(True)
            p_bg = self.forward(c_bg, use_checkpoint=use_checkpoint)
            residual = p_bg - p_obs.detach()
            loss = 0.5 * torch.sum(residual ** 2)
            grad_c = torch.autograd.grad(loss, c_bg, create_graph=False)[0]

        # Standardize per sample to zero mean, unit std for neural conditioning
        grad_flat = grad_c.view(b, -1)
        mean = grad_flat.mean(dim=1, keepdim=True).view(b, 1, 1)
        std = grad_flat.std(dim=1, keepdim=True).clamp(min=1e-8).view(b, 1, 1)
        rtm = (grad_c - mean) / std
        return rtm.unsqueeze(1).detach()
