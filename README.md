# Physics-Guided Bayesian Seismic Waveform Inversion: Dual-Track NeurIPS Benchmark

A unified, mathematically rigorous benchmark comparing two amortized Bayesian generative paradigms for 2D acoustic Full Waveform Inversion (FWI) with calibrated Uncertainty Quantification (UQ) and Out-of-Distribution (OOD) physics adaptation:

- **Track 1 — Spatial Conditional Normalizing Flow (`SpatialConditionalINN`)**: Full-dimensional multi-scale 2D Glow/iUNet (`ActNorm2d` + Cayley orthogonal `Invertible1x1Conv2d` + `HaarDownsample2d` + `RationalQuadraticSplineCoupling2d`) operating directly on 2D velocity fields via an exact `BoundedLogitBijection`. Trained with exact Forward-KL NLL, with **Self-Normalized Importance Sampling (SNIS + ESS)** and **Test-Time Reverse-KL Variational Adaptation** (exact checkpointed FDTD likelihood + TV prior + exact flow entropy).
- **Track 2 — Adjoint-Guided Conditional Flow Matching (`ConditionalFlowMatcher`)**: Optimal-Transport Conditional Flow Matching (OT-CFM) with an AdaGN 2D `ConditionalVelocityUNet` in `BoundedLogitBijection` space, supporting fast Heun ODE sampling and **Adjoint-Guided Physics Sampling** using exact FDTD adjoint gradients with differentiable **1D Optimal Transport ($W_2^2$)** or $L_2$ waveform misfit.

Both tracks share the exact same **4th-order multi-shot FDTD wave physics**, **Reverse-Time Migration (RTM) physics-aligned conditioning**, **SNR-amortized noise model**, **Classical Adjoint-State FWI baseline**, and **NeurIPS-grade UQ evaluation suite**.

## Architecture & Modules

1. **Multi-Shot 4th-Order Acoustic Wave Solver & RTM** (`src/seismic_pi_inn/physics/wave_equation.py`):
   - Differentiable 2D FDTD solver with 4th-order spatial Laplacian, CFL stability check, **free-surface top boundary** (sponge absorbing boundaries strictly on left, right, and bottom), vectorized multi-shot gathers `[B, n_shots, n_receivers, nt]`, gradient checkpointing over time chunks, and built-in **Reverse-Time Migration (RTM)** adjoint imaging `compute_rtm_image`.
2. **Geological Velocity Models & OpenFWI Loader** (`src/seismic_pi_inn/physics/velocity_models.py`):
   - Non-Gaussian dipping/folded strata, discontinuous faults, salt/gas bodies, an **OOD Marmousi-like** benchmark generator, and an OpenFWI `.npy` loader.
3. **Physics-Aligned Conditioning** (`src/seismic_pi_inn/models/conditioning.py`):
   - `PhysicsAlignedConditioner` fusing multi-shot seismogram gathers, spatially aligned $(z,x)$ RTM images, and observation noise level $\log \sigma_\eta$.
4. **Track 1: Spatial cINN** (`src/seismic_pi_inn/models/spatial_cinn.py`, `coupling.py`, `inference/posterior.py`):
   - Exact invertible blocks (`BoundedLogitBijection`, `ActNorm2d`, Cayley `Invertible1x1Conv2d`, `HaarDownsample2d`, `RationalQuadraticSplineCoupling2d`), exact `log_prob`, SNIS (`snis_reweight` + ESS), and test-time Reverse-KL adaptation (`reverse_kl_adapt`).
5. **Track 2: Adjoint-Guided OT-CFM** (`src/seismic_pi_inn/models/flow_matching.py`):
   - `ConditionalVelocityUNet` + `ConditionalFlowMatcher` with Heun ODE sampling and exact-FDTD adjoint guidance (`sample_adjoint_guided`) using $W_2^2$ Optimal Transport (`losses/physics_losses.py`).
6. **Baselines & UQ Evaluation Suite** (`src/seismic_pi_inn/inference/baselines.py`, `evaluation/uq_metrics.py`):
   - Classical deterministic **Adjoint-State FWI** baseline (`classical_adjoint_fwi`).
   - Strictly proper & Bayesian calibration metrics: **RMSE**, **Rel-L2**, **CRPS**, **Empirical Calibration Curve & ECE**, **AUSE** (Area Under Sparsification Error), **SBC** rank uniformity, and **ESS**.

## Quick Start

```bash
# 1. Run unit and end-to-end integration tests
python -m pytest -v

# 2. Run fast CPU development benchmark (32x32, 4 shots, ID + OOD)
python scripts/run_benchmark.py --config configs/cpu_dev.yaml --output-dir outputs_benchmark

# 3. Run full NeurIPS GPU-scale benchmark (64x64 / OpenFWI-ready, 8 shots)
python scripts/run_benchmark.py --config configs/neurips_gpu.yaml --output-dir outputs_neurips
```

## CPU Dev Benchmark Summary (`configs/cpu_dev.yaml`)

| Split | Method | RMSE (m/s) | Rel-L2 | CRPS (m/s) | ECE $\downarrow$ | AUSE $\downarrow$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **ID Test** | Classical Adjoint FWI | 287.5 | 0.095 | — | — | — |
| **ID Test** | Track 1: Spatial cINN (Amortized) | 344.7 | 0.127 | 200.3 | 0.065 | 0.499 |
| **ID Test** | Track 1: Spatial cINN + Reverse-KL | 316.4 | 0.111 | 184.7 | 0.138 | 0.488 |
| **ID Test** | **Track 2: OT-CFM (Amortized)** | **202.3** | **0.073** | **107.3** | **0.034** | **0.173** |
| **ID Test** | Track 2: Adjoint-Guided CFM ($W_2$) | 203.6 | 0.074 | 110.5 | 0.161 | 0.218 |
| **OOD** | Classical Adjoint FWI | 387.0 | 0.150 | — | — | — |
| **OOD** | Track 1: Spatial cINN + Reverse-KL | 448.4 | 0.174 | 253.0 | 0.055 | 0.434 |
| **OOD** | Track 2: OT-CFM (Amortized) | 341.6 | 0.132 | 185.1 | 0.150 | 0.330 |
| **OOD** | **Track 2: Adjoint-Guided CFM ($W_2$)** | **336.9** | **0.130** | **181.3** | **0.192** | **0.324** |
