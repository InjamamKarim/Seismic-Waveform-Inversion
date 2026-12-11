# Physics-Informed Conditional Invertible Neural Network (PI-cINN) for Seismic Waveform Inversion

Amortized Bayesian inversion of 2D subsurface velocity fields $f(x)$ from observed seismic waveforms $p(x_r, t)$ without paired ground-truth velocity labels during INN training.

## Architecture

1. **KLE Reduced Basis** (`src/seismic_pi_inn/basis/kle.py`): Represents 2D velocity fields $f(x) \approx f_0(x) + \sum_{i=1}^{d_f} \kappa_i \sqrt{\lambda_i} \phi_i(x)$ via a Matérn-3/2 Karhunen–Loève Expansion.
2. **iUNet-Style Conditional Invertible Backbone** (`src/seismic_pi_inn/models/iunet.py`, `coupling.py`): Exact analytically invertible multi-scale network $G_\theta(\kappa \mid c) \leftrightarrow (\lambda_u, z)$ built from `ConditionalAffineCoupling2d`, orthogonal `Invertible1x1Conv2d`, and orthonormal `HaarDownsample2d`.
3. **Conditioning & Waveform Encoder** (`src/seismic_pi_inn/models/conditioning.py`): Multi-scale 2D convolutional networks $C_\phi(p)$ and $E_\psi(p)$ extracting conditioning features $c$ and solution latents $\lambda_u$.
4. **Differentiable Forward Surrogates** (`src/seismic_pi_inn/models/surrogate.py`):
   - `FNOForwardSurrogate`: 2D Fourier Neural Operator mapping velocity $f(z, x) \to \hat{p}(x_r, t)$.
   - `WavefieldSurrogate`: DeepONet-style trunk-branch decoder mapping $\lambda_u \to (\hat{p}, \hat{u})$.
5. **2D Acoustic Wave Physics** (`src/seismic_pi_inn/physics/wave_equation.py`): Differentiable 2D FDTD acoustic wave solver with Ricker wavelet source, sponge absorbing boundaries, and interior PDE residual $R(u; f)$.
6. **Physics-Informed Label-Free Training** (`src/seismic_pi_inn/training/trainer.py`, `losses/physics_losses.py`):
   - Stage 1: Physics-only surrogate pretraining.
   - Stage 2: Label-free PI-cINN training with $L_{\text{data}}$, $L_{\text{indep}}$ (MMD), Gaussian prior MMD on $z$, and $L_{\text{PDE}}$.
7. **Amortized Posterior Sampling** (`src/seismic_pi_inn/inference/posterior.py`): Single-pass posterior ensembles $\{f^{(i)}\}_{i=1}^N$, pixel-wise uncertainty maps, parameter correlations, and optional post-hoc latent refinement.

## Quick Start

```bash
# Run unit and integration tests
python -m pytest

# Run end-to-end experiment (training + amortized posterior evaluation + plots)
python scripts/run_experiment.py --config configs/default.yaml --output-dir outputs --refine
```
