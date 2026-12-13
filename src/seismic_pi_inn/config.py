"""Configuration dataclasses and YAML loader for dual-track NeurIPS seismic inversion."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Tuple, Union
import yaml


@dataclass
class PhysicsConfig:
    nx: int = 32
    nz: int = 32
    dx: float = 10.0
    dz: float = 10.0
    nt: int = 160
    dt: float = 0.0012
    n_shots: int = 4
    n_receivers: int = 16
    source_z: int = 1
    receiver_z: int = 1
    peak_freq: float = 15.0
    sponge_width: int = 4
    sponge_damp: float = 0.05
    free_surface_top: bool = True
    fd_order: int = 4
    c_min: float = 1500.0
    c_max: float = 3500.0
    noise_std_min: float = 0.01
    noise_std_max: float = 0.05
    checkpoint_chunk: int = 20


@dataclass
class KLEConfig:
    """Kept for backward compatibility with legacy KLE tests."""
    d_f: int = 64
    length_scale: float = 60.0
    variance: float = 1.0
    nu: float = 1.5
    mean_velocity: float = 2400.0


@dataclass
class ModelConfig:
    # Shared physics-aligned conditioning
    cond_dim: int = 64
    use_rtm: bool = True
    rtm_bg_top: float = 1800.0
    rtm_bg_bottom: float = 3000.0

    # Track 1: Spatial Conditional Normalizing Flow (cINN + RQ-NSF)
    cinn_num_levels: int = 2
    cinn_blocks_per_level: int = 3
    cinn_hidden_channels: int = 32
    cinn_num_bins: int = 8

    # Track 2: Conditional Flow Matching (OT-CFM)
    cfm_base_channels: int = 32
    cfm_time_dim: int = 64
    cfm_ode_steps: int = 20

    # Legacy fields kept for compatibility
    d_z: int = 8
    init_channels: int = 4
    init_height: int = 4
    init_width: int = 4
    num_levels: int = 2
    blocks_per_level: int = 4
    hidden_channels: int = 32
    fno_modes: int = 12
    fno_width: int = 32
    wavefield_downsample_t: int = 4


@dataclass
class TrainingConfig:
    n_train: int = 192
    n_val: int = 32
    n_test: int = 16
    n_ood: int = 4
    batch_size: int = 16
    cinn_epochs: int = 25
    cinn_lr: float = 1e-3
    cfm_epochs: int = 30
    cfm_lr: float = 1e-3
    weight_decay: float = 1e-4
    grad_clip: float = 2.0
    data_dir: str = ""


@dataclass
class InferenceConfig:
    n_posterior_samples: int = 32
    # Track 1 physics refinement
    snis_enabled: bool = True
    rkl_steps: int = 8
    rkl_lr: float = 2e-2
    rkl_tv_weight: float = 1e-3
    # Track 2 adjoint-guided flow matching
    cfm_guidance_scale: float = 0.5
    cfm_guidance_steps: int = 12
    cfm_misfit_type: str = "w2"  # "l2" or "w2"
    # Classical FWI baseline
    fwi_steps: int = 25
    fwi_lr: float = 40.0
    fwi_tv_weight: float = 1e-3


@dataclass
class ExperimentConfig:
    seed: int = 42
    device: str = "auto"
    physics: PhysicsConfig = field(default_factory=PhysicsConfig)
    kle: KLEConfig = field(default_factory=KLEConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)


def _update_dataclass(dc: Any, data: Dict[str, Any]) -> Any:
    for key, value in data.items():
        if hasattr(dc, key):
            setattr(dc, key, value)
    return dc


def load_config(path: Union[str, Path, None] = None) -> ExperimentConfig:
    """Load ExperimentConfig from a YAML file, falling back to defaults."""
    cfg = ExperimentConfig()
    if path is None:
        return cfg
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    if "seed" in raw:
        cfg.seed = int(raw["seed"])
    if "device" in raw:
        cfg.device = str(raw["device"])
    if "physics" in raw:
        _update_dataclass(cfg.physics, raw["physics"])
    if "kle" in raw:
        _update_dataclass(cfg.kle, raw["kle"])
    if "model" in raw:
        _update_dataclass(cfg.model, raw["model"])
    if "training" in raw:
        _update_dataclass(cfg.training, raw["training"])
    if "inference" in raw:
        _update_dataclass(cfg.inference, raw["inference"])
    return cfg
