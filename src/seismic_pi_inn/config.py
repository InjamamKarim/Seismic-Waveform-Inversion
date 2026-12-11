"""Configuration dataclasses and YAML loader."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Union
import yaml


@dataclass
class PhysicsConfig:
    nx: int = 32
    nz: int = 32
    dx: float = 10.0
    dz: float = 10.0
    nt: int = 128
    dt: float = 0.0015
    n_receivers: int = 16
    receiver_depth: int = 2
    source_x: int = 16
    source_z: int = 2
    peak_freq: float = 25.0
    sponge_width: int = 4
    sponge_damp: float = 0.04
    c_min: float = 1500.0
    c_max: float = 3500.0


@dataclass
class KLEConfig:
    d_f: int = 64
    length_scale: float = 60.0
    variance: float = 1.0
    nu: float = 1.5
    mean_velocity: float = 2400.0


@dataclass
class ModelConfig:
    d_z: int = 8
    init_channels: int = 4
    init_height: int = 4
    init_width: int = 4
    num_levels: int = 2
    blocks_per_level: int = 4
    hidden_channels: int = 32
    cond_dim: int = 64
    fno_modes: int = 12
    fno_width: int = 32
    wavefield_downsample_t: int = 4


@dataclass
class TrainingConfig:
    n_surrogate_samples: int = 256
    n_unlabeled_obs: int = 256
    n_test_samples: int = 32
    batch_size: int = 32
    surrogate_epochs: int = 25
    surrogate_lr: float = 1e-3
    inn_epochs: int = 30
    inn_lr: float = 5e-4
    weight_decay: float = 1e-5
    lambda_data: float = 10.0
    lambda_indep: float = 5.0
    lambda_pde: float = 0.5
    lambda_prior: float = 1.0
    lambda_cycle: float = 1.0
    grad_clip: float = 1.0


@dataclass
class InferenceConfig:
    n_posterior_samples: int = 64
    refinement_steps: int = 10
    refinement_lr: float = 5e-2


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
