"""End-to-end integration test for training, posterior sampling, and refinement."""

import torch
from seismic_pi_inn.config import ExperimentConfig, InferenceConfig, KLEConfig, ModelConfig, PhysicsConfig, TrainingConfig
from seismic_pi_inn.inference.posterior import PosteriorSampler, evaluate_posterior
from seismic_pi_inn.training.trainer import PIINNTrainer


def test_end_to_end_pipeline_smoke():
    cfg = ExperimentConfig(
        seed=123,
        device="cpu",
        physics=PhysicsConfig(nx=24, nz=24, nt=48, dt=0.0015, n_receivers=8, source_x=12),
        kle=KLEConfig(d_f=32),
        model=ModelConfig(
            d_z=4,
            init_channels=2,
            init_height=4,
            init_width=4,
            num_levels=2,
            blocks_per_level=2,
            hidden_channels=16,
            cond_dim=16,
            fno_modes=8,
            fno_width=16,
            wavefield_downsample_t=4,
        ),
        training=TrainingConfig(
            n_surrogate_samples=8,
            n_unlabeled_obs=8,
            n_test_samples=4,
            batch_size=4,
            surrogate_epochs=2,
            inn_epochs=2,
        ),
        inference=InferenceConfig(n_posterior_samples=6, refinement_steps=2),
    )

    trainer = PIINNTrainer(cfg, torch.device("cpu"))
    v_surr, p_unlab, v_test, p_test = trainer.generate_datasets()

    surr_hist = trainer.train_surrogates(v_surr)
    assert len(surr_hist) == 2

    inn_hist = trainer.train_inn(p_unlab)
    assert len(inn_hist) == 2

    sampler = PosteriorSampler(
        iunet=trainer.iunet,
        cond_net=trainer.cond_net,
        wave_encoder=trainer.wave_encoder,
        kle=trainer.kle,
        fno_surrogate=trainer.fno_surrogate,
        p_scale=trainer.p_scale,
        inf_cfg=cfg.inference,
    )
    post = sampler.sample(p_test, n_samples=6, refine=True)
    assert post["samples"].shape == (4, 6, 24, 24)
    assert post["mean"].shape == (4, 24, 24)
    assert post["std"].shape == (4, 24, 24)
    assert post["param_corr"].shape == (4, 32, 32)
    assert torch.isfinite(post["mean"]).all()

    metrics = evaluate_posterior(post, v_test)
    assert "rmse_mps" in metrics and metrics["rmse_mps"] > 0.0
    assert 0.0 <= metrics["coverage_95"] <= 1.0
