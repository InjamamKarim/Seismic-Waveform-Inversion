"""End-to-end integration test for Track 1 (Spatial cINN + SNIS/Rev-KL), Track 2 (Adjoint-CFM), FWI & UQ."""

import torch
from seismic_pi_inn.config import ExperimentConfig, InferenceConfig, ModelConfig, PhysicsConfig, TrainingConfig
from seismic_pi_inn.evaluation.uq_metrics import evaluate_posterior_suite
from seismic_pi_inn.inference.baselines import classical_adjoint_fwi
from seismic_pi_inn.inference.posterior import reverse_kl_adapt, snis_reweight
from seismic_pi_inn.training.trainer import DualTrackTrainer


def test_dual_track_end_to_end_smoke():
    cfg = ExperimentConfig(
        seed=123,
        device="cpu",
        physics=PhysicsConfig(nx=16, nz=16, nt=32, dt=0.0012, n_shots=2, n_receivers=8, sponge_width=2),
        model=ModelConfig(
            cond_dim=16,
            cinn_num_levels=2,
            cinn_blocks_per_level=2,
            cinn_hidden_channels=16,
            cinn_num_bins=6,
            cfm_base_channels=16,
            cfm_time_dim=16,
            cfm_ode_steps=4,
        ),
        training=TrainingConfig(n_train=4, n_val=2, n_test=2, n_ood=2, batch_size=2, cinn_epochs=2, cfm_epochs=2),
        inference=InferenceConfig(n_posterior_samples=4, rkl_steps=2, cfm_guidance_steps=4, fwi_steps=2),
    )

    trainer = DualTrackTrainer(cfg, torch.device("cpu"))
    splits = trainer.prepare_datasets()

    h1 = trainer.train_track1_cinn(splits["train"], splits["val"])
    h2 = trainer.train_track2_cfm(splits["train"], splits["val"])
    assert len(h1) == 2 and len(h2) == 2

    v_te, p_te, rtm_te, sig_te = splits["test"]
    p_norm = p_te / trainer.p_scale
    sig_norm = sig_te / trainer.p_scale

    # Track 1: amortized + SNIS + Reverse-KL
    s1, lq1 = trainer.cinn.sample(p_norm, rtm_te, sig_norm, n_samples=4)
    snis = snis_reweight(s1, lq1, p_te, sig_te, trainer.wave_solver)
    rkl = reverse_kl_adapt(trainer.cinn, p_te, rtm_te, sig_te, trainer.wave_solver, n_samples=4, n_steps=2)
    m1 = evaluate_posterior_suite(s1, v_te, mean_override=snis["mean"], std_override=snis["std"], ess=snis["ess"])
    assert m1["rmse_mps"] > 0 and m1["mean_ess"] >= 1.0 and rkl["mean"].shape == (2, 16, 16)

    # Track 2: amortized + Adjoint-Guided W2 CFM
    s2 = trainer.cfm.sample(p_norm, rtm_te, sig_norm, n_samples=4)
    s2_g = trainer.cfm.sample_adjoint_guided(p_te, rtm_te, sig_norm, trainer.wave_solver, n_samples=4, n_steps=4)
    m2 = evaluate_posterior_suite(s2_g, v_te)
    assert s2.shape == (2, 4, 16, 16) and m2["crps_mps"] > 0 and 0.0 <= m2["ece"] <= 1.0

    # Classical FWI baseline
    fwi = classical_adjoint_fwi(p_te, trainer.wave_solver, cfg.physics.c_min, cfg.physics.c_max, n_steps=2)
    assert fwi.shape == (2, 16, 16) and torch.isfinite(fwi).all()
