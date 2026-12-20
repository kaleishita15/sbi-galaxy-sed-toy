"""Fast, deterministic diagnostics tests (no NPE training)."""

from __future__ import annotations

import json

import numpy as np
import pytest
from posteriorcheck.config import (
    C2STConfig,
    ExperimentResult,
    LinearGaussianConfig,
    NonlinearSEDConfig,
    NPETrainConfig,
    library_versions,
)
from posteriorcheck.diagnostics.c2st import c2st
from posteriorcheck.diagnostics.coverage import marginal_coverage
from posteriorcheck.diagnostics.information import (
    closed_form_mi_by_band_count,
    knn_entropy,
)
from posteriorcheck.diagnostics.sbc import sbc_ranks
from posteriorcheck.diagnostics.whitened import whitened_residuals
from posteriorcheck.experiments.presets import preset_configs
from posteriorcheck.experiments.runner import make_result
from posteriorcheck.reference.exact_gaussian import exact_posterior
from posteriorcheck.reference.grid import (
    GridReference,
    discrete_kl,
    grid_from_density_fn,
)
from posteriorcheck.simulators.linear_gaussian import LinearGaussianSED


def test_mi_by_band_count_matches_results(repo_results):
    got = closed_form_mi_by_band_count(LinearGaussianSED())
    expected = repo_results["phase3_summary"]["mutual_information"]["closed_form_by_bands"]
    # Deterministic closed form; tight tolerance (no NPE involved).
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-12)
    assert got[-1] == pytest.approx(6.648, abs=0.001)  # README headline, nats


def test_whitened_residual_stats_match_results(repo_results):
    # Exact reproduction of phase1_check.py: rng=42, n=100000, theta then x.
    cfg = preset_configs("full")["phase1"]
    sim = LinearGaussianSED()
    rng = np.random.default_rng(cfg["seed"])
    theta = sim.sample_prior(cfg["n_draws"], rng=rng)
    x = sim.simulate(theta, rng=rng)
    stats = whitened_residuals(sim, theta, x)
    old = repo_results["phase1_validation"]["noise_whitening"]
    assert stats["overall_mean"] == pytest.approx(old["overall_mean"], abs=1e-12)
    assert stats["overall_var"] == pytest.approx(old["overall_var"], abs=1e-12)
    # README/results headline values.
    assert stats["overall_mean"] == pytest.approx(-0.000844, abs=1e-6)
    assert stats["overall_var"] == pytest.approx(1.000938, abs=1e-6)


def test_exact_posterior_coverage_matches_results(repo_results):
    # Exact reproduction of phase3_calibration_info.py exact-coverage block.
    cfg = preset_configs("full")["phase3"]
    sim = LinearGaussianSED()
    rng = np.random.default_rng(cfg["rng_seed"])
    n = cfg["n_sbc_exact"]
    n_post = cfg["n_post_exact"]
    theta = sim.sample_prior(n, rng=rng)
    x = sim.simulate(theta, rng=rng)
    samples = np.empty((n, n_post, sim.param_dim))
    for i in range(n):
        mu, cov = exact_posterior(sim, x[i])
        samples[i] = mu + rng.standard_normal((n_post, sim.param_dim)) @ np.linalg.cholesky(cov).T
    cov = marginal_coverage(theta, samples)
    old = repo_results["phase3_summary"]["exact_coverage"]
    np.testing.assert_allclose(
        cov["coverage_0_68_per_dim"], old["coverage68_per_dim"], rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        cov["coverage_0_95_per_dim"], old["coverage95_per_dim"], rtol=0, atol=1e-12
    )
    # Results/README headline values (0.670 / 0.950).
    assert cov["coverage_0_68_mean"] == pytest.approx(0.670, abs=0.001)
    assert cov["coverage_0_95_mean"] == pytest.approx(0.950, abs=0.001)


def test_grid_quadrature_validated_on_linear_model():
    """Discrete KL of grid density vs exact Gaussian is ~0 (Phase 4 sanity bar).

    Tolerance: grid quadrature error at 31^3 cells for a smooth 3D Gaussian is
    O(cell^2); the repo records <=1e-3. Allow 0.01 nats to absorb grid choices.
    """
    sim = LinearGaussianSED()
    rng = np.random.default_rng(900)
    theta = sim.sample_prior(5, rng=rng)
    x = sim.simulate(theta, rng=np.random.default_rng(901))
    for n_per_dim in (21, 31):
        vals = []
        for x_i in x:
            mu, cov = exact_posterior(sim, x_i)
            std = np.sqrt(np.diag(cov))

            def logden(t):
                diff = x_i[None, :] - (t @ sim.A.T + sim.b)
                loglik = -0.5 * np.einsum("ij,jk,ik->i", diff, np.linalg.inv(sim.Sigma_n), diff)
                dmu = t - sim.prior_mean
                logprior = -0.5 * np.einsum(
                    "ij,jk,ik->i", dmu, np.linalg.inv(sim.prior_cov), dmu
                )
                return loglik + logprior

            grid = grid_from_density_fn(logden, mu, 4 * std, n_per_dim)
            # Gaussian log-density at the same cells.
            inv = np.linalg.inv(cov)
            d = grid.theta - mu
            logp_exact = -0.5 * np.einsum("ij,jk,ik->i", d, inv, d)
            exact = GridReference.from_log_density(grid.theta, logp_exact, grid.cell_volume)
            vals.append(discrete_kl(grid.logp_cell, exact.logp_cell))
        assert float(np.mean(vals)) < 0.01


def test_c2st_sanity_same_vs_different_distributions():
    rng = np.random.default_rng(0)
    p = rng.normal(size=(800, 3))
    same = c2st(p, rng.normal(size=(800, 3)), seed=1)
    different = c2st(p, rng.normal(loc=5.0, size=(800, 3)), seed=1)
    # Binomial SE at n_test=480 is sqrt(.25/480)=0.0228; allow >8 SE for 'different'.
    assert same == pytest.approx(0.5, abs=0.08)
    assert different > 0.9


def test_sbc_ranks_mean_and_uniformity():
    rng = np.random.default_rng(3)
    theta = rng.uniform(size=(400, 3))
    samples = rng.uniform(size=(400, 300, 3))
    ranks = sbc_ranks(theta, samples)
    # Rank mean SE for 400 draws ~ 0.029/sqrt(12) = 0.0083; allow 5 SE.
    np.testing.assert_allclose(ranks.mean(axis=0), 0.5, atol=0.05)
    assert ranks.shape == (400, 3)


def test_knn_entropy_reproduces_repo_formula():
    rng = np.random.default_rng(5)
    s = rng.normal(size=(120, 3))
    # Same formula as scripts/phase3_calibration_info.py knn_entropy.
    import math

    from scipy.spatial import cKDTree
    from scipy.special import digamma

    tree = cKDTree(s)
    dist, _ = tree.query(s, k=6)
    r = dist[:, 5]
    vol = np.pi ** (3 / 2) / math.gamma(3 / 2 + 1)
    expected = -np.mean(np.log(r**3 + 1e-300)) + digamma(5) + np.log(vol)
    assert knn_entropy(s, k=5) == pytest.approx(float(expected), abs=1e-12)


def test_configs_and_results_are_json_serializable():
    configs = [
        LinearGaussianConfig(band_subset=3),
        NonlinearSEDConfig(noise_kind="student_t", noise_scale=2.0),
        NPETrainConfig(n_sim=10, seed=1, shared_data_seed=101),
        C2STConfig(),
    ]
    for cfg in configs:
        assert json.loads(cfg.model_dump_json()) == cfg.model_dump(mode="json")
    result = make_result(
        name="unit_test",
        config={"seed": 1},
        metrics={"coverage": 0.68},
        seed=1,
        notes=["tolerance from binomial SE"],
    )
    parsed = json.loads(result.model_dump_json())
    assert parsed["metrics"]["coverage"] == 0.68
    assert parsed["seed"] == 1
    assert parsed["seeds"] == {"seed": 1}
    assert "timestamp_utc" in parsed
    assert isinstance(result, ExperimentResult)


def test_seed_fields_defaulted_and_recorded():
    # Seeds are explicit fields with repo-derived defaults, never required inputs.
    cfg = NPETrainConfig(n_sim=10_000)
    dumped = cfg.model_dump(mode="json")
    assert dumped["seed"] == 123
    assert dumped["theta_seed"] == 12_000  # 2000 + n_sim
    assert dumped["x_seed"] == 13_000  # 3000 + n_sim
    assert "seed_scheme" in dumped

    shared = NPETrainConfig(n_sim=100_000, seed_scheme="shared")
    assert shared.shared_data_seed == 101
    assert shared.seed == 123

    with pytest.raises(ValueError):
        NPETrainConfig(n_sim=10, theta_seed=2, shared_data_seed=3)


def test_blas_version_logged_via_threadpoolctl():
    versions = library_versions()
    assert "threadpoolctl" in versions
    assert versions["blas"] != ""


def test_seed_determinism_no_hidden_state():
    sim = LinearGaussianSED()
    a = sim.simulate(sim.sample_prior(10, np.random.default_rng(2)), np.random.default_rng(3))
    b = sim.simulate(sim.sample_prior(10, np.random.default_rng(2)), np.random.default_rng(3))
    np.testing.assert_allclose(a, b, rtol=0, atol=0)
    assert c2st(a, a, seed=9) == c2st(a, a, seed=9)


def test_versions_recorded():
    versions = library_versions()
    for key in ("python", "numpy", "scipy", "torch", "sbi", "blas"):
        assert key in versions


def test_training_data_seed_conventions_match_repo():
    from posteriorcheck.inference.npe import simulate_training_data

    sim = LinearGaussianSED()
    separate = NPETrainConfig(n_sim=20, seed=0, theta_seed=2, x_seed=3)
    theta, x = simulate_training_data(sim, separate)
    np.testing.assert_allclose(
        theta, sim.sample_prior(20, np.random.default_rng(2)), rtol=0, atol=0
    )
    np.testing.assert_allclose(
        x, sim.simulate(theta, np.random.default_rng(3)), rtol=0, atol=0
    )

    shared = NPETrainConfig(n_sim=20, seed=0, shared_data_seed=101)
    rng = np.random.default_rng(101)
    theta_s = sim.sample_prior(20, rng=rng)
    x_s = sim.simulate(theta_s, rng=rng)
    theta_got, x_got = simulate_training_data(sim, shared)
    np.testing.assert_allclose(theta_got, theta_s, rtol=0, atol=0)
    np.testing.assert_allclose(x_got, x_s, rtol=0, atol=0)


def test_presets_match_repo_budgets():
    full = preset_configs("full")
    quick = preset_configs("quick")
    assert full["phase2"]["sim_sizes"] == [10_000, 100_000, 1_000_000]
    assert quick["phase2"]["sim_sizes"] == [10_000, 100_000]
    assert full["phase4_refined"]["grid_sizes"] == [31, 51]
    assert quick["phase4_refined"]["grid_sizes"] == [21, 31]


def test_website_reports_are_json_serializable_with_metadata():
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[2]
    results_dir = repo_root / "results"
    if not (results_dir / "phase2_summary.json").exists():
        pytest.skip("repo result JSON files not available in this test environment")

    from posteriorcheck.experiments import kl_vs_nsim
    if not (kl_vs_nsim.RESULTS_DIR / "phase2_summary.json").exists():
        pytest.skip("repo result JSON files not resolvable by installed package")

    from posteriorcheck.experiments.kl_vs_nsim import (
        full_regression_report,
        seed_variance_report,
    )

    full = full_regression_report()
    for report in (seed_variance_report(), full):
        parsed = json.loads(json.dumps(report))
        for key in ("seed", "config", "versions", "timestamp_utc"):
            assert key in parsed
        assert "blas" in parsed["versions"]
    assert len(json.loads(json.dumps(full))["checks"]) > 0  # table populated
