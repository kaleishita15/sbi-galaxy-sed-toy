"""Differential tests: new library vs the original src/model.py.

Same seeds -> bitwise/tight numerical equality for constants, priors, simulated
data and the exact posterior. Statistical tolerances are used ONLY for
NPE-dependent results (in test_slow_regressions.py).
"""

from __future__ import annotations

import numpy as np

from posteriorcheck.diagnostics.information import closed_form_mi_linear_gaussian
from posteriorcheck.reference.exact_gaussian import exact_posterior
from posteriorcheck.simulators.linear_gaussian import LinearGaussianSED
from posteriorcheck.simulators.nonlinear_sed import NonlinearSED


def test_linear_constants_match_repo(repo_linear):
    sim = LinearGaussianSED()
    for new, old in (
        (sim.A, repo_linear["A"]),
        (sim.b, repo_linear["b"]),
        (sim.prior_mean, repo_linear["mu_prior"]),
        (sim.prior_cov, repo_linear["Sigma_prior"]),
        (sim.Sigma_n, repo_linear["Sigma_n"]),
        (sim.noise_std, repo_linear["noise_std"]),
    ):
        np.testing.assert_allclose(new, old, rtol=0, atol=0)
    assert sim.param_names == repo_linear["param_names"]
    assert sim.obs_names == repo_linear["band_names"]


def test_nonlinear_constants_match_repo(repo_model_module):
    sim = NonlinearSED()
    for new, old in (
        (sim.prior_mean, repo_model_module.NONLINEAR_MU_PRIOR),
        (sim.prior_cov, repo_model_module.NONLINEAR_SIGMA_PRIOR),
        (sim.k_b, repo_model_module.EXTINCTION_KB),
        (sim.sigma_log, repo_model_module.SIGMA_LOG),
    ):
        np.testing.assert_allclose(new, old, rtol=0, atol=0)
    assert sim.flux_scale == repo_model_module.FLUX_SCALE
    assert sim.param_names == repo_model_module.PARAM_NAMES
    assert sim.obs_names == repo_model_module.BAND_NAMES


def test_nonlinear_mean_logx_and_logdensities_match_repo(repo_model_module):
    sim = NonlinearSED()
    theta = np.array([[10.1, 0.7, 4.2], [9.6, 1.3, 6.1], [10.4, 0.2, 5.5]])
    x_obs = np.array([0.12, 0.08, 0.03, -0.02, -0.07])
    np.testing.assert_allclose(
        sim.flux_mean(theta), repo_model_module.nonlinear_flux_mean(theta), rtol=0, atol=0
    )
    np.testing.assert_allclose(
        sim.mean_logx(theta), repo_model_module.nonlinear_mean_logx(theta), rtol=0, atol=0
    )
    np.testing.assert_allclose(
        sim.log_prior(theta), repo_model_module.nonlinear_log_prior(theta), rtol=0, atol=0
    )
    np.testing.assert_allclose(
        sim.log_likelihood(theta, x_obs),
        repo_model_module.nonlinear_log_likelihood(theta, x_obs),
        rtol=0,
        atol=0,
    )
    for scale in (1.0, 2.0):
        np.testing.assert_allclose(
            sim.log_likelihood(theta, x_obs, noise_scale=scale),
            repo_model_module.nonlinear_log_likelihood(theta, x_obs, noise_scale=scale),
            rtol=0,
            atol=0,
        )


def test_linear_simulated_data_matches_repo(repo_model_module, repo_linear):
    sim = LinearGaussianSED()
    theta = repo_model_module.sample_prior(25, repo_linear, rng=np.random.default_rng(7))
    x_repo = repo_model_module.simulate(theta, repo_linear, rng=np.random.default_rng(123))
    x_new = sim.simulate(theta, rng=np.random.default_rng(123))
    np.testing.assert_allclose(x_new, x_repo, rtol=0, atol=0)


def test_nonlinear_simulated_data_matches_repo(repo_model_module):
    sim = NonlinearSED()
    theta = repo_model_module.sample_prior_nonlinear(25, np.random.default_rng(11))
    for kind in ("gaussian", "student_t"):
        for scale in (1.0, 2.0):
            x_repo = repo_model_module.simulate_nonlinear(
                theta, rng=np.random.default_rng(123), noise=kind, noise_scale=scale
            )
            x_new = sim.simulate(
                theta,
                rng=np.random.default_rng(123),
                noise_kind=kind,
                noise_scale=scale,
            )
            np.testing.assert_allclose(x_new, x_repo, rtol=0, atol=0)


def test_exact_posterior_matches_repo(repo_model_module, repo_linear):
    sim = LinearGaussianSED()
    x = repo_model_module.simulate(
        repo_model_module.sample_prior(3, repo_linear, rng=np.random.default_rng(8)),
        repo_linear,
        rng=np.random.default_rng(9),
    )
    for x_i in x:
        m_repo, s_repo = repo_model_module.analytic_posterior(x_i, repo_linear)
        m_new, s_new = exact_posterior(sim, x_i)
        np.testing.assert_allclose(m_new, m_repo, rtol=0, atol=1e-13)
        np.testing.assert_allclose(s_new, s_repo, rtol=0, atol=1e-13)


def test_band_subset_selects_first_k_bands(repo_linear):
    for k in range(1, 6):
        sim = LinearGaussianSED(band_subset=k)
        np.testing.assert_allclose(sim.A, repo_linear["A"][:k], rtol=0, atol=0)
        np.testing.assert_allclose(sim.b, repo_linear["b"][:k], rtol=0, atol=0)
        np.testing.assert_allclose(sim.Sigma_n, repo_linear["Sigma_n"][:k, :k], rtol=0, atol=0)
    # Closed-form MI for a subset matches the subset computation in phase3.
    S0 = repo_linear["Sigma_prior"]
    for k in range(1, 6):
        Ak, Sk = repo_linear["A"][:k], repo_linear["Sigma_n"][:k, :k]
        expected = 0.5 * (
            np.linalg.slogdet(Ak @ S0 @ Ak.T + Sk)[1] - np.linalg.slogdet(Sk)[1]
        )
        assert closed_form_mi_linear_gaussian(LinearGaussianSED(band_subset=k)) == expected
