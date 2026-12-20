"""Posterior comparison diagnostics (Phase 2 protocol)."""

from __future__ import annotations

import numpy as np

from ..reference.exact_gaussian import exact_posterior
from ..simulators.linear_gaussian import LinearGaussianSED


def gaussian_kl(mu_p: np.ndarray, cov_p: np.ndarray, mu_q: np.ndarray, cov_q: np.ndarray) -> float:
    """KL(N(mu_p, cov_p) || N(mu_q, cov_q)) in nats, as in phase2_train_eval.py."""
    d = len(mu_p)
    cov_q_inv = np.linalg.inv(cov_q)
    _, logdet_p = np.linalg.slogdet(cov_p)
    _, logdet_q = np.linalg.slogdet(cov_q)
    trace = np.trace(cov_q_inv @ cov_p)
    quad = (mu_q - mu_p).T @ cov_q_inv @ (mu_q - mu_p)
    return float(0.5 * (logdet_q - logdet_p - d + trace + quad))


def compare_npe_to_exact(
    sim: LinearGaussianSED,
    posterior,
    x_obs: np.ndarray,
    rng: np.random.Generator,
    n_samples: int = 2000,
    sample_seed: int = 0,
    c2st_seed: int | None = None,
) -> dict:
    """Compare NPE and exact posterior for one observation.

    All stochastic inputs are explicit: `rng` supplies the exact-posterior draws
    (and, by default, the C2ST seed), while `sample_seed` controls NPE sampling.
    """
    from ..inference.npe import sample_npe
    from .c2st import c2st

    mu_true, cov_true = exact_posterior(sim, x_obs)
    npe_samples = sample_npe(posterior, x_obs, n_samples, seed=sample_seed)
    true_samples = rng.multivariate_normal(mu_true, cov_true, size=n_samples)
    if c2st_seed is None:
        c2st_seed = int(rng.integers(0, 1_000_000))

    mu_npe = npe_samples.mean(axis=0)
    std_npe = npe_samples.std(axis=0)
    std_true = np.sqrt(np.diag(cov_true))
    cov_npe = np.cov(npe_samples.T) + 1e-8 * np.eye(len(mu_true))
    return {
        "c2st": c2st(true_samples, npe_samples, seed=c2st_seed),
        "mean_err_l2": float(np.linalg.norm(mu_npe - mu_true)),
        "width_rel_err_per_dim": (np.abs(std_npe - std_true) / std_true).tolist(),
        "kl_exact_to_npe_gauss_approx": gaussian_kl(mu_true, cov_true, mu_npe, cov_npe),
        "mu_true": mu_true.tolist(),
        "mu_npe": mu_npe.tolist(),
    }
