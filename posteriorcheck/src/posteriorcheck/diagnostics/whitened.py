"""Whitened residual and posterior-consistency checks (Phase 1)."""

from __future__ import annotations

import numpy as np

from ..reference.exact_gaussian import exact_posterior
from ..simulators.linear_gaussian import LinearGaussianSED


def whitened_residuals(sim: LinearGaussianSED, theta: np.ndarray, x: np.ndarray) -> dict:
    theta = np.atleast_2d(theta)
    x = np.atleast_2d(x)
    resid = x - (theta @ sim.A.T + sim.b)
    whitened = resid / sim.noise_std
    return {
        "overall_mean": float(whitened.mean()),
        "overall_var": float(whitened.var(ddof=0)),
        "per_band_mean": whitened.mean(axis=0),
        "per_band_var": whitened.var(axis=0, ddof=0),
        "whitened": whitened,
    }


def posterior_consistency(
    sim: LinearGaussianSED,
    theta: np.ndarray,
    x: np.ndarray,
    rng: np.random.Generator,
    n_subset: int | None = None,
) -> dict:
    """Posterior-z check and sensitivity perturbation.

    Sensitivity check shifts posterior mean by delta_mu=[0,0.5,0.5] (dust, age),
    about one posterior std in the degenerate direction, and should reduce coverage.
    """
    theta = np.atleast_2d(theta)
    x = np.atleast_2d(x)
    n = theta.shape[0]
    if n_subset is None or n_subset >= n:
        idx = np.arange(n)
    else:
        idx = rng.choice(n, size=n_subset, replace=False)

    post_means = []
    post_covs = []
    for i in idx:
        m, c = exact_posterior(sim, x[i])
        post_means.append(m)
        post_covs.append(c)
    post_means = np.asarray(post_means)
    post_covs = np.asarray(post_covs)
    err = theta[idx] - post_means
    post_std = np.sqrt(np.array([np.diag(c) for c in post_covs]))
    z = err / post_std

    delta_mu = np.array([0.0, 0.5, 0.5])
    z_perturbed = (theta[idx] - (post_means + delta_mu)) / post_std
    cov68 = np.mean(np.abs(z) <= 1.0, axis=0)
    cov95 = np.mean(np.abs(z) <= 1.959963984540054, axis=0)
    cov68_p = np.mean(np.abs(z_perturbed) <= 1.0, axis=0)
    cov95_p = np.mean(np.abs(z_perturbed) <= 1.959963984540054, axis=0)
    return {
        "n_subset": int(len(idx)),
        "posterior_z_mean": z.mean(axis=0),
        "posterior_z_var": z.var(axis=0, ddof=0),
        "coverage68_per_dim": cov68,
        "coverage95_per_dim": cov95,
        "perturbed_delta_mu": delta_mu,
        "perturbed_coverage68_per_dim": cov68_p,
        "perturbed_coverage95_per_dim": cov95_p,
        "perturbed_coverage68_mean": float(cov68_p.mean()),
        "perturbed_coverage95_mean": float(cov95_p.mean()),
    }
