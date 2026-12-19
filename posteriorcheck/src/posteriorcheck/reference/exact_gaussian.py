"""Exact posterior for the linear-Gaussian simulator.

For model
    x = A theta + b + eps,   eps ~ N(0, Sigma_n),   theta ~ N(mu0, S0)

the posterior is Gaussian:
    S_post = (S0^{-1} + A^T Sigma_n^{-1} A)^{-1}
    m_post = S_post (S0^{-1} mu0 + A^T Sigma_n^{-1} (x - b))
"""

from __future__ import annotations

import numpy as np

from ..simulators.linear_gaussian import LinearGaussianSED


def exact_posterior(sim: LinearGaussianSED, x_obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (m_post, S_post) for one observation."""
    x_obs = np.asarray(x_obs)
    A, b = sim.A, sim.b
    mu0, S0, Sn = sim.prior_mean, sim.prior_cov, sim.Sigma_n
    S0_inv = np.linalg.inv(S0)
    Sn_inv = np.linalg.inv(Sn)
    S_post = np.linalg.inv(S0_inv + A.T @ Sn_inv @ A)
    m_post = S_post @ (S0_inv @ mu0 + A.T @ Sn_inv @ (x_obs - b))
    return m_post, S_post


def exact_posterior_log_prob(
    sim: LinearGaussianSED, theta: np.ndarray, x_obs: np.ndarray
) -> np.ndarray:
    """Log N(theta | m_post, S_post) for one observation."""
    theta = np.atleast_2d(theta)
    mu, cov = exact_posterior(sim, x_obs)
    d = len(mu)
    inv = np.linalg.inv(cov)
    sign, logdet = np.linalg.slogdet(cov)
    if sign <= 0:
        raise ValueError("posterior covariance not positive definite")
    diff = theta - mu
    return -0.5 * (d * np.log(2 * np.pi) + logdet + np.einsum("ij,jk,ik->i", diff, inv, diff))


def sample_exact_posterior(
    sim: LinearGaussianSED, x_obs: np.ndarray, n: int, rng: np.random.Generator
) -> np.ndarray:
    mu, cov = exact_posterior(sim, x_obs)
    return rng.multivariate_normal(mu, cov, size=n)
