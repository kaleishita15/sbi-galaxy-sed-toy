"""Nonlinear toy galaxy SED simulator (log-flux observation space).

Canonical convention (from src/model.py / phase4 refined scripts):
    flux = 10**logM * base(age) * 10**(-0.4 * k_b * A_V)
    x = log10(flux / FLUX_SCALE) + eps

Noise is added in log10-flux (dex) space:
    eps ~ N(0, (noise_scale * SIGMA_LOG)^2)  for Gaussian
    eps ~ standardized_t(nu=3) * noise_scale * SIGMA_LOG  for Student-t

The standardized Student-t uses t(nu=3) / sqrt(3), so it has unit variance
before scaling (Var[t_3] = nu/(nu-2) = 3).

"Underestimated noise" experiment convention: train/assume noise_scale=1.0,
test on actual noise_scale=2.0 (true sigma is 2x assumed).
"""

from __future__ import annotations

import numpy as np

from .base import Simulator

PARAM_NAMES = ["log_mass", "dust_Av", "age"]
BAND_NAMES = ["u", "g", "r", "i", "z"]

NONLINEAR_MU_PRIOR = np.array([10.0, 1.0, 5.0], dtype=float)
NONLINEAR_SIGMA_PRIOR = np.diag([0.5**2, 0.6**2, 1.5**2])
EXTINCTION_KB = np.array([4.8, 3.6, 2.8, 2.0, 1.4], dtype=float)
FLUX_SCALE = 1e9
# Roughly 0.8%, 0.7%, ..., of flux in natural-log units, expressed in dex.
SIGMA_LOG = np.array([0.8, 0.7, 0.6, 0.6, 0.7]) * 0.02 / np.log(10)


class NonlinearSED(Simulator):
    """Nonlinear log-flux SED simulator (no exact posterior)."""

    def __init__(self, noise_scale: float = 1.0, noise_kind: str = "gaussian"):
        self.param_names = list(PARAM_NAMES)
        self.obs_names = list(BAND_NAMES)
        self._mu_prior = NONLINEAR_MU_PRIOR.copy()
        self._sigma_prior = NONLINEAR_SIGMA_PRIOR.copy()
        self.k_b = EXTINCTION_KB.copy()
        self.flux_scale = float(FLUX_SCALE)
        self.sigma_log = SIGMA_LOG.copy()
        self.noise_scale = float(noise_scale)
        self.noise_kind = str(noise_kind)

    @property
    def prior_mean(self) -> np.ndarray:
        return self._mu_prior

    @property
    def prior_cov(self) -> np.ndarray:
        return self._sigma_prior

    @property
    def has_exact_posterior(self) -> bool:
        return False

    def flux_mean(self, theta: np.ndarray) -> np.ndarray:
        theta = np.atleast_2d(theta)
        logM, Av, age = theta[:, 0], theta[:, 1], theta[:, 2]
        base = np.stack(
            [
                np.ones_like(age) * 0.8,
                np.ones_like(age) * 0.9,
                np.ones_like(age) * 1.0,
                np.ones_like(age) * 0.9 + 0.02 * age,
                np.ones_like(age) * 0.7 + 0.04 * age,
            ],
            axis=1,
        )
        atten = 10 ** (-0.4 * self.k_b[None, :] * Av[:, None])
        return (10**logM)[:, None] * base * atten

    def mean_logx(self, theta: np.ndarray) -> np.ndarray:
        return np.log10(np.maximum(self.flux_mean(theta), 1e-12) / self.flux_scale)

    def simulate(
        self,
        theta: np.ndarray,
        rng: np.random.Generator,
        noise_kind: str | None = None,
        noise_scale: float | None = None,
    ) -> np.ndarray:
        kind = self.noise_kind if noise_kind is None else noise_kind
        scale = self.noise_scale if noise_scale is None else float(noise_scale)
        theta = np.atleast_2d(theta)
        mu = self.mean_logx(theta)
        # Multiplication order matches src/model.py exactly (bitwise-identical
        # draws from an identical Generator seed).
        if kind == "gaussian":
            eps = rng.standard_normal(mu.shape) * self.sigma_log[None, :] * scale
        elif kind == "student_t":
            # standardized t(nu=3): divide by sqrt(Var[t_3]) = sqrt(3)
            eps = rng.standard_t(3, size=mu.shape) / np.sqrt(3) * self.sigma_log[None, :] * scale
        else:
            raise ValueError(f"unknown noise_kind: {kind}")
        x = mu + eps
        # Always (n, obs_dim), matching src/model.py simulate_nonlinear().
        return x

    def log_prior(self, theta: np.ndarray) -> np.ndarray:
        theta = np.atleast_2d(theta)
        dmu = theta - self.prior_mean
        inv = np.linalg.inv(self.prior_cov)
        return -0.5 * np.einsum("ij,jk,ik->i", dmu, inv, dmu)

    def log_likelihood(self, theta: np.ndarray, x_obs: np.ndarray, noise_scale: float | None = None) -> np.ndarray:
        """Gaussian log-likelihood in log-flux space (canonical)."""
        scale = self.noise_scale if noise_scale is None else float(noise_scale)
        theta = np.atleast_2d(theta)
        mu = self.mean_logx(theta)
        sigma = self.sigma_log[None, :] * scale
        diff = x_obs[None, :] - mu
        return -0.5 * np.sum((diff / sigma) ** 2 + 2 * np.log(sigma), axis=1)

    def to_dict(self) -> dict:
        d = super().to_dict()
        d.update(
            {
                "noise_kind": self.noise_kind,
                "noise_scale": self.noise_scale,
                "k_b": self.k_b.tolist(),
                "flux_scale": self.flux_scale,
                "sigma_log": self.sigma_log.tolist(),
            }
        )
        return d
