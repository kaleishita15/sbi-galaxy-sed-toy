"""Linear-Gaussian toy galaxy SED simulator.

Model (from src/model.py / Phase 1):
    x = A theta + b + eps,   eps ~ N(0, Sigma_n),   theta ~ N(mu0, Sigma0)

Parameters: theta = [log_mass, dust_Av, age]
Bands: u, g, r, i, z (or a prefix subset for MI-by-band-count tests).

The dust and age columns of A are deliberately near-collinear to create an
age--dust degeneracy.
"""

from __future__ import annotations

import numpy as np

from .base import Simulator

# Constants copied exactly from src/model.py.
PARAM_NAMES = ["log_mass", "dust_Av", "age"]
BAND_NAMES = ["u", "g", "r", "i", "z"]

A_FULL = np.array(
    [
        [1.00, -0.30, -0.29],  # u
        [1.00, -0.60, -0.61],  # g
        [1.00, -0.90, -0.88],  # r
        [1.00, -1.20, -1.22],  # i
        [1.00, -1.50, -1.48],  # z
    ],
    dtype=float,
)
B_FULL = np.array([0.50, 0.20, 0.00, -0.10, -0.20], dtype=float)
MU_PRIOR = np.array([10.0, 1.0, 5.0], dtype=float)
SIGMA_PRIOR = np.diag([0.5**2, 0.6**2, 1.5**2])
NOISE_STD_FULL = np.array([0.05, 0.04, 0.04, 0.05, 0.06], dtype=float)


class LinearGaussianSED(Simulator):
    """Linear-Gaussian SED simulator with exact posterior available."""

    def __init__(self, band_subset: int | None = None):
        if band_subset is None:
            k = len(BAND_NAMES)
        else:
            k = int(band_subset)
            if not (1 <= k <= len(BAND_NAMES)):
                raise ValueError(f"band_subset must be in 1..{len(BAND_NAMES)}")
        self.band_subset = k
        self.param_names = list(PARAM_NAMES)
        self.obs_names = list(BAND_NAMES[:k])
        self.A = A_FULL[:k].copy()
        self.b = B_FULL[:k].copy()
        self._mu_prior = MU_PRIOR.copy()
        self._sigma_prior = SIGMA_PRIOR.copy()
        self.noise_std = NOISE_STD_FULL[:k].copy()
        self.Sigma_n = np.diag(self.noise_std**2)

    @property
    def prior_mean(self) -> np.ndarray:
        return self._mu_prior

    @property
    def prior_cov(self) -> np.ndarray:
        return self._sigma_prior

    @property
    def has_exact_posterior(self) -> bool:
        return True

    def simulate(
        self,
        theta: np.ndarray,
        rng: np.random.Generator,
        noise_kind: str = "gaussian",
        noise_scale: float = 1.0,
    ) -> np.ndarray:
        if noise_kind != "gaussian":
            raise ValueError("LinearGaussianSED supports noise_kind='gaussian' only")
        theta = np.atleast_2d(theta)
        mean = theta @ self.A.T + self.b
        cov = (noise_scale**2) * self.Sigma_n
        noise = rng.multivariate_normal(np.zeros(self.obs_dim), cov, size=theta.shape[0])
        x = mean + noise
        # Always (n, obs_dim), matching src/model.py simulate().
        return x

    def to_dict(self) -> dict:
        d = super().to_dict()
        d.update(
            {
                "band_subset": self.band_subset,
                "A": self.A.tolist(),
                "b": self.b.tolist(),
                "noise_std": self.noise_std.tolist(),
            }
        )
        return d
