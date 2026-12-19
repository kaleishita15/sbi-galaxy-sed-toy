"""Simulator interface.

Diagnostics and inference code depend on this interface, not on concrete simulator
internals, so new simulators can be added without touching diagnostics.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np


class Simulator(ABC):
    """Abstract simulator with a Gaussian prior and stochastic observations."""

    param_names: list[str]
    obs_names: list[str]

    @property
    def param_dim(self) -> int:
        return len(self.param_names)

    @property
    def obs_dim(self) -> int:
        return len(self.obs_names)

    @property
    @abstractmethod
    def prior_mean(self) -> np.ndarray:
        ...

    @property
    @abstractmethod
    def prior_cov(self) -> np.ndarray:
        ...

    @property
    def has_exact_posterior(self) -> bool:
        return False

    def sample_prior(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return rng.multivariate_normal(self.prior_mean, self.prior_cov, size=n)

    @abstractmethod
    def simulate(
        self,
        theta: np.ndarray,
        rng: np.random.Generator,
        noise_kind: str = "gaussian",
        noise_scale: float = 1.0,
    ) -> np.ndarray:
        """Simulate observations for theta.

        Parameters
        ----------
        theta: array shape (n, param_dim) or (param_dim,)
        rng: numpy Generator (explicit; no global state)
        noise_kind: simulator-specific noise family
        noise_scale: multiplicative scale on the simulator's canonical noise
            (e.g. 2.0 means true noise is twice the assumed/training noise).
        """

    def to_dict(self) -> dict[str, Any]:
        return {
            "class": self.__class__.__name__,
            "param_names": list(self.param_names),
            "obs_names": list(self.obs_names),
            "prior_mean": self.prior_mean.tolist(),
            "prior_cov": self.prior_cov.tolist(),
            "has_exact_posterior": self.has_exact_posterior,
        }
