"""Density-only grid reference.

IMPORTANT (audit lesson from phase4_reference_audit / README): do NOT compare
NPE samples to samples drawn from a grid/lattice reference with C2ST.
Lattice samples are trivially separable from continuous samples even when the
underlying density is correct (linear-Gaussian sanity check: C2ST 0.981 for
lattice cell centres, 0.891 after jitter, while grid coverage was 0.682/0.951).

This module exposes densities / normalized cell probabilities and discrete KL
over grid cells. It intentionally does not provide a sampling API.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp


@dataclass(frozen=True)
class GridReference:
    """A uniform grid over theta with normalized cell probabilities."""

    theta: np.ndarray  # (N, d)
    cell_volume: float
    log_density: np.ndarray  # (N,) unnormalized log density at cell centres
    logp_cell: np.ndarray  # (N,) normalized log cell probabilities

    @property
    def p_cell(self) -> np.ndarray:
        return np.exp(self.logp_cell)

    @classmethod
    def from_log_density(
        cls, theta: np.ndarray, log_density: np.ndarray, cell_volume: float
    ) -> "GridReference":
        log_density = np.asarray(log_density, dtype=float)
        logp_cell = log_density + np.log(cell_volume) - logsumexp(log_density + np.log(cell_volume))
        return cls(
            theta=np.asarray(theta, dtype=float),
            cell_volume=float(cell_volume),
            log_density=log_density,
            logp_cell=logp_cell,
        )


def make_uniform_grid(center: np.ndarray, half_width: np.ndarray, n_per_dim: int) -> tuple[np.ndarray, float]:
    """Uniform d-dimensional grid centred at `center` with +/- half_width."""
    center = np.asarray(center, dtype=float)
    half_width = np.asarray(half_width, dtype=float)
    d = len(center)
    ranges = [np.linspace(center[j] - half_width[j], center[j] + half_width[j], n_per_dim) for j in range(d)]
    mesh = np.meshgrid(*ranges, indexing="ij")
    theta = np.stack([m.ravel() for m in mesh], axis=1)
    cell_volume = float(np.prod([(r[1] - r[0]) for r in ranges]))
    return theta, cell_volume


def discrete_kl(logp_p: np.ndarray, logp_q: np.ndarray) -> float:
    """KL(P || Q) in nats for normalized discrete distributions given as log-probs."""
    p = np.exp(logp_p)
    # ignore impossible p=0 terms; p*log(p/q) is 0 when p==0
    mask = p > 0
    return float(np.sum(p[mask] * (logp_p[mask] - logp_q[mask])))


def grid_from_density_fn(
    log_density_fn,
    center: np.ndarray,
    half_width: np.ndarray,
    n_per_dim: int,
) -> GridReference:
    theta, cell_volume = make_uniform_grid(center, half_width, n_per_dim)
    log_density = np.asarray(log_density_fn(theta), dtype=float)
    return GridReference.from_log_density(theta, log_density, cell_volume)
