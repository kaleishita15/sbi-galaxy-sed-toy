"""Simulation-based calibration (SBC) rank diagnostics."""

from __future__ import annotations

import numpy as np


def sbc_ranks(theta_true: np.ndarray, samples: np.ndarray) -> np.ndarray:
    """Fractional rank of true value among posterior samples.

    For each dimension, rank = mean(samples < theta_true). Under perfect
    calibration this is approximately Uniform(0,1).

    Parameters
    ----------
    theta_true: (n, d)
    samples: (n, s, d)

    Returns
    -------
    ranks: (n, d)
    """
    theta_true = np.asarray(theta_true)
    samples = np.asarray(samples)
    if theta_true.ndim != 2 or samples.ndim != 3:
        raise ValueError("theta_true must be (n,d) and samples must be (n,s,d)")
    return np.mean(samples < theta_true[:, None, :], axis=1)


def sbc_rank_mean(theta_true: np.ndarray, samples: np.ndarray) -> np.ndarray:
    """Per-dimension mean rank (should be ~0.5)."""
    return sbc_ranks(theta_true, samples).mean(axis=0)
