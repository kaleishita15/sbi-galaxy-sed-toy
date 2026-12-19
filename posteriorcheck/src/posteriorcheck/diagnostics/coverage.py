"""Marginal coverage diagnostics."""

from __future__ import annotations

import numpy as np


def marginal_coverage(
    theta_true: np.ndarray,
    samples: np.ndarray,
    levels: tuple[float, ...] = (0.68, 0.95),
) -> dict[str, np.ndarray | float]:
    """Compute marginal central-interval coverage.

    Parameters
    ----------
    theta_true: (n, d) true parameters.
    samples: (n, s, d) posterior samples per observation.
    levels: central credible interval levels.

    Returns
    -------
    dict with per-dimension and mean coverage for each level.
    """
    theta_true = np.asarray(theta_true)
    samples = np.asarray(samples)
    if theta_true.ndim != 2:
        raise ValueError("theta_true must have shape (n, d)")
    if samples.ndim != 3:
        raise ValueError("samples must have shape (n, s, d)")
    if samples.shape[0] != theta_true.shape[0] or samples.shape[2] != theta_true.shape[1]:
        raise ValueError("shape mismatch between theta_true and samples")

    out: dict[str, np.ndarray | float] = {}
    for level in levels:
        alpha = (1.0 - level) / 2.0
        qlo, qhi = np.quantile(samples, [alpha, 1.0 - alpha], axis=1)  # (n,d)
        covered = (theta_true >= qlo) & (theta_true <= qhi)
        per_dim = covered.mean(axis=0)
        key = str(level).replace(".", "_")
        out[f"coverage_{key}_per_dim"] = per_dim
        out[f"coverage_{key}_mean"] = float(per_dim.mean())
    return out
