"""Mutual-information diagnostics.

For the linear-Gaussian model, the closed-form mutual information is
    I(theta; x) = 0.5 * (logdet(S_x) - logdet(Sigma_n)),
where S_x = A S0 A^T + Sigma_n. Units are nats.

The Gaussian-entropy NPE estimate uses
    I_hat = H(theta) - E_x[H_hat(theta|x)],   H_hat from Gaussian fit to samples.
This agrees well in this repo partly because the true posterior is Gaussian; it
checks posterior covariance, not general non-Gaussian entropy estimation.

The kNN (Kozachenko-Leonenko) entropy estimator is included as a diagnostic but
is flagged unreliable here: it produced negative MI in the Phase 3 run.
"""

from __future__ import annotations

import math

import numpy as np

from ..simulators.linear_gaussian import LinearGaussianSED


def gaussian_entropy(cov: np.ndarray) -> float:
    sign, logdet = np.linalg.slogdet(cov)
    if sign <= 0:
        raise ValueError("covariance must be positive definite")
    d = cov.shape[0]
    return 0.5 * (d * np.log(2 * np.pi * np.e) + logdet)


def closed_form_mi_linear_gaussian(sim: LinearGaussianSED) -> float:
    """Closed-form I(theta;x) in nats for linear-Gaussian simulator."""
    A = sim.A
    S0 = sim.prior_cov
    Sn = sim.Sigma_n
    Sx = A @ S0 @ A.T + Sn
    return 0.5 * (np.linalg.slogdet(Sx)[1] - np.linalg.slogdet(Sn)[1])


def closed_form_mi_by_band_count(sim_full: LinearGaussianSED) -> list[float]:
    """MI for first k bands, k=1..n_bands (as in phase3_calibration_info.py)."""
    from ..simulators.linear_gaussian import LinearGaussianSED as _LGS

    out = []
    for k in range(1, len(sim_full.obs_names) + 1):
        out.append(closed_form_mi_linear_gaussian(_LGS(band_subset=k)))
    return out


def knn_entropy(samples: np.ndarray, k: int = 5) -> float:
    """kNN entropy diagnostic (nats), reproducing scripts/phase3_calibration_info.py.

    This is the repo's Kozachenko-Leonenko-style estimator, copied verbatim so
    historical numbers can be reproduced. It is DIAGNOSTIC ONLY: it produced a
    negative information estimate in Phase 3 and is not used for reported MI.
    """
    from scipy.special import digamma
    from scipy.spatial import cKDTree

    x = np.asarray(samples)
    n, d = x.shape
    if n <= k:
        return float("nan")
    tree = cKDTree(x)
    dist, _ = tree.query(x, k=k + 1)
    r = dist[:, k]  # kth neighbour excluding self
    vol = np.pi ** (d / 2) / math.gamma(d / 2 + 1)
    h = -np.mean(np.log(r**d + 1e-300)) + digamma(k) + np.log(vol)
    return float(h)


def gaussian_mi_from_samples(
    prior_cov: np.ndarray,
    posterior_samples: list[np.ndarray] | np.ndarray,
) -> dict[str, float]:
    """Estimate MI as prior entropy minus mean Gaussian posterior entropy."""
    prior_h = gaussian_entropy(prior_cov)
    post_h = []
    for s in posterior_samples:
        s = np.asarray(s)
        cov_s = np.cov(s.T)
        cov_s = cov_s + 1e-8 * np.eye(cov_s.shape[0])
        post_h.append(gaussian_entropy(cov_s))
    post_h = np.asarray(post_h)
    return {
        "prior_entropy": float(prior_h),
        "posterior_entropy_gauss_mean": float(post_h.mean()),
        "mi_gauss_mean": float(prior_h - post_h.mean()),
        "mi_gauss_median": float(prior_h - np.median(post_h)),
    }
