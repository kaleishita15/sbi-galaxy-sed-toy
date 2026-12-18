"""Toy galaxy SED forward models.

Linear model (Phases 1--3):
    x = A @ theta + b + eps,  eps ~ N(0, Sigma_n)

Nonlinear model (Phase 4):
    flux = 10**logM * base(age) * 10**(-0.4 * k_b * A_V)
    x = log10(flux / FLUX_SCALE) + eps,  eps ~ N(0, SIGMA_LOG**2)

The dust and age columns of the linear design matrix are deliberately close to
collinear so the age--dust degeneracy is present by construction. Random seeds
are set in the scripts, not here.
"""

import numpy as np

# Parameters: theta = [logM, A_V, age]
PARAM_NAMES = ["log_mass", "dust_Av", "age"]
BAND_NAMES = ["u", "g", "r", "i", "z"]


# ---------------------------------------------------------------------------
# Linear-Gaussian model
# ---------------------------------------------------------------------------


def get_model():
    """Return components of the linear-Gaussian toy SED model."""
    A = np.array([
        [1.00, -0.30, -0.29],  # u
        [1.00, -0.60, -0.61],  # g
        [1.00, -0.90, -0.88],  # r
        [1.00, -1.20, -1.22],  # i
        [1.00, -1.50, -1.48],  # z
    ], dtype=float)

    b = np.array([0.50, 0.20, 0.00, -0.10, -0.20], dtype=float)
    mu_prior = np.array([10.0, 1.0, 5.0], dtype=float)  # logM, A_V, age (Gyr)
    Sigma_prior = np.diag([0.5**2, 0.6**2, 1.5**2])

    noise_std = np.array([0.05, 0.04, 0.04, 0.05, 0.06], dtype=float)
    Sigma_n = np.diag(noise_std**2)

    return {
        "A": A,
        "b": b,
        "mu_prior": mu_prior,
        "Sigma_prior": Sigma_prior,
        "Sigma_n": Sigma_n,
        "noise_std": noise_std,
        "param_names": PARAM_NAMES,
        "band_names": BAND_NAMES,
    }


def sample_prior(n, model, rng=None):
    """Draw theta from the linear model's Gaussian prior."""
    rng = np.random.default_rng(rng)
    return rng.multivariate_normal(model["mu_prior"], model["Sigma_prior"], size=n)


def simulate(theta, model, rng=None):
    """Simulate observations x for theta with shape (n, d) or (d,)."""
    rng = np.random.default_rng(rng)
    theta = np.atleast_2d(theta)
    A, b, Sigma_n = model["A"], model["b"], model["Sigma_n"]
    mean = theta @ A.T + b
    noise = rng.multivariate_normal(np.zeros(A.shape[0]), Sigma_n, size=theta.shape[0])
    return mean + noise


def analytic_posterior(x, model):
    """Analytic posterior mean and covariance for one observation x."""
    A, b = model["A"], model["b"]
    mu0, S0, Sn = model["mu_prior"], model["Sigma_prior"], model["Sigma_n"]
    S0_inv = np.linalg.inv(S0)
    Sn_inv = np.linalg.inv(Sn)
    Spost = np.linalg.inv(S0_inv + A.T @ Sn_inv @ A)
    mpost = Spost @ (S0_inv @ mu0 + A.T @ Sn_inv @ (x - b))
    return mpost, Spost


def posterior_predictive_moments(model):
    """Marginal moments of x under the linear-Gaussian joint model."""
    A, b = model["A"], model["b"]
    mu0, S0, Sn = model["mu_prior"], model["Sigma_prior"], model["Sigma_n"]
    mu_x = A @ mu0 + b
    Sx = A @ S0 @ A.T + Sn
    return mu_x, Sx


def collinearity_diagnostics(model):
    """Condition number and dust/age column geometry of A."""
    A = model["A"]
    cond = float(np.linalg.cond(A))
    dust, age = A[:, 1], A[:, 2]
    corr = float(np.corrcoef(dust, age)[0, 1])
    cosang = np.dot(dust, age) / (np.linalg.norm(dust) * np.linalg.norm(age))
    angle_deg = float(np.degrees(np.arccos(np.clip(cosang, -1, 1))))
    return {
        "A_condition_number": cond,
        "dust_age_column_corr": corr,
        "dust_age_angle_deg": angle_deg,
    }


# ---------------------------------------------------------------------------
# Nonlinear model
# ---------------------------------------------------------------------------

NONLINEAR_MU_PRIOR = np.array([10.0, 1.0, 5.0], dtype=float)
NONLINEAR_SIGMA_PRIOR = np.diag([0.5**2, 0.6**2, 1.5**2])
EXTINCTION_KB = np.array([4.8, 3.6, 2.8, 2.0, 1.4], dtype=float)
FLUX_SCALE = 1e9

# The simulator adds noise in log10(flux / FLUX_SCALE), i.e. in dex. These
# values are roughly 0.8%, 0.7%, ..., of flux in natural-log units.
SIGMA_LOG = np.array([0.8, 0.7, 0.6, 0.6, 0.7]) * 0.02 / np.log(10)


def sample_prior_nonlinear(n, rng=None):
    """Draw theta from the nonlinear model's Gaussian prior."""
    rng = np.random.default_rng(rng)
    return rng.multivariate_normal(NONLINEAR_MU_PRIOR, NONLINEAR_SIGMA_PRIOR, size=n)


def nonlinear_flux_mean(theta):
    """Mean linear flux: 10**logM * base(age) * 10**(-0.4 k_b A_V)."""
    theta = np.atleast_2d(theta)
    logM, Av, age = theta[:, 0], theta[:, 1], theta[:, 2]
    base = np.stack([
        np.ones_like(age) * 0.8,
        np.ones_like(age) * 0.9,
        np.ones_like(age) * 1.0,
        np.ones_like(age) * 0.9 + 0.02 * age,
        np.ones_like(age) * 0.7 + 0.04 * age,
    ], axis=1)
    atten = 10 ** (-0.4 * EXTINCTION_KB[None, :] * Av[:, None])
    return (10 ** logM)[:, None] * base * atten


def nonlinear_mean_logx(theta):
    """Mean observation x = log10(flux / FLUX_SCALE)."""
    return np.log10(np.maximum(nonlinear_flux_mean(theta), 1e-12) / FLUX_SCALE)


def simulate_nonlinear(theta, rng=None, noise="gaussian", noise_scale=1.0):
    """Simulate nonlinear log-flux observations.

    noise:
      - "gaussian": N(0, SIGMA_LOG * noise_scale)
      - "student_t": standardized t_nu=3 with the same scale
    """
    rng = np.random.default_rng(rng) if rng is None else rng
    if not isinstance(rng, np.random.Generator):
        rng = np.random.default_rng(rng)

    mu = nonlinear_mean_logx(theta)
    if noise == "gaussian":
        eps = rng.standard_normal(mu.shape) * SIGMA_LOG[None, :] * noise_scale
    elif noise == "student_t":
        eps = rng.standard_t(3, size=mu.shape) / np.sqrt(3) * SIGMA_LOG[None, :] * noise_scale
    else:
        raise ValueError(f"unknown noise type: {noise}")
    return mu + eps


def nonlinear_log_prior(theta):
    """Log prior density at theta for the nonlinear model."""
    theta = np.atleast_2d(theta)
    dmu = theta - NONLINEAR_MU_PRIOR
    inv = np.linalg.inv(NONLINEAR_SIGMA_PRIOR)
    return -0.5 * np.einsum("ij,jk,ik->i", dmu, inv, dmu)


def nonlinear_log_likelihood(theta, x_obs, noise_scale=1.0):
    """Log Gaussian likelihood on the log-flux observation scale."""
    mu = nonlinear_mean_logx(theta)
    sigma = SIGMA_LOG[None, :] * noise_scale
    diff = x_obs[None, :] - mu
    return -0.5 * np.sum((diff / sigma) ** 2 + 2 * np.log(sigma), axis=1)
