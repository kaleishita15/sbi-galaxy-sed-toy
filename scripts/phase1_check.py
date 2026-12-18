import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from model import (
    analytic_posterior,
    collinearity_diagnostics,
    get_model,
    posterior_predictive_moments,
    sample_prior,
    simulate,
)

QUICK = os.environ.get("SBI_SED_QUICK", "0") == "1"
TAG = "_quick" if QUICK else ""


def main():
    rng = np.random.default_rng(42)
    model = get_model()
    A = model["A"]
    b = model["b"]
    Sn = model["Sigma_n"]
    noise_std = model["noise_std"]

    n = 20_000 if QUICK else 100_000
    theta = sample_prior(n, model, rng=rng)
    x = simulate(theta, model, rng=rng)

    # Forward-model residuals (observation noise): should be N(0, Sigma_n)
    resid = x - (theta @ A.T + b)
    whitened = resid / noise_std  # since Sigma_n is diagonal

    per_band_mean = whitened.mean(axis=0)
    per_band_var = whitened.var(axis=0, ddof=0)
    overall_mean = float(whitened.mean())
    overall_var = float(whitened.var(ddof=0))

    # Also check full-cov whitening (robust/general)
    L = np.linalg.cholesky(Sn)
    whitened_full = np.linalg.solve(L, resid.T).T
    full_mean = whitened_full.mean(axis=0)
    full_var = whitened_full.var(axis=0, ddof=0)
    cov_whitened = np.cov(whitened_full.T)

    # Posterior consistency check: for draws from joint prior,
    # theta - m_post(x) should have mean ~0 and covariance matching average Sigma_post
    # (spot-check on subset for speed)
    m = 500 if QUICK else 2000
    idx = rng.choice(n, size=m, replace=False)
    post_means = []
    post_covs = []
    for i in idx:
        mpost, spost = analytic_posterior(x[i], model)
        post_means.append(mpost)
        post_covs.append(spost)
    post_means = np.array(post_means)
    post_covs = np.array(post_covs)
    mean_post_cov = post_covs.mean(axis=0)
    err = theta[idx] - post_means
    empirical_err_cov = np.cov(err.T)
    err_mean = err.mean(axis=0)
    # normalized posterior errors (z-score per dimension using posterior std)
    post_std = np.sqrt(np.array([np.diag(c) for c in post_covs]))
    z_post = err / post_std
    post_z_mean = z_post.mean(axis=0)
    post_z_var = z_post.var(axis=0, ddof=0)

    # Sensitivity check: shift the posterior mean by 0.5 in dust and age.
    # This is about one posterior standard deviation along the degenerate
    # direction, and should visibly break marginal coverage.
    delta_mu = np.array([0.0, 0.5, 0.5])
    z_perturbed = (theta[idx] - (post_means + delta_mu)) / post_std
    cov68_correct = np.mean(np.abs(z_post) <= 1.0, axis=0)
    cov95_correct = np.mean(np.abs(z_post) <= 1.959963984540054, axis=0)
    cov68_perturbed = np.mean(np.abs(z_perturbed) <= 1.0, axis=0)
    cov95_perturbed = np.mean(np.abs(z_perturbed) <= 1.959963984540054, axis=0)

    # Marginal x moments check (sanity)
    mu_x_pred, Sx_pred = posterior_predictive_moments(model)
    mu_x_emp = x.mean(axis=0)
    Sx_emp = np.cov(x.T)

    diag = collinearity_diagnostics(model)

    # Pass criteria from plan
    mean_ok = abs(overall_mean) <= 0.05
    var_ok = 0.95 <= overall_var <= 1.05
    per_band_ok = bool(np.all(np.abs(per_band_mean) <= 0.05) and np.all((per_band_var >= 0.95) & (per_band_var <= 1.05)))

    summary = {
        "n_draws": n,
        "bands": model["band_names"],
        "params": model["param_names"],
        "collinearity": diag,
        "noise_whitening": {
            "overall_mean": overall_mean,
            "overall_var": overall_var,
            "per_band_mean": per_band_mean.tolist(),
            "per_band_var": per_band_var.tolist(),
            "full_whitened_mean": full_mean.tolist(),
            "full_whitened_var": full_var.tolist(),
            "whitened_covariance": cov_whitened.tolist(),
        },
        "posterior_consistency_subset": {
            "n_subset": int(m),
            "posterior_error_mean": err_mean.tolist(),
            "posterior_z_mean": post_z_mean.tolist(),
            "posterior_z_var": post_z_var.tolist(),
            "mean_posterior_cov_diag": np.diag(mean_post_cov).tolist(),
            "empirical_error_cov_diag": np.diag(empirical_err_cov).tolist(),
            "marginal_coverage68_per_dim": cov68_correct.tolist(),
            "marginal_coverage95_per_dim": cov95_correct.tolist(),
        },
        "sensitivity_perturbed_posterior": {
            "delta_mu": delta_mu.tolist(),
            "marginal_coverage68_per_dim": cov68_perturbed.tolist(),
            "marginal_coverage95_per_dim": cov95_perturbed.tolist(),
            "marginal_coverage68_mean": float(cov68_perturbed.mean()),
            "marginal_coverage95_mean": float(cov95_perturbed.mean()),
        },
        "marginal_x_check": {
            "pred_mean": mu_x_pred.tolist(),
            "emp_mean": mu_x_emp.tolist(),
            "pred_var": np.diag(Sx_pred).tolist(),
            "emp_var": np.diag(Sx_emp).tolist(),
        },
        "pass_criteria": {
            "overall_mean_within_0.05": mean_ok,
            "overall_var_within_0.95_1.05": var_ok,
            "per_band_pass": per_band_ok,
            "overall_pass": bool(mean_ok and var_ok and per_band_ok),
        },
    }

    out_path = os.path.join(ROOT, "results", f"phase1_validation{TAG}.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("=== Phase 1 validation ===")
    print(f"n_draws: {n}")
    print(f"A condition number: {diag['A_condition_number']:.2f}")
    print(f"dust-age column corr: {diag['dust_age_column_corr']:.6f} (angle {diag['dust_age_angle_deg']:.3f} deg)")
    print(f"whitened residual overall mean: {overall_mean:.6f}")
    print(f"whitened residual overall var:  {overall_var:.6f}")
    print("per-band mean:", np.array2string(per_band_mean, precision=6))
    print("per-band var: ", np.array2string(per_band_var, precision=6))
    print(f"PASS mean within +/-0.05: {mean_ok}")
    print(f"PASS var within 0.95-1.05: {var_ok}")
    print(f"PASS per-band: {per_band_ok}")
    print(f"OVERALL PASS: {summary['pass_criteria']['overall_pass']}")
    print(f"posterior-z mean/var: {post_z_mean} / {post_z_var}")
    print(f"perturbed posterior coverage68/95 means: "
          f"{cov68_perturbed.mean():.3f} / {cov95_perturbed.mean():.3f}")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
