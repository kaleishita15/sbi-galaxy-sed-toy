"""Phase 4 refined checks: density KL and NPE-only misspecification coverage.

Key changes relative to the early Phase 4 attempt:
- The grid is compared by discrete density/quadrature KL, not C2ST against
  lattice samples. No posterior samples are drawn from the grid here.
- The quadrature is validated on the Phase 1 model, where the exact posterior
  is known.
- The nonlinear simulator convention is shared with all other Phase 4 scripts
  via src/model.py.
- Misspecification degradation is measured with NPE-only coverage against the
  simulator's true theta, so no reference sampler is needed.

Run from the repo root:
    python scripts/phase4_density_and_misspec.py

Set SBI_SED_QUICK=1 for a smaller run that writes *_quick outputs.
"""

import json
import os
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.special import logsumexp
from sbi import utils as sbi_utils
from sbi.inference import NPE
from sbi.neural_nets import MAFConfig

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from model import (  # noqa: E402
    EXTINCTION_KB,
    NONLINEAR_MU_PRIOR,
    NONLINEAR_SIGMA_PRIOR,
    PARAM_NAMES,
    SIGMA_LOG,
    analytic_posterior,
    get_model,
    nonlinear_log_likelihood,
    nonlinear_log_prior,
    sample_prior as sample_prior_linear,
    sample_prior_nonlinear,
    simulate as simulate_linear,
    simulate_nonlinear,
)

QUICK = os.environ.get("SBI_SED_QUICK", "0") == "1"
TAG = "_quick" if QUICK else ""


def build_gaussian_prior():
    from torch.distributions import MultivariateNormal

    return sbi_utils.process_prior(
        MultivariateNormal(
            loc=torch.tensor(NONLINEAR_MU_PRIOR, dtype=torch.float32),
            covariance_matrix=torch.tensor(NONLINEAR_SIGMA_PRIOR, dtype=torch.float32),
        )
    )[0]


def coverage(theta_true, samples, level):
    qlo, qhi = np.quantile(samples, [(1 - level) / 2, (1 + level) / 2], axis=0)
    return np.mean((theta_true >= qlo) & (theta_true <= qhi), axis=0)


def gaussian_logpdf(x, mu, cov):
    x = np.atleast_2d(x)
    d = len(mu)
    inv = np.linalg.inv(cov)
    _, logdet = np.linalg.slogdet(cov)
    diff = x - mu
    return -0.5 * (d * np.log(2 * np.pi) + logdet + np.einsum("ij,jk,ik->i", diff, inv, diff))


def adaptive_grid(center, width, n):
    """Uniform 3D grid centered on the posterior mass."""
    ranges = [np.linspace(center[j] - width[j], center[j] + width[j], n) for j in range(3)]
    mesh = np.meshgrid(*ranges, indexing="ij")
    theta = np.stack([m.ravel() for m in mesh], axis=1)
    cell_volume = np.prod([r[1] - r[0] for r in ranges])
    return theta, cell_volume


def cell_logp(log_density, cell_volume):
    """Turn densities at cell centres into normalized cell probabilities."""
    log_cell = log_density + np.log(cell_volume)
    return log_cell - logsumexp(log_cell)


def discrete_kl(logp_p_cells, logp_q_cells):
    """KL(p_cells || q_cells) in nats, both inputs normalized in log space."""
    p = np.exp(logp_p_cells)
    return float(np.sum(p * (logp_p_cells - logp_q_cells)))


def exact_linear_grid_logdensity(theta, x_obs, model):
    A, b = model["A"], model["b"]
    mu0 = model["mu_prior"]
    diff = x_obs[None, :] - (theta @ A.T + b)
    loglik = -0.5 * np.einsum("ij,jk,ik->i", diff, np.linalg.inv(model["Sigma_n"]), diff)
    dmu = theta - mu0
    logprior = -0.5 * np.einsum("ij,jk,ik->i", dmu, np.linalg.inv(model["Sigma_prior"]), dmu)
    return loglik + logprior


def nonlinear_grid_logdensity(theta, x_obs, noise_scale=1.0):
    return (
        nonlinear_log_likelihood(theta, x_obs, noise_scale=noise_scale)
        + nonlinear_log_prior(theta)
    )


def npe_log_prob(posterior, theta, x_obs, batch_size=5000):
    vals = []
    xt = torch.tensor(x_obs, dtype=torch.float32)
    with torch.no_grad():
        for i in range(0, len(theta), batch_size):
            tt = torch.tensor(theta[i:i + batch_size], dtype=torch.float32)
            lp = posterior.log_prob(tt, x=xt, norm_posterior=False)
            vals.append(lp.cpu().numpy())
    return np.concatenate(vals).astype(float)


def main():
    out = {"phase": 4, "audit": "density_kl_and_misspec", "param_names": PARAM_NAMES, "quick": QUICK}

    # ---- 1) Validate quadrature on Phase 1 ----
    print("=== 1) Quadrature validation on the Phase 1 linear-Gaussian model ===")
    model = get_model()
    n_val = 5 if QUICK else 20
    grid_sizes = [21, 31] if QUICK else [31, 51]
    th_val = sample_prior_linear(n_val, model, rng=np.random.default_rng(900))
    x_val = simulate_linear(th_val, model, rng=np.random.default_rng(901))

    kl_phase1 = []
    for grid_n in grid_sizes:
        vals = []
        for i in range(n_val):
            mu, cov = analytic_posterior(x_val[i], model)
            std = np.sqrt(np.diag(cov))
            theta_grid, cell_vol = adaptive_grid(mu, 4 * std, grid_n)

            log_grid = exact_linear_grid_logdensity(theta_grid, x_val[i], model)
            logp_grid = cell_logp(log_grid, cell_vol)
            log_exact_density = gaussian_logpdf(theta_grid, mu, cov)
            logp_exact = cell_logp(log_exact_density, cell_vol)
            vals.append(discrete_kl(logp_grid, logp_exact))

        row = {
            "grid_n": grid_n,
            "kl_mean": float(np.mean(vals)),
            "kl_median": float(np.median(vals)),
            "kl_max": float(np.max(vals)),
        }
        kl_phase1.append(row)
        print(f"Phase1 grid_n={grid_n}: KL(grid || exact) mean={row['kl_mean']:.6f}, "
              f"median={row['kl_median']:.6f}, max={row['kl_max']:.6f}")
    out["phase1_quadrature_validation"] = kl_phase1

    # ---- 2) Train nonlinear NPE ----
    print("\n=== 2) Train nonlinear NPE ===")
    n_train = 20_000 if QUICK else 100_000
    rng_train = np.random.default_rng(101)
    th_train = sample_prior_nonlinear(n_train, rng_train)
    x_train = simulate_nonlinear(th_train, rng=rng_train, noise="gaussian", noise_scale=1.0)

    t0 = time.time()
    inf = NPE(prior=build_gaussian_prior(), density_estimator=MAFConfig())
    est = inf.append_simulations(
        torch.tensor(th_train, dtype=torch.float32),
        torch.tensor(x_train, dtype=torch.float32),
    ).train(show_train_summary=False)
    posterior = inf.build_posterior(est)
    train_time = time.time() - t0
    print(f"train time={train_time:.1f}s")

    # ---- 3) Nonlinear density KL: grid || NPE ----
    print("\n=== 3) Nonlinear density KL(grid || NPE) ===")
    n_kl = 5 if QUICK else 20
    n_post_kl = 500 if QUICK else 2000
    th_kl = sample_prior_nonlinear(n_kl, np.random.default_rng(202))
    x_kl = simulate_nonlinear(
        th_kl, rng=np.random.default_rng(203), noise="gaussian", noise_scale=1.0
    )

    kl_nonlin = []
    for grid_n in grid_sizes:
        vals = []
        for i in range(n_kl):
            xt = torch.tensor(x_kl[i], dtype=torch.float32)
            s = posterior.sample((n_post_kl,), x=xt, show_progress_bars=False).cpu().numpy()
            center, std = s.mean(axis=0), s.std(axis=0)
            theta_grid, cell_vol = adaptive_grid(center, 4 * std, grid_n)

            log_grid = nonlinear_grid_logdensity(theta_grid, x_kl[i], noise_scale=1.0)
            logp_grid = cell_logp(log_grid, cell_vol)
            logp_npe = npe_log_prob(posterior, theta_grid, x_kl[i])
            logp_npe_cells = cell_logp(logp_npe, cell_vol)
            vals.append(discrete_kl(logp_grid, logp_npe_cells))

        row = {
            "grid_n": grid_n,
            "kl_mean": float(np.mean(vals)),
            "kl_median": float(np.median(vals)),
            "kl_max": float(np.max(vals)),
        }
        kl_nonlin.append(row)
        print(f"Nonlinear grid_n={grid_n}: KL(grid || NPE) mean={row['kl_mean']:.6f}, "
              f"median={row['kl_median']:.6f}, max={row['kl_max']:.6f}")

    out["nonlinear_density_kl"] = kl_nonlin
    out["nonlinear_train"] = {"n_train": n_train, "train_time_sec": train_time}

    # ---- 4) NPE-only misspecification coverage ----
    print("\n=== 4) NPE-only misspecification coverage ===")
    n_test = 100 if QUICK else 500
    n_post = 500 if QUICK else 1000
    th_test = sample_prior_nonlinear(n_test, np.random.default_rng(404))
    noise_cases = [
        ("matched_gaussian", "gaussian", 1.0),
        ("student_t_nu3", "student_t", 1.0),
        ("underestimated_2x", "gaussian", 2.0),
    ]

    misspec = {}
    for name, kind, scale in noise_cases:
        seed = 500 + sum(ord(c) for c in name)
        x_test = simulate_nonlinear(
            th_test, rng=np.random.default_rng(seed), noise=kind, noise_scale=scale
        )
        cov68, cov95, ranks, mean_err = [], [], [], []
        for i in range(n_test):
            xt = torch.tensor(x_test[i], dtype=torch.float32)
            s = posterior.sample((n_post,), x=xt, show_progress_bars=False).cpu().numpy()
            cov68.append(coverage(th_test[i][None, :], s, 0.68))
            cov95.append(coverage(th_test[i][None, :], s, 0.95))
            ranks.append(np.mean(s < th_test[i][None, :], axis=0))
            mean_err.append(np.linalg.norm(s.mean(axis=0) - th_test[i]))

        cov68 = np.array(cov68)
        cov95 = np.array(cov95)
        ranks = np.array(ranks)
        misspec[name] = {
            "coverage68_per_dim": cov68.mean(axis=0).tolist(),
            "coverage95_per_dim": cov95.mean(axis=0).tolist(),
            "coverage68_mean": float(cov68.mean()),
            "coverage95_mean": float(cov95.mean()),
            "rank_mean_per_dim": ranks.mean(axis=0).tolist(),
            "post_mean_err_l2_mean": float(np.mean(mean_err)),
        }
        print(f"{name}: cov68={cov68.mean():.3f}, cov95={cov95.mean():.3f}, "
              f"mean_err={np.mean(mean_err):.3f}")

    out["misspecification_npe_only"] = {"n_test": n_test, "results": misspec}
    out["simulator_conventions"] = {
        "nonlinear_mean": "10**logM * base(age) * 10**(-0.4 * KB * A_V)",
        "KB": EXTINCTION_KB.tolist(),
        "x": "log10(mean_flux / 1e9)",
        "training_noise": "Gaussian additive in x, sigma_log in dex",
        "sigma_log": SIGMA_LOG.tolist(),
        "student_t": "standardized t_nu=3 scaled to sigma_log",
        "underestimated_2x": "true sigma_log is 2x the training sigma_log",
        "quadrature": "discrete KL over cell probabilities on a uniform 3D grid",
    }

    result_path = os.path.join(ROOT, "results", f"phase4_refined_summary{TAG}.json")
    with open(result_path, "w") as f:
        json.dump(out, f, indent=2)

    fig, ax = plt.subplots(figsize=(6, 4))
    ns = [r["grid_n"] for r in kl_nonlin]
    ax.plot(ns, [r["kl_mean"] for r in kl_nonlin], "o-", label="KL(grid || NPE)")
    ax.set_xlabel("grid points per dimension")
    ax.set_ylabel("KL (nats)")
    ax.set_title("Nonlinear density agreement")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "figures", f"phase4_density_kl{TAG}.png"), dpi=160)
    plt.close(fig)

    names = list(misspec.keys())
    fig, ax = plt.subplots(figsize=(7, 4))
    xpos = np.arange(len(names))
    ax.plot(xpos, [misspec[n]["coverage68_mean"] for n in names], "o-", label="68%")
    ax.plot(xpos, [misspec[n]["coverage95_mean"] for n in names], "s-", label="95%")
    ax.axhline(0.68, color="C0", ls=":")
    ax.axhline(0.95, color="C1", ls=":")
    ax.set_xticks(xpos)
    ax.set_xticklabels(names, rotation=15)
    ax.set_ylim(0.35, 1.0)
    ax.set_ylabel("Coverage vs true theta")
    ax.set_title("NPE-only noise misspecification")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "figures", f"phase4_misspec_npe_coverage{TAG}.png"), dpi=160)
    plt.close(fig)

    matched = misspec["matched_gaussian"]
    matched_ok = (
        abs(matched["coverage68_mean"] - 0.68) <= 0.05
        and abs(matched["coverage95_mean"] - 0.95) <= 0.05
    )
    degraded = (
        misspec["underestimated_2x"]["coverage68_mean"] < matched["coverage68_mean"] - 0.03
        or misspec["student_t_nu3"]["coverage68_mean"] < matched["coverage68_mean"] - 0.03
    )
    hint = "SUCCESS (misspecification only)" if matched_ok and degraded else "DOABLE"
    print("\nDECISION HINT:", hint)
    print(f"Saved results/phase4_refined_summary{TAG}.json and "
          f"figures/phase4_density_kl{TAG}.png, "
          f"figures/phase4_misspec_npe_coverage{TAG}.png")


if __name__ == "__main__":
    main()
