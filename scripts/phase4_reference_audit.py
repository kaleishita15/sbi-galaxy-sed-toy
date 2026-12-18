"""Phase 4 reference audit.

Decides whether the early Phase 4 failure came from the reference sampler or
from the nonlinear NPE.

Checks:
1) Run the grid sampler on the Phase 1 linear-Gaussian model, where the exact
   posterior is known. Compare lattice samples, jittered samples and coverage.
2) Run independent NPE-only SBC/coverage on the nonlinear simulator against
   the simulator's true theta, with no grid reference.
3) Record the simulator conventions used by every Phase 4 script.

Run from the repo root:
    python scripts/phase4_reference_audit.py

Set SBI_SED_QUICK=1 for a smaller run that writes *_quick outputs.
"""

import json
import os
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
from sbi import utils as sbi_utils
from sbi.inference import NPE
from sbi.neural_nets import MAFConfig

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from model import (  # noqa: E402
    EXTINCTION_KB,
    FLUX_SCALE,
    NONLINEAR_MU_PRIOR,
    NONLINEAR_SIGMA_PRIOR,
    PARAM_NAMES,
    SIGMA_LOG,
    analytic_posterior,
    get_model,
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


def c2st(samples_p, samples_q, seed=0):
    """Classifier two-sample test accuracy. 0.5 = indistinguishable."""
    from sklearn.model_selection import train_test_split
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler

    rng = np.random.default_rng(seed)
    n = min(len(samples_p), len(samples_q))
    p = samples_p[rng.choice(len(samples_p), n, replace=False)]
    q = samples_q[rng.choice(len(samples_q), n, replace=False)]
    X = np.vstack([p, q])
    y = np.concatenate([np.zeros(n), np.ones(n)])
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.3, random_state=seed, stratify=y
    )
    scaler = StandardScaler()
    Xtr, Xte = scaler.fit_transform(Xtr), scaler.transform(Xte)
    clf = MLPClassifier(hidden_layer_sizes=(64, 64), max_iter=500, random_state=seed)
    clf.fit(Xtr, ytr)
    return float(clf.score(Xte, yte))


def coverage(theta_true, samples, level):
    qlo, qhi = np.quantile(samples, [(1 - level) / 2, (1 + level) / 2], axis=0)
    return np.mean((theta_true >= qlo) & (theta_true <= qhi), axis=0)


def lin_grid_posterior(x_obs, model, grid_n=31, n_samples=1500, jitter=False, rng=None):
    """Grid posterior on the linear model, using exactly the Phase 1 equations."""
    rng = np.random.default_rng(rng)
    A, b = model["A"], model["b"]
    Sn, S0, mu0 = model["Sigma_n"], model["Sigma_prior"], model["mu_prior"]

    ranges = [
        np.linspace(mu0[j] - 4 * np.sqrt(S0[j, j]), mu0[j] + 4 * np.sqrt(S0[j, j]), grid_n)
        for j in range(3)
    ]
    mesh = np.meshgrid(*ranges, indexing="ij")
    theta_grid = np.stack([m.ravel() for m in mesh], axis=1)

    diff = x_obs[None, :] - (theta_grid @ A.T + b)
    loglik = -0.5 * np.einsum("ij,jk,ik->i", diff, np.linalg.inv(Sn), diff)
    dmu = theta_grid - mu0
    logprior = -0.5 * np.einsum("ij,jk,ik->i", dmu, np.linalg.inv(S0), dmu)
    logw = loglik + logprior

    p = np.exp(logw - logw.max())
    p /= p.sum()
    norm = float(p.sum())

    idx = rng.choice(len(p), size=n_samples, replace=True, p=p)
    samples = theta_grid[idx]
    if jitter:
        cell = np.array([r[1] - r[0] for r in ranges])
        samples = samples + rng.uniform(-cell / 2, cell / 2, size=samples.shape)
    return samples, {"grid_prob_sum": norm, "grid_n": grid_n}


def main():
    rng = np.random.default_rng(31415)
    audit = {"phase": 4, "audit": "reference_sampler", "quick": QUICK}

    # ---- Check 1: grid machinery on the linear-Gaussian model ----
    print("=== Check 1: grid machinery on the linear-Gaussian Phase 1 model ===")
    model = get_model()
    n_grid_test = 10 if QUICK else 50
    n_grid_samples = 500 if QUICK else 1500
    th_lin = sample_prior_linear(n_grid_test, model, rng=np.random.default_rng(1234))
    x_lin = simulate_linear(th_lin, model, rng=np.random.default_rng(1235))

    c2_lattice, c2_jitter = [], []
    for i in range(n_grid_test):
        mu, cov = analytic_posterior(x_lin[i], model)
        exact = rng.multivariate_normal(mu, cov, size=n_grid_samples)
        s_lat, info = lin_grid_posterior(
            x_lin[i], model, grid_n=31, n_samples=n_grid_samples,
            jitter=False, rng=10000 + i
        )
        s_jit, _ = lin_grid_posterior(
            x_lin[i], model, grid_n=31, n_samples=n_grid_samples,
            jitter=True, rng=20000 + i
        )
        c2_lattice.append(c2st(exact, s_lat, seed=i))
        c2_jitter.append(c2st(exact, s_jit, seed=1000 + i))

    c2_lattice = np.array(c2_lattice)
    c2_jitter = np.array(c2_jitter)
    audit["linear_grid_validation"] = {
        "n_test": n_grid_test,
        "n_samples_per_test": n_grid_samples,
        "lattice_c2st_mean": float(c2_lattice.mean()),
        "lattice_c2st_median": float(np.median(c2_lattice)),
        "jitter_c2st_mean": float(c2_jitter.mean()),
        "jitter_c2st_median": float(np.median(c2_jitter)),
        "lattice_frac_lt_0.55": float(np.mean(c2_lattice < 0.55)),
        "jitter_frac_lt_0.55": float(np.mean(c2_jitter < 0.55)),
        "grid_prob_sum_example": info["grid_prob_sum"],
    }
    print(f"linear grid lattice C2ST mean={c2_lattice.mean():.4f}, "
          f"jitter C2ST mean={c2_jitter.mean():.4f}")
    print(f"grid_prob_sum example={info['grid_prob_sum']}")

    n_cov_lin = 100 if QUICK else 500
    th_lin_cov = sample_prior_linear(n_cov_lin, model, rng=np.random.default_rng(2345))
    x_lin_cov = simulate_linear(th_lin_cov, model, rng=np.random.default_rng(2346))
    cov68_lin, cov95_lin = [], []
    for i in range(n_cov_lin):
        s, _ = lin_grid_posterior(
            x_lin_cov[i], model, grid_n=31, n_samples=1000,
            jitter=True, rng=30000 + i
        )
        cov68_lin.append(coverage(th_lin_cov[i][None, :], s, 0.68))
        cov95_lin.append(coverage(th_lin_cov[i][None, :], s, 0.95))

    cov68_lin = np.array(cov68_lin).mean(axis=0)
    cov95_lin = np.array(cov95_lin).mean(axis=0)
    audit["linear_grid_validation"]["n_coverage"] = n_cov_lin
    audit["linear_grid_validation"]["coverage68_per_dim"] = cov68_lin.tolist()
    audit["linear_grid_validation"]["coverage95_per_dim"] = cov95_lin.tolist()
    print(f"linear grid coverage68={cov68_lin.mean():.3f}, "
          f"coverage95={cov95_lin.mean():.3f}")

    # ---- Check 2: independent NPE-only nonlinear SBC ----
    print("\n=== Check 2: independent NPE-only nonlinear SBC ===")
    n_train = 20_000 if QUICK else 100_000
    rng_sim = np.random.default_rng(101)
    th_train = sample_prior_nonlinear(n_train, rng_sim)
    x_train = simulate_nonlinear(th_train, rng=rng_sim, noise="gaussian", noise_scale=1.0)

    inf = NPE(prior=build_gaussian_prior(), density_estimator=MAFConfig())
    t0 = time.time()
    est = inf.append_simulations(
        torch.tensor(th_train, dtype=torch.float32),
        torch.tensor(x_train, dtype=torch.float32),
    ).train(show_train_summary=False)
    posterior = inf.build_posterior(est)
    train_time = time.time() - t0
    print(f"NPE train time: {train_time:.1f}s")

    n_sbc_nl = 200 if QUICK else 1000
    n_post = 500 if QUICK else 1000
    th_sbc = sample_prior_nonlinear(n_sbc_nl, np.random.default_rng(404))
    x_sbc = simulate_nonlinear(
        th_sbc, rng=np.random.default_rng(405), noise="gaussian", noise_scale=1.0
    )
    cov68_nl, cov95_nl, rank_nl = [], [], []
    for i in range(n_sbc_nl):
        xt = torch.tensor(x_sbc[i], dtype=torch.float32)
        s = posterior.sample((n_post,), x=xt, show_progress_bars=False).cpu().numpy()
        cov68_nl.append(coverage(th_sbc[i][None, :], s, 0.68))
        cov95_nl.append(coverage(th_sbc[i][None, :], s, 0.95))
        rank_nl.append(np.mean(s < th_sbc[i][None, :], axis=0))
        if (i + 1) % (50 if QUICK else 250) == 0:
            print(f"NPE nonlinear SBC {i + 1}/{n_sbc_nl}")

    cov68_nl = np.array(cov68_nl).mean(axis=0)
    cov95_nl = np.array(cov95_nl).mean(axis=0)
    rank_nl = np.array(rank_nl)
    audit["nonlinear_npe_only_sbc"] = {
        "n_train": n_train,
        "n_sbc": n_sbc_nl,
        "n_posterior_samples": n_post,
        "train_time_sec": train_time,
        "coverage68_per_dim": cov68_nl.tolist(),
        "coverage95_per_dim": cov95_nl.tolist(),
        "coverage68_mean": float(cov68_nl.mean()),
        "coverage95_mean": float(cov95_nl.mean()),
        "rank_mean_per_dim": rank_nl.mean(axis=0).tolist(),
    }
    print(f"NPE-only nonlinear coverage68={cov68_nl.mean():.3f}, "
          f"coverage95={cov95_nl.mean():.3f}")

    audit["simulator_conventions"] = {
        "nonlinear_mean": "10**logM * base(age) * 10**(-0.4 * KB * A_V)",
        "KB": EXTINCTION_KB.tolist(),
        "x": "log10(mean_flux / 1e9)",
        "training_noise": "Gaussian additive in x, sigma_log in dex",
        "sigma_log": SIGMA_LOG.tolist(),
        "flux_scale": FLUX_SCALE,
        "grid_log_likelihood": "Gaussian in x with the same sigma_log",
    }

    result_path = os.path.join(ROOT, "results", f"phase4_reference_audit{TAG}.json")
    with open(result_path, "w") as f:
        json.dump(audit, f, indent=2)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot([0, 1], [c2_lattice.mean(), c2_jitter.mean()], "o-")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["lattice\n(no jitter)", "jittered\ncell samples"])
    ax.axhline(0.5, color="k", ls="--")
    ax.axhline(0.55, color="r", ls="--")
    ax.set_ylabel("C2ST vs exact posterior")
    ax.set_title("Linear-Gaussian grid sanity check")
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "figures", f"phase4_grid_jitter_check{TAG}.png"), dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    xpos = np.arange(3)
    ax.plot(xpos, cov68_nl, "o", label="68%")
    ax.plot(xpos, cov95_nl, "s", label="95%")
    ax.axhline(0.68, color="C0", ls=":")
    ax.axhline(0.95, color="C1", ls=":")
    ax.set_xticks(xpos)
    ax.set_xticklabels(PARAM_NAMES, rotation=20)
    ax.set_ylim(0.5, 1.0)
    ax.legend()
    ax.set_title("NPE-only nonlinear SBC coverage")
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "figures", f"phase4_npe_only_sbc{TAG}.png"), dpi=160)
    plt.close(fig)

    print(f"\nSaved results/phase4_reference_audit{TAG}.json and "
          f"figures/phase4_grid_jitter_check{TAG}.png, "
          f"figures/phase4_npe_only_sbc{TAG}.png")


if __name__ == "__main__":
    main()
