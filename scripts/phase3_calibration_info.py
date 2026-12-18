"""
Phase 3: Calibration and information analysis.

Runs SBC/coverage checks against the exact posterior, computes closed-form mutual
information, estimates information from the NPE network (prior entropy - posterior entropy),
and plots information vs number of bands.

Run from the repo root:
    python scripts/phase3_calibration_info.py

Set SBI_SED_QUICK=1 for a smaller run that writes *_quick outputs.
"""
import os
import sys
import json
import time
import numpy as np
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from model import get_model, sample_prior, simulate, analytic_posterior, posterior_predictive_moments

import torch
from sbi import utils as sbi_utils
from sbi.inference import NPE
from sbi.neural_nets import MAFConfig

QUICK = os.environ.get("SBI_SED_QUICK", "0") == "1"
TAG = "_quick" if QUICK else ""


def rank_sbc(theta_true, samples):
    """Rank of true value among posterior samples for each dimension."""
    samples = np.asarray(samples)
    theta_true = np.asarray(theta_true)
    # rank: fraction of posterior samples less than true value
    ranks = np.mean(samples < theta_true[None, :], axis=0)
    return ranks


def gaussian_entropy(cov):
    sign, logdet = np.linalg.slogdet(cov)
    d = cov.shape[0]
    return 0.5 * (d * np.log(2 * np.pi * np.e) + logdet)


def knn_entropy(x, k=5):
    """Kozachenko-Leonenko kNN entropy estimator."""
    x = np.asarray(x)
    n, d = x.shape
    if n <= k:
        return np.nan
    from scipy.spatial import cKDTree
    tree = cKDTree(x)
    dist, _ = tree.query(x, k=k + 1)
    r = dist[:, k]  # kth neighbor excluding self
    # volume of d-dim unit ball
    import math
    from scipy.special import digamma
    vol = np.pi ** (d / 2) / math.gamma(d / 2 + 1)
    h = -np.mean(np.log(r ** d + 1e-300)) + digamma(k) + np.log(vol)
    return float(h)


def build_gaussian_prior(model):
    from torch.distributions import MultivariateNormal
    prior = sbi_utils.process_prior(
        MultivariateNormal(
            loc=torch.tensor(model["mu_prior"], dtype=torch.float32),
            covariance_matrix=torch.tensor(model["Sigma_prior"], dtype=torch.float32),
        )
    )[0]
    return prior


def main():
    model = get_model()
    A = model["A"]
    Sn = model["Sigma_n"]
    S0 = model["Sigma_prior"]
    n_params = A.shape[1]
    n_bands = A.shape[0]
    param_names = model["param_names"]

    rng = np.random.default_rng(2026)

    # ---- Exact posterior coverage / SBC ----
    n_sbc = 500 if QUICK else 5000
    n_post_exact = 500 if QUICK else 2000
    theta = sample_prior(n_sbc, model, rng=rng)
    x = simulate(theta, model, rng=rng)

    post_samples_exact = np.empty((n_sbc, n_post_exact, n_params))
    # vectorized-ish: draw for each using precomputed Cholesky
    for i in range(n_sbc):
        mu, cov = analytic_posterior(x[i], model)
        L = np.linalg.cholesky(cov)
        z = rng.standard_normal((n_post_exact, n_params))
        post_samples_exact[i] = mu + z @ L.T
        if (i + 1) % 1000 == 0:
            print(f"exact posterior draws {i+1}/{n_sbc}")

    ranks = np.array([rank_sbc(theta[i], post_samples_exact[i]) for i in range(n_sbc)])
    # SBC rank uniformity: ranks should be uniform(0,1)
    rank_mean = ranks.mean(axis=0)
    # equal-tailed credible intervals
    q = np.quantile(post_samples_exact, [0.16, 0.84, 0.025, 0.975], axis=1)  # shape (4,n_sbc,n_params)
    cov68 = np.mean((theta >= q[0]) & (theta <= q[1]), axis=0)
    cov95 = np.mean((theta >= q[2]) & (theta <= q[3]), axis=0)

    # ---- Closed-form MI vs bands ----
    mi_closed = []
    mi_closed_by_band = []
    for k in range(1, n_bands + 1):
        Ak = A[:k]
        Sk = Sn[:k, :k]
        Sx = Ak @ S0 @ Ak.T + Sk
        mi = 0.5 * (np.linalg.slogdet(Sx)[1] - np.linalg.slogdet(Sk)[1])
        mi_closed.append(float(mi))
        mi_closed_by_band.append(float(mi))

    # also compute MI using cumulative selected band subsets (u..z same as above)
    # ---- Train NPE for network-estimated information (on all 5 bands) ----
    n_train = 20_000 if QUICK else 100_000
    print(f"\nTraining NPE for phase 3 with n_train={n_train} ...")
    t0 = time.time()
    th_train = sample_prior(n_train, model, rng=np.random.default_rng(2000 + n_train))
    x_train = simulate(th_train, model, rng=np.random.default_rng(3000 + n_train))
    prior = build_gaussian_prior(model)
    inference = NPE(prior=prior, density_estimator=MAFConfig())
    density_estimator = inference.append_simulations(
        torch.tensor(th_train, dtype=torch.float32),
        torch.tensor(x_train, dtype=torch.float32),
    ).train(show_train_summary=False)
    posterior = inference.build_posterior(density_estimator)
    train_time = time.time() - t0
    print(f"train time: {train_time:.1f}s")

    # Evaluate network info on held-out x drawn from model
    n_eval = 50 if QUICK else 200
    th_eval = sample_prior(n_eval, model, rng=np.random.default_rng(5555))
    x_eval = simulate(th_eval, model, rng=np.random.default_rng(5556))
    prior_entropy = gaussian_entropy(S0)

    n_post = 500 if QUICK else 2000
    ent_gauss = []
    ent_knn = []
    post_mu_err = []
    post_width_err = []
    for i in range(n_eval):
        xt = torch.tensor(x_eval[i], dtype=torch.float32)
        s = posterior.sample((n_post,), x=xt, show_progress_bars=False).cpu().numpy()
        # Gaussian entropy estimate
        cov_s = np.cov(s.T) + 1e-8 * np.eye(n_params)
        ent_gauss.append(gaussian_entropy(cov_s))
        # kNN entropy (subsample for speed)
        ent_knn.append(knn_entropy(s[::4], k=5))
        # compare moments to analytic
        mu_true, cov_true = analytic_posterior(x_eval[i], model)
        post_mu_err.append(np.linalg.norm(s.mean(axis=0) - mu_true))
        post_width_err.append(np.linalg.norm(np.sqrt(np.diag(cov_s)) - np.sqrt(np.diag(cov_true))))
        if (i + 1) % (25 if QUICK else 50) == 0:
            print(f"NPE info eval {i+1}/{n_eval}")

    ent_gauss = np.array(ent_gauss)
    ent_knn = np.array(ent_knn)
    info_gauss = prior_entropy - ent_gauss
    info_knn = prior_entropy - ent_knn
    mi_closed_5 = mi_closed[-1]

    # NPE coverage / SBC on the same design, using NPE samples
    n_sbc_npe = 200 if QUICK else 1000
    th_npe = sample_prior(n_sbc_npe, model, rng=np.random.default_rng(7777))
    x_npe = simulate(th_npe, model, rng=np.random.default_rng(7778))
    ranks_npe = np.empty((n_sbc_npe, n_params))
    q_npe = np.empty((4, n_sbc_npe, n_params))
    for i in range(n_sbc_npe):
        xt = torch.tensor(x_npe[i], dtype=torch.float32)
        s = posterior.sample((n_post,), x=xt, show_progress_bars=False).cpu().numpy()
        ranks_npe[i] = rank_sbc(th_npe[i], s)
        qs = np.quantile(s, [0.16, 0.84, 0.025, 0.975], axis=0)
        q_npe[:, i, :] = qs
        if (i + 1) % 500 == 0:
            print(f"NPE SBC {i+1}/{n_sbc_npe}")
    cov68_npe = np.mean((th_npe >= q_npe[0]) & (th_npe <= q_npe[1]), axis=0)
    cov95_npe = np.mean((th_npe >= q_npe[2]) & (th_npe <= q_npe[3]), axis=0)

    summary = {
        "phase": 3,
        "exact_coverage": {
            "n_sbc": n_sbc,
            "n_posterior_samples": int(post_samples_exact.shape[1]),
            "coverage68_per_dim": cov68.tolist(),
            "coverage95_per_dim": cov95.tolist(),
            "coverage68_mean": float(cov68.mean()),
            "coverage95_mean": float(cov95.mean()),
            "rank_mean_per_dim": rank_mean.tolist(),
            # simple uniform rank KS test
        },
        "npe_coverage": {
            "n_sbc": n_sbc_npe,
            "n_posterior_samples": n_post,
            "coverage68_per_dim": cov68_npe.tolist(),
            "coverage95_per_dim": cov95_npe.tolist(),
            "coverage68_mean": float(cov68_npe.mean()),
            "coverage95_mean": float(cov95_npe.mean()),
            "rank_mean_per_dim": ranks_npe.mean(axis=0).tolist(),
        },
        "mutual_information": {
            "closed_form_by_bands": mi_closed,
            "closed_form_5bands": mi_closed_5,
            "npe_info_gauss_mean": float(info_gauss.mean()),
            "npe_info_gauss_median": float(np.median(info_gauss)),
            "npe_info_gauss_rel_err": float(np.abs(info_gauss.mean() - mi_closed_5) / mi_closed_5),
            "npe_info_knn_mean": float(np.nanmean(info_knn)),
            "npe_info_knn_median": float(np.nanmedian(info_knn)),
            "npe_info_knn_rel_err": float(np.abs(np.nanmean(info_knn) - mi_closed_5) / mi_closed_5),
            "prior_entropy": float(prior_entropy),
            "posterior_entropy_gauss_mean": float(ent_gauss.mean()),
            "posterior_entropy_knn_mean": float(np.nanmean(ent_knn)),
            "units": "nats",
            "gaussian_entropy_caveat": (
                "Agreement with the closed form partly reflects the Gaussian true "
                "posterior; this checks posterior covariance, not general entropy estimation."
            ),
            "knn_entropy_caveat": (
                "kNN entropy is diagnostic only here; it is sensitive to dimension, "
                "scaling, and correlated posterior samples."
            ),
        },
        "npe_eval": {
            "n_eval": n_eval,
            "n_train": n_train,
            "train_time_sec": train_time,
            "post_mean_err_l2_mean": float(np.mean(post_mu_err)),
            "post_width_err_l2_mean": float(np.mean(post_width_err)),
        },
        "param_names": param_names,
    }

    with open(os.path.join(ROOT, "results", f"phase3_summary{TAG}.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # ---- Plots ----
    bands = np.arange(1, n_bands + 1)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(bands, mi_closed, "o-", label="closed-form I(θ;x)")
    ax.axhline(mi_closed_5, color="gray", ls=":", lw=1)
    ax.axvline(3, color="r", ls="--", alpha=0.5, label="3 params fully represented")
    ax.set_xticks(bands)
    ax.set_xlabel("Number of bands (cumulative)")
    ax.set_ylabel("Mutual information (nats)")
    ax.set_title("Information vs number of bands")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "figures", f"phase3_info_vs_bands{TAG}.png"), dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, cov, title in zip(
        axes,
        [(cov68, cov95), (cov68_npe, cov95_npe)],
        ["Exact posterior coverage", "NPE coverage"],
    ):
        xpos = np.arange(n_params)
        ax.plot(xpos, cov[0], "o", label="68% (target 0.68)")
        ax.plot(xpos, cov[1], "s", label="95% (target 0.95)")
        ax.axhline(0.68, color="C0", ls=":", lw=1)
        ax.axhline(0.95, color="C1", ls=":", lw=1)
        ax.set_xticks(xpos)
        ax.set_xticklabels(param_names, rotation=20)
        ax.set_ylim(0.5, 1.0)
        ax.set_title(title)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "figures", f"phase3_coverage{TAG}.png"), dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].hist(ranks.ravel(), bins=20, density=True, alpha=0.7)
    axes[0].axhline(1, color="k", ls="--")
    axes[0].set_title("Exact SBC ranks (uniform=calibrated)")
    axes[1].hist(ranks_npe.ravel(), bins=20, density=True, alpha=0.7)
    axes[1].axhline(1, color="k", ls="--")
    axes[1].set_title("NPE SBC ranks")
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "figures", f"phase3_sbc_ranks{TAG}.png"), dpi=160)
    plt.close(fig)

    # Decision hint
    cov_ok = (
        np.all(np.abs(cov68 - 0.68) <= 0.03)
        and np.all(np.abs(cov95 - 0.95) <= 0.03)
        and np.all(np.abs(cov68_npe - 0.68) <= 0.03)
        and np.all(np.abs(cov95_npe - 0.95) <= 0.03)
    )
    # Use the Gaussian entropy estimate for the decision; kNN is diagnostic only.
    info_ok = abs(summary["mutual_information"]["npe_info_gauss_rel_err"]) <= 0.10
    if cov_ok and info_ok:
        hint = "SUCCESS"
    elif np.all(np.abs(cov68_npe - 0.68) <= 0.08) and np.all(np.abs(cov95_npe - 0.95) <= 0.08):
        hint = "DOABLE"
    else:
        hint = "PIVOT"

    print("\n=== Phase 3 summary ===")
    print(f"Exact coverage 68: {cov68.tolist()} (mean {cov68.mean():.3f})")
    print(f"Exact coverage 95: {cov95.tolist()} (mean {cov95.mean():.3f})")
    print(f"NPE  coverage 68: {cov68_npe.tolist()} (mean {cov68_npe.mean():.3f})")
    print(f"NPE  coverage 95: {cov95_npe.tolist()} (mean {cov95_npe.mean():.3f})")
    print(f"Closed-form MI (5 bands): {mi_closed_5:.4f}")
    print(f"NPE info estimator (Gaussian): {info_gauss.mean():.4f} (rel err {summary['mutual_information']['npe_info_gauss_rel_err']:.3f})")
    print(f"NPE info estimator (kNN):     {np.nanmean(info_knn):.4f} (rel err {summary['mutual_information']['npe_info_knn_rel_err']:.3f})")
    print(f"DECISION HINT: {hint}")
    print(f"Saved results/phase3_summary{TAG}.json and figures/phase3_*{TAG}.png")


if __name__ == "__main__":
    main()
