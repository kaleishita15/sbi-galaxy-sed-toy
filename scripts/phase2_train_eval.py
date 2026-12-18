"""
Phase 2: Train NPE (sbi) and compare to the analytic posterior.

Run from repo root:
    python scripts/phase2_train_eval.py

Set SBI_SED_QUICK=1 for a smaller run that writes *_quick outputs.
"""
import os
import sys
import json
import time
import math
import numpy as np
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from model import get_model, sample_prior, simulate, analytic_posterior

import torch
from sbi import utils as sbi_utils
from sbi.inference import NPE
from sbi.neural_nets import MAFConfig

QUICK = os.environ.get("SBI_SED_QUICK", "0") == "1"
TAG = "_quick" if QUICK else ""


def gaussian_kl(mu_p, cov_p, mu_q, cov_q):
    """KL(N(mu_p,cov_p) || N(mu_q,cov_q))."""
    d = len(mu_p)
    cov_q_inv = np.linalg.inv(cov_q)
    sign_p, logdet_p = np.linalg.slogdet(cov_p)
    sign_q, logdet_q = np.linalg.slogdet(cov_q)
    trace = np.trace(cov_q_inv @ cov_p)
    quad = (mu_q - mu_p).T @ cov_q_inv @ (mu_q - mu_p)
    return 0.5 * (logdet_q - logdet_p - d + trace + quad)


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
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=seed, stratify=y)
    scaler = StandardScaler()
    Xtr = scaler.fit_transform(Xtr)
    Xte = scaler.transform(Xte)
    clf = MLPClassifier(hidden_layer_sizes=(64, 64), max_iter=500, random_state=seed)
    clf.fit(Xtr, ytr)
    return float(clf.score(Xte, yte))


def sample_analytic_posterior(mu, cov, n, rng):
    return rng.multivariate_normal(mu, cov, size=n)


def evaluate_posterior(posterior, x_obs, model, rng, n_samples=2000):
    """Compare NPE posterior to analytic for one observation."""
    mu_true, cov_true = analytic_posterior(x_obs, model)

    # NPE samples
    x_t = torch.tensor(x_obs, dtype=torch.float32)
    npe_samples = posterior.sample((n_samples,), x=x_t, show_progress_bars=False).cpu().numpy()
    true_samples = sample_analytic_posterior(mu_true, cov_true, n_samples, rng)

    # C2ST
    c2st_acc = c2st(true_samples, npe_samples, seed=int(rng.integers(0, 1_000_000)))

    # Moment-based comparison
    mu_npe = npe_samples.mean(axis=0)
    std_npe = npe_samples.std(axis=0)
    std_true = np.sqrt(np.diag(cov_true))
    mean_err = float(np.linalg.norm(mu_npe - mu_true))
    mean_err_per_dim = (np.abs(mu_npe - mu_true)).tolist()
    width_err = (np.abs(std_npe - std_true)).tolist()
    width_rel_err = (np.abs(std_npe - std_true) / std_true).tolist()

    # KL(analytic || NPE) via sample-based Gaussian approximation of NPE (stable proxy)
    cov_npe = np.cov(npe_samples.T)
    cov_npe += 1e-8 * np.eye(cov_npe.shape[0])
    kl_analytic_to_npe_gauss = float(gaussian_kl(mu_true, cov_true, mu_npe, cov_npe))
    kl_npe_to_analytic_gauss = float(gaussian_kl(mu_npe, cov_npe, mu_true, cov_true))

    # Also MC estimate of KL(analytic || NPE) using NPE log_prob when available
    kl_mc = None
    try:
        log_p = []
        for s in true_samples:
            # analytic log prob
            d = len(mu_true)
            cov_inv = np.linalg.inv(cov_true)
            sign, logdet = np.linalg.slogdet(cov_true)
            diff = s - mu_true
            lp = -0.5 * (d * np.log(2 * np.pi) + logdet + diff @ cov_inv @ diff)
            log_p.append(lp)
        log_p = np.array(log_p)
        s_t = torch.tensor(true_samples, dtype=torch.float32)
        log_q = posterior.log_prob(s_t, x=x_t, show_progress_bars=False).cpu().numpy()
        kl_mc = float(np.mean(log_p - log_q))
    except Exception as e:
        kl_mc = None

    return {
        "c2st": c2st_acc,
        "mean_err_l2": mean_err,
        "mean_err_per_dim": mean_err_per_dim,
        "width_abs_err_per_dim": width_err,
        "width_rel_err_per_dim": width_rel_err,
        "kl_analytic_to_npe_gauss_approx": kl_analytic_to_npe_gauss,
        "kl_npe_to_analytic_gauss_approx": kl_npe_to_analytic_gauss,
        "kl_analytic_to_npe_mc": kl_mc,
        "mu_true": mu_true.tolist(),
        "mu_npe": mu_npe.tolist(),
        "std_true": std_true.tolist(),
        "std_npe": std_npe.tolist(),
    }


def main():
    rng = np.random.default_rng(123)
    model = get_model()
    param_names = model["param_names"]

    # Held-out test observations (fixed)
    n_test = 50 if QUICK else 100
    n_post = 1000 if QUICK else 2000
    theta_test = sample_prior(n_test, model, rng=np.random.default_rng(999))
    x_test = simulate(theta_test, model, rng=np.random.default_rng(1000))

    sim_sizes = [10_000, 100_000] if QUICK else [10_000, 100_000, 1_000_000]
    all_results = []
    summary_rows = []

    for n_sim in sim_sizes:
        print(f"\n=== Training NPE with n_sim={n_sim} ===")
        t0 = time.time()
        theta = sample_prior(n_sim, model, rng=np.random.default_rng(2000 + n_sim))
        x = simulate(theta, model, rng=np.random.default_rng(3000 + n_sim))

        # Use the same Gaussian prior as the simulator so the analytic posterior is comparable.
        from torch.distributions import MultivariateNormal
        prior = sbi_utils.process_prior(
            MultivariateNormal(
                loc=torch.tensor(model["mu_prior"], dtype=torch.float32),
                covariance_matrix=torch.tensor(model["Sigma_prior"], dtype=torch.float32),
            )
        )[0]

        inference = NPE(prior=prior, density_estimator=MAFConfig())
        density_estimator = inference.append_simulations(
            torch.tensor(theta, dtype=torch.float32),
            torch.tensor(x, dtype=torch.float32),
        ).train(show_train_summary=True)
        posterior = inference.build_posterior(density_estimator)
        train_time = time.time() - t0
        print(f"Training+build time: {train_time:.1f}s")

        # Evaluate on held-out observations
        per_obs = []
        for i in range(n_test):
            if (i + 1) % 25 == 0:
                print(f"  eval {i+1}/{n_test}")
            res = evaluate_posterior(posterior, x_test[i], model, rng, n_samples=n_post)
            # annotate with degenerate direction info
            # projection onto dust-age difference direction in parameter space
            err = np.array(res["mu_npe"]) - np.array(res["mu_true"])
            # degenerate direction approx: increase dust, increase age similarly
            degen = np.array([0.0, 1.0, 1.0])
            degen = degen / np.linalg.norm(degen)
            res["err_along_degenerate_dir"] = float(np.dot(err, degen))
            res["err_orthogonal_degenerate_dir"] = float(np.linalg.norm(err - np.dot(err, degen) * degen))
            per_obs.append(res)

        c2sts = np.array([r["c2st"] for r in per_obs])
        mean_errs = np.array([r["mean_err_l2"] for r in per_obs])
        width_rel = np.array([r["width_rel_err_per_dim"] for r in per_obs])  # (n_test,3)
        kls = np.array([r["kl_analytic_to_npe_gauss_approx"] for r in per_obs])
        kls_mc = [r["kl_analytic_to_npe_mc"] for r in per_obs if r["kl_analytic_to_npe_mc"] is not None]

        row = {
            "n_sim": n_sim,
            "train_time_sec": train_time,
            "n_test": n_test,
            "c2st_mean": float(c2sts.mean()),
            "c2st_median": float(np.median(c2sts)),
            "c2st_std": float(c2sts.std()),
            "c2st_frac_lt_0.55": float(np.mean(c2sts < 0.55)),
            "c2st_frac_lt_0.60": float(np.mean(c2sts < 0.60)),
            "mean_err_l2_mean": float(mean_errs.mean()),
            "mean_err_l2_median": float(np.median(mean_errs)),
            "width_rel_err_mean_per_dim": width_rel.mean(axis=0).tolist(),
            "width_rel_err_median_per_dim": np.median(width_rel, axis=0).tolist(),
            "kl_gauss_approx_mean": float(kls.mean()),
            "kl_gauss_approx_median": float(np.median(kls)),
            "kl_mc_mean": float(np.mean(kls_mc)) if kls_mc else None,
            "kl_mc_median": float(np.median(kls_mc)) if kls_mc else None,
            "err_along_degenerate_mean_abs": float(np.mean(np.abs([r["err_along_degenerate_dir"] for r in per_obs]))),
            "err_orthogonal_degenerate_mean_abs": float(np.mean(np.abs([r["err_orthogonal_degenerate_dir"] for r in per_obs]))),
        }
        summary_rows.append(row)
        all_results.append({"summary": row, "per_obs": per_obs})
        print(f"n_sim={n_sim}: C2ST mean={row['c2st_mean']:.4f}, median={row['c2st_median']:.4f}, <0.55 frac={row['c2st_frac_lt_0.55']:.2f}")
        print(f"  mean_err_l2={row['mean_err_l2_mean']:.4f}, KL_gauss_approx={row['kl_gauss_approx_mean']:.4f}")
        print(f"  width_rel_err_mean_per_dim={row['width_rel_err_mean_per_dim']}")

    # Save results
    out = {
        "phase": 2,
        "sim_sizes": sim_sizes,
        "n_test": n_test,
        "param_names": param_names,
        "summary": summary_rows,
    }
    with open(os.path.join(ROOT, "results", f"phase2_summary{TAG}.json"), "w") as f:
        json.dump(out, f, indent=2)

    # Plot
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    xs = sim_sizes
    axes[0].plot(xs, [r["c2st_mean"] for r in summary_rows], "o-", label="mean C2ST")
    axes[0].plot(xs, [r["c2st_median"] for r in summary_rows], "s--", label="median C2ST")
    axes[0].axhline(0.5, color="k", lw=1, alpha=0.5)
    axes[0].axhline(0.55, color="r", lw=1, ls=":", alpha=0.7, label="0.55 target")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("Training simulations")
    axes[0].set_ylabel("C2ST accuracy")
    axes[0].set_title("C2ST vs training size")
    axes[0].legend(fontsize=8)

    axes[1].plot(xs, [r["mean_err_l2_mean"] for r in summary_rows], "o-", label="mean L2 error")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("Training simulations")
    axes[1].set_ylabel("Posterior mean error (L2)")
    axes[1].set_title("Mean error vs training size")
    axes[1].legend(fontsize=8)

    width_means = np.array([r["width_rel_err_mean_per_dim"] for r in summary_rows])
    for j, name in enumerate(param_names):
        axes[2].plot(xs, width_means[:, j], "o-", label=name)
    axes[2].set_xscale("log")
    axes[2].set_xlabel("Training simulations")
    axes[2].set_ylabel("Mean relative width error")
    axes[2].set_title("Width error vs training size")
    axes[2].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "figures", f"phase2_metrics_vs_sims{TAG}.png"), dpi=160)
    plt.close(fig)

    # C2ST distribution plot
    fig, axes = plt.subplots(1, len(sim_sizes), figsize=(4 * len(sim_sizes), 3), sharey=True)
    if len(sim_sizes) == 1:
        axes = [axes]
    for ax, res in zip(axes, all_results):
        c2sts = [r["c2st"] for r in res["per_obs"]]
        ax.hist(c2sts, bins=15, alpha=0.8)
        ax.axvline(0.5, color="k", lw=1)
        ax.axvline(0.55, color="r", ls="--", lw=1)
        ax.set_title(f"n_sim={res['summary']['n_sim']}")
        ax.set_xlabel("C2ST")
    axes[0].set_ylabel("Count")
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "figures", f"phase2_c2st_distribution{TAG}.png"), dpi=160)
    plt.close(fig)

    print(f"\nSaved results/phase2_summary{TAG}.json and figures/phase2_*{TAG}.png")

    # Decision hint
    best = summary_rows[-1]
    if best["c2st_mean"] < 0.55 and best["c2st_frac_lt_0.55"] >= 0.5:
        print("DECISION HINT: SUCCESS (C2ST < 0.55 on most test points at largest sim budget)")
    elif best["c2st_mean"] <= 0.70:
        print("DECISION HINT: DOABLE (C2ST 0.55-0.70 or mixed; tune/report degenerate direction)")
    else:
        print("DECISION HINT: PIVOT (C2ST > 0.70 even at largest budget after this run)")


if __name__ == "__main__":
    main()
