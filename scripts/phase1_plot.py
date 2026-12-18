"""Plot one Phase 1 linear-Gaussian posterior example.

Run from the repo root:
    python scripts/phase1_plot.py
"""

import os
import sys

import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from model import analytic_posterior, get_model, sample_prior, simulate  # noqa: E402

QUICK = os.environ.get("SBI_SED_QUICK", "0") == "1"
TAG = "_quick" if QUICK else ""

model = get_model()
rng = np.random.default_rng(0)
theta_true = np.array([10.2, 1.4, 4.0])
x_obs = simulate(theta_true[None, :], model, rng=rng)[0]
mpost, spost = analytic_posterior(x_obs, model)

n_samples = 1000 if QUICK else 5000
post = rng.multivariate_normal(mpost, spost, size=n_samples)
prior = sample_prior(n_samples, model, rng=rng)

fig, axes = plt.subplots(1, 3, figsize=(10, 3))
for i, ax in enumerate(axes):
    ax.hist(prior[:, i], bins=40, alpha=0.4, density=True, label="prior")
    ax.hist(post[:, i], bins=40, alpha=0.6, density=True, label="posterior")
    ax.axvline(theta_true[i], color="k", ls="--", label="true")
    ax.set_title(model["param_names"][i])
axes[0].legend(fontsize=8)
fig.tight_layout()
out = os.path.join(ROOT, "figures", f"phase1_posterior_example{TAG}.png")
fig.savefig(out, dpi=160)
plt.close(fig)
print(f"Saved {out}")
