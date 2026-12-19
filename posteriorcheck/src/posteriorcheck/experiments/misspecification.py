"""NPE-only noise-misspecification coverage (Phase 4 refined protocol).

Definition of "underestimated noise": the NPE is TRAINED assuming Gaussian noise
with `noise_scale=1.0`; the test data are generated with Gaussian noise at
`noise_scale=2.0`, so the true noise sigma is twice the assumed one. This matches
scripts/phase4_density_and_misspec.py exactly.

Note on the two distinct coverage numbers in the study:

* `nonlinear_npe_sbc_truth` (phase4_reference_audit.json, 0.686 / 0.948) trains
  on rng=101 with n_train=100000 and evaluates on a separate SBC design
  (theta seed 404, x seed 405, n_sbc=1000, n_post=1000). Its purpose is to audit
  whether the earlier reference sampler, not the NPE, caused the Phase 4 failure.
* `misspecification_matched_gaussian` (phase4_refined_summary.json, 0.710 / 0.948)
  uses the same trained NPE but a different test design (theta seed 404, x seed
  derived from `500 + sum(ord(c) for c in name)`, n_test=500, n_post=1000) and is
  the matched-noise sanity bar for comparing Student-t and 2x-underestimated
  cases. Different test sets/seeds and purposes; do not collapse them.
"""

from __future__ import annotations

import numpy as np

from ..diagnostics.coverage import marginal_coverage
from ..diagnostics.sbc import sbc_ranks
from ..inference.npe import sample_npe
from ..simulators.nonlinear_sed import NonlinearSED

# Exact case list and seed formula from scripts/phase4_density_and_misspec.py.
NOISE_CASES: tuple[tuple[str, str, float], ...] = (
    ("matched_gaussian", "gaussian", 1.0),
    ("student_t_nu3", "student_t", 1.0),
    ("underestimated_2x", "gaussian", 2.0),
)


def case_x_seed(name: str) -> int:
    """Seed for a case's test observations: 500 + sum(ord(c) for c in name)."""
    return 500 + sum(ord(c) for c in name)


def run_misspecification(
    posterior,
    theta_test: np.ndarray,
    n_post: int = 1000,
    sample_seed_base: int = 70000,
) -> dict[str, dict]:
    """Compute NPE-only coverage/ranks for each noise case.

    `posterior` must be trained on matched Gaussian noise_scale=1.0. Each case
    simulates its own x_test with the case's exact seed, then draws NPE samples
    per observation using deterministic, explicit per-observation seeds.
    """
    out: dict[str, dict] = {}
    sim_gaussian = NonlinearSED(noise_kind="gaussian", noise_scale=1.0)
    for name, kind, scale in NOISE_CASES:
        x_test = sim_gaussian.simulate(
            theta_test,
            rng=np.random.default_rng(case_x_seed(name)),
            noise_kind=kind,
            noise_scale=scale,
        )
        samples = np.empty((len(theta_test), n_post, theta_test.shape[1]))
        for i in range(len(theta_test)):
            samples[i] = sample_npe(posterior, x_test[i], n_post, sample_seed_base + i)
        cov = marginal_coverage(theta_test, samples)
        ranks = sbc_ranks(theta_test, samples).mean(axis=0)
        out[name] = {
            "n_test": int(len(theta_test)),
            "n_post": int(n_post),
            "x_seed": case_x_seed(name),
            "coverage68_per_dim": cov["coverage_0_68_per_dim"].tolist(),
            "coverage95_per_dim": cov["coverage_0_95_per_dim"].tolist(),
            "coverage68_mean": cov["coverage_0_68_mean"],
            "coverage95_mean": cov["coverage_0_95_mean"],
            "rank_mean_per_dim": ranks.tolist(),
            "post_mean_err_l2_mean": float(
                np.mean([np.linalg.norm(s.mean(axis=0) - t) for s, t in zip(samples, theta_test)])
            ),
        }
    return out
