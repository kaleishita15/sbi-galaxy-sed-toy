"""Opt-in NPE regression tier.

Run with: pytest -m slow   (or -m full for the 1M-sim test)

Every tolerance is derived below from sampling error, not chosen to make a test
pass. If a result drifts outside the stated bound, report the drift; do not
widen the tolerance.
"""

from __future__ import annotations

import time

import numpy as np
import pytest

from posteriorcheck.config import NPETrainConfig, library_versions
from posteriorcheck.diagnostics.c2st import c2st
from posteriorcheck.diagnostics.compare import compare_npe_to_exact
from posteriorcheck.diagnostics.coverage import marginal_coverage
from posteriorcheck.experiments.misspecification import run_misspecification
from posteriorcheck.inference.npe import npe_log_prob, sample_npe, train_npe
from posteriorcheck.reference.grid import GridReference, discrete_kl, grid_from_density_fn
from posteriorcheck.simulators.linear_gaussian import LinearGaussianSED
from posteriorcheck.simulators.nonlinear_sed import NonlinearSED


def _samples_for(posterior, theta, x, n_post, seed_base):
    out = np.empty((len(theta), n_post, theta.shape[1]))
    for i, x_i in enumerate(x):
        out[i] = sample_npe(posterior, x_i, n_post, seed_base + i)
    return out


@pytest.fixture(scope="module")
def linear_npe_10k():
    sim = LinearGaussianSED()
    # torch seed: phase2 scripts had no explicit torch seed; 123 is their eval rng seed.
    cfg = NPETrainConfig(n_sim=10_000, seed=123, theta_seed=12_000, x_seed=13_000)
    result = train_npe(sim, cfg)
    print("versions:", library_versions())
    return sim, result.posterior


@pytest.fixture(scope="module")
def nonlinear_npe_100k():
    sim = NonlinearSED()
    # torch seed: phase4 scripts had no explicit torch seed; 101 is their data seed.
    cfg = NPETrainConfig(n_sim=100_000, seed=101, shared_data_seed=101)
    result = train_npe(sim, cfg)
    print("versions:", library_versions())
    return sim, result.posterior


@pytest.mark.slow
def test_npe_pipeline_smoke():
    """Tiny end-to-end NPE run; checks plumbing, not research numbers."""
    sim = LinearGaussianSED()
    cfg = NPETrainConfig(n_sim=2_000, seed=0, theta_seed=2, x_seed=3)
    trained = train_npe(sim, cfg)
    theta = sim.sample_prior(10, np.random.default_rng(4))
    x = sim.simulate(theta, np.random.default_rng(5))
    s = sample_npe(trained.posterior, x[0], 100, seed=6)
    assert s.shape == (100, 3)
    assert np.isfinite(s).all()
    assert npe_log_prob(trained.posterior, s[:5], x[0]).shape == (5,)
    assert trained.record["metrics"]["n_sim"] == 2_000


@pytest.mark.slow
def test_phase2_npe_c2st_10k(linear_npe_10k, repo_results):
    """Phase 2 C2ST at 10k sims vs README/results mean 0.5868.

    Tolerance: C2ST uses 2000/class with 30% held out => 1200 test rows,
    binomial SE = sqrt(0.25/1200) = 0.0144 per observation; averaged over
    100 observations this is ~0.0014. Allow 0.05 (>> sampling SE) to absorb
    torch/sbi training stochasticity, not to hide a protocol error.
    """
    sim, posterior = linear_npe_10k
    theta = sim.sample_prior(100, np.random.default_rng(999))
    x = sim.simulate(theta, np.random.default_rng(1000))
    rng = np.random.default_rng(123)
    rows = [
        compare_npe_to_exact(sim, posterior, x_i, rng, n_samples=2000, sample_seed=100 + i)
        for i, x_i in enumerate(x)
    ]
    got = float(np.mean([r["c2st"] for r in rows]))
    expected = repo_results["phase2_summary"]["summary"][0]["c2st_mean"]
    print(f"phase2 10k C2ST: expected {expected:.4f}, reproduced {got:.4f}")
    assert got == pytest.approx(expected, abs=0.05)


@pytest.mark.slow
def test_phase3_npe_coverage(repo_results):
    """Phase 3 NPE coverage vs 0.6837 / 0.957.

    Tolerance: n_sbc=1000 => binomial SE at p=0.68 is 0.0148; three SE ~0.045.
    Allow 0.06 for training stochasticity. Uses the linear NPE trained with the
    Phase 3 data seeds (2000+100000, 3000+100000) — see below.
    """
    sim = LinearGaussianSED()
    cfg = NPETrainConfig(
        n_sim=100_000, seed=123, theta_seed=102_000, x_seed=103_000
    )
    posterior = train_npe(sim, cfg).posterior
    theta = sim.sample_prior(1000, np.random.default_rng(7777))
    x = sim.simulate(theta, np.random.default_rng(7778))
    samples = _samples_for(posterior, theta, x, 2000, 90_000)
    cov = marginal_coverage(theta, samples)
    old = repo_results["phase3_summary"]["npe_coverage"]
    print(f"phase3 NPE coverage: expected {old['coverage68_mean']:.4f}/{old['coverage95_mean']:.4f}, "
          f"reproduced {cov['coverage_0_68_mean']:.4f}/{cov['coverage_0_95_mean']:.4f}")
    assert cov["coverage_0_68_mean"] == pytest.approx(old["coverage68_mean"], abs=0.06)
    assert cov["coverage_0_95_mean"] == pytest.approx(old["coverage95_mean"], abs=0.06)


@pytest.mark.slow
def test_nonlinear_npe_sbc_truth(nonlinear_npe_100k, repo_results):
    """Nonlinear NPE-only SBC vs true theta: 0.686 / 0.948.

    Distinct from misspecification_matched_gaussian (different test design:
    theta seed 404 / x seed 405, n_post=1000; purpose = reference-sampler audit).

    Tolerance: n_sbc=1000 => SE at p=0.686 is 0.0146; allow 4 SE ~0.06.
    """
    _, posterior = nonlinear_npe_100k
    sim = NonlinearSED()
    theta = sim.sample_prior(1000, np.random.default_rng(404))
    x = sim.simulate(theta, np.random.default_rng(405))
    samples = _samples_for(posterior, theta, x, 1000, 80_000)
    cov = marginal_coverage(theta, samples)
    old = repo_results["phase4_reference_audit"]["nonlinear_npe_only_sbc"]
    print(f"nonlinear NPE-only SBC: expected {old['coverage68_mean']:.4f}/{old['coverage95_mean']:.4f}, "
          f"reproduced {cov['coverage_0_68_mean']:.4f}/{cov['coverage_0_95_mean']:.4f}")
    assert cov["coverage_0_68_mean"] == pytest.approx(old["coverage68_mean"], abs=0.06)
    assert cov["coverage_0_95_mean"] == pytest.approx(old["coverage95_mean"], abs=0.06)


@pytest.mark.slow
def test_misspecification_matched_and_degraded(nonlinear_npe_100k, repo_results):
    """Matched Gaussian 0.710/0.948; Student-t 0.778/0.968; 2x 0.433/0.756.

    Distinct from nonlinear_npe_sbc_truth: same NPE, different x-test seed
    (500 + sum(ord(c) for c in name)) and n_test=500; purpose = matched-noise
    sanity bar for the degradation comparison.

    Tolerance: n_test=500 => SE at p=0.71 is 0.0203; allow 3 SE ~0.06 for
    matched and Student-t, 0.07 for the more extreme 2x case.
    """
    _, posterior = nonlinear_npe_100k
    theta = NonlinearSED().sample_prior(500, np.random.default_rng(404))
    got = run_misspecification(posterior, theta, n_post=1000, sample_seed_base=60_000)
    old = repo_results["phase4_refined_summary"]["misspecification_npe_only"]["results"]
    bounds = {"matched_gaussian": 0.06, "student_t_nu3": 0.06, "underestimated_2x": 0.07}
    for name in bounds:
        print(f"misspec {name}: expected {old[name]['coverage68_mean']:.4f}/{old[name]['coverage95_mean']:.4f}, "
              f"reproduced {got[name]['coverage68_mean']:.4f}/{got[name]['coverage95_mean']:.4f}")
    for name, bound in bounds.items():
        assert got[name]["coverage68_mean"] == pytest.approx(
            old[name]["coverage68_mean"], abs=bound
        )
        assert got[name]["coverage95_mean"] == pytest.approx(
            old[name]["coverage95_mean"], abs=bound
        )
    # Sanity bar: matched noise must be near nominal before degradation claims.
    assert abs(got["matched_gaussian"]["coverage68_mean"] - 0.68) <= 0.05
    assert got["underestimated_2x"]["coverage68_mean"] < got["matched_gaussian"]["coverage68_mean"] - 0.03


@pytest.mark.slow
def test_nonlinear_density_kl_remains_unresolved(nonlinear_npe_100k, repo_results):
    """KL(grid || NPE) ~0.24 nats at 31^3/51^3; stable but NOT zero.

    This is an unresolved finding, not ground-truth agreement. Tolerance 0.15
    nats reflects NPE stochasticity across the 20 test observations (the repo
    records mean 0.240 at both grid sizes); it is not a claim of agreement.
    """
    sim, posterior = nonlinear_npe_100k
    theta = sim.sample_prior(20, np.random.default_rng(202))
    x = sim.simulate(theta, np.random.default_rng(203))
    old = repo_results["phase4_refined_summary"]["nonlinear_density_kl"]
    for row in old:
        n_per_dim = row["grid_n"]
        vals = []
        for x_i in x:
            s = sample_npe(posterior, x_i, 2000, seed=50_000 + len(vals))
            center, std = s.mean(axis=0), s.std(axis=0)
            grid = grid_from_density_fn(
                lambda t, xi=x_i: sim.log_likelihood(t, xi) + sim.log_prior(t),
                center,
                4 * std,
                n_per_dim,
            )
            lp_npe = npe_log_prob(posterior, grid.theta, x_i)
            q = GridReference.from_log_density(grid.theta, lp_npe, grid.cell_volume)
            vals.append(discrete_kl(grid.logp_cell, q.logp_cell))
        reproduced = float(np.mean(vals))
        print(f"nonlinear density KL grid={n_per_dim}: expected {row['kl_mean']:.4f}, reproduced {reproduced:.4f}")
        assert reproduced == pytest.approx(row["kl_mean"], abs=0.15)


@pytest.mark.full
def test_phase2_npe_c2st_100k(repo_results):
    """Full-budget 100k-sim C2ST mean 0.5304 (opt-in).

    Same 1200-row C2ST test set per observation => SE 0.0144; allow 0.05.
    """
    sim = LinearGaussianSED()
    cfg = NPETrainConfig(n_sim=100_000, seed=123, theta_seed=102_000, x_seed=103_000)
    wall0 = time.perf_counter()
    posterior = train_npe(sim, cfg).posterior
    train_wall = time.perf_counter() - wall0
    theta = sim.sample_prior(100, np.random.default_rng(999))
    x = sim.simulate(theta, np.random.default_rng(1000))
    rng = np.random.default_rng(123)
    rows = [
        compare_npe_to_exact(sim, posterior, x_i, rng, n_samples=2000, sample_seed=300 + i)
        for i, x_i in enumerate(x)
    ]
    got = float(np.mean([r["c2st"] for r in rows]))
    expected = repo_results["phase2_summary"]["summary"][1]["c2st_mean"]
    print(f"phase2 100k C2ST: expected {expected:.4f}, reproduced {got:.4f}; "
          f"train wall {train_wall:.1f}s, total wall {time.perf_counter() - wall0:.1f}s")
    assert got == pytest.approx(expected, abs=0.05)


@pytest.mark.full
def test_phase2_npe_c2st_1m(repo_results):
    """Full-budget 1M-sim C2ST mean 0.5143 (opt-in, CPU-heavy)."""
    sim = LinearGaussianSED()
    cfg = NPETrainConfig(n_sim=1_000_000, seed=123, theta_seed=1_002_000, x_seed=1_003_000)
    wall0 = time.perf_counter()
    posterior = train_npe(sim, cfg).posterior
    train_wall = time.perf_counter() - wall0
    theta = sim.sample_prior(100, np.random.default_rng(999))
    x = sim.simulate(theta, np.random.default_rng(1000))
    rng = np.random.default_rng(123)
    rows = [
        compare_npe_to_exact(sim, posterior, x_i, rng, n_samples=2000, sample_seed=200 + i)
        for i, x_i in enumerate(x)
    ]
    got = float(np.mean([r["c2st"] for r in rows]))
    # Same 1200-row C2ST test set per observation => SE 0.0144, allow 0.05.
    expected = repo_results["phase2_summary"]["summary"][2]["c2st_mean"]
    print(f"phase2 1M C2ST: expected {expected:.4f}, reproduced {got:.4f}; "
          f"train wall {train_wall:.1f}s, total wall {time.perf_counter() - wall0:.1f}s")
    assert got == pytest.approx(expected, abs=0.05)


@pytest.mark.full
def test_kl_seed_study_100k():
    """Report-only: KL(grid||NPE) at 31^3 over 10 retraining seeds, n_sim=1e5.

    No expected KL value is asserted. The 1e6 variant is available through
    posteriorcheck.experiments.run_kl_seed_study(n_sim=1_000_000, seeds=...) but is
    not run here (10 x ~38 min training exceeds the session budget).
    """
    from posteriorcheck.experiments import run_kl_seed_study

    report = run_kl_seed_study(
        n_sim=100_000,
        seeds=[101, 102, 103, 104, 105, 106, 107, 108, 109, 110],
        n_kl=20,
        n_post_kl=2000,
        grid_n=31,
    )
    import json

    print(json.dumps(report["summary"], indent=2))
    print("per-seed:", [round(v["kl_mean_nats"], 4) for v in report["per_seed"]])
    assert len(report["per_seed"]) == 10
    print("versions:", report["versions"])
