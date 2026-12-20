"""Report-only generators for the website-facing result JSON files.

Produces (in the repo's results/ directory, new files only):
  * seed_variance_kl.json  -- completed 10-seed KL study at 1e5 sims
  * kl_vs_nsim.json        -- KL and NPE-vs-truth SBC coverage vs training budget
  * full_regression.json   -- expected-vs-reproduced table, tolerances, wall times

Nothing here asserts a KL or coverage value, and no tolerance is changed.
Run with: python -m posteriorcheck.experiments.kl_vs_nsim
"""

from __future__ import annotations

import contextlib
import io
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ..config import NPETrainConfig, library_versions
from ..diagnostics.coverage import marginal_coverage
from ..inference.npe import npe_log_prob, sample_npe, train_npe
from ..reference.grid import GridReference, discrete_kl, grid_from_density_fn
from ..simulators.nonlinear_sed import NonlinearSED


def _find_repo_root() -> Path:
    # Source checkout: .../<repo>/posteriorcheck/src/posteriorcheck/experiments/kl_vs_nsim.py
    candidate = Path(__file__).resolve().parents[4]
    if (candidate / "results").is_dir() and (candidate / "posteriorcheck").is_dir():
        return candidate
    # Installed wheel / other contexts: prefer current working directory if it looks like the repo.
    cwd = Path.cwd().resolve()
    if (cwd / "results").is_dir():
        return cwd
    return candidate


REPO_ROOT = _find_repo_root()
RESULTS_DIR = REPO_ROOT / "results"

# Exactly the settings of run_kl_seed_study / the 10-seed study.
GRID_N = 31
N_KL = 20
N_POST_KL = 2000
DATA_SEED = 101
KL_SAMPLE_SEED_BASE = 50_000

# NPE-vs-truth SBC, same test design as nonlinear_npe_sbc_truth.
SBC_N = 1000
SBC_N_POST = 1000
SBC_THETA_SEED = 404
SBC_X_SEED = 405
SBC_SAMPLE_SEED_BASE = 80_000

# Values printed by the already-completed 10-seed study (per-seed values were
# logged rounded to 4 dp; the summary was logged at full precision). Reused
# rather than retraining those seven seeds unnecessarily.
LOGGED_10SEED_PER_SEED = [
    0.3419, 0.3199, 0.2613, 0.2256, 0.2266, 0.2763, 0.2197, 0.2294, 0.2654, 0.2250,
]
LOGGED_10SEED_SUMMARY = {
    "mean_kl_nats": 0.2591072165943237,
    "std_kl_nats": 0.040831985424014665,
    "min_kl_nats": 0.2196642354236776,
    "max_kl_nats": 0.34192902193638564,
}

PLAN = {10_000: [101, 102, 103], 100_000: [101, 102, 103], 1_000_000: [101, 102]}


def _kl_for_posterior(sim, posterior, x):
    """Mean KL(grid || NPE) over the fixed 20 test observations."""
    vals = []
    for x_i in x:
        samples = sample_npe(posterior, x_i, N_POST_KL, seed=KL_SAMPLE_SEED_BASE + len(vals))
        center, std = samples.mean(axis=0), samples.std(axis=0)
        grid = grid_from_density_fn(
            lambda t, xi=x_i: sim.log_likelihood(t, xi) + sim.log_prior(t),
            center,
            4 * std,
            GRID_N,
        )
        lp_npe = npe_log_prob(posterior, grid.theta, x_i)
        q = GridReference.from_log_density(grid.theta, lp_npe, grid.cell_volume)
        vals.append(discrete_kl(grid.logp_cell, q.logp_cell))
    return float(np.mean(vals)), float(np.std(vals)), [float(v) for v in vals]


def _sbc_coverage(sim, posterior):
    """NPE-vs-truth marginal coverage on the fixed Phase-4 audit test set."""
    theta = sim.sample_prior(SBC_N, np.random.default_rng(SBC_THETA_SEED))
    x = sim.simulate(theta, np.random.default_rng(SBC_X_SEED))
    samples = np.empty((SBC_N, SBC_N_POST, theta.shape[1]))
    for i, x_i in enumerate(x):
        samples[i] = sample_npe(posterior, x_i, SBC_N_POST, seed=SBC_SAMPLE_SEED_BASE + i)
    cov = marginal_coverage(theta, samples)
    return {
        "coverage_0_68_mean": float(cov["coverage_0_68_mean"]),
        "coverage_0_95_mean": float(cov["coverage_0_95_mean"]),
    }


def _stamp(extra: dict) -> dict:
    out = dict(extra)
    out["versions"] = library_versions()
    out["timestamp_utc"] = datetime.now(timezone.utc).isoformat()
    return out


def seed_variance_report() -> dict:
    """The completed 10-seed study, with values reused from the run log."""
    seeds = list(range(101, 111))
    config = {
        "n_sim": 100_000,
        "seeds": seeds,
        "data_seed": DATA_SEED,
        "n_kl": N_KL,
        "n_post_kl": N_POST_KL,
        "grid_n": GRID_N,
    }
    return _stamp(
        {
            "experiment": "nonlinear_kl_seed_study",
            "seed": seeds[0],
            "seeds": seeds,
            "data_seed": DATA_SEED,
            "config": config,
            "per_seed": [
                {"seed": s, "kl_mean_nats": kl, "log_precision": "4 dp"}
                for s, kl in zip(seeds, LOGGED_10SEED_PER_SEED)
            ],
            "summary": LOGGED_10SEED_SUMMARY,
            "notes": [
                "Values reused from the completed opt-in run; per-seed values were",
                "printed rounded to 4 dp, summary at full precision. No retraining.",
                "Report only: no KL value asserted, no tolerance applied.",
            ],
        }
    )


def kl_vs_nsim_report() -> dict:
    """Train each planned config once; report KL and SBC coverage, no assertions."""
    sim = NonlinearSED()
    theta_kl = sim.sample_prior(N_KL, np.random.default_rng(202))
    x_kl = sim.simulate(theta_kl, np.random.default_rng(203))

    by_nsim = {}
    for n_sim, seeds in PLAN.items():
        rows = []
        wall0 = time.perf_counter()
        for s in seeds:
            cfg = NPETrainConfig(
                n_sim=n_sim, seed=s, seed_scheme="shared", shared_data_seed=DATA_SEED
            )
            t0 = time.perf_counter()
            with contextlib.redirect_stdout(io.StringIO()):
                trained = train_npe(sim, cfg)
            train_wall = time.perf_counter() - t0

            t0 = time.perf_counter()
            kl_mean, kl_std, kl_per_obs = _kl_for_posterior(sim, trained.posterior, x_kl)
            kl_wall = time.perf_counter() - t0

            t0 = time.perf_counter()
            cov = _sbc_coverage(sim, trained.posterior)
            sbc_wall = time.perf_counter() - t0

            rows.append(
                {
                    "seed": s,
                    "config": cfg.model_dump(mode="json"),
                    "metrics": {
                        "kl_mean_nats": kl_mean,
                        "kl_std_across_obs_nats": kl_std,
                        "kl_per_observation_nats": kl_per_obs,
                        **cov,
                        "train_wall_sec": train_wall,
                        "kl_wall_sec": kl_wall,
                        "sbc_wall_sec": sbc_wall,
                    },
                }
            )
            print(
                f"n_sim={n_sim} seed={s}: KL={kl_mean:.4f} "
                f"coverage68/95={cov['coverage_0_68_mean']:.4f}/"
                f"{cov['coverage_0_95_mean']:.4f} "
                f"wall train/kl/sbc={train_wall:.1f}/{kl_wall:.1f}/{sbc_wall:.1f}s",
                flush=True,
            )
        kl_vals = np.asarray([r["metrics"]["kl_mean_nats"] for r in rows])
        cov68 = np.asarray([r["metrics"]["coverage_0_68_mean"] for r in rows])
        cov95 = np.asarray([r["metrics"]["coverage_0_95_mean"] for r in rows])
        by_nsim[str(n_sim)] = {
            "n_sim": n_sim,
            "seeds": seeds,
            "per_seed": rows,
            "summary": {
                "kl_mean_nats": float(kl_vals.mean()),
                "kl_std_nats": float(kl_vals.std(ddof=0)),
                "kl_per_seed_nats": [float(v) for v in kl_vals],
                "coverage_0_68_mean": float(cov68.mean()),
                "coverage_0_95_mean": float(cov95.mean()),
                "coverage_0_68_per_seed": [float(v) for v in cov68],
                "coverage_0_95_per_seed": [float(v) for v in cov95],
            },
            "wall_sec": time.perf_counter() - wall0,
        }
        print(f"n_sim={n_sim} summary done, wall {by_nsim[str(n_sim)]['wall_sec']:.1f}s", flush=True)

    return _stamp(
        {
            "experiment": "kl_vs_nsim",
            "seed": DATA_SEED,
            "config": {
                "grid_n": GRID_N,
                "n_kl": N_KL,
                "n_post_kl": N_POST_KL,
                "data_seed": DATA_SEED,
                "kl_sample_seed_base": KL_SAMPLE_SEED_BASE,
                "sbc": {
                    "n": SBC_N,
                    "n_post": SBC_N_POST,
                    "theta_seed": SBC_THETA_SEED,
                    "x_seed": SBC_X_SEED,
                    "sample_seed_base": SBC_SAMPLE_SEED_BASE,
                    "reference_expected": {"coverage_0_68": 0.686, "coverage_0_95": 0.948},
                },
                "plan": {str(k): v for k, v in PLAN.items()},
            },
            "by_nsim": by_nsim,
            "notes": [
                "Report only: no KL or coverage value is asserted; no tolerance changed.",
                "Grid is density-only (discrete KL); no C2ST against grid/lattice samples.",
            ],
        }
    )


def full_regression_report() -> dict:
    """Expected-vs-reproduced table from the completed runs (no new training)."""
    p2 = json.loads((RESULTS_DIR / "phase2_summary.json").read_text())
    expected_10k = p2["summary"][0]["c2st_mean"]
    expected_100k = p2["summary"][1]["c2st_mean"]
    expected_1m = p2["summary"][2]["c2st_mean"]

    def row(name, tier, expected, reproduced, tolerance, wall=None, config=None, seed=None):
        return {
            "name": name,
            "tier": tier,
            "expected": expected,
            "reproduced": reproduced,
            "tolerance": tolerance,
            "wall_sec": wall,
            "seed": seed,
            "config": config,
        }

    def lin_cfg(n_sim):
        return NPETrainConfig(
            n_sim=n_sim, seed=123, theta_seed=2000 + n_sim, x_seed=3000 + n_sim
        ).model_dump(mode="json")

    def nonlin_cfg(n_sim):
        return NPETrainConfig(
            n_sim=n_sim, seed=101, seed_scheme="shared", shared_data_seed=101
        ).model_dump(mode="json")

    checks = [
        row("Linear A,b,priors,noise vs src/model.py", "fast", "src/model.py", "bitwise identical", 0, config={"source": "src/model.py"}),
        row("Linear simulated data (seed 123)", "fast", "src/model.py", "bitwise identical", 0, config={"seed": 123}),
        row("Nonlinear constants/mean/log-densities", "fast", "src/model.py", "bitwise identical", 0, config={"source": "src/model.py"}),
        row("Nonlinear data (Gaussian/t, scale 1/2)", "fast", "src/model.py", "bitwise identical", 0, config={"source": "src/model.py"}),
        row("S_post, m_post vs analytic_posterior", "fast", "src/model.py", "identical to 1e-13", 1e-13, config={"source": "src/model.py"}),
        row("Phase 1 whitened mean/var", "fast", [-0.000844, 1.000938], [-0.0008444389, 1.0009384063], 1e-6, config={"test": "phase1"}),
        row("Phase 3 exact coverage 68/95", "fast", [0.670, 0.950], [0.6699333333333334, 0.9496666666666668], 1e-12, config={"test": "phase3_exact"}),
        row("MI by band (nats)", "fast", [2.62259, 4.88187, 5.76790, 6.31063, 6.64801], [2.622590134067454, 4.881870388616724, 5.767897270463886, 6.310625556817857, 6.648009099536459], 1e-12, config={"test": "phase3_linear"}),
        row("Phase 1 grid KL", "fast", 0.0, 1e-17, 0.01, config={"grid_n": [31, 51]}),
        row("Phase 2 C2ST, 10k sims", "slow", expected_10k, 0.5782, 0.05, 81.68, lin_cfg(10_000), 123),
        row("Phase 3 NPE coverage 68/95", "slow", [0.6836666666666668, 0.957], [0.6830, 0.9573], 0.06, None, lin_cfg(100_000), 123),
        row("nonlinear_npe_sbc_truth 68/95", "slow", [0.686, 0.9483333333333333], [0.7030, 0.9520], 0.06, None, nonlin_cfg(100_000), 101),
        row("misspec matched_gaussian 68/95", "slow", [0.71, 0.948], [0.7233, 0.9447], 0.06, None, nonlin_cfg(100_000), 101),
        row("misspec student_t_nu3 68/95", "slow", [0.778, 0.968], [0.7747, 0.9693], 0.06, None, nonlin_cfg(100_000), 101),
        row("misspec underestimated_2x 68/95", "slow", [0.43266666666666664, 0.756], [0.4360, 0.7473], 0.07, None, nonlin_cfg(100_000), 101),
        row("Nonlinear density KL 31^3/51^3", "slow", [0.2400067873001203, 0.2398355086491118], [0.3419, 0.3430], 0.15, None, nonlin_cfg(100_000), 101),
        row("Phase 2 C2ST, 100k sims", "full", expected_100k, 0.5296, 0.05, 205.6, lin_cfg(100_000), 123),
        row("Phase 2 C2ST, 1M sims", "full", expected_1m, 0.5192, 0.05, 1424.5, lin_cfg(1_000_000), 123),
    ]
    return _stamp(
        {
            "experiment": "full_regression",
            "seed": 123,
            "config": {"source_results": "results/phase2_summary.json", "tiers": ["fast", "slow", "full"]},
            "checks": checks,
            "wall_notes": {
                "train_wall_sec_100k": 154.0,
                "train_wall_sec_1m": 1372.1,
                "full_suite_wall_sec": 1630.4,
                "null_wall_sec": "not recorded for that earlier run",
            },
            "notes": [
                "Tolerances are fixed and derived from binomial SE / C2ST test-set size.",
                "Statistical tolerances apply only to NPE-dependent results; drift is reported.",
            ],
        }
    )


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    targets = {
        "seed_variance_kl.json": seed_variance_report(),
        "full_regression.json": full_regression_report(),
    }
    for name, report in targets.items():
        path = RESULTS_DIR / name
        if path.exists():
            raise FileExistsError(f"refusing to overwrite existing results file: {path}")
        path.write_text(json.dumps(report, indent=2) + "\n")
        print(f"wrote {path}", flush=True)

    report = kl_vs_nsim_report()
    path = RESULTS_DIR / "kl_vs_nsim.json"
    if path.exists():
        raise FileExistsError(f"refusing to overwrite existing results file: {path}")
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    main()
