"""Report-only study: KL(grid || NPE) across NPE training seeds.

Retrains the nonlinear NPE over an explicit list of seeds at a fixed training
budget and fixed data seed, then reports mean/std/min/max of the discrete KL at
31^3 grid cells. The point is to measure training-seed spread before attempting
any MCMC/dynesty reference — it does NOT assert or target a KL value.

All stochastic inputs are explicit. Every per-seed configuration is recorded.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Sequence

import numpy as np

from ..config import NPETrainConfig, library_versions
from ..inference.npe import npe_log_prob, sample_npe, train_npe
from ..reference.grid import GridReference, grid_from_density_fn
from ..simulators.nonlinear_sed import NonlinearSED


def run_kl_seed_study(
    n_sim: int,
    seeds: Sequence[int],
    n_kl: int = 20,
    n_post_kl: int = 2000,
    grid_n: int = 31,
    data_seed: int = 101,
) -> dict:
    """Return a JSON-serializable report; no assertions on KL magnitudes."""
    sim = NonlinearSED()
    theta = sim.sample_prior(n_kl, np.random.default_rng(202))
    x = sim.simulate(theta, np.random.default_rng(203))

    per_seed: list[float] = []
    records: list[dict] = []
    for s in seeds:
        cfg = NPETrainConfig(
            n_sim=n_sim,
            seed=int(s),
            seed_scheme="shared",
            shared_data_seed=int(data_seed),
        )
        trained = train_npe(sim, cfg)
        vals = []
        for x_i in x:
            samples = sample_npe(trained.posterior, x_i, n_post_kl, seed=50_000 + len(vals))
            center, std = samples.mean(axis=0), samples.std(axis=0)
            grid = grid_from_density_fn(
                lambda t, xi=x_i: sim.log_likelihood(t, xi) + sim.log_prior(t),
                center,
                4 * std,
                grid_n,
            )
            lp_npe = npe_log_prob(trained.posterior, grid.theta, x_i)
            q = GridReference.from_log_density(grid.theta, lp_npe, grid.cell_volume)
            vals.append(float(np.sum(np.exp(grid.logp_cell) * (grid.logp_cell - q.logp_cell))))
        kl = float(np.mean(vals))
        per_seed.append(kl)
        records.append(
            {
                "seed": int(s),
                "kl_mean_nats": kl,
                "kl_median_nats": float(np.median(vals)),
                "kl_max_nats": float(np.max(vals)),
                "train_time_sec": trained.record["metrics"]["train_time_sec"],
                "config": cfg.model_dump(mode="json"),
            }
        )

    arr = np.asarray(per_seed)
    return {
        "experiment": "nonlinear_kl_seed_study",
        "config": {
            "n_sim": n_sim,
            "seeds": [int(s) for s in seeds],
            "data_seed": int(data_seed),
            "n_kl": n_kl,
            "n_post_kl": n_post_kl,
            "grid_n": grid_n,
        },
        "per_seed": records,
        "summary": {
            "mean_kl_nats": float(arr.mean()),
            "std_kl_nats": float(arr.std(ddof=0)),
            "min_kl_nats": float(arr.min()),
            "max_kl_nats": float(arr.max()),
        },
        "versions": library_versions(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "notes": [
            "Report only: no expected KL value is asserted and no tolerance is applied.",
            "Training data seed is fixed; only the NPE training seed varies.",
        ],
    }
