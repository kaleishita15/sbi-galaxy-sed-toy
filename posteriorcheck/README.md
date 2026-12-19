# posteriorcheck

Reusable, library-only diagnostics extracted from the `sbi-galaxy-sed-toy` study.
It checks neural posterior estimators (NPE) against exact Gaussian posteriors or
density-only grid references. No web/API/database code and no plotting in core.

## Install

```bash
pip install -e posteriorcheck
```

Dev/test extras (`pytest>=8`, `threadpoolctl>=3`):
`pip install -e "posteriorcheck[dev]"`. In an offline environment with setuptools
already present, use `--no-build-isolation --no-deps`.

## Quickstart (CPU, ~40 s including a 10k-sim NPE training)

```python
import numpy as np
from posteriorcheck.config import NPETrainConfig
from posteriorcheck.simulators.linear_gaussian import LinearGaussianSED
from posteriorcheck.inference.npe import train_npe, sample_npe
from posteriorcheck.reference.exact_gaussian import exact_posterior
from posteriorcheck.diagnostics.c2st import c2st

sim = LinearGaussianSED()
cfg = NPETrainConfig(n_sim=10_000, seed=123, theta_seed=12_000, x_seed=13_000)
posterior = train_npe(sim, cfg).posterior
theta = sim.sample_prior(5, np.random.default_rng(999))
x = sim.simulate(theta, np.random.default_rng(1000))
s = sample_npe(posterior, x[0], 2000, seed=2)
mu, cov = exact_posterior(sim, x[0])
print("C2ST:", c2st(np.random.default_rng(3).multivariate_normal(mu, cov, 2000), s, seed=4))
```

## Conventions

- Simulators are generic (`Simulator` interface); diagnostics consume samples,
  ranks and log-probs, not simulator internals. The torch/numpy boundary lives
  only in `inference/npe.py`.
- Every stochastic call takes an explicit seed. Seeds are also explicit config
  fields with repo-derived defaults (torch seed 123; data seeds `2000+n_sim` /
  `3000+n_sim`, or shared seed 101 for Phase 4) and are never required inputs;
  all resolved seeds are recorded in every config/result. Configs/results are
  Pydantic v2 models and JSON-serializable, with metrics, seed(s), config,
  versions (including BLAS via `threadpoolctl`) and a UTC timestamp.
- The nonlinear simulator is the refined `src/model.py` convention: Gaussian or
  standardized Student-t(ν=3) noise added in log-flux (`sigma_log`, dex) space.
  "Underestimated noise" means train/assume `noise_scale=1.0`, test at `2.0`.
- Grid references expose densities/normalized cell probabilities and **discrete
  KL only**. C2ST against grid/lattice samples is intentionally unsupported:
  the repo audit found lattice C2ST 0.981 / jittered 0.891 even when the grid
  density was correct.
- Information is reported in **nats**. The Gaussian-entropy agreement partly
  reflects the Gaussian true posterior; kNN entropy is a flagged diagnostic.

## Two distinct coverage experiments

- `nonlinear_npe_sbc_truth`: 0.686 / 0.948 (`phase4_reference_audit.json`), a
  reference-sampler audit on theta seed 404 / x seed 405.
- `misspecification_matched_gaussian`: 0.710 / 0.948
  (`phase4_refined_summary.json`), the matched-noise sanity bar on a different
  test set (x seed `500 + sum(ord(c) for c in name)`).

They differ by test design/seed and purpose; do not merge them.

## Tests

```bash
pytest posteriorcheck/tests -q                 # fast tier: no NPE training, <10 s
pytest posteriorcheck/tests -q -m slow         # NPE regressions (minutes)
pytest posteriorcheck/tests -q -m full         # 100k/1M C2ST + 10-seed KL study
```

`.github/workflows/fast-tests.yml` runs the fast tier on Python 3.11 and 3.12.
`experiments.run_kl_seed_study(n_sim, seeds)` reports mean/std/min/max KL over
retraining seeds at 31³ with no asserted target. At 1e5 sims over seeds
101–110 it gave mean 0.2591, std 0.0408, min 0.2197, max 0.3419 nats. The 1e6
variant is not run by default (10 retrainings × ~23 min); call the function with
`n_sim=1_000_000` to run it.

Fast tests include differential checks against the original `src/model.py`
(identical seeds, tight tolerance on constants, simulated data, `S_post`,
`m_post`) and exact deterministic reproduction of Phase 1 whitened stats and
Phase 3 exact-posterior coverage. Statistical tolerances apply only to
NPE-dependent results and are derived from binomial SE / C2ST test-set size in
the test source. Slow runs log torch, sbi, numpy and BLAS versions.

`python -m posteriorcheck.experiments.kl_vs_nsim` writes machine-readable
report-only outputs to `results/`: `seed_variance_kl.json`, `kl_vs_nsim.json`
(KL and NPE-vs-truth coverage versus training budget) and `full_regression.json`
(expected-vs-reproduced with tolerances and wall times). Each file records
seed(s), config, library versions and a UTC timestamp; nothing is asserted.

See `NOTES.md` for the source-file mapping and known limitations.
