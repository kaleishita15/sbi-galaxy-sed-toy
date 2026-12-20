# posteriorcheck

`posteriorcheck` provides small, explicit calibration and reference-posterior checks for simulation-based inference (SBI) toy models.

> **Scope:** toy models and synthetic data only. This package and the accompanying results are research code, not peer reviewed, and not a general-purpose SBI benchmarking framework.

## What it includes

- Linear-Gaussian and nonlinear toy simulators with explicit seeds.
- Exact Gaussian posterior reference for the linear-Gaussian model.
- Density/grid reference utilities (discrete KL over grid cell probabilities; no C2ST against lattice samples).
- Diagnostics: marginal coverage, SBC ranks, whitened residuals, posterior consistency checks, closed-form Gaussian information/MI.
- Optional NPE wrapper (`posteriorcheck[npe]`) for training/sampling with `sbi`/PyTorch and C2ST comparisons.

Results site: https://kaleishita15.github.io/sbi-galaxy-sed-toy/

Repository: https://github.com/kaleishita15/sbi-galaxy-sed-toy

## Install

Core (exact/reference/diagnostic path, no PyTorch/SBI required):

```bash
pip install posteriorcheck
```

NPE training/sampling + C2ST (optional):

```bash
pip install "posteriorcheck[npe]"
```

Development:

```bash
pip install -e "posteriorcheck[dev,npe]"
```

## Quickstart (core, no NPE extra)

This runs with core dependencies only (`numpy`, `scipy`, `pydantic`).

```python
import numpy as np

from posteriorcheck.diagnostics.coverage import marginal_coverage
from posteriorcheck.diagnostics.whitened import posterior_consistency, whitened_residuals
from posteriorcheck.reference.exact_gaussian import exact_posterior, sample_exact_posterior
from posteriorcheck.simulators.linear_gaussian import LinearGaussianSED

sim = LinearGaussianSED()
rng = np.random.default_rng(0)
theta = sim.sample_prior(64, rng=rng)
x = sim.simulate(theta, rng=np.random.default_rng(1))

# Exact posterior for one observation.
mu, cov = exact_posterior(sim, x[0])
samples = sample_exact_posterior(sim, x[0], n=2000, rng=np.random.default_rng(2))
print(mu.shape, cov.shape, samples.shape)  # (3,) (3, 3) (2000, 3)

# Core diagnostics.
wr = whitened_residuals(sim, theta, x)
pc = posterior_consistency(sim, theta, x, rng=np.random.default_rng(3), n_subset=32)
cov_out = marginal_coverage(
    theta[:8],
    np.stack([
        sample_exact_posterior(sim, x[i], n=500, rng=np.random.default_rng(100 + i))
        for i in range(8)
    ]),
)
print(wr["overall_mean"], pc["n_subset"], cov_out["coverage_0_95_mean"])
```

## NPE example (optional extra)

Requires `pip install "posteriorcheck[npe]"`.

```python
import numpy as np

from posteriorcheck.config import NPETrainConfig
from posteriorcheck.diagnostics.c2st import c2st
from posteriorcheck.inference.npe import sample_npe, train_npe
from posteriorcheck.reference.exact_gaussian import sample_exact_posterior
from posteriorcheck.simulators.linear_gaussian import LinearGaussianSED

sim = LinearGaussianSED()
cfg = NPETrainConfig(n_sim=2000, seed=123, theta_seed=4000, x_seed=5000)
result = train_npe(sim, cfg)

theta = sim.sample_prior(1, np.random.default_rng(999))
x = sim.simulate(theta, np.random.default_rng(1000))
npe_samples = sample_npe(result.posterior, x[0], 500, seed=2)
exact_samples = sample_exact_posterior(sim, x[0], 500, np.random.default_rng(3))
print(c2st(exact_samples, npe_samples, seed=4))
```

## Notes

- Every stochastic API takes an explicit seed; configs/results record resolved seeds/config/versions.
- Grid references are density/cell-probability objects; use discrete KL, not C2ST against lattice samples.
- The API is not yet stable (`0.1.0`).

## Citing

Concept DOI (all versions): [10.5281/zenodo.25440893](https://doi.org/10.5281/zenodo.25440893). See `CITATION.cff`.

## References and acknowledgements

The optional NPE wrapper uses sbi (Apache-2.0) as a dependency; sbi is not bundled or modified. The study used sbi 0.28.0. If you use sbi, please also cite the sbi paper(s) and the algorithm papers it asks for.

1. Boelts, Deistler, Gloeckler, Álvaro Tejero-Cantero, Lueckmann, Moss, Steinbach, Moreau, Muratore, Linhart, Durkan, Vetter, Miller, Herold, Ziaeemehr, Pals, Gruner, Bischoff, Krouglova, Gao, Lappalainen, Bálint Mucsányi, Pei, Schulz, Stefanidi, Rodrigues, Cornelius Schröder, Abu Zaid, Beck, Kapoor, Greenberg, Pedro J. Gonçalves, Macke. “sbi reloaded: a toolkit for simulation-based inference workflows”. Journal of Open Source Software, 2025, volume 10, issue 108, article 7754. DOI [10.21105/joss.07754](https://doi.org/10.21105/joss.07754). URL https://doi.org/10.21105/joss.07754
2. Tejero-Cantero, Boelts, Deistler, Lueckmann, Durkan, Goncalves, Greenberg, Macke. “sbi: A toolkit for simulation-based inference”. Journal of Open Source Software, 2020, volume 5, issue 52, article 2505. DOI [10.21105/joss.02505](https://doi.org/10.21105/joss.02505).
3. Papamakarios, G. and Murray, I. “Fast epsilon-free Inference of Simulation Models with Bayesian Conditional Density Estimation”. NeurIPS 2016. UNVERIFIED for pages/URL.
4. Papamakarios, G., Pavlakou, T., Murray, I. “Masked Autoregressive Flow for Density Estimation”. NeurIPS 2017. arXiv:1705.07057. UNVERIFIED.
5. Lopez-Paz, D. and Oquab, M. “Revisiting Classifier Two-Sample Tests”. ICLR 2017. arXiv:1610.06545. UNVERIFIED.
6. Deistler, Boelts, Steinbach, Moss, Moreau, Gloeckler, et al. “Simulation-based inference: A practical guide”. arXiv:2508.12939, 2025.

The machine-readable source of truth for these references is the repository-level `CITATION.cff`.

## License

MIT. See [LICENSE](https://github.com/kaleishita15/sbi-galaxy-sed-toy/blob/main/posteriorcheck/LICENSE).
