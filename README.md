# sbi-galaxy-sed-toy

> Exploratory preparatory study in toy models. Not a research result.

Results site: https://kaleishita15.github.io/sbi-galaxy-sed-toy/ · Library: [`posteriorcheck/`](posteriorcheck/)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25440893.svg)](https://doi.org/10.5281/zenodo.25440893)

How close is a neural posterior estimator (NPE) to the exact posterior in a toy galaxy-SED model, and where does it fail?

![Key figure: NPE-only coverage under noise misspecification](figures/phase4_misspec_npe_coverage.png)

The earlier `phase4_noise_degradation.png` was excluded: it came from the reference-sampler artifact described in the audit.

## Headline results

- **Matches the exact posterior (linear-Gaussian toy model):** C2ST **0.514** at 10⁶ simulations (**0.530** at 10⁵).
- **Calibrated:** 68% / 95% coverage **0.684 / 0.957**; SBC ranks centred near 0.5.
- **Information content:** NPE-estimated mutual information within **0.7%** of the closed form (nats).
- **Noise misspecification:** 2× underestimated noise drops 68% coverage to **0.433**, versus **0.710** for matched noise.
- **Not resolved:** on the nonlinear model, NPE is calibrated against true parameters (**0.686 / 0.948**), but its density disagrees with the grid reference. In the original run (10⁵ training simulations; a single training run, data seed 101, PyTorch not seeded) KL(grid ‖ NPE) was **0.24 nats**; in library re-runs it falls with training budget (mean 1.28 → 0.31 → 0.15 nats at 10⁴ / 10⁵ / 10⁶ simulations, 3 / 3 / 2 seeds) and varies across training seeds at 10⁵ (10 seeds: mean 0.26, std 0.04, range 0.22–0.34). Whether it reaches zero is untested, and the grid reference has only been validated on the linear model. The previously reported 7.78 nats came from an inconsistent early implementation and is superseded.

## Scope and what this does not claim

This is an exploratory toy-model study, not research on real galaxies and not peer reviewed. No real photometry is used anywhere. The age–dust degeneracy is a deliberate test feature of the linear model. I do **not** claim agreement between the nonlinear NPE and a nonlinear ground-truth posterior; the grid-density comparison is unresolved.

## Model

- Parameters: log stellar mass, dust `A_V`, age.
- Bands: `u, g, r, i, z`.
- Linear-Gaussian: `x = Aθ + b + ε`, with a deliberate age–dust degeneracy (column correlation **0.999268**, condition number **147.17**).
- Nonlinear: `flux = 10**logM × base(age) × 10**(-0.4 k_b A_V)`, observed as `x = log10(flux / 1e9)`; `k_b = [4.8, 3.6, 2.8, 2.0, 1.4]`.
- Noise level: linear per-band `σ = [0.05, 0.04, 0.04, 0.05, 0.06]`, giving approximate S/N **175 / 164 / 118 / 52 / 15** at the prior-mean flux. Nonlinear noise is Gaussian in log flux with `σ_log = [0.00695, 0.00608, 0.00521, 0.00521, 0.00608]` dex, about **1.2–1.6%** flux error (S/N ≈ 60–80).
- Priors: `θ ~ N([10, 1, 5], diag(0.5², 0.6², 1.5²))` for both models; the final scripts use an untruncated Gaussian age prior.

## Methods

- Exact posterior: `S_post = (S0⁻¹ + Aᵀ Sn⁻¹ A)⁻¹`, `m_post = S_post (S0⁻¹ μ0 + Aᵀ Sn⁻¹ (x − b))`.
- NPE: `sbi` 0.28.0 with a masked autoregressive flow (`MAFConfig`), trained on 10⁴, 10⁵ and 10⁶ simulations; the prior passed to `sbi` matches the simulator prior. Data and simulation seeds are fixed in the scripts (e.g. 42, 123, 2026, 101); the original scripts did not seed PyTorch, so NPE training is not bit-for-bit reproducible.
- Metrics: C2ST, posterior mean/width errors, Gaussian-approximation KL for Phase 2, discrete quadrature KL for Phase 4, coverage, SBC ranks, and mutual information in **nats**.

## Results by phase

### Phase 1: Exact posterior validation

| Check | Result |
|---|---:|
| Whitened residual mean (all bands) | −0.000844 |
| Whitened residual variance (all bands) | 1.000938 |
| Per-band whitened mean range | −0.00403 to 0.00476 |
| Per-band whitened variance range | 0.99305 to 1.00890 |
| Posterior-space z mean | [−0.006, −0.038, 0.037] |
| Posterior-space z variance | [1.029, 1.002, 0.996] |
| Correct posterior marginal coverage (68 / 95) | 0.680 / 0.948 |
| Perturbed posterior marginal coverage (68 / 95) | **0.544 / 0.874** |

The sensitivity test shifted the posterior mean by `[0, 0.5, 0.5]` in dust and age, about one posterior standard deviation along the degenerate direction. Coverage visibly fails, confirming the check is sensitive to posterior misspecification.

Outputs: `results/phase1_validation.json`, `figures/phase1_posterior_example.png`.

### Phase 2: NPE vs exact posterior

| Sims | C2ST mean | C2ST median | C2ST < 0.55 | Mean L2 error | KL (Gaussian approx.) |
|---:|---:|---:|---:|---:|---:|
| 10⁴ | 0.587 | 0.572 | 29% | 0.241 | 0.177 |
| 10⁵ | 0.530 | 0.522 | 80% | 0.028 | 0.046 |
| 10⁶ | 0.514 | 0.513 | 95% | 0.030 | 0.022 |

Most residual error is orthogonal to the dust–age degenerate direction, not along it. Monte-Carlo KL was unavailable; the KL column is a Gaussian approximation only.

### Phase 3: Calibration and information

![Information vs bands](figures/phase3_info_vs_bands.png)

- Exact posterior coverage: 68% = **0.670**, 95% = **0.950**.
- NPE coverage: 68% = **0.684**, 95% = **0.957**.
- SBC rank means are approximately 0.5.
- Closed-form information by band count (nats): **2.623, 4.882, 5.768, 6.311, 6.648**.
- Gaussian-entropy estimate: **6.601 nats**, relative error **0.7%**.

The Gaussian-entropy agreement partly reflects the Gaussian true posterior: it checks the network's covariance, not general entropy estimation. The kNN estimator failed badly here (−8.399 nats estimated information), a known limitation of that estimator under correlated samples, dimension and scaling.

Outputs: `results/phase3_summary.json`, `figures/phase3_info_vs_bands.png`, `figures/phase3_coverage.png`, `figures/phase3_sbc_ranks.png`.

### Phase 4: Nonlinear model and misspecification

| Test noise | 68% coverage | 95% coverage |
|---|---:|---:|
| matched Gaussian | 0.710 | 0.948 |
| Student-t, ν=3 | 0.778 | 0.968 |
| Gaussian noise 2× too large | 0.433 | 0.756 |

Student-t noise was standardized by dividing by `sqrt(3)` so it has unit variance, then scaled by the same `σ_log` as the matched Gaussian case. Heavy tails make coverage conservative; underestimated noise produces clear under-coverage. Independent NPE-only SBC on the nonlinear simulator against true θ gives **0.686 / 0.948**.

Outputs: `results/phase4_reference_audit.json`, `results/phase4_refined_summary.json`, `figures/phase4_npe_only_sbc.png`, `figures/phase4_misspec_npe_coverage.png`.

## Audit: what went wrong and how I found it

The first nonlinear grid comparison gave C2ST ≈ 1.0 and coverage ≈ 100%. That was a reference-sampler artifact, not a model failure. On the Phase 1 model, where the exact posterior is known, the grid density was correct (probabilities summed to 1.0; coverage 0.682 / 0.951), but samples were trivially separable: C2ST **0.981** for lattice cell centres and **0.891** even after cell jittering.

I therefore stopped using C2ST against grid samples. The replacement was density-based discrete KL over grid cell probabilities, validated to be ≈ 0 on Phase 1 at 31³ and 51³. On the nonlinear model, KL(grid ‖ NPE) is **0.240 / 0.240 nats** at 31³ / 51³. It is stable but not zero, so it is reported as unresolved rather than as ground-truth agreement. The earlier 7.78 nats value used an inconsistent simulator/quadrature version and is not used.

The original 0.240 came from a single training run at 10⁵ simulations. In library re-runs (`results/kl_vs_nsim.json`, `results/seed_variance_kl.json`) the nonlinear KL depends on training budget and seed. Standard deviations are across seeds (population, ddof = 0).

| Sims | Seeds | KL(grid ‖ NPE), mean ± std (nats) | Marginal coverage 68% / 95% (mean) |
|---|---|---|---|
| 10⁴ | 3 | 1.285 ± 0.073 | 0.703 / 0.961 |
| 10⁵ | 3 | 0.308 ± 0.034 | 0.700 / 0.949 |
| 10⁶ | 2 | 0.151 ± 0.017 | 0.706 / 0.953 |

At 10⁵, ten training seeds give a mean of 0.259 (std 0.041, range 0.220–0.342). Marginal coverage stayed near nominal at every budget, including where KL was largest; this is an observation about this toy setup, not a general claim.

Outputs: `figures/phase4_grid_jitter_check.png`, `figures/phase4_density_kl.png`.

## Limitations

- Toy models only; no real photometry.
- Nonlinear NPE-vs-grid KL (**0.240 nats** in the original run) is unresolved; in library re-runs it falls with training budget, but whether it reaches zero is untested. Possible causes include a grid centred on the NPE posterior rather than the true posterior, flow-density leakage outside the prior support, a narrow degenerate direction that is hard to resolve, and finite grid resolution. A long MCMC/dynesty reference is the natural next check.
- Gaussian-entropy agreement is model-specific; kNN entropy failed in this setting.
- Early Phase 4 C2ST/coverage values were reference artifacts and are excluded.
- Not peer reviewed.

## Reproduce

```bash
pip install -r requirements.txt
bash run_all.sh          # full run: CPU-only, roughly 45–60 minutes
bash run_all.sh --quick  # reduced run for a quick check, roughly 5–8 minutes
```

Data and simulation seeds are fixed; the `posteriorcheck` library also sets and records every training seed. NPE-dependent numbers reproduce within sampling tolerance, not exactly. Outputs go to `results/` and `figures/`. The quick run writes `*_quick` files and does not overwrite the headline results.

## Repository layout

```text
sbi_sed_toy/
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
├── run_all.sh
├── src/model.py                 # linear and nonlinear simulators
├── scripts/                     # phase scripts, audit and density-KL checks
├── results/                     # small summary JSONs only
└── figures/                     # plots referenced above
```

## References and acknowledgements

The optional NPE wrapper uses sbi (Apache-2.0) as a dependency; sbi is not bundled or modified. The study used sbi 0.28.0. If you use sbi, please also cite the sbi paper(s) and the algorithm papers it asks for.

1. Boelts, Deistler, Gloeckler, Tejero-Cantero, Lueckmann, Moss, Steinbach, Moreau, Muratore, Linhart, Durkan, Vetter, Miller, Herold, Ziaeemehr, Pals, Gruner, Bischoff, Krouglova, Gao, Lappalainen, Mucsányi, Pei, Schulz, Stefanidi, Rodrigues, Schröder, Abu Zaid, Beck, Kapoor, Greenberg, Gonçalves, Macke. “sbi reloaded: a toolkit for simulation-based inference workflows”. Journal of Open Source Software, 2025, volume 10, issue 108, article 7754. DOI [10.21105/joss.07754](https://doi.org/10.21105/joss.07754).
2. Tejero-Cantero, Boelts, Deistler, Lueckmann, Durkan, Goncalves, Greenberg, Macke. “sbi: A toolkit for simulation-based inference”. Journal of Open Source Software, 2020, volume 5, issue 52, article 2505. DOI [10.21105/joss.02505](https://doi.org/10.21105/joss.02505).
3. Papamakarios, G. and Murray, I. “Fast epsilon-free Inference of Simulation Models with Bayesian Conditional Density Estimation”. NeurIPS 2016. arXiv:1605.06376.
4. Papamakarios, G., Pavlakou, T., Murray, I. “Masked Autoregressive Flow for Density Estimation”. arXiv:1705.07057, 2017.
5. Lopez-Paz, D. and Oquab, M. “Revisiting Classifier Two-Sample Tests”. arXiv:1610.06545, 2016.
6. Deistler, Boelts, Steinbach, Moss, Moreau, Gloeckler, et al. “Simulation-based inference: A practical guide”. arXiv:2508.12939, 2025.

Background:

- Cranmer, Brehmer & Louppe (2020), *The frontier of simulation-based inference*, PNAS 117, 30055–30062.
- Conroy (2013), *Modeling the Panchromatic Spectral Energy Distributions of Galaxies*, ARA&A 51, 393.

The machine-readable source of truth for these references is `CITATION.cff`.

## Author and license

Ishita Kale · MIT License (see `LICENSE`).
