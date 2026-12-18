# sbi_sed_toy

**Exploratory preparatory study in toy models. Not a research result.**

How close is a neural posterior estimator (NPE) to the exact posterior in a toy galaxy SED model, and where does it fail?

## Headline results

- In the toy **linear-Gaussian** model, NPE matches the exact posterior: C2ST mean **0.514** at 10⁶ simulations; 95% of held-out observations are below 0.55.
- Calibration is close to nominal: 68% / 95% coverage **0.684 / 0.957**; information agrees with the closed form to **0.7%**, reported in **nats**.
- Noise misspecification breaks calibration: with 2× underestimated noise, 68% coverage falls to **0.433**, versus **0.710** for matched noise.
- The **nonlinear** NPE is calibrated against the simulator's true θ (**0.686 / 0.948**), but its density comparison with the grid reference remains unresolved (KL ≈ **0.24 nats**, stable across resolutions).

![Coverage under noise misspecification](figures/phase4_misspec_npe_coverage.png)

## Reproduce

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
./run_all.sh
```

- Full run: roughly **45–60 minutes** on one CPU core. No GPU is needed. The 10⁶-simulation Phase 2 run is the slow part.
- Quick check: `./run_all.sh --quick` uses 10⁴ / 10⁵ budgets and writes `*_quick` outputs, usually **5–8 minutes**.
- All seeds are fixed in the scripts. Results and figures are written to `results/` and `figures/`.

Status: Phases 1–3 are **Success**. Phase 4 is **Success for NPE calibration and misspecification degradation**, with the nonlinear grid-density comparison explicitly unresolved.

## Limitations and what this does not claim

- This is an exploratory toy study, not a scientific result about real galaxies.
- The linear model has a built-in dust–age degeneracy; that is a deliberate test feature, not an astrophysical finding.
- The Gaussian-entropy information estimate agrees with the closed form partly because the true posterior is Gaussian. It checks the network's posterior covariance; it is not evidence that the estimator works on non-Gaussian posteriors. The kNN entropy estimator failed here (negative estimated information) and is reported only as a known limitation of that estimator in this setting.
- Do not claim agreement between the nonlinear NPE and a nonlinear ground-truth posterior. The grid-density comparison is still unresolved.
- The early Phase 4 C2ST/coverage numbers are excluded because they were reference-sampler artefacts, not measurements.

## Details by phase

### Phase 1 — toy forward model and exact posterior

`x = Aθ + b + ε`, with θ = (log stellar mass, dust A_V, age) and five bands `(u, g, r, i, z)`. The dust and age columns of `A` are nearly collinear.

- `A` condition number: **147.17**
- dust–age column correlation: **0.999268**
- whitened residual mean / variance over 10⁵ draws: **−0.000844 / 1.000938**

Outputs: `results/phase1_validation.json`, `figures/phase1_posterior_example.png`.

### Phase 2 — NPE vs analytic posterior

| Simulations | C2ST mean | C2ST median | C2ST < 0.55 | Mean posterior L2 error |
|---:|---:|---:|---:|---:|
| 10⁴ | 0.587 | 0.572 | 29% | 0.241 |
| 10⁵ | 0.530 | 0.522 | 80% | 0.028 |
| 10⁶ | 0.514 | 0.513 | 95% | 0.030 |

Most residual error is orthogonal to the dust–age degenerate direction, not along it. MC KL was unavailable; the reported KL values are Gaussian-approximation diagnostics only.

Outputs: `results/phase2_summary.json`, `figures/phase2_metrics_vs_sims.png`, `figures/phase2_c2st_distribution.png`.

### Phase 3 — calibration and information

- Exact posterior coverage: 68% = **0.670**, 95% = **0.950**
- NPE coverage: 68% = **0.684**, 95% = **0.957**
- SBC rank means are approximately 0.5.

Closed-form information by band count (nats): **2.623, 4.882, 5.768, 6.311, 6.648**. The Gaussian-entropy estimate from NPE is **6.601 nats**, a **0.7%** relative error. The units are nats throughout; kNN entropy is a diagnostic only here.

Outputs: `results/phase3_summary.json`, `figures/phase3_info_vs_bands.png`, `figures/phase3_coverage.png`, `figures/phase3_sbc_ranks.png`.

### Phase 4 — nonlinear model, reference audit and misspecification

The first nonlinear grid comparison gave C2ST ≈ 1.0 and near-100% coverage. The audit showed the reference sampler, not the NPE, was responsible:

- grid probabilities sum to **1.0**;
- on the Phase 1 model, grid coverage is **0.682 / 0.951**;
- C2ST against the exact posterior is **0.981** for lattice samples and **0.891** for jittered samples, even though the density is right;
- independent NPE-only SBC on the nonlinear simulator gives **0.686 / 0.948** against true θ.

C2ST against grid samples was therefore dropped. Density-based KL was validated on Phase 1, where quadrature gives ≈ 0 at both 31³ and 51³. For the nonlinear model:

| Grid | KL(grid ‖ NPE), nats |
|---:|---:|
| 31³ | 0.240 |
| 51³ | 0.240 |

It is stable but not zero, so it is reported as unresolved rather than as ground-truth agreement.

Noise misspecification was then measured with NPE-only coverage (no grid):

| Test noise | 68% coverage | 95% coverage |
|---|---:|---:|
| matched Gaussian | 0.710 | 0.948 |
| Student-t, ν=3 | 0.778 | 0.968 |
| Gaussian noise 2× too large | 0.433 | 0.756 |

The matched case passes the sanity bar. Heavy-tailed noise is conservative; underestimated noise produces clear under-coverage.

Outputs: `results/phase4_reference_audit.json`, `results/phase4_refined_summary.json`, `figures/phase4_grid_jitter_check.png`, `figures/phase4_npe_only_sbc.png`, `figures/phase4_density_kl.png`, `figures/phase4_misspec_npe_coverage.png`.

## Repository layout

```text
sbi_sed_toy/
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
├── run_all.sh
├── src/model.py
├── scripts/
│   ├── phase1_check.py
│   ├── phase1_plot.py
│   ├── phase2_train_eval.py
│   ├── phase3_calibration_info.py
│   ├── phase4_reference_audit.py
│   └── phase4_density_and_misspec.py
├── results/        # small summary JSONs only
└── figures/        # plots referenced above
```

Trained checkpoints, large simulation arrays, `phase2_detailed.json`, virtual environments, caches and superseded early diagnostics are excluded via `.gitignore`.
