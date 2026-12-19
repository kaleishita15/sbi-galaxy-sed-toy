# NOTES — posteriorcheck build record

## Goal and boundaries

Build `posteriorcheck/`, a reusable library extracted from this repo. No edits to
the existing `src/`, `scripts/`, `results/`, `figures/`, `run_all.sh` or `README.md`.
No web/API/database code, no plotting in core, no global state.

## Source-file → module mapping

| Existing source | New module |
| --- | --- |
| `src/model.py` (`get_model`, priors, noise) | `simulators/linear_gaussian.py` |
| `src/model.py` (nonlinear flux/log-flux, `SIGMA_LOG`, `EXTINCTION_KB`) | `simulators/nonlinear_sed.py` |
| `src/model.py` (`Simulator`-like prior/simulate interface) | `simulators/base.py` |
| `src/model.py` (`analytic_posterior`) | `reference/exact_gaussian.py` |
| `scripts/phase1_check.py` | `diagnostics/whitened.py`, `experiments/presets.py` |
| `scripts/phase2_train_eval.py` | `inference/npe.py`, `diagnostics/c2st.py`, `diagnostics/compare.py` |
| `scripts/phase3_calibration_info.py` | `diagnostics/coverage.py`, `diagnostics/sbc.py`, `diagnostics/information.py` |
| `scripts/phase4_reference_audit.py` | `reference/grid.py` docs (audit lesson), slow regression for `nonlinear_npe_sbc_truth` |
| `scripts/phase4_density_and_misspec.py` | `reference/grid.py`, `experiments/misspecification.py`, slow KL/misspec regressions |
| `run_all.sh` (`SBI_SED_QUICK`) | `experiments/presets.py` (quick/full budgets and seeds) |

All constants are copied verbatim from `src/model.py`; no constant was invented.
Seeds and budgets are copied from the phase scripts and recorded in `presets.py`.

## Canonical conventions

- Nonlinear simulator: noise in log-flux space (`sigma_log`, dex); Gaussian or
  standardized Student-t(ν=3). `scripts/phase4_break_toy.py` used a superseded
  flux-then-log convention and is intentionally **not ported**.
- "Underestimated noise": train/assume `noise_scale=1.0`, test at `2.0`.
- Two distinct coverage experiments (different test sets/seeds/purposes):
  `nonlinear_npe_sbc_truth` (0.686/0.948) and
  `misspecification_matched_gaussian` (0.710/0.948).
- Grid is density-only: normalized cell probabilities and discrete KL. C2ST
  against lattice/jittered grid samples is deliberately unsupported (audit:
  lattice 0.981, jitter 0.891 on a known linear-Gaussian posterior).
- Information in nats. Gaussian-entropy agreement partly reflects the Gaussian
  true posterior; kNN entropy is reproduced for fidelity but flagged unreliable
  (Phase 3 produced a negative value).
- Nonlinear KL ≈ 0.24 nats is reported as **unresolved**, not agreement.

## Verification performed

- Fast tier: 19 tests, ~5 s. Includes differential checks (identical seeds,
  tight tolerance) against `src/model.py` for A, b, priors, simulated data,
  `S_post`, `m_post`, nonlinear log-densities, and band subsets; deterministic
  reproduction of Phase 1 whitened stats (`-0.000844`, `1.000938`) and Phase 3
  exact coverage (`0.66993`, `0.94967`); MI-by-band; grid KL validation;
  C2ST/SBC sanity; Pydantic JSON round-trip; seed determinism.
- Slow tier (opt-in): tiny NPE smoke, Phase 2 10k C2ST, Phase 3 NPE coverage,
  nonlinear NPE-only SBC, misspecification cases, nonlinear density KL.
  Nonlinear suite reproduced: SBC 0.7030/0.9520 (expected 0.6860/0.9483),
  matched 0.7233/0.9447 (expected 0.7100/0.9480), Student-t 0.7747/0.9693
  (expected 0.7780/0.9680), 2x 0.4360/0.7473 (expected 0.4327/0.7560),
  density KL 0.342 nats (expected ~0.240) at 31^3/51^3 — all within the
  pre-declared statistical tolerances; KL drift is reported, not hidden.
- Full tier (opt-in): 100k C2ST 0.5296 (expected 0.5304; train 154.0 s, total
  205.6 s) and 1M C2ST 0.5192 (expected 0.5143; train 1372.1 s, total 1424.5 s);
  combined suite wall 1630.4 s.
- Report-only 10-seed KL study at 1e5 sims (31^3 grid; seed 101..110, fixed data
  seed 101): mean 0.2591, std 0.0408, min 0.2197, max 0.3419 nats; per-seed
  [0.3419, 0.3199, 0.2613, 0.2256, 0.2266, 0.2763, 0.2197, 0.2294, 0.2654,
  0.2250]; wall 1660.0 s. No value asserted, no tolerance changed. The 1e6
  variant was NOT run (10 x ~23 min training exceeds the session budget); it is
  available via `run_kl_seed_study(n_sim=1_000_000, seeds=[...])`.
- `pip install -e posteriorcheck --no-build-isolation --no-deps` succeeded;
  documented quickstart ran end-to-end.
- Seeds are explicit config fields with repo-derived defaults (torch 123;
  data `2000+n_sim` / `3000+n_sim` or shared 101) and appear in every result;
  BLAS is logged via `threadpoolctl` with a numpy-build-config fallback
  (`accelerate:unknown` on this macOS machine); dev extra pins
  `pytest>=8`, `threadpoolctl>=3`.
- `.github/workflows/fast-tests.yml` runs the fast tier on Python 3.11 and 3.12.
- Website outputs (new files only; existing `results/*.json` untouched):
  `results/seed_variance_kl.json` (completed 10-seed study; per-seed values reused
  from the run log at 4 dp, summary at full precision), `results/kl_vs_nsim.json`
  (KL and NPE-vs-truth SBC coverage at 1e4/1e5/1e6 with wall times), and
  `results/full_regression.json` (expected-vs-reproduced rows with tolerances and
  wall times). Generated by `python -m posteriorcheck.experiments.kl_vs_nsim`.
  All three carry seed(s), config, library versions and a UTC timestamp; no
  KL/coverage value is asserted and no tolerance is changed.

## Stale-number finding (left untouched, per instruction)

- `README.md` line 17 and line 97 mention the superseded value **7.78 nats**
  explicitly as superseded context. No code/test uses it.
- The value **0.417** was searched across README, `results/*.json`, `scripts/*.py`
  and `src/*.py` and was **not found**.

## Known limitations / open questions

1. NPE results are stochastic: the source scripts set no explicit torch seed, so
   the library seeds torch with a documented, traceable value (123 for linear,
   101 for nonlinear). Exact per-run equality with the old JSONs is not expected;
   statistical tolerances are used and derived in test comments.
2. Recommended change to the existing repo `README.md` (NOT made here): state
   explicitly that all experiment seeds are now fixed/recorded in the
   `posteriorcheck` configs/results, rather than implying they are set ad hoc in
   scripts only. The study README was left untouched per instruction.
3. The 1M-sim full test is CPU-heavy and not part of normal CI.
4. `pip` cannot reach PyPI in this environment; pytest and build isolation were
   worked around locally (copied pytest from another Python 3.14 env; installed
   with `--no-build-isolation --no-deps`). In a normal environment the plain
   commands in README work.
