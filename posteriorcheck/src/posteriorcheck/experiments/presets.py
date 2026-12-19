"""Quick/full presets mirroring run_all.sh and the SBI_SED_QUICK flag.

Every number here is copied from an existing script (phase1_check.py,
phase2_train_eval.py, phase3_calibration_info.py, phase4_reference_audit.py,
phase4_density_and_misspec.py). Nothing is invented. Returned dicts are plain
JSON-serializable data.
"""

from __future__ import annotations

from typing import Literal


def preset_configs(mode: Literal["quick", "full"] = "full") -> dict:
    """Return all budgets/seeds for `mode` (quick = SBI_SED_QUICK=1)."""
    if mode not in ("quick", "full"):
        raise ValueError("mode must be 'quick' or 'full'")
    q = mode == "quick"
    return {
        "mode": mode,
        "phase1": {
            "n_draws": 20_000 if q else 100_000,
            "seed": 42,
            "n_subset": 500 if q else 2000,
        },
        "phase2": {
            "sim_sizes": [10_000, 100_000] if q else [10_000, 100_000, 1_000_000],
            "n_test": 50 if q else 100,
            "n_post": 1000 if q else 2000,
            "theta_test_seed": 999,
            "x_test_seed": 1000,
            "eval_rng_seed": 123,
            "train_theta_seed_offset": 2000,
            "train_x_seed_offset": 3000,
        },
        "phase3": {
            "n_sbc_exact": 500 if q else 5000,
            "n_post_exact": 500 if q else 2000,
            "rng_seed": 2026,
            "n_train": 20_000 if q else 100_000,
            "train_theta_seed_offset": 2000,
            "train_x_seed_offset": 3000,
            "n_eval": 50 if q else 200,
            "eval_theta_seed": 5555,
            "eval_x_seed": 5556,
            "n_post": 500 if q else 2000,
            "n_sbc_npe": 200 if q else 1000,
            "sbc_theta_seed": 7777,
            "sbc_x_seed": 7778,
        },
        "phase4_audit": {
            "n_grid_test": 10 if q else 50,
            "n_grid_samples": 500 if q else 1500,
            "rng_seed": 31415,
            "lin_theta_seed": 1234,
            "lin_x_seed": 1235,
            "n_cov_lin": 100 if q else 500,
            "cov_theta_seed": 2345,
            "cov_x_seed": 2346,
            "n_train": 20_000 if q else 100_000,
            "train_shared_seed": 101,
            "n_sbc_nl": 200 if q else 1000,
            "n_post": 500 if q else 1000,
            "sbc_theta_seed": 404,
            "sbc_x_seed": 405,
        },
        "phase4_refined": {
            "n_val": 5 if q else 20,
            "grid_sizes": [21, 31] if q else [31, 51],
            "val_theta_seed": 900,
            "val_x_seed": 901,
            "n_train": 20_000 if q else 100_000,
            "train_shared_seed": 101,
            "n_kl": 5 if q else 20,
            "n_post_kl": 500 if q else 2000,
            "kl_theta_seed": 202,
            "kl_x_seed": 203,
            "n_test": 100 if q else 500,
            "n_post": 500 if q else 1000,
            "test_theta_seed": 404,
        },
    }
