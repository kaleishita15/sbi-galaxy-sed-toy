"""Export simulator constants and exact-posterior test vectors from the library.

Never retypes constants: everything is imported from posteriorcheck. The output
is consumed by the browser widget and by the Vitest comparison tests.
Run from the repo root: python3 site/scripts/export_library.py
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "posteriorcheck" / "src"))

from posteriorcheck.diagnostics.information import closed_form_mi_linear_gaussian  # noqa: E402
from posteriorcheck.reference.exact_gaussian import exact_posterior  # noqa: E402
from posteriorcheck.simulators.linear_gaussian import (  # noqa: E402
    A_FULL,
    B_FULL,
    BAND_NAMES,
    MU_PRIOR,
    NOISE_STD_FULL,
    PARAM_NAMES,
    SIGMA_PRIOR,
    LinearGaussianSED,
)

OUT = ROOT / "site" / "src" / "data" / "generated"
NOISE_SCALES = (0.5, 1.0, 2.0)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    constants = {
        "param_names": list(PARAM_NAMES),
        "band_names": list(BAND_NAMES),
        "A": A_FULL.tolist(),
        "b": B_FULL.tolist(),
        "mu_prior": MU_PRIOR.tolist(),
        "sigma_prior": np.diag(SIGMA_PRIOR).tolist(),
        "noise_std": NOISE_STD_FULL.tolist(),
        "observation_rule": "x = A mu_prior + b + noise_std (one-sigma offset, derived from constants)",
        "source": "posteriorcheck/src/posteriorcheck/simulators/linear_gaussian.py",
    }
    (OUT / "model-constants.json").write_text(json.dumps(constants, indent=2) + "\n")

    vectors = []
    for k in range(1, len(BAND_NAMES) + 1):
        base_std = NOISE_STD_FULL[:k]
        for scale in NOISE_SCALES:
            sim = LinearGaussianSED(band_subset=k)
            sim.noise_std = base_std * scale
            sim.Sigma_n = np.diag(sim.noise_std**2)
            x_obs = sim.A @ sim.prior_mean + sim.b + sim.noise_std
            m_post, S_post = exact_posterior(sim, x_obs)
            vectors.append(
                {
                    "k": k,
                    "noise_scale": scale,
                    "x_obs": x_obs.tolist(),
                    "m_post": m_post.tolist(),
                    "S_post": S_post.tolist(),
                    "mi_nats": float(closed_form_mi_linear_gaussian(sim)),
                }
            )
    payload = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "source": "posteriorcheck (exact_posterior + closed_form_mi_by_band_count)",
        "tolerance": 1e-9,
        "vectors": vectors,
    }
    target = OUT / "exact-vectors.json"
    target.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"wrote {OUT / 'model-constants.json'} and {target} ({len(vectors)} vectors)")


if __name__ == "__main__":
    main()
