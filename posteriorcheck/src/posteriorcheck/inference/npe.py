"""NPE training/inference wrapper — the single torch/numpy boundary.

All tensor conversion and torch RNG handling lives in this module so diagnostics
and simulators stay pure numpy. Seeds are explicit on every stochastic call.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import numpy as np

from ..config import NPETrainConfig, library_versions
from ..simulators.base import Simulator


@dataclass(frozen=True)
class NPETrainResult:
    """Opaque trained posterior plus a fully serializable record."""

    posterior: Any
    record: dict[str, Any]


def _require_npe_extra():
    try:
        import torch  # noqa: F401

        import sbi  # noqa: F401
    except ModuleNotFoundError as e:
        missing = e.name or "a required package"
        raise ImportError(
            f"posteriorcheck NPE functionality requires optional dependency {missing!r}. "
            "Install with: pip install 'posteriorcheck[npe]'"
        ) from e


def build_sbi_prior(prior_mean: np.ndarray, prior_cov: np.ndarray):
    """Build the sbi prior from numpy moments.

    This is the ONLY place in the library where simulation moments cross into
    torch. It reproduces scripts/phase2_train_eval.py and phase3/phase4 exactly:
        sbi_utils.process_prior(
            MultivariateNormal(loc=torch.tensor(mu, float32),
                               covariance_matrix=torch.tensor(cov, float32))
        )[0]
    """
    _require_npe_extra()
    import torch
    from torch.distributions import MultivariateNormal

    from sbi import utils as sbi_utils

    return sbi_utils.process_prior(
        MultivariateNormal(
            loc=torch.tensor(np.asarray(prior_mean), dtype=torch.float32),
            covariance_matrix=torch.tensor(np.asarray(prior_cov), dtype=torch.float32),
        )
    )[0]


def simulate_training_data(
    sim: Simulator, config: NPETrainConfig
) -> tuple[np.ndarray, np.ndarray]:
    """Generate (theta, x) using the repo's exact seed conventions.

    - (theta_seed, x_seed): two independent generators, as in Phase 2/3.
    - shared_data_seed: one generator used for theta then x, as in Phase 4.
    """
    if config.shared_data_seed is not None:
        rng = np.random.default_rng(config.shared_data_seed)
        theta = sim.sample_prior(config.n_sim, rng=rng)
        x = sim.simulate(
            theta,
            rng=rng,
            noise_kind=config.noise_kind,
            noise_scale=config.noise_scale,
        )
        return theta, x
    if config.theta_seed is None or config.x_seed is None:
        raise ValueError("set (theta_seed,x_seed) or shared_data_seed")
    theta = sim.sample_prior(config.n_sim, rng=np.random.default_rng(config.theta_seed))
    x = sim.simulate(
        theta,
        rng=np.random.default_rng(config.x_seed),
        noise_kind=config.noise_kind,
        noise_scale=config.noise_scale,
    )
    return theta, x


def train_npe(
    sim: Simulator,
    config: NPETrainConfig,
    theta: np.ndarray | None = None,
    x: np.ndarray | None = None,
) -> NPETrainResult:
    """Train an sbi NPE posterior and return it with a JSON-serializable record.

    `config.seed` controls torch/numpy global-seeding for reproducibility of the
    training run. Data are generated from the config's explicit data seeds unless
    arrays are supplied.
    """
    import torch
    from sbi.inference import NPE
    from sbi.neural_nets import MAFConfig

    if (theta is None) != (x is None):
        raise ValueError("pass theta and x together, or neither")
    if theta is None:
        theta, x = simulate_training_data(sim, config)

    # Seed RNGs for this call only, then restore their prior state. No global
    # state is relied on or leaked; every later stochastic API takes its own seed.
    torch_state = torch.get_rng_state()
    numpy_state = np.random.get_state()
    torch.manual_seed(config.seed)
    np.random.seed(config.seed % (2**32))
    try:
        t0 = time.time()
        inference = NPE(
            prior=build_sbi_prior(sim.prior_mean, sim.prior_cov),
            density_estimator=MAFConfig(),
        )
        density_estimator = inference.append_simulations(
            torch.tensor(np.asarray(theta), dtype=torch.float32),
            torch.tensor(np.asarray(x), dtype=torch.float32),
        ).train(show_train_summary=config.show_train_summary)
        posterior = inference.build_posterior(density_estimator)
        train_time = time.time() - t0
    finally:
        torch.set_rng_state(torch_state)
        np.random.set_state(numpy_state)

    record = {
        "name": "npe_train",
        "config": config.model_dump(mode="json"),
        "metrics": {
            "n_sim": config.n_sim,
            "train_time_sec": train_time,
            "obs_dim": sim.obs_dim,
            "param_dim": sim.param_dim,
        },
        "seed": config.seed,
        "versions": library_versions(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    return NPETrainResult(posterior=posterior, record=record)


def sample_npe(
    posterior, x_obs: np.ndarray, n: int, seed: int
) -> np.ndarray:
    """Draw `n` posterior samples for one observation with an explicit seed."""
    import torch

    # sbi's sampler uses torch RNG; seed it for this call only and restore after.
    state = torch.get_rng_state()
    torch.manual_seed(seed)
    try:
        x_t = torch.tensor(np.asarray(x_obs), dtype=torch.float32)
        samples = posterior.sample((int(n),), x=x_t, show_progress_bars=False)
    finally:
        torch.set_rng_state(state)
    return samples.cpu().numpy()


def npe_log_prob(
    posterior, theta: np.ndarray, x_obs: np.ndarray, batch_size: int = 5000
) -> np.ndarray:
    """NPE log density at grid points, reproducing phase4_density_and_misspec.py."""
    import torch

    theta = np.asarray(theta)
    x_t = torch.tensor(np.asarray(x_obs), dtype=torch.float32)
    vals = []
    with torch.no_grad():
        for i in range(0, len(theta), batch_size):
            tt = torch.tensor(theta[i : i + batch_size], dtype=torch.float32)
            lp = posterior.log_prob(tt, x=x_t, norm_posterior=False)
            vals.append(lp.cpu().numpy())
    return np.concatenate(vals).astype(float)
