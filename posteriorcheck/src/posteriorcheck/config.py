"""Pydantic configuration and result models.

All experiment configs and results are JSON-serializable so they can be reused by a
future API layer without translation.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=False)


class LinearGaussianConfig(_Model):
    """Configuration for the linear-Gaussian SED simulator.

    Defaults match src/model.py exactly.
    """

    param_names: list[str] = Field(default_factory=lambda: ["log_mass", "dust_Av", "age"])
    band_names: list[str] = Field(default_factory=lambda: ["u", "g", "r", "i", "z"])
    # A, b, priors, noise are fixed by the repo's model; band_subset selects first k bands.
    band_subset: int | None = None  # if set, use first k bands (Phase 3 MI-by-band-count)


class NonlinearSEDConfig(_Model):
    """Configuration for the nonlinear log-flux SED simulator.

    Defaults match src/model.py exactly. Noise is added in log10-flux (dex) space.
    """

    param_names: list[str] = Field(default_factory=lambda: ["log_mass", "dust_Av", "age"])
    band_names: list[str] = Field(default_factory=lambda: ["u", "g", "r", "i", "z"])
    noise_scale: float = 1.0
    noise_kind: Literal["gaussian", "student_t"] = "gaussian"


class NPETrainConfig(_Model):
    """NPE configuration; all stochastic fields are explicit and defaulted.

    Seeds are never required inputs. Defaults are taken from the repo scripts:
      * torch seed = 123 (the phase2 evaluation rng seed; scripts set no torch seed)
      * phase2/phase3 data convention: theta_seed=2000+n_sim, x_seed=3000+n_sim
      * phase4 data convention: one shared generator, shared_data_seed=101
    Providing any data seed selects that convention; otherwise `seed_scheme`
    selects it. Every dumped config therefore contains all resolved seeds and is
    copied into every result.
    """

    n_sim: int
    seed: int = 123
    seed_scheme: Literal["separate", "shared"] = "separate"
    theta_seed: int | None = None
    x_seed: int | None = None
    shared_data_seed: int | None = None
    noise_kind: Literal["gaussian", "student_t"] = "gaussian"
    noise_scale: float = 1.0
    density_estimator: Literal["maf"] = "maf"
    show_train_summary: bool = False

    def model_post_init(self, __context: Any) -> None:
        if self.shared_data_seed is not None and (
            self.theta_seed is not None or self.x_seed is not None
        ):
            raise ValueError("use (theta_seed,x_seed) or shared_data_seed, not both")
        if self.shared_data_seed is not None:
            self.seed_scheme = "shared"
        elif self.theta_seed is not None or self.x_seed is not None:
            self.seed_scheme = "separate"
        if self.seed_scheme == "shared":
            if self.shared_data_seed is None:
                self.shared_data_seed = 101  # phase4 data seed
        else:
            if self.theta_seed is None:
                self.theta_seed = 2000 + self.n_sim
            if self.x_seed is None:
                self.x_seed = 3000 + self.n_sim


class C2STConfig(_Model):
    n_samples: int = 2000
    seed: int = 0
    hidden_layer_sizes: tuple[int, int] = (64, 64)
    max_iter: int = 500
    test_size: float = 0.3


class CoverageConfig(_Model):
    levels: tuple[float, ...] = (0.68, 0.95)
    n_samples: int = 2000


class ExperimentResult(_Model):
    """Serializable experiment result."""

    name: str
    config: dict[str, Any]
    metrics: dict[str, Any]
    seed: int | None = None
    seeds: dict[str, int] = Field(default_factory=dict)
    versions: dict[str, str] = Field(default_factory=dict)
    timestamp_utc: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    notes: list[str] = Field(default_factory=list)


def library_versions() -> dict[str, str]:
    """Record runtime versions relevant to reproducibility."""
    import platform

    versions: dict[str, str] = {"python": platform.python_version()}
    for mod_name in ("numpy", "scipy", "torch", "sbi"):
        try:
            mod = __import__(mod_name)
            versions[mod_name] = getattr(mod, "__version__", "unknown")
        except Exception as e:  # pragma: no cover
            versions[mod_name] = f"unavailable:{e}"
    # BLAS info via threadpoolctl; fall back to numpy's build config (e.g. Apple
    # Accelerate, which threadpoolctl cannot introspect). numpy 2.x no longer
    # exposes blas_opt_info, so neither path relies on it.
    try:
        import threadpoolctl

        versions["threadpoolctl"] = threadpoolctl.__version__
        infos = threadpoolctl.threadpool_info()
        libs = sorted(
            {
                f"{i.get('internal_api', '?')}:{i.get('version') or 'unknown-version'}"
                for i in infos
                if i.get("user_api") == "blas"
            }
        )
        versions["blas"] = ",".join(libs) if libs else "unknown"
    except Exception:
        versions["blas"] = "unknown"
    if versions["blas"] == "unknown":
        try:
            import numpy as np

            cfg = np.__config__.show(mode="dicts") or {}
            blas = cfg.get("Build Dependencies", {}).get("blas", {})
            name = blas.get("name") or "unknown"
            version = blas.get("version") or "unknown-version"
            versions["blas"] = f"{name}:{version}"
        except Exception:
            pass
    return versions
