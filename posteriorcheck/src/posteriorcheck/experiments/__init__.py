"""Experiment runners and presets.

NPE-dependent runners require the optional ``posteriorcheck[npe]`` extra.
"""

__all__ = [
    "NOISE_CASES",
    "case_x_seed",
    "run_misspecification",
    "run_kl_seed_study",
    "preset_configs",
    "make_result",
    "save_result",
]


def __getattr__(name):  # pragma: no cover - tiny import shim
    if name in {"run_kl_seed_study"}:
        from .kl_seed_study import run_kl_seed_study

        return run_kl_seed_study
    if name in {"NOISE_CASES", "case_x_seed", "run_misspecification"}:
        from .misspecification import NOISE_CASES, case_x_seed, run_misspecification

        return {
            "NOISE_CASES": NOISE_CASES,
            "case_x_seed": case_x_seed,
            "run_misspecification": run_misspecification,
        }[name]
    if name == "preset_configs":
        from .presets import preset_configs

        return preset_configs
    if name in {"make_result", "save_result"}:
        from .runner import make_result, save_result

        return {"make_result": make_result, "save_result": save_result}[name]
    raise AttributeError(name)
