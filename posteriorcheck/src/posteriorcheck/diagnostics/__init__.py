"""Diagnostics for posterior/reference comparisons.

The `c2st` and NPE-comparison helpers require the optional ``posteriorcheck[npe]``
extra (scikit-learn / torch+sbi). Core diagnostics are available from their
submodules without the extra.
"""

__all__ = [
    "compare_npe_to_exact",
    "gaussian_kl",
    "marginal_coverage",
    "sbc_ranks",
    "c2st",
    "closed_form_mi_by_band_count",
    "closed_form_mi_linear_gaussian",
    "gaussian_entropy",
    "knn_entropy",
    "whitened_residuals",
    "posterior_consistency",
]


def __getattr__(name):  # pragma: no cover - tiny import shim
    if name in {"compare_npe_to_exact", "gaussian_kl"}:
        from .compare import compare_npe_to_exact, gaussian_kl

        return {"compare_npe_to_exact": compare_npe_to_exact, "gaussian_kl": gaussian_kl}[name]
    if name in {"marginal_coverage"}:
        from .coverage import marginal_coverage

        return marginal_coverage
    if name in {"sbc_ranks"}:
        from .sbc import sbc_ranks

        return sbc_ranks
    if name == "c2st":
        from .c2st import c2st

        return c2st
    if name in {
        "closed_form_mi_by_band_count",
        "closed_form_mi_linear_gaussian",
        "gaussian_entropy",
        "knn_entropy",
    }:
        from .information import (
            closed_form_mi_by_band_count,
            closed_form_mi_linear_gaussian,
            gaussian_entropy,
            knn_entropy,
        )

        return {
            "closed_form_mi_by_band_count": closed_form_mi_by_band_count,
            "closed_form_mi_linear_gaussian": closed_form_mi_linear_gaussian,
            "gaussian_entropy": gaussian_entropy,
            "knn_entropy": knn_entropy,
        }[name]
    if name in {"whitened_residuals", "posterior_consistency"}:
        from .whitened import posterior_consistency, whitened_residuals

        return {
            "whitened_residuals": whitened_residuals,
            "posterior_consistency": posterior_consistency,
        }[name]
    raise AttributeError(name)
