"""NPE training/sampling wrappers (requires ``posteriorcheck[npe]``)."""

__all__ = ["train_npe", "build_sbi_prior", "npe_log_prob", "sample_npe"]


def _missing_extra(exc: ModuleNotFoundError) -> ImportError:
    missing = exc.name or "a required package"
    return ImportError(
        f"posteriorcheck.inference requires optional dependency {missing!r}. "
        "Install with: pip install 'posteriorcheck[npe]'"
    )


def __getattr__(name):  # pragma: no cover - tiny import shim
    if name in {"train_npe", "build_sbi_prior", "npe_log_prob", "sample_npe"}:
        try:
            import sbi.utils  # noqa: F401
            import torch  # noqa: F401

            from .npe import build_sbi_prior, npe_log_prob, sample_npe, train_npe
        except ModuleNotFoundError as e:
            raise _missing_extra(e) from e
        return {
            "train_npe": train_npe,
            "build_sbi_prior": build_sbi_prior,
            "npe_log_prob": npe_log_prob,
            "sample_npe": sample_npe,
        }[name]
    raise AttributeError(name)
