"""posteriorcheck: diagnostics for neural posterior estimators on toy simulators."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("posteriorcheck")
except PackageNotFoundError:  # pragma: no cover - editable/source-tree fallback
    __version__ = "0.1.0"

__all__ = ["__version__"]
