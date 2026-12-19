"""Thin, serializable experiment runner (no I/O beyond optional JSON writing)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..config import ExperimentResult, library_versions


def make_result(
    name: str,
    config: dict[str, Any],
    metrics: dict[str, Any],
    seed: int | None = None,
    notes: list[str] | None = None,
    versions: dict[str, str] | None = None,
) -> ExperimentResult:
    """Attach seed, config, versions and timestamp to a metrics dict."""
    seeds = {
        key: int(value)
        for key, value in config.items()
        if "seed" in key and isinstance(value, int)
    }
    if seed is not None:
        seeds.setdefault("seed", int(seed))
    return ExperimentResult(
        name=name,
        config=config,
        metrics=metrics,
        seed=seed,
        seeds=seeds,
        versions=versions or library_versions(),
        notes=notes or [],
    )


def save_result(result: ExperimentResult, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(result.model_dump_json(indent=2), encoding="utf-8")
    return path
