"""Shared fixtures and repo-path setup for tests."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPO_ROOT / "results"

# The original model is the differential-test oracle. It is never imported by
# the library itself; this path insertion is test-only.
sys.path.insert(0, str(REPO_ROOT / "src"))
import model as repo_model  # noqa: E402


@pytest.fixture(scope="session")
def repo_model_module():
    return repo_model


@pytest.fixture(scope="session")
def repo_linear():
    return repo_model.get_model()


@pytest.fixture(scope="session")
def repo_results():
    import json

    return {
        name: json.loads((RESULTS_DIR / f"{name}.json").read_text())
        for name in (
            "phase1_validation",
            "phase2_summary",
            "phase3_summary",
            "phase4_reference_audit",
            "phase4_refined_summary",
        )
    }
