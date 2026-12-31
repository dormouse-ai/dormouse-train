"""Pytest wrapper for the data-foundry self-test (CPU only, ~0.1 s)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import data_foundry


def test_data_foundry_selftest() -> None:
    summary = data_foundry.selftest(verbose=False)
    assert summary["passed"] >= 35
    assert "dedup_pipeline" in summary["checks"]
    assert "eval_overlap_detected" in summary["checks"]
    assert "manifest_valid" in summary["checks"]
