"""A rate over zero rows is unknown in the report tools too, and renders as `—`."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


report = _load("agentic_report", ROOT / "tools" / "agentic" / "report.py")
report_batch = _load("agentic_report_batch", ROOT / "tools" / "agentic" / "report_batch.py")


def test_empty_summary_names_every_rate_as_unknown() -> None:
    empty = report._summary([])
    rates = [key for key in empty if "_rate" in key]
    assert {"pass_rate", "valid_rate", "stop_rate"} <= set(rates)
    assert {key: empty[key] for key in rates if empty[key] is not None} == {}
    assert empty["mean_steps"] is None
    assert empty["mean_seconds"] is None
    assert report._shown(empty, "stop_rate", "{:.1%}") == "—"
    assert report._shown(empty, "mean_steps") == "—"


def test_report_batch_rate_over_zero_rollouts_is_unknown() -> None:
    assert report_batch._rate(0, 0) is None
    assert report_batch._rate(1, 4) == 0.25
    assert report_batch._pct(None) == "—"
    assert report_batch._pct(0.25) == "25.0%"
