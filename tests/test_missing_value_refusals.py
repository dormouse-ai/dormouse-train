"""A missing measurement must be named, never rendered as a number.

An end token that is absent became id 0, so decode ran its whole budget without ever
stopping; an empty run printed `0.0%` resolved over no rows. Both are the same defect:
a default that looks like a measurement.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import ClassVar

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "agentic"))


def _module(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


bench = _module("bench_missing_eos", ROOT / "tools" / "bench.py")
evolve = _module("evolve_missing_eos", ROOT / "tools" / "evolve.py")
report = _module("agentic_report_missing_rate", ROOT / "tools" / "agentic" / "report.py")


class _Ids:
    ids: ClassVar[list[int]] = [1, 2, 3]


class _TokenizerWithoutEnd:
    def encode(self, _prompt: str) -> _Ids:
        return _Ids()

    def token_to_id(self, _token: str) -> None:
        return None


def test_greedy_generation_refuses_a_tokenizer_without_an_end_token() -> None:
    with pytest.raises(SystemExit, match="end"):
        bench.generate(None, _TokenizerWithoutEnd(), "hi", 4, "cpu")


def test_sampling_refuses_a_tokenizer_without_an_end_token() -> None:
    with pytest.raises(SystemExit, match="end"):
        evolve.sample(None, _TokenizerWithoutEnd(), "hi", 4, 1.0, "cpu")


def test_an_empty_run_reports_the_rate_as_an_absence() -> None:
    empty = report._summary([])
    #: The summary now carries every rate key, and each one is an absence rather than
    #: a zero: an empty run has no pass rate, it does not have a pass rate of 0.
    assert empty["total"] == 0
    #: A count of zero is a fact; a *rate* of zero over no items is a lie, so every
    #: rate key must be an absence. Counts and rates are different things.
    rates = {k: v for k, v in empty.items() if k.endswith("_rate")}
    assert rates and all(v is None for v in rates.values())
    assert report._shown(empty, "pass_rate", "{:.1%}") == "—"
