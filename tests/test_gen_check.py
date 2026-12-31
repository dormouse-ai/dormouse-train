"""A guard rate over zero judged replies is unknown, not a clean zero."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("gen_check", ROOT / "tools" / "gen_check.py")
assert SPEC and SPEC.loader
gen_check = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = gen_check
SPEC.loader.exec_module(gen_check)


def test_a_reply_with_no_16_gram_has_no_rep16_rate() -> None:
    assert gen_check.repetition([1, 2, 3]) is None
    assert gen_check.repetition(list(range(20))) == 0.0


def test_empty_aggregates_render_as_an_absence() -> None:
    assert gen_check._rate(0, 0) is None
    assert gen_check._shown(None) == "—"
