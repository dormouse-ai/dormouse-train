"""A short reply must be flagged, not scored as a clean no-repeat."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _chat_eval():
    sys.path.insert(0, str(ROOT / "tools"))
    path = ROOT / "tools" / "chat_eval.py"
    spec = importlib.util.spec_from_file_location("chat_eval", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_four_token_reply_is_flagged_and_duplicate_counted() -> None:
    chat_eval = _chat_eval()
    #: `DONE` then the end token: the exact reply the splice produces.
    done = [38, 3315, 39, 32770]
    flags = chat_eval.completion_flags(done)
    assert flags["tokens"] == 4
    assert flags["short"] is True
    #: No 16-gram exists, so the 16-gram metric is unknown, not a clean 0.0.
    assert flags["rep16"] is None
    assert flags["repeated16"] is None
    assert chat_eval.duplicate_completion_rate([done, done, [1, 2, 3, 4, 5]]) == 1 / 3


def test_long_reply_is_judged_and_not_short() -> None:
    chat_eval = _chat_eval()
    flags = chat_eval.completion_flags(list(range(20)))
    assert flags["short"] is False
    assert flags["rep16"] == 0.0
    assert flags["repeated16"] is False


def test_summary_reports_median_and_never_the_mean_of_budget_hits() -> None:
    chat_eval = _chat_eval()
    loop = {
        "ids": [1] * 96,
        "tokens": 96,
        "short": False,
        "rep16": 0.9,
        "repeated16": True,
        "stopped": False,
    }
    done = {
        "ids": [38, 3315, 39, 32770],
        "tokens": 4,
        "short": True,
        "rep16": None,
        "repeated16": None,
        "stopped": True,
    }
    out = chat_eval.summary([loop, loop, done])
    #: Two budget-hits and one short reply: the mean (65.3) hides the loop, the median does not.
    assert out["median_tokens"] == 96
    assert "mean_tokens" not in out
    assert out["short_rate"] == 0.3333
    assert out["any_repeat_rate"] == 1.0


def test_an_empty_summary_renders_the_median_as_an_absence() -> None:
    """No rows has no median; 0.0 would claim every reply was zero tokens."""
    chat_eval = _chat_eval()
    empty = chat_eval.summary([])
    assert empty["median_tokens"] is None
    rendered = "\n".join(chat_eval.summary_lines(empty))
    assert "median_tokens: —" in rendered
    assert "median_tokens: 0.0" not in rendered
