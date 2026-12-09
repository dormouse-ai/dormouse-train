"""Speed is the run rate, not one row.

A single step's tokens per second swung between 15.5k and 25.5k across one run while the
total tokens over total step time was 21.1k, and both extremes were quoted as "the speed".
"""

from __future__ import annotations

import pytest

from dormouse_train.train.rate import rate


def test_the_rate_is_total_tokens_over_total_time() -> None:
    rows = [
        {"kind": "step", "tokens": 8192, "step_s": 0.5, "tok_s": 16384.0},
        {"kind": "step", "tokens": 8192, "step_s": 0.25, "tok_s": 32768.0},
        {"kind": "eval", "bpb": 1.0},
    ]
    got = rate(rows)
    assert got["run"] == pytest.approx(2 * 8192 / 0.75)
    assert got["median"] == pytest.approx((16384 + 32768) / 2)
    assert got["last"] == pytest.approx(32768.0)
    assert got["steps"] == 2.0


def test_a_single_fast_row_does_not_become_the_rate() -> None:
    slow = [{"kind": "step", "tokens": 8192, "step_s": 0.8, "tok_s": 10240.0}] * 9
    fast = [{"kind": "step", "tokens": 8192, "step_s": 0.2, "tok_s": 40960.0}]
    got = rate(slow + fast)
    assert got["last"] == pytest.approx(40960.0)
    assert got["run"] < 15000.0, "the run rate must reflect the nine slow steps"


def test_no_steps_reports_zero() -> None:
    got = rate([{"kind": "eval", "bpb": 1.0}])
    assert got["steps"] == 0.0
    assert got["run"] == 0.0
