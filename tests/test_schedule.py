"""Warmup, stable and decay: the three regions of the schedule, and the refusals."""

from __future__ import annotations

import itertools

import pytest

from dormouse_train.train.schedule import lr_at


def test_warmup_rises_from_zero_to_base() -> None:
    total = 100
    assert lr_at(0, total, 1.0, warmup=0.1) == 0.0
    assert lr_at(5, total, 1.0, warmup=0.1) == pytest.approx(0.5)
    assert lr_at(10, total, 1.0, warmup=0.1) == pytest.approx(1.0)


def test_stable_phase_holds_the_base_rate() -> None:
    assert lr_at(50, 100, 1e-3, warmup=0.0, stable=0.9) == pytest.approx(1e-3)


def test_decay_falls_toward_the_floor() -> None:
    at_start = lr_at(50, 100, 1.0, warmup=0.0, stable=0.5, min_ratio=0.1)
    at_end = lr_at(99, 100, 1.0, warmup=0.0, stable=0.5, min_ratio=0.1)
    assert at_start == pytest.approx(1.0)
    assert 0.1 <= at_end < 0.2


def test_constant_ignores_the_decay() -> None:
    for step in (0, 10, 50, 99):
        assert lr_at(step, 100, 1e-3, schedule="constant", warmup=0.0) == pytest.approx(1e-3)


def test_out_of_range_steps_are_clamped() -> None:
    assert lr_at(-5, 100, 1.0, warmup=0.0, stable=0.9) == pytest.approx(1.0)
    assert lr_at(500, 100, 1.0, warmup=0.0, stable=0.9) == lr_at(99, 100, 1.0, warmup=0.0)


def test_a_typo_is_refused() -> None:
    with pytest.raises(ValueError, match="schedule must be one of"):
        lr_at(0, 100, 1.0, schedule="wsd-typo")


def test_a_run_with_no_steps_is_refused() -> None:
    with pytest.raises(ValueError, match="total must be > 0"):
        lr_at(0, 0, 1.0)


def test_warmup_rises_from_a_floor_to_base() -> None:
    """The recipe: 2% warmup from 0.01, so step 0 is 1% of peak, not zero."""
    total = 1000
    assert lr_at(0, total, 1.0, warmup=0.02, warmup_start=0.01) == pytest.approx(0.01)
    assert lr_at(10, total, 1.0, warmup=0.02, warmup_start=0.01) == pytest.approx(0.505)
    assert lr_at(20, total, 1.0, warmup=0.02, warmup_start=0.01) == pytest.approx(1.0)


def test_cosine_lands_on_the_floor() -> None:
    """The recipe's cosine keeps 10% of peak at the last step."""
    total, warm = 1000, 20

    def at(step: int) -> float:
        return lr_at(step, total, 1.0, schedule="cosine", warmup=0.02, min_ratio=0.1)

    assert at(warm) == pytest.approx(1.0)
    assert at(warm + (total - warm) // 2) == pytest.approx(0.55, abs=0.01)
    assert at(total - 1) == pytest.approx(0.1, abs=1e-3)
    series = [at(step) for step in range(warm, total)]
    assert all(left >= right - 1e-12 for left, right in itertools.pairwise(series))


def test_warmup_start_is_refused_outside_the_unit_interval() -> None:
    with pytest.raises(ValueError, match="warmup_start"):
        lr_at(0, 100, 1.0, warmup=0.02, warmup_start=1.5)
