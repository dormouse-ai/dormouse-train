"""Warmup, stable and decay: the three regions of the schedule, and the refusals."""

from __future__ import annotations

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
