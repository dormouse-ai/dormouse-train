"""Best-of-N driver: early exit, the cap, and refusal of impossible records."""

from __future__ import annotations

import importlib.util
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "agentic_bestofn", ROOT / "tools" / "agentic" / "bestofn.py"
)
assert SPEC and SPEC.loader
mod = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = mod
SPEC.loader.exec_module(mod)

TASK = {"id": "sort-001", "family": "sort", "split": "heldout"}


def _row(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "task": "sort-001",
        "family": "sort",
        "split": "heldout",
        "samples_used": 1,
        "resolved": False,
        "censored": False,
        "tokens_generated": 10,
        "seconds": 1.0,
    }
    row.update(overrides)
    return row


def test_drive_task_stops_at_the_first_pass() -> None:
    calls: list[int] = []

    def run_sample(sample: int) -> dict[str, object]:
        calls.append(sample)
        return {"resolved": sample == 2, "tokens_out": 10}

    row = mod.drive_task(TASK, 8, run_sample)

    assert calls == [0, 1, 2], "must stop as soon as the checker passes"
    assert row["samples_used"] == 3
    assert row["resolved"] is True
    assert row["tokens_generated"] == 30
    assert row["censored"] is False


def test_drive_task_uses_the_cap_when_nothing_passes() -> None:
    calls: list[int] = []

    def run_sample(sample: int) -> dict[str, object]:
        calls.append(sample)
        return {"resolved": False, "tokens_out": 4}

    row = mod.drive_task(TASK, 5, run_sample)

    assert calls == [0, 1, 2, 3, 4]
    assert row["samples_used"] == 5
    assert row["resolved"] is False
    assert row["tokens_generated"] == 20


def test_drive_task_censors_at_the_deadline_without_starting_a_sample() -> None:
    calls: list[int] = []

    def run_sample(sample: int) -> dict[str, object]:
        calls.append(sample)
        return {"resolved": False, "tokens_out": 1}

    row = mod.drive_task(TASK, 5, run_sample, deadline=time.monotonic() - 1)

    assert calls == []
    assert row["samples_used"] == 0
    assert row["censored"] is True


def test_summary_counts_early_exit_and_first_sample_solves() -> None:
    rows = [
        _row(task="a", samples_used=1, resolved=True, seconds=2.0, tokens_generated=5),
        _row(task="b", samples_used=3, resolved=True, seconds=6.0, tokens_generated=15),
        _row(task="c", samples_used=4, resolved=False, seconds=8.0, tokens_generated=20),
        _row(task="d", samples_used=0, censored=True, seconds=0.0, tokens_generated=0),
    ]

    summary = mod.summarize(rows, cap=4)

    assert summary["tasks_evaluated"] == 3
    assert summary["tasks_resolved"] == 2
    assert summary["pass_at_n"] == round(2 / 3, 4)
    assert summary["solved_at_sample_1"] == 1
    assert summary["median_samples_per_solved_task"] == 2
    assert summary["samples_used"] == 8
    assert summary["tokens_generated"] == 40
    assert summary["censored_tasks"] == 1
    assert summary["complete"] is False


def test_validate_refuses_a_resolved_task_with_zero_samples() -> None:
    with pytest.raises(ValueError, match="zero samples"):
        mod.validate_rows([_row(samples_used=0, resolved=True)], cap=4)


def test_validate_refuses_a_sample_count_above_the_cap() -> None:
    with pytest.raises(ValueError, match="outside"):
        mod.validate_rows([_row(samples_used=5)], cap=4)


def test_validate_refuses_an_uncensored_zero_sample_row() -> None:
    with pytest.raises(ValueError, match="censored"):
        mod.validate_rows([_row(samples_used=0)], cap=4)


def test_validate_refuses_a_duplicated_task() -> None:
    with pytest.raises(ValueError, match="twice"):
        mod.validate_rows([_row(), _row()], cap=4)


def test_validate_refuses_a_bool_masquerading_as_a_sample_count() -> None:
    with pytest.raises(ValueError, match="must be an int"):
        mod.validate_rows([_row(samples_used=True)], cap=4)


def test_validate_refuses_negative_tokens() -> None:
    with pytest.raises(ValueError, match="tokens_generated"):
        mod.validate_rows([_row(tokens_generated=-1)], cap=4)
