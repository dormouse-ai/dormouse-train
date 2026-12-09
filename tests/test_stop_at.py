"""The stop-at tool must compute the step and refuse a run with no checkpoint."""

from __future__ import annotations

import pytest

from tools.stop_at import main, tokens_at


def test_the_step_arithmetic() -> None:
    assert tokens_at(146_484, 8192) == 1_199_996_928
    assert tokens_at(0, 8192) == 0


def test_a_missing_journal_refuses(tmp_path) -> None:
    assert main(["--run", str(tmp_path), "--pid", "1", "--tokens", "8192"]) == 2


def test_a_dead_process_refuses(tmp_path) -> None:
    (tmp_path / "run.jsonl").write_text("")
    assert main(["--run", str(tmp_path), "--pid", "999999", "--tokens", "8192"]) == 1
