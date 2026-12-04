"""A watcher must see a dead run, and must not see a live one as dead."""

from __future__ import annotations

import json
import time
from pathlib import Path

from dormouse_train.train.health import check_health


def _write(run: Path, step: int, age: float, tokens: int = 8192) -> None:
    run.mkdir(parents=True, exist_ok=True)
    record = {"kind": "step", "step": step, "tokens": tokens, "t": time.time() - age}
    (run / "run.jsonl").write_text(json.dumps(record) + "\n")


def test_a_recent_step_is_healthy(tmp_path: Path) -> None:
    _write(tmp_path, 120, age=5.0)
    report = check_health(tmp_path, max_age=900)
    assert report.ok and report.step == 120 and report.age_s < 60


def test_a_stale_run_is_refused(tmp_path: Path) -> None:
    _write(tmp_path, 7, age=3600.0)
    report = check_health(tmp_path, max_age=900)
    assert not report.ok and report.step == 7


def test_the_checkpoint_stamp_is_reported(tmp_path: Path) -> None:
    _write(tmp_path, 50, age=1.0)
    (tmp_path / "ckpt.pt").write_bytes(b"")
    (tmp_path / "ckpt.step").write_text("48")
    assert check_health(tmp_path, max_age=900).checkpoint_step == 48


def test_a_missing_journal_raises(tmp_path: Path) -> None:
    try:
        check_health(tmp_path, max_age=1)
    except FileNotFoundError:
        return
    raise AssertionError("a run directory without a journal must not read as healthy")
