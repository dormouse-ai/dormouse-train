"""The stop-at tool must compute the step and refuse a run with no checkpoint."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

from tools import stop_at
from tools.stop_at import main, tokens_at


def test_the_step_arithmetic() -> None:
    assert tokens_at(146_484, 8192) == 1_199_996_928
    assert tokens_at(0, 8192) == 0


def test_a_missing_journal_refuses(tmp_path: Path) -> None:
    assert main(["--run", str(tmp_path), "--pid", "1", "--tokens", "8192"]) == 2


def test_a_dead_process_refuses(tmp_path: Path) -> None:
    (tmp_path / "run.jsonl").write_text("")
    assert main(["--run", str(tmp_path), "--pid", "999999", "--tokens", "8192"]) == 1


def test_a_live_non_trainer_is_never_signalled(tmp_path: Path) -> None:
    """A pid is not an identity: a reused number must not receive SIGTERM."""
    (tmp_path / "run.jsonl").write_text(
        json.dumps({"kind": "step", "step": 5}) + "\n", encoding="utf-8"
    )
    process = subprocess.Popen(["sleep", "30"])
    try:
        assert main(["--run", str(tmp_path), "--pid", str(process.pid), "--tokens", "8192"]) == 2
        assert process.poll() is None, "the tool signalled a process that is not a trainer"
    finally:
        process.kill()
        process.wait()


def test_a_reused_pid_is_refused_before_signalling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The start time is recorded and re-checked, so a reused pid is never signalled."""
    (tmp_path / "run.jsonl").write_text(
        json.dumps({"kind": "step", "step": 0}) + "\n", encoding="utf-8"
    )
    script = tmp_path / "dormouse_train" / "cli.py"
    script.parent.mkdir()
    script.write_text("import time\ntime.sleep(30)\n", encoding="utf-8")
    process = subprocess.Popen([sys.executable, str(script)])
    times = iter(["100", "200"])
    try:
        _wait_for_trainer(process.pid)
        monkeypatch.setattr(stop_at, "_start_time", lambda pid: next(times))
        assert main(["--run", str(tmp_path), "--pid", str(process.pid), "--tokens", "0"]) == 1
        assert process.poll() is None, "the tool signalled a process that replaced the pid"
    finally:
        process.kill()
        process.wait()


def _wait_for_trainer(pid: int) -> None:
    """Wait until the child has exec'd, so `/proc/<pid>/cmdline` names its script."""
    for _ in range(200):
        if stop_at._is_trainer(pid):
            return
        time.sleep(0.01)
    raise AssertionError(f"pid {pid} never ran the stub")


def test_a_trainer_is_recognised_by_its_command_line(tmp_path: Path) -> None:
    script = tmp_path / "dormouse_train" / "cli.py"
    script.parent.mkdir()
    script.write_text("import time\ntime.sleep(30)\n", encoding="utf-8")
    process = subprocess.Popen([sys.executable, str(script)])
    try:
        _wait_for_trainer(process.pid)
        assert stop_at._is_trainer(process.pid)
        assert stop_at._start_time(process.pid) is not None
    finally:
        process.kill()
        process.wait()
    assert not stop_at._is_trainer(process.pid)
