"""The claim must name one owner, and eight processes must produce one winner."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

import dormouse_train
from dormouse_train.train import gpulock

#: Each child is a real file, not `python -c`: a fork or a spawn hands a different pid
#: and a different import path to the child, and a `-c` run measured the wrong process.
_HOLDER = """\
import sys, time
from pathlib import Path
from dormouse_train.train import gpulock

gpulock.CLAIM = Path(sys.argv[1])
gpulock.claim(sys.argv[2])
print("ready", flush=True)
time.sleep(float(sys.argv[3]))
"""

_RACER = """\
import sys, time
from pathlib import Path
from dormouse_train.train import gpulock

gpulock.CLAIM = Path(sys.argv[1])
barrier = Path(sys.argv[2])
(barrier / sys.argv[3]).write_text("x")
while len(list(barrier.iterdir())) < int(sys.argv[4]):
    time.sleep(0.002)
try:
    gpulock.claim(sys.argv[5])
    print("claimed", flush=True)
except RuntimeError:
    print("refused", flush=True)
#: The winner must keep the lock while the losers try: a release here would let the
#: next process through and the test would count a sequence of winners, not a race.
time.sleep(float(sys.argv[6]))
"""


def _env() -> dict[str, str]:
    """The child's environment: importable sources, and no sharing escape hatch."""
    env = dict(os.environ)
    env.pop("DORMOUSE_ALLOW_SHARED", None)
    source = Path(dormouse_train.__file__).resolve().parents[1]
    core = source.parent.parent / "core" / "src"
    env["PYTHONPATH"] = os.pathsep.join([str(source), str(core), env.get("PYTHONPATH", "")])
    return env


@pytest.fixture()
def claim_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "holder"
    monkeypatch.setattr(gpulock, "CLAIM", path)
    monkeypatch.delenv("DORMOUSE_ALLOW_SHARED", raising=False)
    yield path
    gpulock.release()


def _holder(tmp_path: Path, claim: Path, seconds: float = 20.0) -> subprocess.Popen[str]:
    """A second process that claims the card and keeps the lock until killed."""
    script = tmp_path / "holder.py"
    script.write_text(_HOLDER, encoding="utf-8")
    process = subprocess.Popen(
        [sys.executable, str(script), str(claim), "runs/other", str(seconds)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=_env(),
    )
    assert process.stdout is not None
    ready = process.stdout.readline().strip()
    assert ready == "ready", ready + (process.stderr.read() if process.stderr else "")
    return process


def test_a_free_card_is_claimed(claim_path: Path) -> None:
    gpulock.claim("runs/x")
    assert claim_path.exists()
    assert int(claim_path.read_text().split()[0]) == os.getpid()


def test_a_stale_claim_is_taken_over(claim_path: Path) -> None:
    claim_path.write_text("999999 0 runs/old\n")
    gpulock.claim("runs/x")
    assert int(claim_path.read_text().split()[0]) == os.getpid()


def test_a_live_owner_refuses(tmp_path: Path, claim_path: Path) -> None:
    holder = _holder(tmp_path, claim_path)
    try:
        with pytest.raises(RuntimeError, match="one card runs one training job"):
            gpulock.claim("runs/x")
    finally:
        holder.kill()
        holder.wait()


def test_the_escape_hatch_shares(claim_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DORMOUSE_ALLOW_SHARED", "1")
    claim_path.write_text(f"{os.getppid()} 0 runs/other\n")
    gpulock.claim("runs/x")  # must not raise
    #: Sharing is a pass, not a steal: the live owner's claim must still be there.
    assert claim_path.read_text().startswith(f"{os.getppid()} "), (
        "the escape hatch overwrote the live owner's claim"
    )


def test_release_only_drops_our_own(claim_path: Path) -> None:
    claim_path.write_text(f"{os.getppid()} 0 runs/other\n")
    gpulock.release()
    assert claim_path.read_text().startswith(f"{os.getppid()} ")
    gpulock.claim("runs/x")
    assert claim_path.read_text().startswith(f"{os.getpid()} ")
    gpulock.release()
    #: Released means "names nobody", not "unlinked": an unlink while a waiter holds the
    #: old inode would let two processes own two files at this path.
    assert claim_path.read_text().strip() == ""


def test_the_claim_is_exclusive_and_names_the_owner(claim_path: Path) -> None:
    """A post-condition, not a hope: the file must name this process after claiming."""
    gpulock.claim(str(claim_path.parent))
    assert claim_path.exists()
    assert int(claim_path.read_text().split()[0]) == os.getpid()
    #: A dead pid in the bytes is a crash artifact; the lock is what decides ownership.
    gpulock.release()
    claim_path.write_text("999999 0 elsewhere\n")
    gpulock.claim(str(claim_path.parent))
    assert int(claim_path.read_text().split()[0]) == os.getpid()


def test_a_live_claim_refusal_names_the_escape_path(tmp_path: Path, claim_path: Path) -> None:
    """A claim naming a live non-trainer is not an unbreakable hold: say how to break it."""
    holder = _holder(tmp_path, claim_path)
    try:
        #: The holder wrote its own start time; a claim older than its process is the
        #: stale case. The refusal must name the timestamp and the escape path.
        claim_path.write_text(f"{holder.pid} {int(time.time()) - 600} runs/other\n")
        with pytest.raises(RuntimeError) as error:
            gpulock.claim("runs/x")
        message = str(error.value)
        assert "claimed 600" in message or "claimed 60" in message, message
        assert "DORMOUSE_ALLOW_SHARED=1" in message
        assert f"delete {claim_path}" in message
    finally:
        holder.kill()
        holder.wait()


def test_a_claim_naming_a_live_non_trainer_is_taken_over(claim_path: Path) -> None:
    """A reused pid must not wedge the card forever: a pid is not an owner, a lock is."""
    process = subprocess.Popen(["sleep", "30"])
    try:
        claim_path.write_text(f"{process.pid} {int(time.time()) - 3600} runs/old\n")
        gpulock.claim("runs/x")
        assert int(claim_path.read_text().split()[0]) == os.getpid()
    finally:
        process.kill()
        process.wait()


def test_eight_processes_produce_one_winner(tmp_path: Path) -> None:
    """The property, measured: eight holders stay alive, exactly one claims.

    Five rounds, eight processes started together behind a file barrier. Before the
    lock this printed 2-3 winners in some rounds: the losers unlinked the winner's
    half-written claim. Every round's count is printed as the evidence.
    """
    script = tmp_path / "racer.py"
    script.write_text(_RACER, encoding="utf-8")
    rounds = 5
    for round_number in range(rounds):
        claim = tmp_path / f"claim{round_number}"
        barrier = tmp_path / f"barrier{round_number}"
        barrier.mkdir()
        processes = [
            subprocess.Popen(
                [
                    sys.executable,
                    str(script),
                    str(claim),
                    str(barrier),
                    str(index),
                    "8",
                    "runs/x",
                    "5",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=_env(),
            )
            for index in range(8)
        ]
        claimed = 0
        for process in processes:
            out, err = process.communicate(timeout=30)
            assert process.returncode == 0, err
            claimed += out.split().count("claimed")
        print(f"{claimed} of 8 claimed (round {round_number + 1})", flush=True)
        assert claimed == 1, f"{claimed} of 8 claimed in round {round_number + 1}"
