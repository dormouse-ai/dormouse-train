"""The claim must take over a dead owner and refuse a live one."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from dormouse_train.train import gpulock


@pytest.fixture()
def claim_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "holder"
    monkeypatch.setattr(gpulock, "CLAIM", path)
    monkeypatch.delenv("DORMOUSE_ALLOW_SHARED", raising=False)
    return path


def test_a_free_card_is_claimed(claim_path: Path) -> None:
    gpulock.claim("runs/x")
    assert claim_path.exists()
    assert int(claim_path.read_text().split()[0]) == os.getpid()


def test_a_stale_claim_is_taken_over(claim_path: Path) -> None:
    claim_path.write_text("999999 0 runs/old\n")
    gpulock.claim("runs/x")
    assert int(claim_path.read_text().split()[0]) == os.getpid()


def test_a_live_foreign_claim_refuses(claim_path: Path) -> None:
    claim_path.write_text(f"{os.getppid()} 0 runs/other\n")
    with pytest.raises(RuntimeError, match="one card runs one training job"):
        gpulock.claim("runs/x")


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
    assert claim_path.exists()
    claim_path.write_text(f"{os.getpid()} 0 runs/x\n")
    gpulock.release()
    assert not claim_path.exists()
