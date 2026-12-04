"""Is a long run still alive, still moving, and still writing checkpoints?

A training process can die while systemd still reports `active` if the wrapper sleeps, and
a journal can stop growing while the process holds the GPU. This checks the three facts a
watcher actually needs: the newest journal step, its age, and the newest checkpoint. Exit
1 when the run is stale, so a cron job or a human can act on it.

    python -m dormouse_train.cli health --dir runs/tsct_scratch --max-age 900
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

__all__ = ["Health", "check_health"]


@dataclass(frozen=True)
class Health:
    """The freshness of one run directory."""

    step: int
    age_s: float
    tokens: int
    checkpoint_step: int | None
    stale_after: float

    @property
    def ok(self) -> bool:
        """True when the journal moved within the allowed window."""
        return self.age_s <= self.stale_after


def check_health(run_dir: Path, max_age: float = 900.0) -> Health:
    """Read the journal's tail and the checkpoint, without loading the weights."""
    journal = run_dir / "run.jsonl"
    if not journal.exists():
        raise FileNotFoundError(f"no journal at {journal}")
    step = 0
    tokens = 0
    newest = 0.0
    with journal.open("rb") as handle:
        #: Read the tail only: a 30k-step journal is a few megabytes, but a long run's is
        #: not something a health check should parse in full.
        handle.seek(0, 2)
        size = handle.tell()
        handle.seek(max(0, size - 64_000))
        tail = handle.read().decode("utf-8", "ignore").splitlines()
    for line in reversed(tail):
        #: A journal is written by a live process: a truncated tail line, a hand-edited
        #: record or a non-numeric field must read as "skip this line", not as a crash
        #: in the tool whose job is to report that something is wrong.
        try:
            record = json.loads(line)
            if not isinstance(record, dict):
                continue
            newest = max(newest, float(record.get("t") or 0.0))
            if record.get("kind") == "step":
                step = int(record.get("step") or 0)
                tokens = int(record.get("tokens") or 0)
                break
        except (ValueError, TypeError, AttributeError):
            continue
    checkpoint = run_dir / "ckpt.pt"
    checkpoint_step = None
    if checkpoint.exists():
        stamp = run_dir / "ckpt.step"
        if stamp.exists():
            checkpoint_step = int(stamp.read_text().strip() or 0)
    return Health(
        step=step,
        age_s=max(0.0, time.time() - newest),
        tokens=tokens,
        checkpoint_step=checkpoint_step,
        stale_after=max_age,
    )
