"""Report a run's speed from its whole journal, not from one row.

A single step's `tok_s` is noisy by more than twenty percent: on `runs/train138m` the
last row read 25 470 and one earlier row read 18 776, against a run rate of 21 139. Both
extremes have been quoted as "the speed", which is how an estimate became seventeen hours
when the honest figure was twenty two.
"""

from __future__ import annotations

import statistics
from collections.abc import Iterable
from typing import Any

__all__ = ["rate"]


def rate(rows: Iterable[dict[str, Any]]) -> dict[str, float]:
    """Return `run`, `median` and `last` tokens/s plus the step count.

    `run` is the total tokens over the total in-step time: it is what the wall clock
    actually delivers and the only figure a schedule may be built on. `median` is the
    typical step and is reported beside it because a stalled stretch moves the mean and a
    fast window does not move the median.
    """
    steps = [row for row in rows if row.get("kind") == "step"]
    tokens = sum(int(row.get("tokens", 0)) for row in steps)
    seconds = sum(float(row.get("step_s", 0.0)) for row in steps)
    medians = [float(row["tok_s"]) for row in steps if row.get("tok_s")]
    return {
        "steps": float(len(steps)),
        "run": tokens / seconds if seconds > 0 else 0.0,
        "median": statistics.median(medians) if medians else 0.0,
        "last": float(steps[-1]["tok_s"]) if steps and "tok_s" in steps[-1] else 0.0,
    }
