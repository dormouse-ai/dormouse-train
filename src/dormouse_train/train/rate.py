"""Report a run's speed from its whole journal, not from one row.

A single step's `tok_s` is noisy by more than twenty percent, and quoting an
extreme turned an honest twenty-two hour estimate into seventeen.
"""

from __future__ import annotations

import statistics
from collections.abc import Iterable
from typing import Any

__all__ = ["rate"]


def rate(rows: Iterable[dict[str, Any]]) -> dict[str, float]:
    """Return `run`, `median` and `last` tokens/s plus the step count.

    `run` is total tokens over total in-step time: the only figure a schedule may be
    built on. `median` is the typical step, reported because a stalled stretch moves
    the mean and a fast window does not move the median.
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
