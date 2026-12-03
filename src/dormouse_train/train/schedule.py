"""Learning-rate schedules: warmup-stable-decay, and constant.

WSD (Hägele et al. 2024, "Scaling Laws and Compute-Optimal Training Beyond Fixed
Training Durations") vs the usual cosine: a linear warmup over the first `warmup`
fraction of the run, a flat stable phase, then a decay over the last
`1 - stable` fraction. A run can be extended at the end of the stable phase and lose
nothing but the decay, which is why the recipe uses it.

The fraction is of *total steps*, and `step` is 0-based:

    step <  warmup·total   base · step / (warmup·total)      (0 at the first step)
    step <  stable·total   base
    else                   base · (1 - (1-min_ratio)·progress)

`constant` keeps the same warmup and then holds `base` to the last step.
"""

from __future__ import annotations

import math

__all__ = ["SCHEDULES", "lr_at"]

#: The schedules this module knows; a typo must not silently become constant.
SCHEDULES = ("wsd", "cosine", "constant")


def lr_at(
    step: int,
    total: int,
    base: float,
    *,
    schedule: str = "wsd",
    warmup: float = 0.01,
    stable: float = 0.9,
    min_ratio: float = 0.0,
    warmup_start: float = 0.0,
) -> float:
    """Return the learning rate at `step` of a `total`-step run starting from `base`.

    `warmup` and `stable` are fractions of `total`; `stable` is where the flat phase
    ends. `min_ratio` is the fraction of `base` the decay lands on at the last step.
    """
    if schedule not in SCHEDULES:
        raise ValueError(f"schedule must be one of {SCHEDULES}, got {schedule!r}")
    if total <= 0:
        raise ValueError(f"total must be > 0, got {total}")
    if base < 0.0:
        raise ValueError(f"base must be >= 0, got {base}")
    if not 0.0 <= warmup <= stable <= 1.0:
        raise ValueError(f"need 0 <= warmup <= stable <= 1, got warmup={warmup}, stable={stable}")
    if not 0.0 <= min_ratio <= 1.0:
        raise ValueError(f"min_ratio must be in [0, 1], got {min_ratio}")
    if not 0.0 <= warmup_start <= 1.0:
        raise ValueError(f"warmup_start must be in [0, 1], got {warmup_start}")
    step = min(max(step, 0), total - 1)
    warm_steps = round(warmup * total)
    if step < warm_steps:
        rise = warmup_start + (1.0 - warmup_start) * step / warm_steps
        return base * rise
    if schedule == "constant":
        return base
    if schedule == "cosine":
        span = max(total - warm_steps, 1)
        progress = min((step - warm_steps) / span, 1.0)
        return base * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress)))
    stable_end = round(stable * total)
    if step < stable_end:
        return base
    decay_steps = max(total - stable_end, 1)
    progress = (step - stable_end) / decay_steps
    return base * (1.0 - (1.0 - min_ratio) * progress)
