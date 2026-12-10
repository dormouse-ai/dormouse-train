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

__all__ = ["MIN_TERNARY_TAIL", "SCHEDULES", "bits_at", "lr_at", "parse_bits_schedule"]

#: The schedules this module knows; a typo must not silently become constant.
SCHEDULES = ("wsd", "cosine", "constant")

#: The shortest ternary tail a bit-width schedule may declare, as a fraction of the run.
#: Below 5% the tail is too short to call an anneal, and the published QAT recipes need
#: far more than it.
MIN_TERNARY_TAIL = 0.05

#: Weight widths the anneal moves between: four bits, three, ternary.
ANNEAL_WIDTHS = (4, 3, 2)


def parse_bits_schedule(text: str) -> tuple[tuple[int, float], ...]:
    """Read `"4:0.8,3:0.9,2:1.0"` into `((4, 0.8), (3, 0.9), (2, 1.0))`.

    Each entry is `width:fraction`: the width runs until that fraction of the budget,
    and the last fraction must be 1.0. A schedule that does not anneal is refused here,
    at config load, because every rule below is a way to train a width the run never
    declares: widths that rise or repeat, a run that ends above ternary, or a ternary
    tail too short to train.
    """
    entries: list[tuple[int, float]] = []
    for item in text.split(","):
        entry = item.strip()
        if not entry:
            raise ValueError(f"weight_bits_schedule has an empty entry: {text!r}")
        bits_text, colon, fraction_text = entry.partition(":")
        if not colon:
            raise ValueError(
                f"weight_bits_schedule entry {entry!r} is not width:fraction, e.g. 4:0.8"
            )
        try:
            bits = int(bits_text)
            fraction = float(fraction_text)
        except ValueError as error:
            raise ValueError(
                f"weight_bits_schedule entry {entry!r} is not width:fraction, e.g. 4:0.8"
            ) from error
        if bits not in ANNEAL_WIDTHS:
            raise ValueError(
                f"weight_bits_schedule width {bits} is not one of {ANNEAL_WIDTHS}; "
                "the run only computes four, three and two bits"
            )
        if not 0.0 < fraction <= 1.0 or fraction != fraction:
            raise ValueError(
                f"weight_bits_schedule fraction {fraction} is outside (0, 1]; "
                f"got entry {entry!r}"
            )
        entries.append((bits, fraction))
    schedule = tuple(entries)
    if len(schedule) < 2:
        raise ValueError(
            f"weight_bits_schedule {text!r} has no width change; set weight_qat alone "
            "for a fixed width"
        )
    for (wide, _), (narrow, _) in zip(schedule, schedule[1:], strict=False):
        if narrow >= wide:
            raise ValueError(
                f"weight_bits_schedule widths must fall: {wide} then {narrow} in {text!r}"
            )
    for (_, before), (_, after) in zip(schedule, schedule[1:], strict=False):
        if after <= before:
            raise ValueError(
                f"weight_bits_schedule fractions must rise: {before} then {after} in {text!r}"
            )
    last_bits, last_fraction = schedule[-1]
    if last_fraction != 1.0:
        raise ValueError(
            f"weight_bits_schedule ends at {last_fraction}, not 1.0: {text!r} leaves "
            "part of the run unscheduled"
        )
    if last_bits != 2:
        raise ValueError(
            f"weight_bits_schedule ends at {last_bits} bits, not ternary: the full "
            "anneal has to reach two bits or the tail is not the shipped format"
        )
    tail = 1.0 - schedule[-2][1]
    if tail < MIN_TERNARY_TAIL:
        raise ValueError(
            f"weight_bits_schedule ternary tail is {tail:.0%}, under the {MIN_TERNARY_TAIL:.0%} "
            "minimum; lengthen the run or move the boundary earlier"
        )
    return schedule


def bits_at(schedule: tuple[tuple[int, float], ...], step: int, total: int) -> int:
    """Return the weight width `step` of a `total`-step run reads.

    `step` is 0-based and the boundary is where a fraction is reached: with
    `4:0.8,3:0.9,2:1.0` over 300 steps, step 240 is the first three-bit step and step
    270 the first ternary one.
    """
    if total <= 0:
        raise ValueError(f"total must be > 0, got {total}")
    progress = min(max(step, 0), total - 1) / total
    for bits, fraction in schedule:
        if progress < fraction:
            return bits
    return schedule[-1][0]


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
