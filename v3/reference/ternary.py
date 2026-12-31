"""Float64 ternary oracle: scale, round half to even, clamp, dequantise.

The three steps are separate functions because each one owns an edge case the
spec names: the zero scale, the tie, and the clamp boundary.
"""

from __future__ import annotations

import numpy as np


def scale(weight: np.ndarray) -> float:
    """Return ``mean(|w|)`` in float64."""
    wf = np.asarray(weight, dtype=np.float64)
    if wf.size == 0:
        raise ValueError("ternary scale needs at least one weight")
    return float(np.mean(np.abs(wf)))


def nearest_even(ratio: np.ndarray) -> np.ndarray:
    """Return the nearest integer with ties to even (IEEE 754). No clamp."""
    return np.rint(np.asarray(ratio, dtype=np.float64)).astype(np.int64)


def clamp_code(values: np.ndarray) -> np.ndarray:
    """Clamp integers to the ternary alphabet ``{-1, 0, 1}``."""
    return np.clip(np.asarray(values, dtype=np.int64), -1, 1)


def codes(weight: np.ndarray) -> tuple[np.ndarray, float]:
    """Return ``(code, scale)``. An all-zero weight has scale 0 and code 0."""
    wf = np.asarray(weight, dtype=np.float64)
    s = scale(wf)
    if s == 0.0:
        return np.zeros(wf.shape, dtype=np.int64), 0.0
    return clamp_code(nearest_even(wf / s)), s


def dequant(code: np.ndarray, s: float) -> np.ndarray:
    """Return ``code * s`` in float64."""
    return np.asarray(code, dtype=np.float64) * float(s)


def quantise(weight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(code, dequantised weight)``."""
    q, s = codes(weight)
    return q, dequant(q, s)
