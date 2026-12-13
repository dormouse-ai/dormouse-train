"""Float32 ternary kernel: abs-mean scale, half-even round, clamp, dequantise.

The zero scale is handled before the division. The old engine clamps the scale
to ``1e-8`` instead; ``v3/compare/old_engine.py`` measures that difference.
"""

from __future__ import annotations

import numpy as np


def scale(weight: np.ndarray) -> np.float32:
    """Return ``mean(|w|)`` in float32."""
    wf = np.asarray(weight, dtype=np.float32)
    if wf.size == 0:
        raise ValueError("ternary scale needs at least one weight")
    return np.mean(np.abs(wf), dtype=np.float32)


def nearest_even(ratio: np.ndarray) -> np.ndarray:
    """Return the nearest integer with ties to even. No clamp."""
    return np.rint(np.asarray(ratio, dtype=np.float32)).astype(np.int64)


def clamp_code(values: np.ndarray) -> np.ndarray:
    """Clamp integers to ``{-1, 0, 1}``."""
    return np.clip(np.asarray(values, dtype=np.int64), -1, 1)


def codes(weight: np.ndarray) -> tuple[np.ndarray, np.float32]:
    """Return ``(code, scale)``. An all-zero weight has scale 0 and code 0."""
    wf = np.asarray(weight, dtype=np.float32)
    s = scale(wf)
    if s == 0.0:
        return np.zeros(wf.shape, dtype=np.int64), np.float32(0.0)
    return clamp_code(nearest_even(wf / np.float32(s))), s


def dequant(code: np.ndarray, s: np.float32) -> np.ndarray:
    """Return ``code * s`` in float32."""
    return np.asarray(code, dtype=np.float32) * np.float32(s)


def quantise(weight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(code, dequantised weight)``."""
    q, s = codes(weight)
    return q, dequant(q, s)
