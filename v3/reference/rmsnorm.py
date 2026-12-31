"""Float64 RMSNorm oracle: one row at a time, every sum written out.

The oracle is deliberately slow and deliberately float64. It is the value the
kernel is measured against, so it must not share the kernel's rounding.
"""

from __future__ import annotations

import numpy as np

#: The one epsilon the stack uses, and the floor the spec requires.
DEFAULT_EPS = 1e-6


def rmsnorm(x: np.ndarray, weight: np.ndarray, eps: float = DEFAULT_EPS) -> np.ndarray:
    """Return ``x / sqrt(mean(x**2) + eps) * weight`` over the last axis, in float64."""
    if eps <= 0.0:
        raise ValueError(f"RMSNorm eps must be positive, got {eps!r}")
    xf = np.asarray(x, dtype=np.float64)
    wf = np.asarray(weight, dtype=np.float64)
    if xf.ndim == 0:
        raise ValueError("RMSNorm needs at least one axis")
    width = xf.shape[-1]
    if wf.shape != (width,):
        raise ValueError(f"weight shape {wf.shape} does not match last axis {width}")

    rows = xf.reshape(-1, width)
    out = np.empty_like(rows)
    for row in range(rows.shape[0]):
        total = 0.0
        for value in rows[row]:
            total += float(value) * float(value)
        inv = 1.0 / np.sqrt(total / width + float(eps))
        for col in range(width):
            out[row, col] = rows[row, col] * inv * wf[col]
    return out.reshape(xf.shape)
