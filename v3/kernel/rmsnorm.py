"""Float32 RMSNorm kernel: one reduction over the last axis, rsqrt, scale.

The multiplication by ``1 / sqrt`` is the old engine's eager form. It is
algebraically the spec's division and differs only in the last float32 bit.
"""

from __future__ import annotations

import numpy as np

DEFAULT_EPS = 1e-6


def rmsnorm(x: np.ndarray, weight: np.ndarray, eps: float = DEFAULT_EPS) -> np.ndarray:
    """Return float32 ``x / sqrt(mean(x**2) + eps) * weight`` over the last axis."""
    if eps <= 0.0:
        raise ValueError(f"RMSNorm eps must be positive, got {eps!r}")
    xf = np.asarray(x, dtype=np.float32)
    wf = np.asarray(weight, dtype=np.float32)
    if xf.ndim == 0:
        raise ValueError("RMSNorm needs at least one axis")
    width = xf.shape[-1]
    if wf.shape != (width,):
        raise ValueError(f"weight shape {wf.shape} does not match last axis {width}")

    mean_sq = np.mean(np.square(xf), axis=-1, keepdims=True, dtype=np.float32)
    inv = np.reciprocal(np.sqrt(mean_sq + np.float32(eps)))
    return xf * inv * wf
