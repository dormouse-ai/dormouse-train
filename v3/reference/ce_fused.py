"""Float64 cross-entropy oracle: stable logsumexp and its backward, no exp materialised.

The forward never forms ``exp(logits)`` over the whole row: it subtracts the row max,
sums the exponentials, and returns ``max + log(sum) - logit[target]``. The backward is
``softmax - onehot`` scaled by the upstream gradient; the softmax is rebuilt from the
same logsumexp, one row at a time, so a caller can stream it.
"""

from __future__ import annotations

import numpy as np

__all__ = ["backward", "forward", "logsumexp"]


def logsumexp(logits: np.ndarray) -> np.ndarray:
    """Return the stable log-sum-exp of each row, in float64."""
    x = np.asarray(logits, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError(f"logsumexp needs a 2-D [rows, vocab] array, got {x.shape}")
    row_max = np.max(x, axis=1, keepdims=True)
    return np.squeeze(row_max, axis=1) + np.log(np.sum(np.exp(x - row_max), axis=1))


def forward(
    logits: np.ndarray,
    targets: np.ndarray,
    weights: np.ndarray | None = None,
) -> tuple[float, np.ndarray]:
    """Return ``(mean CE, per-row CE)``; with weights the mean is over supervised mass."""
    x = np.asarray(logits, dtype=np.float64)
    t = np.asarray(targets, dtype=np.int64)
    if x.ndim != 2 or t.shape != (x.shape[0],):
        raise ValueError(f"shape mismatch: logits {x.shape}, targets {t.shape}")
    rows = np.arange(x.shape[0])
    per_row = logsumexp(x) - x[rows, t]
    if weights is None:
        return float(np.mean(per_row)), per_row
    w = np.asarray(weights, dtype=np.float64)
    mass = float(np.sum(w))
    if mass <= 0.0:
        raise ValueError("the weights select no target")
    return float(np.sum(per_row * w) / mass), per_row


def backward(
    logits: np.ndarray,
    targets: np.ndarray,
    grad: float,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    """Return ``d loss / d logits`` in float64 for an upstream scalar ``grad``."""
    x = np.asarray(logits, dtype=np.float64)
    t = np.asarray(targets, dtype=np.int64)
    rows = np.arange(x.shape[0])
    lse = logsumexp(x)
    softmax = np.exp(x - lse[:, None])
    softmax[rows, t] -= 1.0
    scale = grad / x.shape[0] if weights is None else grad / float(np.sum(weights))
    if weights is not None:
        softmax *= np.asarray(weights, dtype=np.float64)[:, None]
    return softmax * scale
