"""0-dim constants worth keeping: one tensor per (value, dtype, device), reused.

A Python float in a binary op is materialised as a 0-dim tensor and then cast to the
operand's dtype by ATen, which costs a `to`, a `_to_copy`, an allocation and a copy.
A 0-dim tensor of the right dtype is the same arithmetic without the cast, so the
norms that run on every block keep theirs instead of rebuilding it every step.
"""

from __future__ import annotations

import torch

__all__ = ["scalar"]

_CACHE: dict[tuple[float, torch.dtype, str], torch.Tensor] = {}


def scalar(value: float, like: torch.Tensor) -> torch.Tensor:
    """Return a 0-dim constant at `like`'s dtype and device, cached across steps."""
    key = (float(value), like.dtype, str(like.device))
    found = _CACHE.get(key)
    if found is None:
        found = torch.tensor(value, dtype=like.dtype, device=like.device)
        _CACHE[key] = found
    return found
