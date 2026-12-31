"""RMSNorm: the single kernels/ implementation (pilot copy, not yet wired).

Copied from the eager fallback in ``model/fused.py:173-187`` (``norm``):
``y = x * rsqrt(mean(x^2) + eps) * weight`` computed in fp32, returned in
``x``'s dtype. The production path stays ``model/fused.py`` until the
``kernels/`` promotion replaces it; this module is imported by nothing in
``src/``. Parity vs the original is checked externally (see README.md).
"""

from __future__ import annotations

import torch

__all__ = ["rmsnorm"]


def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Return `rmsnorm(x)`; fp32 reduction, input-dtype output."""
    if weight.ndim != 1 or weight.shape[0] != x.shape[-1] or weight.device != x.device:
        raise ValueError(
            f"rmsnorm weight must be a 1-D vector of width {x.shape[-1]} on {x.device}, "
            f"got {tuple(weight.shape)} on {weight.device}")
    xf = x.to(torch.float32) if x.dtype != torch.float32 else x
    normed = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps) * weight
    return normed.to(x.dtype) if normed.dtype != x.dtype else normed
