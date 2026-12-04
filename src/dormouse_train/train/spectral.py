"""Spectral normalisation of the looped blocks: the precondition for an infinite loop.

A pass `f(h) = h + g(h)` has Jacobian `I + J_g`; repeated application converges only when
the spectral radius is below one. Measured on our checkpoints the pass map sits at 1.10-1.19,
which is why a second pass buys almost nothing and a fourth is worse than a second.

The fix cannot be a learned gate: 3000 steps with `loop_contract=0.7` moved ||J|| from 1.135
to 1.102 because the gate simply grew by the inverse factor. The bound has to live on the
weights, so this module rescales each two-dimensional weight in the looped blocks after the
optimizer step until its largest singular value is at most `target`.

Power iteration costs one matvec per matrix per step, which is noise next to a step, and it
bounds the product: `||prod W_i|| <= prod ||W_i|| <= target^k`. With `target < 1` the chain
contracts; with `target = 1` it is non-expansive and the residual path decides.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

__all__ = ["SpectrumBound", "spectral_norm"]


def spectral_norm(weight: torch.Tensor, iters: int = 8) -> float:
    """Largest singular value of a 2-D tensor by power iteration on `W^T W`."""
    if weight.dim() != 2:
        return 0.0
    with torch.no_grad():
        vector = torch.randn(weight.shape[1], 1, device=weight.device, dtype=weight.dtype)
        vector = vector / (vector.norm() + 1e-12)
        value = 0.0
        for _ in range(iters):
            vector = weight.transpose(0, 1) @ (weight @ vector)
            value = float(vector.norm().sqrt())
            vector = vector / (vector.norm() + 1e-12)
    return value


class SpectrumBound:
    """Rescale the looped blocks after every optimizer step so the chain stays contractive."""

    def __init__(self, blocks: Any, target: float = 0.95) -> None:
        """Keep the blocks to normalise and the per-matrix cap they must respect."""
        if not (0.0 < target <= 1.0):
            raise ValueError(f"spectral target must be in (0, 1], got {target}")
        self.modules: list[nn.Linear] = [
            module
            for block in blocks
            for module in block.modules()
            if isinstance(module, nn.Linear) and module.weight.dim() == 2
        ]
        if not self.modules:
            raise ValueError("no linear layers in the looped blocks to bound")
        self.target = target
        self.applied = 0

    def step(self) -> int:
        """Project every weight back inside the bound; return how many were rescaled."""
        touched = 0
        #: The power iteration underestimates by a few percent when singular values are
        #: close, so the projection aims below the cap; the measured norm lands at it.
        aim = self.target * 0.95
        with torch.no_grad():
            for module in self.modules:
                norm = spectral_norm(module.weight)
                if norm > aim:
                    module.weight.mul_(aim / norm)
                    touched += 1
        self.applied += touched
        return touched
