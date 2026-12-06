"""Spectral normalisation of the looped blocks: the precondition for an infinite loop.

A pass `f(h) = h + g(h)` has Jacobian `I + J_g`; repetition converges only while the
spectral radius is below one. The bound cannot be a learned gate (it grows by the
inverse factor), so after every optimizer step each 2-D weight in the looped blocks
is rescaled until its largest singular value is at most `target`.

The per-matrix loop synchronised 8 times per matrix: 52.5 ms of a 197 ms step at 22
matrices. `SpectrumBound` runs them as one zero-padded batch, which leaves every
singular value unchanged.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

__all__ = ["SpectrumBound", "spectral_norm"]


def spectral_norm(weight: torch.Tensor, iters: int = 8) -> float:
    """Largest singular value of a 2-D tensor by power iteration on `W^T W`."""
    if weight.dim() != 2 or iters <= 0:
        return 0.0
    with torch.no_grad():
        vector = torch.randn(weight.shape[1], 1, device=weight.device, dtype=weight.dtype)
        vector = vector / (vector.norm() + 1e-12)
        for _ in range(iters):
            vector = weight.transpose(0, 1) @ (weight @ vector)
            norm = vector.norm()
            vector = vector / (norm + 1e-12)
    return float(norm.sqrt())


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
        #: One padded batch: the per-matrix loop issued about 900 aten calls per step.
        self.rows = max(module.weight.shape[0] for module in self.modules)
        self.cols = max(module.weight.shape[1] for module in self.modules)
        self._padded: torch.Tensor | None = None
        self._starts: torch.Tensor | None = None

    def step(self) -> int:
        """Project every weight back inside the bound; return how many were rescaled."""
        aim = self.target * 0.95
        with torch.no_grad():
            first = self.modules[0].weight
            if self._padded is None or self._padded.device != first.device:
                self._padded = first.new_zeros((len(self.modules), self.rows, self.cols))
                self._starts = first.new_zeros((len(self.modules), self.cols, 1))
            padded, starts = self._padded, self._starts
            assert starts is not None
            for index, module in enumerate(self.modules):
                weight = module.weight
                padded[index, : weight.shape[0], : weight.shape[1]].copy_(weight)
                #: The same draws, in the scalar path's order: only the batching differs.
                vector = torch.randn(weight.shape[1], 1, device=weight.device, dtype=weight.dtype)
                starts[index, : weight.shape[1]].copy_(vector / (vector.norm() + 1e-12))
            for _ in range(8):
                starts = torch.bmm(padded, starts)
                starts = torch.bmm(padded.transpose(1, 2), starts)
                norm = starts.norm(dim=(1, 2), keepdim=True)
                starts = starts / (norm + 1e-12)
            norms = norm.sqrt().reshape(-1)
            hot = norms > aim
            #: Scaling by one is exact, so the branch is arithmetic: an `if` would sync.
            factor = torch.where(hot, aim / norms, torch.ones_like(norms))
            for module, scale in zip(self.modules, factor, strict=True):
                module.weight.mul_(scale)
            touched = int(hot.sum())
        return touched
