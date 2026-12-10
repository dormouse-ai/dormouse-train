"""BitNet v2 building blocks: an online Hadamard rotation and native INT4 activations.

The paper (arXiv:2504.18415) replaces the attention output and FFN down projections with
`H-BitLinear`: the activation is rotated by a Hadamard matrix, then quantised to INT4 with
a per-token absmean scale. Rotation is what makes 4 bits survivable, because it spreads
the outlier channels that the intermediate states carry; without it the paper's models
diverge at both 8 and 4 bits.

Two differences from the paper, both forced by our geometry:

* Our `d_ffn=2304` and `d_model=576` are not powers of two, so the rotation is applied in
  blocks of the largest power of two that divides the width (256 and 64). A block-diagonal
  Hadamard is still orthogonal, and it keeps the fast transform's `O(n log n)` cost.
* The weights stay ternary through `NativeTernaryLinear`; this module only touches the
  activation path, which is what the paper's ablation says is sufficient.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

import torch
from torch import nn

__all__ = ["HBit", "block_size", "hadamard", "quantize_int4", "take_rotations"]

#: How many activations went through the rotated INT4 path since the last read.
_rotations = 0


def block_size(width: int, cap: int = 256) -> int:
    """Largest power of two that divides `width`, capped so the transform stays cheap."""
    if width < 1:
        raise ValueError(f"width={width} has no block")
    size = width & -width
    return min(size, cap)


def hadamard(x: torch.Tensor, block: int | None = None) -> torch.Tensor:
    """Rotate the last axis in place-free blocks: `H·x` with `H` orthogonal and symmetric.

    The butterfly is the fast Walsh-Hadamard transform, so the cost is `n log n`
    additions per token instead of a `block`-squared matmul.
    """
    *lead, width = x.shape
    size = block_size(width) if block is None else block
    if width % size:
        raise ValueError(f"width={width} is not a multiple of block={size}")
    y = x.reshape(-1, width // size, size).clone()
    span = 1
    while span < size:
        view = y.reshape(y.shape[0], y.shape[1], size // (2 * span), 2, span)
        left = view[:, :, :, 0, :]
        right = view[:, :, :, 1, :]
        merged = torch.stack((left + right, left - right), dim=3)
        y = merged.reshape(y.shape[0], y.shape[1], size)
        span *= 2
    y = y / math.sqrt(size)
    return y.reshape(*lead, width)


def quantize_int4(x: torch.Tensor, *, eps: float = 1e-5) -> torch.Tensor:
    """Per-token INT4 activation with the paper's absmean scale, straight-through.

    `β = mean(|x|)`, `scale = β/√7` (and `eps` for an all-zero row), values clamped
    to `[-8, 7]` and dequantised by the same `scale` they were divided by. Adding
    `eps` to the divisor while multiplying by the bare scale gave a row below
    `eps·√7` a step it was never multiplied back with, and annihilated it.
    """
    beta = x.detach().abs().mean(dim=-1, keepdim=True)
    scale = beta / math.sqrt(7.0)
    #: `eps` guards only the all-zero row: a floor in absolute units would replace a tiny
    #: row's own step with one it was never multiplied back with, zeroing the row.
    scale = torch.where(scale > 0.0, scale, torch.full_like(scale, eps))
    codes = torch.round(x / scale).clamp(-8, 7)
    return x + (codes * scale - x).detach()


class HBit(nn.Module):
    """Wrap a projection with the rotation and INT4 activation of `H-BitLinear`."""

    def __init__(self, inner: nn.Module, *, bits: int = 4) -> None:
        """Keep the wrapped module's parameters and name, add no state of its own."""
        super().__init__()
        if bits not in (8, 4):
            raise ValueError(f"act bits={bits} is not 8 or 4")
        self.inner = inner
        self.bits = bits
        self.rotated = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Rotate, quantise to 4 bits, then run the wrapped projection."""
        global _rotations
        if self.bits == 4:
            x = hadamard(x)
        self.rotated += 1
        _rotations += 1
        out: torch.Tensor = self.inner(quantize_int4(x))
        return out

    def extra_repr(self) -> str:
        """Show the activation width and the wrapped module."""
        return f"bits={self.bits}, inner={type(self.inner).__name__}"


def wrap(module: nn.Module, *, bits: int = 4) -> HBit:
    """Replace a projection's activation path with the rotated INT4 one."""
    return HBit(module, bits=bits)


def take_rotations() -> int:
    """Return and reset the number of rotated activations since the previous read."""
    global _rotations
    seen = _rotations
    _rotations = 0
    return seen


def apply_to_blocks(blocks: Iterable[Any], bits: int) -> int:
    """Wrap the attention writer and the FFN down projection of every block.

    KDA writes through `proj`, GQA through `o_proj`; both are the layer whose input
    carries the outlier channels the rotation exists to spread. `HBit` holds no
    parameters, so a checkpoint written by the plain arm loads unchanged.
    """
    wrapped = 0
    for module in blocks:
        block = module
        writer = getattr(block.attn, "o_proj", None) or block.attn.proj
        name = "o_proj" if hasattr(block.attn, "o_proj") else "proj"
        setattr(block.attn, name, wrap(writer, bits=bits))
        block.mlp.down = wrap(block.mlp.down, bits=bits)
        wrapped += 1
    return wrapped
