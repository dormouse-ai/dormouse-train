"""The vision interface: a two-layer map from a placeholder pair into the stream.

`config.vision` is an interface, not an encoder. The first `vision_tokens` positions of
every row are placeholders whose embedding is concatenated with the matching
`[batch, vision_tokens, d_model]` feature and mapped back into the stream by `Projector`.
The loss drops those positions, because a placeholder predicts no token. `vision=False`
builds no projector, so the state dict stays the text-only one.
"""

from __future__ import annotations

from typing import cast

import torch
from torch import nn
from torch.nn import functional as F

from .block import INIT_STD

__all__ = ["Projector"]


class Projector(nn.Module):
    """Two-layer MLP from a `[placeholder; vision feature]` pair into the stream.

    Both halves are `d_model` wide, so the input is `2·d_model` and the output is the
    `d_model` written where the placeholder token sat. The encoder itself is not part
    of this stack: features arrive from outside, so the interface holds no vision
    weights until one is chosen.
    """

    def __init__(self, d_model: int) -> None:
        """Build the two bias-free projections, drawn like the block's projections."""
        super().__init__()
        self.d_model = d_model
        self.inp = nn.Linear(2 * d_model, d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)
        nn.init.normal_(self.inp.weight, std=INIT_STD)
        nn.init.normal_(self.out.weight, std=INIT_STD)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """`x [batch, vision_tokens, 2·d_model]` → `[batch, vision_tokens, d_model]`."""
        return cast(torch.Tensor, self.out(F.silu(self.inp(x))))
