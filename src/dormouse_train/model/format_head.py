"""A zero-initialised residual output head: a new format without moving the table.

The tied head has no parameter of its own: `logits = (h @ b.T) @ a.T`, and `a`/`b`
are also the input table. Teaching it a stop token therefore has to move the
embedding, and the measured run did exactly that: SFT loss 2.385 → 22.547 in 60
steps and a model that lost its language. This head is a separate correction:

    logits = base(h) + sigmoid(gate) · up(down(h))

`up.weight` is zero at build time, so the correction is exactly zero at step 0 and
the base logits are untouched. The gate is a learned scalar initialised at
`sigmoid(gate) = 0.5`: not 0, because a zero gate would multiply the gradient into
`up` by zero and the head would never start; `up` is zero, so even a half gate leaves
the step-0 logits exact. The 0.02 start could not move the synthetic arm off a base
rank of three thousand, which is why the measured value is a half. The head reads the
same hidden state the base head reads, after the final norm.
"""

from __future__ import annotations

import math
from typing import cast

import torch
from torch import nn

__all__ = ["GATE_START", "FormatHead"]

#: The residual share at step 0. Small enough that the base logits are intact, and
#: non-zero so the first gradient reaches `up` instead of being multiplied by zero.
GATE_START = 0.5


class FormatHead(nn.Module):
    """`base(hidden) + sigmoid(gate) · up(down(hidden))`, with `up` drawn to zero."""

    def __init__(
        self, base: nn.Module, rank: int, d_model: int, vocab: int, extra: int = 0
    ) -> None:
        """Build the correction around `base`; keep `base` out of the module tree."""
        super().__init__()
        if rank < 1:
            raise ValueError(f"format_rank={rank} keeps no direction")
        #: A tuple, not a submodule: registering the tied head would duplicate the
        #: shared `embed.weight` into the checkpoint under a second name.
        self._base = (base,)
        self.rank = rank
        self.down = nn.Linear(d_model, rank, bias=False)
        self.up = nn.Linear(rank, vocab, bias=False)
        #: Zero, not small: at step 0 the correction has to be exactly zero so the
        #: held-out loss of a format run starts at the base model's own number.
        nn.init.zeros_(self.up.weight)
        #: `logit(GATE_START)` is the gate whose sigmoid is 0.02.
        self.gate = nn.Parameter(torch.tensor(math.log(GATE_START / (1.0 - GATE_START))))

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        """`hidden [..., d_model]` → logits `[..., vocab]`, base plus the correction."""
        base = cast(torch.Tensor, self._base[0](hidden))
        correction = cast(torch.Tensor, self.up(self.down(hidden)))
        if correction.shape[-1] > base.shape[-1]:
            #: The base cannot answer with the new ids at all, so its logits are padded
            #: with zeros and the correction alone decides them. Padding with a finite
            #: floor would make a new id unreachable by the base's own scale.
            base = torch.nn.functional.pad(base, (0, correction.shape[-1] - base.shape[-1]))
        return base + torch.sigmoid(self.gate) * correction

    def extra_repr(self) -> str:
        """Show the width and the gate the correction starts at."""
        return f"rank={self.rank}, gate={float(torch.sigmoid(self.gate)):.4f}"
