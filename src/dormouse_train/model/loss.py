"""Chunked cross-entropy: one logits chunk alive at a time, optional token mask.

Shared by the pretrain loss (every target) and the SFT loss (assistant targets only),
so the two paths cannot drift in chunking or reduction. `weights` is the per-target
mask after `.to(torch.float32)`; a mask that selects nothing is refused before the
division, because a zero denominator would make the loss NaN and the run silent.
"""

from __future__ import annotations

from typing import cast

import torch
from dormouse_core.errors import LoudError
from torch import nn
from torch.nn import functional as F

__all__ = ["LOSS_CHUNK", "chunked_loss"]

#: Tokens per cross-entropy chunk: 256 MiB of fp32 logits at vocab 32 768.
LOSS_CHUNK = 2048


def chunked_loss(
    head: nn.Linear,
    hidden: torch.Tensor,
    targets: torch.Tensor,
    *,
    weights: torch.Tensor | None = None,
    chunk: int = LOSS_CHUNK,
) -> torch.Tensor:
    """Mean cross-entropy of `targets` under `head(hidden)`, summed in chunks.

    With `weights`, the mean is over the weighted targets instead of every token.
    """
    total = hidden.new_zeros((), dtype=torch.float32)
    for start in range(0, hidden.shape[0], chunk):
        logits = cast(torch.Tensor, head(hidden[start : start + chunk]))
        target = targets[start : start + chunk]
        if weights is None:
            total = total + F.cross_entropy(logits, target, reduction="sum")
        else:
            per_token = F.cross_entropy(logits, target, reduction="none")
            total = total + (per_token * weights[start : start + chunk]).sum()
    if weights is None:
        return total / hidden.shape[0]
    supervised = weights.sum()
    if float(supervised) <= 0.0:
        raise LoudError(
            "the assistant mask selects no targets",
            "the batch carries no assistant turn; check the SFT stream and the role ids",
        )
    return total / supervised
