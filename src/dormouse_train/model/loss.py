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
from torch.utils.checkpoint import checkpoint

__all__ = ["LOSS_CHUNK", "chunked_loss", "chunked_slice_loss"]

#: Tokens per cross-entropy chunk: 256 MiB of fp32 logits at vocab 32 768.
LOSS_CHUNK = 2048


def chunked_slice_loss(
    head: nn.Module,
    hidden: torch.Tensor,
    targets: torch.Tensor,
    *,
    width: int,
    weights: torch.Tensor | None = None,
    chunk: int = LOSS_CHUNK,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Whole-window mean CE and one mean per `width`-row slice, from one head pass.

    The scan's per-pass supervision scores contiguous slices of the same stream the main
    loss scores, so the head runs once for both instead of twice over the window. The
    slice means are the main term's own terms: with equal slices the whole mean is their
    mean, and with `weights` each slice is divided by its own supervised mass, which is
    what a per-slice `chunked_loss` call did.
    """
    rows = hidden.shape[0]
    if width < 1 or rows % width:
        raise LoudError(
            f"a slice of {width} rows does not tile the {rows} scored rows",
            "score whole slices, or use chunked_loss when the window has a remainder",
        )
    slices = rows // width
    sums = [hidden.new_zeros((), dtype=torch.float32) for _ in range(slices)]
    masses = [0.0] * slices
    total = hidden.new_zeros((), dtype=torch.float32)
    total_mass = 0.0
    for start in range(0, rows, chunk):
        stop = min(start + chunk, rows)
        logits = cast(torch.Tensor, head(hidden[start:stop]))
        per_token = F.cross_entropy(logits, targets[start:stop], reduction="none")
        if weights is not None:
            per_token = per_token * weights[start:stop]
            total_mass += float(weights[start:stop].sum())
        total = total + per_token.sum()
        for index in range(start // width, (stop - 1) // width + 1):
            low = max(index * width, start) - start
            high = min((index + 1) * width, stop) - start
            sums[index] = sums[index] + per_token[low:high].sum()
            if weights is not None:
                masses[index] += float(weights[start + low : start + high].sum())
    if weights is None:
        return total / rows, [part / width for part in sums]
    if total_mass <= 0.0:
        raise LoudError(
            "the assistant mask selects no targets",
            "the batch carries no assistant turn; check the SFT stream and the role ids",
        )
    for index, mass in enumerate(masses):
        if mass <= 0.0:
            raise LoudError(
                f"scored slice {index} has no supervised target",
                "a pass with no assistant token cannot carry a loss; widen the turns "
                "or score whole slices only",
            )
    return total / total_mass, [part / mass for part, mass in zip(sums, masses, strict=True)]


def _chunk_sum(
    head: nn.Module,
    hidden: torch.Tensor,
    targets: torch.Tensor,
    weights: torch.Tensor | None,
) -> torch.Tensor:
    """One chunk's summed CE; a checkpoint recomputes its logits in the backward."""
    logits = cast(torch.Tensor, head(hidden))
    if weights is None:
        return F.cross_entropy(logits, targets, reduction="sum")
    return (F.cross_entropy(logits, targets, reduction="none") * weights).sum()


def chunked_loss(
    head: nn.Module,
    hidden: torch.Tensor,
    targets: torch.Tensor,
    *,
    weights: torch.Tensor | None = None,
    chunk: int = LOSS_CHUNK,
) -> torch.Tensor:
    """Mean cross-entropy of `targets` under `head(hidden)`, summed in chunks.

    With `weights`, the mean is over the weighted targets instead of every token.

    THE LOGITS OF EVERY CHUNK WOULD OTHERWISE STAY ALIVE UNTIL THE BACKWARD. Autograd
    keeps each chunk's `[chunk, vocab]` fp32 logits, so the loss is O(tokens x vocab):
    32 chunks at 64k tokens is 16 GiB and 512 chunks at 1M is 128 GiB, and no window
    wider than ~48k fits whatever the loop does. A checkpoint keeps the hidden slice and
    recomputes one chunk's logits in the backward, so the loss is O(tokens) memory and
    one extra head pass. Same matmul on the same values: the result is bit-identical.
    """
    total = hidden.new_zeros((), dtype=torch.float32)
    replay = torch.is_grad_enabled() and hidden.requires_grad
    for start in range(0, hidden.shape[0], chunk):
        piece = hidden[start : start + chunk]
        target = targets[start : start + chunk]
        weight = None if weights is None else weights[start : start + chunk]
        if replay:
            total = total + checkpoint(_chunk_sum, head, piece, target, weight, use_reentrant=False)
        else:
            total = total + _chunk_sum(head, piece, target, weight)
    if weights is None:
        return total / hidden.shape[0]
    supervised = weights.sum()
    if float(supervised) <= 0.0:
        raise LoudError(
            "the assistant mask selects no targets",
            "the batch carries no assistant turn; check the SFT stream and the role ids",
        )
    return total / supervised
