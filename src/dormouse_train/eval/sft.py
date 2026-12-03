"""Held-out loss for SFT: the mean over assistant targets, not over prompts.

The denominator is `mask.sum()` — the number of supervised tokens — because that is
what the training loss divided by. Reporting the plain token mean would mix prompt
tokens into the number and make an SFT curve incomparable with its own training loss.
"""

from __future__ import annotations

import torch
from dormouse_core.errors import LoudError

from ..data.sft import SFTBin
from ..model.model import DormouseModel

__all__ = ["sft_heldout_loss"]


def sft_heldout_loss(
    model: DormouseModel,
    tokens: SFTBin,
    *,
    batches: int,
    batch: int,
    seq_len: int,
    seed: int,
    device: torch.device | str = "cpu",
) -> float:
    """Mean cross-entropy over the assistant targets of `batches` held-out windows.

    The windows tile the stream without overlap and `seed` no longer selects them; it
    stays in the signature because every caller already passes it.
    """
    if batches < 1:
        raise LoudError(
            f"batches={batches} evaluates nothing",
            "evaluate at least one batch; a loss over zero tokens is not a measurement",
        )
    target = torch.device(device)
    was_training = model.training
    model.eval()
    total = 0.0
    seen = 0
    try:
        with torch.no_grad():
            for index in range(batches):
                x, y, mask = tokens.eval_batch(index, batch, seq_len)
                x, y, mask = x.to(target), y.to(target), mask.to(target)
                supervised = int(mask.sum())
                total += float(model.loss(x, y, mask=mask)) * supervised
                seen += supervised
    finally:
        # Scoring is not a mode switch for the caller: the trainer evaluates in the
        # middle of a run and resumes training with whatever mode it had.
        model.train(was_training)
    return total / seen
