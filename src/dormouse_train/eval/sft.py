# SFT held-out loss: mean over assistant targets (`mask.sum()` denominator).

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
