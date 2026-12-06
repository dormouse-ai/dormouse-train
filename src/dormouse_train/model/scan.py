"""Reading a window in slices, one per pass, with the recurrent carry moved forward.

Every other loop form re-reads the same slice, so the second pass has nothing new to add and
the measurement says so: one pass beats twelve on heldout BPB. A scan gives each pass new
tokens, so the memory of the document is O(1) in its length while the cost stays one pass per
token.
"""

from __future__ import annotations

from typing import Any

import torch
from dormouse_core.counters import Counters

from .delta import load_balance_loss

__all__ = ["scan"]


def scan(model: Any, h: torch.Tensor, counters: Counters | None) -> torch.Tensor:
    """Read the window once, in `loop_passes` slices, carrying the state forward.

    Every other loop form re-reads the same slice, so the second pass has nothing new to add
    and the measurement says so: one pass beats twelve on BPB. A scan gives each pass new
    tokens and lets the recurrent carry move information between them, so the cost stays one
    pass per token while the memory of the document is O(1) in its length.
    """
    passes = int(model.config.loop_passes)
    length = h.shape[1]
    if passes < 2 or length % passes:
        return h
    width = length // passes
    pieces = h.reshape(h.shape[0], passes, width, h.shape[-1])
    carries: list[torch.Tensor | None] = [None] * len(model.blocks)
    out: list[torch.Tensor] = []
    for index in range(passes):
        stream = pieces[:, index]
        for slot, block in enumerate(model.blocks):
            stream, carries[slot] = block.run(stream, counters, carries[slot])
        if model.experts is not None:
            correction, probabilities, _ = model.experts(stream)
            stream = stream + correction
            model._aux.append((load_balance_loss(probabilities), model.config.delta_balance))
        out.append(stream)
        if counters is not None:
            counters.count("loop_scan")
    merged: torch.Tensor = torch.stack(out, dim=1).reshape(h.shape)
    return merged
