"""A lag-one scratchpad between loop passes: pass t reads what pass t-1 wrote.

The loop's measured failure is that repeating the block on the state it was handed lands
on a fixed point by pass two. The scratchpad does not change that map; it changes the
input. Pass t writes its result into cell t and adds cell t-1's entry back into its own
output, so the input of pass t is the output of pass t-1 plus the output of pass t-2.
There is no fixed point to converge to, because the map is never handed the same tensor
twice.

The address is the pass index, so the mechanism adds no parameters. Cells hold tensors,
not weights: `cells` is the pass history the recurrence can reach, and it is dropped when
the forward ends.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
from dormouse_core.counters import Counters

__all__ = ["ScratchState", "Scratchpad"]


@dataclass
class ScratchState:
    """The cells written this forward, one tensor per pass index modulo `cells`."""

    cells: list[torch.Tensor | None] = field(default_factory=list)
    #: Every pass index written, in order. Distinct slots are what "the head moved"
    #: means; a repeated index would mean the scratchpad overwrote its own input.
    written: list[int] = field(default_factory=list)


class Scratchpad:
    """A fixed bank of per-token cells addressed by pass index."""

    def __init__(self, cells: int) -> None:
        """A ring of `cells` slots; two is the minimum that can hold t and t-1."""
        self.cells = int(cells)

    def init(self) -> ScratchState:
        """An empty tape: every slot unwritten."""
        return ScratchState(cells=[None] * self.cells)

    def slot(self, index: int) -> int:
        """The cell pass `index` occupies in the ring."""
        return index % self.cells

    def write(self, state: ScratchState, index: int, value: torch.Tensor) -> None:
        """Store one pass's result at its own address."""
        state.cells[self.slot(index)] = value
        state.written.append(index)

    def read(self, state: ScratchState, index: int) -> torch.Tensor | None:
        """The entry pass `index` left behind, or None before the first pass."""
        if index < 0:
            return None
        return state.cells[self.slot(index)]


def apply_scratchpad(
    model: Any, h: torch.Tensor, counters: Counters | None, pass_index: int
) -> torch.Tensor:
    """Write this pass's state to its cell and add the previous pass's entry back.

    The write is the result the block just produced and the read is the entry pass
    `pass_index - 1` wrote, so the two addresses differ by exactly one. Pass t is handed
    the output of pass t-1 plus the output of pass t-2; it is never handed the tensor its
    own block map was applied to, which is the fixed point the loop falls into.

    The read is a tensor from the previous pass, so the backward crosses passes through
    it as well: the extra depth is trainable, not a detached cache. `model` is the
    engine stack; only the scratch attributes are read, so a sandbox harness can hand
    in any object with them.
    """
    pad = model.scratch
    if pad is None:
        return h
    state = model.scratch_state
    if state is None:
        state = pad.init()
        model.scratch_state = state
    shape = h.shape
    flat = h.reshape(-1, shape[-1])
    pad.write(state, pass_index, flat)
    if counters is not None:
        counters.count("scratch_write")
    previous = pad.read(state, pass_index - 1)
    if previous is None:
        return h
    flat = flat + previous
    if counters is not None:
        counters.count("scratch_read")
    out: torch.Tensor = flat.reshape(shape)
    return out
