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

import torch

__all__ = ["Scratchpad", "ScratchState"]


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
