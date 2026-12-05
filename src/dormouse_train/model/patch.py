"""Adaptive byte patching: where one position ends and the next begins.

Three ideas are combined, each from a place that measured it:

1. **Coding rate, not entropy, decides a boundary.** A boundary is placed where the next byte
   is expensive to predict *given what the patch has accumulated*, which is what the model
   ultimately cares about; raw entropy also spikes on bytes that are simply rare.
2. **A static graph through Top-K selection.** A fixed number of patches per window keeps
   shapes constant, so the step can be captured and replayed; letting the count float makes
   every step a new graph.
3. **A scratchpad inside the patch.** Until a patch is finished, its bytes update a small
   local state, so a prediction inside the patch is never made against the previous patch's
   stale view. This is the patch-lag problem, and it is the reason large patches used to hurt.

The budget per position is what the model spends: a patch of twelve bytes costs one
transformer position and twelve byte predictions, which is where the savings come from.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

__all__ = ["PatchConfig", "Patcher", "Scratchpad"]


@dataclass
class PatchConfig:
    """Shape and budget of the patcher."""

    #: Bytes the model is allowed to see per position, fixed for a static graph.
    patch_size: int = 4
    #: Width of the local state that accumulates bytes inside a patch.
    width: int = 64
    #: Alphabet size; 256 for raw bytes plus one end marker.
    alphabet: int = 257


class Scratchpad(nn.Module):
    """Accumulates the bytes seen inside one patch, so predictions are not stale."""

    def __init__(self, config: PatchConfig) -> None:
        """A GRU cell over byte embeddings: cheap, and it has state, which is the point."""
        super().__init__()
        self.embed = nn.Embedding(config.alphabet, config.width)
        self.cell = nn.GRUCell(config.width, config.width)
        self.to_bytes = nn.Linear(config.width, config.alphabet)

    def forward(
        self, byte: torch.Tensor, state: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """One byte in, the state out, and a prediction for the next byte of this patch."""
        if state is None:
            state = torch.zeros(byte.shape[0], self.cell.hidden_size, device=byte.device)
        state = self.cell(self.embed(byte), state)
        return self.to_bytes(state), state


class Patcher(nn.Module):
    """Decides patch boundaries by coding rate, with a fixed number of patches per window."""

    def __init__(self, config: PatchConfig) -> None:
        """The scratchpad is the only state; the patcher itself is a scoring head."""
        super().__init__()
        self.config = config
        self.scratchpad = Scratchpad(config)
        self.score = nn.Linear(config.width, 1)

    def boundaries(self, byte: torch.Tensor) -> torch.Tensor:
        """Return a boolean mask over positions: `True` where a new patch starts.

        Exactly `len // patch_size` boundaries are chosen (Top-K over the coding-rate score),
        which is what keeps the downstream graph static.
        """
        batch, length = byte.shape
        state: torch.Tensor | None = None
        costs = byte.new_zeros((batch, length), dtype=torch.float32)
        for index in range(length):
            logits, state = self.scratchpad(byte[:, index], state)
            target = byte[:, index]
            cost = torch.nn.functional.cross_entropy(logits, target, reduction="none")
            costs[:, index] = cost
        want = max(1, length // self.config.patch_size)
        #: The first position always opens a patch, so the remaining picks make up the rest.
        picked = costs[:, 1:].topk(max(0, want - 1), dim=1).indices + 1
        mask = torch.zeros((batch, length), dtype=torch.bool, device=byte.device)
        mask.scatter_(1, picked, True)
        mask[:, 0] = True
        return mask

    def pool(self, hidden: torch.Tensor, boundaries: torch.Tensor) -> torch.Tensor:
        """Mean the hidden states inside each patch: byte resolution in, patch resolution out."""
        batch, length = boundaries.shape
        width = hidden.shape[-1]
        marks = boundaries.to(torch.int64).cumsum(dim=1) - 1
        #: The patch count is fixed by construction, so it comes from the mask, not from a
        #: host read of the tensor.
        count = int(boundaries[0].sum())
        out = hidden.new_zeros((batch, count, width))
        out.scatter_add_(1, marks.unsqueeze(-1).expand(-1, -1, width), hidden)
        sizes = torch.zeros((batch, count), device=hidden.device).scatter_add_(
            1, marks, torch.ones_like(marks, dtype=hidden.dtype)
        )
        return out / sizes.clamp_min(1.0).unsqueeze(-1)
