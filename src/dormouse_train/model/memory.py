"""A memory bank written during pretraining, so the context stops being the memory.

A transformer's memory is its context: every token of history costs KV cache, and the
window is the wall. This module replaces that with a fixed-size bank of cells that the
model writes to at the end of every chunk and reads at the start of the next one. The
write is learned from the plain next-token loss, with no teacher: writing is useful only
if it makes the next chunk easier to predict.

Shape of the computation, per chunk:

    read  = bank.read(state)                 [batch, d_model]
    h     = embed(chunk) + gate * read       the history enters as one vector, not as KV
    h     = stack(h)
    state = bank.write(state, pool(h))       one cell update per chunk

Cost is constant in the number of chunks, which is what makes a 100k-token document fit
the same 16 GB as a 2k one.
"""

from __future__ import annotations

from typing import cast

import torch
from torch import nn

__all__ = ["ChunkMemory", "MemoryBank"]


class MemoryBank(nn.Module):
    """Read and write heads over a fixed number of cells; the state travels with the caller."""

    def __init__(self, cells: int, d_model: int) -> None:
        """Build both heads; the cells themselves are created per batch in `init`."""
        super().__init__()
        self.cells = cells
        self.d_model = d_model
        self.read_key = nn.Linear(d_model, d_model, bias=False)
        self.erase = nn.Linear(d_model, d_model, bias=False)
        self.add = nn.Linear(d_model, d_model, bias=False)
        self.gate = nn.Linear(d_model, 1)

    def init(self, batch: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """An empty bank: zero cells, so the first chunk sees no history."""
        return torch.zeros(batch, self.cells, self.d_model, device=device, dtype=dtype)

    def read(self, state: torch.Tensor, query: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Content address: cosine scores over cells, softmax, weighted sum."""
        key = torch.nn.functional.normalize(self.read_key(query), dim=-1)
        cells = torch.nn.functional.normalize(state, dim=-1)
        weights = torch.softmax(torch.einsum("bd,bcd->bc", key, cells) * 8.0, dim=-1)
        return torch.einsum("bc,bcd->bd", weights, state), weights

    def write(self, state: torch.Tensor, summary: torch.Tensor) -> torch.Tensor:
        """Erase then add, gated by the summary, so a chunk can clear as well as fill."""
        weights = torch.softmax(
            torch.einsum(
                "bd,bcd->bc",
                torch.nn.functional.normalize(summary, dim=-1),
                torch.nn.functional.normalize(state, dim=-1),
            )
            * 8.0,
            dim=-1,
        )
        erase = torch.sigmoid(self.erase(summary))
        add = torch.tanh(self.add(summary))
        keep = 1.0 - weights.unsqueeze(-1) * erase.unsqueeze(1)
        return state * keep + weights.unsqueeze(-1) * add.unsqueeze(1)


class ChunkMemory(nn.Module):
    """The bank plus the projection that folds a read vector back into the stream."""

    def __init__(self, cells: int, d_model: int) -> None:
        """`cells` is the whole memory: 1024 cells hold 1024 chunk summaries."""
        super().__init__()
        self.bank = MemoryBank(cells, d_model)
        self.project = nn.Linear(d_model, d_model, bias=False)
        nn.init.zeros_(self.project.weight)

    def fold(self, state: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
        """`[batch, d_model]` additive write for the stream; zero at init, so a fresh
        model is exactly the model without memory and the gate opens as it becomes useful."""
        value, _ = self.bank.read(state, query)
        return cast(torch.Tensor, self.project(value))

    def update(self, state: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        """Summarise a chunk by its mean hidden state and write it into the bank."""
        return self.bank.write(state, hidden.mean(dim=1))
