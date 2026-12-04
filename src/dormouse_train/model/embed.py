"""A factorised token table: `a[vocab, rank] @ b[rank, d_model]`.

THE STORAGE. A dense table stores `vocab·d_model` rows; the factors store
`rank·(vocab + d_model)`. At `vocab=32768`, `d_model=576`, `rank=128` that is 4.3M
values instead of 18.9M.

THE TIED HEAD. The logits' matrix is the same table, so the head reads the two factors
in place: `hidden @ (a·b).T = (hidden @ b.T) @ a.T`. The factored order is used because
it never materialises the `[vocab, d_model]` product; no second parameter is stored and
the embedding gradient and the head gradient meet in the same `a`/`b`.
"""

from __future__ import annotations

import math

import torch
from torch import nn

__all__ = ["FactoredEmbedding", "FactoredHead"]

#: Two public classes: the table and its tied read.
__concepts__ = ("FactoredEmbedding", "FactoredHead")


class FactoredEmbedding(nn.Module):
    """The token table as two bias-free factors, drawn to the dense row variance."""

    def __init__(
        self,
        vocab: int,
        rank: int,
        d_model: int,
        *,
        device: torch.device | str | None = None,
    ) -> None:
        """Draw `a [vocab, rank]` and `b [rank, d_model]` so a row has variance `1/d_model`."""
        super().__init__()
        if rank < 1:
            raise ValueError(f"embed rank={rank} keeps no direction")
        self.vocab = vocab
        self.rank = rank
        self.d_model = d_model
        self.a = nn.Parameter(torch.randn(vocab, rank, device=device) * (1.0 / math.sqrt(rank)))
        self.b = nn.Parameter(
            torch.randn(rank, d_model, device=device) * (1.0 / math.sqrt(d_model))
        )

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        """`ids [...]` → `[..., d_model]` through the two factors."""
        return self.a[ids] @ self.b

    def project(self, hidden: torch.Tensor) -> torch.Tensor:
        """`hidden [..., d_model]` → logits `[..., vocab]` without a dense table."""
        return (hidden @ self.b.T) @ self.a.T

    def extra_repr(self) -> str:
        """Show the shapes the bill is quoted for."""
        return f"vocab={self.vocab}, rank={self.rank}, d_model={self.d_model}"


class FactoredHead(nn.Module):
    """The tied read of a `FactoredEmbedding`; it holds no parameters of its own."""

    def __init__(self, table: FactoredEmbedding) -> None:
        """Keep the table outside the module tree so the checkpoint has one copy."""
        super().__init__()
        #: A tuple, not a submodule: registering it would duplicate `embed.a`/`embed.b`.
        self._table = (table,)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        """`hidden [..., d_model]` → logits `[..., vocab]` from the shared factors."""
        return self._table[0].project(hidden)
