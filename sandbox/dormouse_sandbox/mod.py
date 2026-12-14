"""Mixture-of-Depths: a per-block top-k router over tokens (Raposo et al. 2024).

THE MECHANISM. A block's router emits one scalar per token:

    r_i = sigmoid(w^T x_i + b)

The top-C tokens of each sequence run the block; the rest take the residual. The
selected tokens receive the block's *update* weighted by the router:

    x_i' = x_i + r_i (f(x_i) - x_i)   if i is in top-C
    x_i' = x_i                        otherwise

so the router sits on the gradient path. `f` is the whole pre-norm block.

CAPACITY. C = capacity x seq is fixed before the step, which is the point: tensor
sizes stay static and the FLOP saving is known ahead of time (MoD §3.1). At
capacity 1.0 every token is selected; with r = 1 the block is the dense arm.

AUXILIARY LOSS. Top-k over a sequence is non-causal, so at inference a token
cannot see whether a later token will outrank it. The binary cross-entropy
between r and the selection mask teaches the router to approximate that decision
from the token alone (MoD §3.5). It is a router regulariser, not a balancing
loss: top-k already balances.

SKIPPED TOKENS. Gather/scatter leaves them bit-identical to the input; the
backward still reaches their embeddings through the residual.

POSITIONS. Selected tokens are compacted before the block, in original order (the
router's top-k is sorted by position, not score), so RoPE rotates by the
compacted index and a KDA block sees contiguous chunks. Below capacity 1.0 the
rotation still uses the compacted index rather than the original one (upgrade
path: thread original positions through Block/GQA).

`multiple` rounds C up to a kernel tile (KDA's chunk); a capacity below one tile
therefore selects one tile, the smallest unit the block can run.
"""

from __future__ import annotations

from typing import cast

import torch
from dormouse_core.counters import Counters
from dormouse_core.errors import LoudError
from torch import nn
from torch.nn import functional as F

from dormouse_train.config import ModelConfig
from dormouse_train.model.block import Block

__all__ = ["MoDBlock", "MoDRouter"]

#: Two classes: the router and the block that carries it.
__concepts__ = ("MoDRouter", "MoDBlock")


class MoDRouter(nn.Module):
    """One scalar per token, top-C per sequence, and the router's BCE target."""

    def __init__(self, d_model: int, capacity: float = 0.5, *, multiple: int = 1) -> None:
        """Build the scalar router; weights start neutral so the gate is 0.5."""
        super().__init__()
        if not 0.0 < capacity <= 1.0:
            raise LoudError(
                f"MoDRouter(capacity={capacity})",
                "capacity is the fraction of tokens the block processes, in (0, 1]",
            )
        if multiple < 1:
            raise LoudError(
                f"MoDRouter(multiple={multiple})",
                "a tile of zero tokens cannot be run",
            )
        self.capacity = float(capacity)
        self.multiple = multiple
        self.linear = nn.Linear(d_model, 1, bias=True)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def plan(self, seq: int) -> int:
        """How many tokens one sequence sends through the block."""
        if self.capacity >= 1.0:
            return seq
        k = max(1, round(self.capacity * seq))
        if self.multiple > 1:
            if seq < self.multiple:
                raise LoudError(
                    f"seq={seq} is shorter than the KDA tile {self.multiple}",
                    "a routed KDA block rounds its budget up to a whole chunk; "
                    "shorten kda_chunk or keep the block dense",
                )
            k = max(self.multiple, (k // self.multiple) * self.multiple)
        return min(k, seq)

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(indices [b, k], probabilities [b, seq], aux loss)`."""
        batch, seq, _ = h.shape
        logit = self.linear(h).squeeze(-1)
        probability = torch.sigmoid(logit)
        k = self.plan(seq)
        index = probability.topk(k, dim=1).indices
        target = probability.new_zeros(batch, seq).scatter(1, index, 1.0)
        aux = F.binary_cross_entropy_with_logits(logit, target)
        return index, probability, aux


class MoDBlock(nn.Module):
    """A dense block behind a top-k router; the skipped tokens are the residual."""

    def __init__(self, config: ModelConfig, kind: str = "gqa", *, capacity: float = 0.5) -> None:
        """Build the routed block; KDA needs its capacity rounded to a chunk."""
        super().__init__()
        multiple = config.kda_chunk if kind == "kda" else 1
        self.router = MoDRouter(config.d_model, capacity, multiple=multiple)
        self.block = Block(config, kind)

    def forward(
        self,
        x: torch.Tensor,
        counters: Counters | None = None,
        positions: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Route the top-k tokens through the block, return `(stream, aux loss)`.

        `positions` is forwarded so the routed block sees the same position ids it would
        see un-routed; without it a packed document would restart RoPE at the wrong row.
        """
        index, probability, aux = self.router(x)
        batch, k = index.shape
        width = x.shape[-1]
        if self.router.capacity >= 1.0:
            # Dense arm: top-k covers every position, so no permutation. Running the
            # block on the original order is what keeps positions and KDA chunks right.
            written = cast(torch.Tensor, self.block(x, counters, positions))
            if counters is not None:
                counters.count("mod_tokens", batch * k)
            return x + probability.unsqueeze(-1) * (written - x), aux
        #: Position order, not router order: a KDA block tiles the compacted stream
        #: into fixed chunks, so a score-sorted gather would mix tokens across chunks.
        index = torch.sort(index, dim=1).values
        gather = index.unsqueeze(-1).expand(batch, k, width)
        selected = torch.gather(x, 1, gather)
        written = cast(torch.Tensor, self.block(selected, counters, positions))
        weight = torch.gather(probability, 1, index).unsqueeze(-1)
        updated = selected + weight * (written - selected)
        stream = x.clone().scatter(1, gather, updated)
        if counters is not None:
            counters.count("mod_tokens", batch * k)
            counters.count("mod_skipped", batch * (x.shape[1] - k))
        return stream, aux
