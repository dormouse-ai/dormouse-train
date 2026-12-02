"""The stack: token table → L pre-norm blocks → RMSNorm → tied head.

    logits = W_emb · norm(block_L( … block_1(W_emb[ids]) … ))

TIED HEAD. The logits' matrix IS the token table, transposed: `head.weight` and
`embed.weight` are the same `Parameter`, so `vocab · d_model` exists once. At 32 768
rows a separate head would be 18.9M more parameters learning "predict token t"
apart from "read token t".

INITIALISATION. Token rows draw `N(0, 1/d_model)` and projections `N(0, 0.02²)`.
A unit-variance table tied to the head would put the logits' standard deviation at
`√d_model` and the initial cross-entropy near 580 at d=576 instead of `ln(32768) ≈
10.4`; RMSNorm is scale-free, so shrinking the rows changes nothing the blocks see.

CHUNKED LOSS. `loss()` projects hidden states into logits in chunks of `LOSS_CHUNK`
tokens and accumulates `cross_entropy(reduction="sum")`, so the `[batch, seq, vocab]`
tensor is never alive at once. A full 8 192-token window at vocab 32 768 would be
1 GiB of fp32 logits; the chunk is 256 MiB at 2 048 tokens. The result is identical
to one `cross_entropy` over the whole batch up to float summation order.

GRADIENT CHECKPOINTING. With `grad_checkpoint=True` each block's activations are
dropped after the forward and recomputed in the backward. The loss and the
gradients are unchanged; the price is a second forward, the gain is an 8k window at
batch 8 on a card that would otherwise need every block's residual stream alive.
The flag is off by default and skipped under `no_grad` (evaluation), where there is
nothing to recompute for.
"""

from __future__ import annotations

import math
from typing import cast

import torch
from dormouse_core.counters import Counters
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ..config import ModelConfig
from .block import Block, RMSNorm

__all__ = ["DormouseModel"]

#: Tokens per cross-entropy chunk: 256 MiB of fp32 logits at vocab 32 768.
LOSS_CHUNK = 2048


class DormouseModel(nn.Module):
    """Decoder-only stack over `config.layers` dense GQA blocks."""

    def __init__(self, config: ModelConfig, *, grad_checkpoint: bool = False) -> None:
        """Build the token table, the blocks, the final norm and the tied head."""
        super().__init__()
        self.config = config
        self.grad_checkpoint = grad_checkpoint
        self.embed = nn.Embedding(config.vocab, config.d_model)
        nn.init.normal_(self.embed.weight, std=1.0 / math.sqrt(config.d_model))
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.layers))
        self.norm = RMSNorm(config.d_model)
        self.head = nn.Linear(config.d_model, config.vocab, bias=False)
        self.head.weight = self.embed.weight

    def forward(self, x: torch.Tensor, counters: Counters | None = None) -> torch.Tensor:
        """`x [batch, seq]` token ids → `logits [batch, seq, vocab]`."""
        return cast(torch.Tensor, self.head(self._hidden(x, counters)))

    def loss(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        *,
        chunk: int = LOSS_CHUNK,
        counters: Counters | None = None,
    ) -> torch.Tensor:
        """Mean token-level cross-entropy of `y` under the stack, logits in chunks."""
        hidden = self._hidden(x, counters).reshape(-1, self.config.d_model)
        targets = y.reshape(-1)
        total = hidden.new_zeros((), dtype=torch.float32)
        for start in range(0, hidden.shape[0], chunk):
            logits = cast(torch.Tensor, self.head(hidden[start : start + chunk]))
            total = total + F.cross_entropy(logits, targets[start : start + chunk], reduction="sum")
        return total / hidden.shape[0]

    def _hidden(self, x: torch.Tensor, counters: Counters | None = None) -> torch.Tensor:
        """`x [batch, seq]` → the final normalised stream `[batch, seq, d_model]`."""
        h = cast(torch.Tensor, self.embed(x))
        for block in self.blocks:
            if self.grad_checkpoint and torch.is_grad_enabled():
                if counters is not None:
                    counters.count("ckpt_blocks")
                h = cast(
                    torch.Tensor,
                    checkpoint(block, h, counters, use_reentrant=False),
                )
            else:
                h = block(h, counters)
        return cast(torch.Tensor, self.norm(h))
