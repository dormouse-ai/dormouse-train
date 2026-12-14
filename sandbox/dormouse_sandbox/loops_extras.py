"""Loop arms beyond the plain pass loop: pass attention, dual streams, distillation.

The engine keeps only the plain pass loop (a window traversed `loop_passes` times,
gate-blended). These are the policies that were measured beside it and are kept here
so an arm can be re-measured without resurrecting it from git history.
"""

from __future__ import annotations

from typing import cast

import torch
from torch import nn

__all__ = ["PassAttention", "StreamExchange", "distill", "token_entropy"]

#: Width of the two-stream exchange's q/k/v; 64 keeps the coupling at ~0.2M numbers.
EXCHANGE_RANK = 64

#: The block init std; the exchange must not consume the global seed.
INIT_STD = 0.02


def token_entropy(model: object, hidden: torch.Tensor, chunk: int = 512) -> torch.Tensor:
    """Per-token entropy of `head(norm(hidden))`, as a routing signal.

    No gradient is kept: the selection is a fixed quantile, and a pass-1 head graph
    would hold `[tokens, vocab]` logits for the backward. Chunked so the probe does
    not build the full-vocabulary tensor in one allocation.
    """
    rows = hidden.reshape(-1, hidden.shape[-1])
    span = max(1, min(int(chunk), rows.shape[0]))
    out = hidden.new_zeros((rows.shape[0],), dtype=torch.float32)
    with torch.no_grad():
        scored = model.norm(rows.detach())  # type: ignore[attr-defined]
        for start in range(0, rows.shape[0], span):
            logits = model.head(scored[start : start + span]).float()  # type: ignore[attr-defined]
            log_probs = torch.log_softmax(logits, dim=-1)
            out[start : start + span] = -(log_probs.exp() * log_probs).sum(dim=-1)
    return out.reshape(hidden.shape[0], hidden.shape[1])


class PassAttention(nn.Module):
    """Let each pass read the whole trajectory, not only the state it was handed.

    A fixed-point iteration that uses only the last iterate converges linearly; using the
    history is what Anderson acceleration does, and here it is one small attention over at
    most `loop_passes` states, so the cost is eight vectors of `d_model` per position.
    """

    def __init__(self, d_model: int) -> None:
        """Four projections, no bias: the mixing must be scale-free at init."""
        super().__init__()
        self.q = nn.Linear(d_model, d_model, bias=False)
        self.k = nn.Linear(d_model, d_model, bias=False)
        self.v = nn.Linear(d_model, d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)
        nn.init.zeros_(self.out.weight)

    def forward(self, hidden: torch.Tensor, history: list[torch.Tensor]) -> torch.Tensor:
        """`hidden [b, s, d]` plus a read of `history`; zero at init, so the loop is unchanged."""
        if not history:
            return hidden.new_zeros(hidden.shape)
        query = self.q(hidden).unsqueeze(2)
        keys = torch.stack([self.k(state) for state in history], dim=2)
        values = torch.stack([self.v(state) for state in history], dim=2)
        scores = (query * keys).sum(-1) / (hidden.shape[-1] ** 0.5)
        weights = torch.softmax(scores, dim=-1).unsqueeze(-1)
        return cast(torch.Tensor, self.out((weights * values).sum(dim=2)))


class StreamExchange(nn.Module):
    """Couple the two loop streams: a 2-way attention at every position.

    Each stream queries the pair and reads a low-rank value (`d -> rank -> d`), so the
    exchange costs no sequence-axis work. `offset` breaks the symmetry of two streams
    that start from the same embedding: with identical inputs every block would apply
    the same function twice and the pair would stay identical for the whole run. The
    gate mixes the pair into the one state the head reads; zero-init makes the output
    their mean at step 0, so the first pass sees the plain window.
    """

    def __init__(self, d_model: int, streams: int, rank: int = EXCHANGE_RANK) -> None:
        """Four low-rank projections, the stream offset and the output gate."""
        super().__init__()
        self.streams = streams
        self.rank = rank
        self.q = nn.Linear(d_model, rank, bias=False)
        self.k = nn.Linear(d_model, rank, bias=False)
        self.v = nn.Linear(d_model, rank, bias=False)
        self.out = nn.Linear(rank, d_model, bias=False)
        for layer in (self.q, self.k, self.v):
            nn.init.normal_(layer.weight, std=INIT_STD)
        nn.init.zeros_(self.out.weight)
        self.offset = nn.Parameter(torch.zeros(streams, d_model))
        nn.init.normal_(self.offset[1:], std=INIT_STD)
        self.gate = nn.Linear(d_model, 1)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """`[streams, batch, seq, d]` plus each stream's read of the other, same shape."""
        query = self.q(x)
        key = self.k(x)
        value = self.v(x)
        scores = torch.einsum("ibsd,jbsd->ijbs", query, key) * self.rank**-0.5
        weights = torch.softmax(scores, dim=0)
        mixed = torch.einsum("ijbs,jbsd->ibsd", weights, value)
        return cast(torch.Tensor, x + self.out(mixed))

    def combine(self, x: torch.Tensor) -> torch.Tensor:
        """The gate-weighted mean of the streams: `[streams, b, s, d] -> [b, s, d]`."""
        gate = torch.sigmoid(self.gate(x))
        return (gate * x).sum(dim=0) / gate.sum(dim=0)


def distill(
    head: torch.nn.Module, teacher: torch.Tensor, student: torch.Tensor, chunk: int
) -> torch.Tensor:
    """Mean KL from the settled pass to an earlier one, over token chunks."""
    #: The caller keeps pass states at [batch, seq, d] while the final state is [batch*seq, d];
    #: both are flattened here so the chunk slices rows of the same axis for every batch item.
    if teacher.dim() == 3:
        teacher = teacher.reshape(-1, teacher.shape[-1])
    if student.dim() == 3:
        student = student.reshape(-1, student.shape[-1])
    total = teacher.new_zeros(())
    tokens = 0
    for start in range(0, teacher.shape[0], chunk):
        t = teacher[start : start + chunk]
        s = student[start : start + chunk]
        total = total + torch.nn.functional.kl_div(
            torch.log_softmax(head(s), dim=-1),
            torch.softmax(head(t), dim=-1),
            reduction="sum",
        )
        tokens += t.shape[0]
    return total / tokens
