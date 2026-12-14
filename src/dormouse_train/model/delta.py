"""Delta experts: capacity from routing, paid in megabytes instead of hundreds.

A dense layer stores every fact in the same weights, so facts interfere (the Hopfield
bound: ~0.14 patterns per parameter). A mixture of full experts avoids that, but at our
budget 8 full experts give each 2.4 tokens per parameter: undertrained, not a
specialist. A delta expert is the cheap version, a low-rank correction on the *same*
base weights:

    y = base(x) + sum_{i in top-k} g_i * (u_i v_i x)

Rank 32 on 576/2304 costs ~180k parameters, so 32 experts are 1.5% of the base in bytes
at 2 bits and each still sees 300+ tokens per parameter. The router decides per token;
a load-balancing term keeps it from collapsing. An interference lever, not a parameter
lever: the base stays small, routing keeps different data out of the same weights, and
capacity per byte rises.
"""

from __future__ import annotations

import torch
from torch import nn

__all__ = ["DeltaExperts", "load_balance_loss"]


class DeltaExperts(nn.Module):
    """A router plus `experts` low-rank corrections, added to a hidden state."""

    def __init__(
        self,
        d_model: int,
        experts: int,
        rank: int = 32,
        top_k: int = 1,
    ) -> None:
        """Build the router and the per-expert factor pair; the branches start at zero."""
        super().__init__()
        if top_k > experts:
            raise ValueError(f"top_k={top_k} exceeds experts={experts}")
        self.experts = experts
        self.rank = rank
        self.top_k = top_k
        self.router = nn.Linear(d_model, experts, bias=False)
        self.down = nn.Parameter(torch.zeros(experts, d_model, rank))
        self.up = nn.Parameter(torch.zeros(experts, rank, d_model))
        with torch.no_grad():
            self.down.normal_(std=0.02)
            self.up.normal_(std=0.02 / (rank**0.5))

    def forward(self, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """`[b, s, d]` → the correction, the router probabilities and the chosen indices."""
        logits = self.router(hidden)
        probabilities = torch.softmax(logits, dim=-1)
        weights, chosen = probabilities.topk(self.top_k, dim=-1)
        correction = hidden.new_zeros(hidden.shape)
        for slot in range(self.top_k):
            index = chosen[..., slot]
            combine = weights[..., slot].unsqueeze(-1)
            low = torch.einsum("bsd,edr->bse r", hidden, self.down).reshape(
                hidden.shape[0], hidden.shape[1], self.experts, self.rank
            )
            picked = low.gather(2, index.reshape(*index.shape, 1, 1).expand(-1, -1, 1, self.rank))
            out = torch.einsum("bsr,erd->bsd", picked.squeeze(2), self.up)
            correction = correction + combine * out
        return correction, probabilities, chosen


def load_balance_loss(probabilities: torch.Tensor) -> torch.Tensor:
    """Switch-style balance term: uniform usage has the lowest loss, one-hot the highest."""
    usage = probabilities.mean(dim=(0, 1))
    uniform = torch.full_like(usage, 1.0 / usage.numel())
    return ((usage - uniform) ** 2).sum() * usage.numel()
