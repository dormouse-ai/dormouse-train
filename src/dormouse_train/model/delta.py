"""Delta experts: capacity from routing, paid in a few megabytes instead of a few hundred.

A dense layer stores every fact in the same weights, so the facts interfere: the Hopfield
bound puts a dense memory at roughly 0.14 patterns per parameter. A mixture of full experts
avoids that by giving each expert its own weights, but at our budget it is the wrong trade:
8 full experts give each one 2.4 tokens per parameter, which is an undertrained expert, not
a specialist.

A delta expert is the cheap version. Every expert is a low-rank correction on the *same*
base weights:

    y = base(x) + sum_{i in top-k} g_i * (u_i v_i x)

With `rank=32` on a 576/2304 model an expert costs about 180k parameters, so 32 of them are
1.5% of the base in bytes at 2 bits, and each one still sees 300+ tokens per parameter. The
router decides per token; a load-balancing term keeps it from collapsing onto one expert.

This is the interference lever, not a parameter lever: the base stays small, the routing
keeps different data out of the same weights, and the capacity per byte rises.
"""

from __future__ import annotations

import torch
from torch import nn

__all__ = ["DeltaExperts", "load_balance_loss"]

#: Tokens per routed-expert gather. The selected weights are `[tokens, d, rank]`, so a
#: whole 8k window would keep 2.5 GB alive; 512 tokens bound the temporary at 50 MB.
_GATHER = 512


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
        """`[b, s, d]` → the correction, the router probabilities and the chosen indices.

        The selected expert is projected, not every expert: the router picks one row of
        `down` and the matching `up` per token, so the correction is `g · u_i v_i x`.
        The old read built `low` for all `experts` and then contracted `up` over every
        expert as well, which was 32x the arithmetic and a different function (every
        `up` received the same gradient, chosen or not).

        The gather is chunked over tokens: the selected rows are `[tokens, d, rank]`, and
        a whole long window of them is the one place this read is not cheap.
        """
        logits = self.router(hidden)
        probabilities = torch.softmax(logits, dim=-1)
        weights, chosen = probabilities.topk(self.top_k, dim=-1)
        flat = hidden.reshape(-1, hidden.shape[-1])
        correction = hidden.new_zeros(hidden.shape)
        for slot in range(self.top_k):
            index = chosen[..., slot].reshape(-1)
            combine = weights[..., slot].reshape(-1, 1)
            parts: list[torch.Tensor] = []
            for start in range(0, flat.shape[0], _GATHER):
                stop = start + _GATHER
                picked = index[start:stop]
                low = torch.bmm(flat[start:stop].unsqueeze(1), self.down[picked]).squeeze(1)
                out = torch.bmm(low.unsqueeze(1), self.up[picked]).squeeze(1)
                parts.append(combine[start:stop] * out)
            correction = correction + torch.cat(parts, dim=0).reshape(hidden.shape)
        return correction, probabilities, chosen


def load_balance_loss(probabilities: torch.Tensor) -> torch.Tensor:
    """Switch-style balance term: uniform usage has the lowest loss, one-hot the highest."""
    usage = probabilities.mean(dim=(0, 1))
    uniform = torch.full_like(usage, 1.0 / usage.numel())
    return ((usage - uniform) ** 2).sum() * usage.numel()
