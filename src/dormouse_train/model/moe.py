"""Mixture of full SwiGLU experts, top-k routed, plus one always-on shared expert.

    y = shared(x) + Σ_{i ∈ top-k} w_i · expert_i(x)

The router is the one learned softmax in this file, and it addresses 16 experts, not
the 10^7-row table. That is deliberate: a 16-way router can be trained and inspected;
the memory table's address is computed instead (see `memory_ffn`).

Top-k weights are the softmax over the selected logits, renormalised to sum to one.
An auxiliary-loss-free balancing bias moves by a fixed step toward a uniform load;
it is a buffer, not a parameter, and is absent from the state dict.
"""

from __future__ import annotations

import math
from typing import cast

import torch
from dormouse_core.counters import Counters
from torch import nn

__all__ = ["MoEFFN"]

#: Fixed step of the aux-loss-free load balancer. One forward moves one expert by at
#: most this much logit; 5,000 steps cannot exhaust the ±1 clamp.
BALANCE_STEP = 0.001


class MoEFFN(nn.Module):
    """`shared + top-k experts`; every expert is a full SwiGLU at `d_ffn`."""

    balance_bias: torch.Tensor
    expert_hits: torch.Tensor
    pending_hits: torch.Tensor
    dropped: torch.Tensor

    def __init__(
        self,
        d_model: int,
        d_ffn: int,
        *,
        experts: int,
        top_k: int = 2,
        shared: int = 1,
        act: str = "swiglu",
        write_std: float,
        dispatch: str = "eager",
        capacity: int = 0,
        rank: int = 0,
    ) -> None:
        """Build the shared expert, the routed experts and the router."""
        super().__init__()
        if experts < 1:
            raise ValueError(f"moe_experts={experts} needs at least one expert")
        if not 1 <= top_k <= experts:
            raise ValueError(f"moe_topk={top_k} is outside [1, {experts}]")
        #: Imported here because `block` imports this module at load time.
        from .block import SwiGLU

        self.experts = int(experts)
        self.top_k = int(top_k)
        if dispatch not in ("eager", "capacity"):
            raise ValueError(f"dispatch={dispatch!r} is not eager or capacity")
        self.dispatch = dispatch
        self.capacity = int(capacity)
        self.rank = int(rank)
        self.shared = (
            SwiGLU(d_model, d_ffn, rank=rank, act=act, write_std=write_std) if shared else None
        )
        self.experts_list = nn.ModuleList(
            [
                SwiGLU(d_model, d_ffn, rank=rank, act=act, write_std=write_std)
                for _ in range(experts)
            ]
        )
        self.router = nn.Linear(d_model, experts, bias=False)
        nn.init.normal_(self.router.weight, std=0.02)
        self.register_buffer("balance_bias", torch.zeros(experts), persistent=False)
        self.register_buffer("expert_hits", torch.zeros(experts), persistent=False)
        self.register_buffer("pending_hits", torch.zeros(experts), persistent=False)
        #: Assignments past the fixed capacity, summed over forwards; zero is the proof
        #: that capacity dispatch read the same set the eager gather would have.
        self.register_buffer("dropped", torch.zeros((), dtype=torch.long), persistent=False)
        self.track_usage = True

    def _counts(self, ids: torch.Tensor) -> torch.Tensor:
        """Histogram of expert ids as float32, fixed shape `experts`.

        `torch.bincount` copies its `minlength` through the host and refuses a CUDA
        capture; `index_add_` into a fixed buffer is the same count with a fixed launch.
        """
        counts = torch.zeros(self.experts, device=ids.device)
        return counts.index_add_(0, ids, torch.ones(ids.numel(), device=ids.device))

    def reset_usage(self) -> None:
        """Clear the expert hit counts before a probe."""
        self.expert_hits.zero_()

    def update_balance(self) -> None:
        """Move the routing bias toward a uniform load from the last forward's counts.

        Called once per model forward, before the blocks. The forward itself never
        mutates the bias: a gradient-checkpoint recompute that routes tokens again
        must see the same logits, or it rebuilds different-shaped expert gathers.
        """
        if not self.training:
            return
        #: No host read: a `float(total)` here would synchronise inside a captured graph.
        #: When the previous forward saw no tokens, the scale is zero and nothing moves.
        with torch.no_grad():
            total = self.pending_hits.sum()
            scale = (total > 0).to(self.pending_hits.dtype)
            load = self.pending_hits / total.clamp_min(1.0)
            self.balance_bias.add_(scale * (BALANCE_STEP * (1.0 / self.experts - load)))
            self.balance_bias.clamp_(-1.0, 1.0)
            self.pending_hits.zero_()

    def forward(self, x: torch.Tensor, counters: Counters | None = None) -> torch.Tensor:
        """`x [..., d_model]` → the shared read plus the two routed expert reads."""
        leading = x.shape[:-1]
        flat = x.reshape(-1, x.shape[-1])

        #: One expert at top-1: softmax over a single logit is exactly 1 and topk
        #: picks index 0 for every row, so the router GEMM, its softmax/topk/renorm,
        #: both dispatch histograms and the weight multiply are all identities.
        #: Run shared+expert on the rows (exact when no row can be dropped: eager
        #: never drops; capacity slots cover all rows). The router weight then gets
        #: no gradient instead of an exactly-zero one: its value cannot reach the
        #: output, so loss and every other gradient are unchanged, while the
        #: `moe_route` counter and both hit histograms keep their old values.
        if (
            self.experts == 1
            and self.top_k == 1
            and (self.dispatch == "eager" or self.capacity == 0 or self.capacity >= flat.shape[0])
        ):
            if self.training:
                with torch.no_grad():
                    self.pending_hits[0].add_(float(flat.shape[0]))
            out = (
                self.shared(flat, counters)
                if self.shared is not None
                else flat.new_zeros(flat.shape[0], flat.shape[1])
            )
            read = self.experts_list[0](flat, counters)
            out = out + read
            if self.track_usage:
                with torch.no_grad():
                    self.expert_hits[0].add_(float(flat.shape[0]))
            if counters is not None:
                counters.count("moe_route", flat.shape[0])
            return cast(torch.Tensor, out).reshape(*leading, x.shape[-1])

        logits = self.router(flat) + self.balance_bias
        probabilities = torch.softmax(logits, dim=-1)
        weights, chosen = probabilities.topk(self.top_k, dim=-1)
        weights = weights / weights.sum(dim=-1, keepdim=True)

        if self.training:
            with torch.no_grad():
                self.pending_hits.add_(self._counts(chosen.reshape(-1)))

        out = (
            self.shared(flat, counters)
            if self.shared is not None
            else flat.new_zeros(flat.shape[0], flat.shape[1])
        )
        if self.dispatch == "eager":
            for index, expert in enumerate(self.experts_list):
                match = chosen == index
                ids = torch.nonzero(match.any(dim=-1), as_tuple=False).squeeze(1)
                if ids.numel() == 0:
                    continue
                combine = (weights * match).sum(dim=-1).index_select(0, ids)
                read = expert(flat.index_select(0, ids), counters)
                out = out.index_add(0, ids, combine.to(read.dtype).unsqueeze(-1) * read)
        else:
            out = self._forward_capacity(flat, weights, chosen, out, counters)

        if self.track_usage:
            with torch.no_grad():
                self.expert_hits.add_(self._counts(chosen.reshape(-1)))
        if counters is not None:
            counters.count("moe_route", flat.shape[0] * self.top_k)
        return out.reshape(*leading, x.shape[-1])

    def _slots(self, tokens: int) -> int:
        """Fixed slots per expert: the config's number, else mean plus six sigma."""
        if self.capacity > 0:
            return self.capacity
        mean = tokens * self.top_k / self.experts
        slots = math.ceil(mean + 6.0 * math.sqrt(max(mean, 1.0)))
        return max(8, (slots + 7) // 8 * 8)

    def _forward_capacity(
        self,
        flat: torch.Tensor,
        weights: torch.Tensor,
        chosen: torch.Tensor,
        out: torch.Tensor,
        counters: Counters | None,
    ) -> torch.Tensor:
        """Read every expert at one fixed shape; the assignment index is data, not a shape.

        A sort by expert turns the assignments into `experts` contiguous segments. Each
        expert then reads exactly `slots` rows: its own segment, padded with the last
        assignment and weighted zero past the count. Every launch has the same shape, so
        a captured graph replays against the new sort indices. Overflow past `slots` is
        dropped and counted; the default slack is six sigma.
        """
        tokens = flat.shape[0]
        slots = self._slots(tokens)
        assignments = tokens * self.top_k
        expert_ids = chosen.reshape(-1)
        token_ids = torch.arange(tokens, device=flat.device).repeat_interleave(self.top_k)
        combine = weights.reshape(-1)
        order = torch.argsort(expert_ids, stable=True)
        counts = self._counts(expert_ids)
        ends = torch.cumsum(counts, dim=0).to(torch.int64)
        starts = ends - counts.to(torch.int64)
        lane = torch.arange(slots, device=flat.device)
        slots_at = (starts[:, None] + lane[None, :]).clamp_max(assignments - 1)
        valid = lane[None, :] < counts[:, None]
        gather = order[slots_at]
        read_at = token_ids[gather]
        weight = combine[gather] * valid.to(combine.dtype)
        routed_in = flat[read_at.reshape(-1)]
        pieces = [
            expert(routed_in[index * slots : (index + 1) * slots], counters)
            for index, expert in enumerate(self.experts_list)
        ]
        routed = torch.stack(pieces, dim=0)
        contribution = (weight.unsqueeze(-1) * routed).reshape(-1, flat.shape[1])
        out.index_add_(0, read_at.reshape(-1), contribution.to(out.dtype))
        with torch.no_grad():
            self.dropped.add_((counts - slots).clamp_min(0).sum().long())
        return out
