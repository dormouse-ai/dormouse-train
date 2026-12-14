"""Causal token merging: drop a later near-duplicate before the blocks, rebuild it after.

A window of `window` positions is split into its even slots (set A) and odd slots
(set B).  Every odd `b` picks the most cosine-similar even `a` with `a < b`; the
top `round(ratio * window)` odd slots are removed from the block input.  The kept
tokens run through the stack in their original order, so the block sees a shorter
sequence and the causal mask still points backwards.

The unmerge is weighted.  A removed `b` is rebuilt as

    out[b] = w · out[a] + (1 - w) · h[b],     w = max(cos(a, b), 0)

so a duplicate takes the representative's processed state while a weak match keeps
its own embedding.  `a < b` and `h[b]` is b's own token, so the rebuilt state at b
depends only on positions at or before b: the value path is causal.  The top-k
choice itself reads every odd slot in the window, which is a selection decision,
not a value carried backwards.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from dormouse_core.counters import Counters
from torch import nn
from torch.nn import functional as F

__all__ = ["MergeState", "TokenMerge"]

#: The state a merge hands to the unmerge, and the merger itself.
__concepts__ = ("MergeState", "TokenMerge")


@dataclass(frozen=True)
class MergeState:
    """Everything the unmerge needs: where each original position reads from."""

    #: Kept-sequence index for every original position; a kept token reads itself.
    src: torch.Tensor
    #: Weight of the representative's output; 1 for a token that was kept.
    weight: torch.Tensor
    #: The pre-block stream, so a removed token can keep its own embedding.
    original: torch.Tensor
    #: Original position of every kept token, so RoPE keeps absolute distances.
    keep_index: torch.Tensor
    #: Removed tokens per row, and the row length before the merge.
    removed: int
    length: int

    @property
    def rate(self) -> float:
        """Fraction of positions removed from the block input."""
        return self.removed / self.length if self.length else 0.0


class TokenMerge(nn.Module):
    """Bipartite cosine matching inside a window, with a weighted unmerge."""

    def __init__(self, window: int, ratio: float) -> None:
        """Store the window and the fraction of it to remove; both are validated upstream."""
        super().__init__()
        self.window = int(window)
        self.ratio = float(ratio)
        self.last_rate = 0.0

    def merge(
        self, h: torch.Tensor, counters: Counters | None = None
    ) -> tuple[torch.Tensor, MergeState]:
        """`h [batch, seq, d]` → the kept stream and the unmerge state."""
        batch, length, width = h.shape
        window = self.window
        windows = length // window
        keep = torch.ones((batch, length), dtype=torch.bool, device=h.device)
        src = torch.arange(length, device=h.device).expand(batch, -1).clone()
        weight = torch.ones((batch, length), dtype=h.dtype, device=h.device)
        removed = 0
        if windows and self.ratio > 0.0:
            half = window // 2
            #: Even slots are A and odd slots are B; the offset table is [windows, half].
            base = torch.arange(windows, device=h.device).unsqueeze(1) * window
            even = base + torch.arange(0, window, 2, device=h.device).unsqueeze(0)
            odd = base + torch.arange(1, window, 2, device=h.device).unsqueeze(0)
            #: `[batch, windows, half, d]` for each side.
            shape = (batch, windows, half, width)
            h_even = h[:, even.reshape(-1)].reshape(shape)
            h_odd = h[:, odd.reshape(-1)].reshape(shape)
            sim = torch.einsum(
                "bwad,bwod->bwao", F.normalize(h_even, dim=-1), F.normalize(h_odd, dim=-1)
            )
            #: An odd slot may only read an even slot that sits before it.
            before = torch.arange(0, window, 2, device=h.device).unsqueeze(1) < torch.arange(
                1, window, 2, device=h.device
            ).unsqueeze(0)
            sim = sim.masked_fill(~before, float("-inf"))
            best_sim, best_even = sim.max(dim=2)
            picks = min(half, round(self.ratio * window))
            if picks > 0:
                values, chosen = best_sim.topk(picks, dim=2)
                offset = torch.arange(windows, device=h.device).view(1, windows, 1) * half
                odd_flat = odd.reshape(-1)
                even_flat = even.reshape(-1)
                b_index = odd_flat[(chosen + offset).reshape(batch, -1)]
                a_index = even_flat[(best_even.gather(2, chosen) + offset).reshape(batch, -1)]
                w = values.clamp(min=0.0).reshape(batch, -1).to(weight.dtype)
                keep.scatter_(1, b_index, False)
                src.scatter_(1, b_index, a_index)
                weight.scatter_(1, b_index, w)
                removed = int(w.shape[1])
        kept = length - removed
        if counters is not None and removed:
            counters.count("token_merge_pairs", removed * batch)
        order = torch.arange(length, device=h.device).expand(batch, -1)
        keep_index = order[keep].reshape(batch, kept) if removed else order
        state = MergeState(
            src=src,
            weight=weight,
            original=h,
            keep_index=keep_index,
            removed=removed,
            length=length,
        )
        self.last_rate = state.rate
        if removed == 0:
            return h, state
        rank = torch.full((batch, length), -1, dtype=torch.long, device=h.device)
        rank.scatter_(1, keep_index, torch.arange(kept, device=h.device).expand(batch, -1))
        state.src.copy_(rank.gather(1, state.src))
        return h.gather(1, keep_index.unsqueeze(-1).expand(-1, -1, width)), state

    def unmerge(self, h: torch.Tensor, state: MergeState) -> torch.Tensor:
        """`h [batch, kept, d]` → `[batch, seq, d]`, weighted toward the representative."""
        if state.removed == 0:
            return h
        gathered = h.gather(1, state.src.unsqueeze(-1).expand(-1, -1, h.shape[-1]))
        w = state.weight.unsqueeze(-1)
        return w * gathered + (1.0 - w) * state.original
