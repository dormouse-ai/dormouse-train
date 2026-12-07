"""A max-pooled key pyramid: coarse-to-fine retrieval without examining every key.

Exhaustive retrieval costs one dot product per token: at 4M tokens with 64-wide keys
that is 256 MFLOP per query, fifteen times the model's own cost. An index avoids most
of it, but a mean-pooled index would blur the one sharp peak a needle case depends on.
A maximum preserves it: the coarse key of a span is the coordinate-wise maximum of its
children, so a peak survives every level.

One query descends `levels` times, taking `fanout` children at each, for
`levels * fanout` comparisons at the coarse levels plus `fanout ** levels` at the leaf
instead of `tokens`.

    index = KeyPyramid.load(keys, levels=3, fanout=4)
    scores, positions = index.search(query, top_k=4)
"""

from __future__ import annotations

import torch
from torch import nn

__all__ = ["KeyPyramid"]

#: A leaf block below this size makes the descent cost more than the scan it avoids.
_MIN_BLOCK = 16


class KeyPyramid(nn.Module):
    """Levels of coordinate-wise max-pooled keys over a sequence of per-token keys."""

    def __init__(self, levels: int = 3, fanout: int = 4) -> None:
        """Fix the depth of the descent and how many children a level keeps."""
        super().__init__()
        if levels < 1:
            raise ValueError(f"levels={levels}: at least one level")
        if fanout < 1:
            raise ValueError(f"fanout={fanout}: at least one child")
        self.levels = levels
        self.fanout = fanout
        self._levels: list[torch.Tensor] = []
        self._spans: list[int] = []

    @classmethod
    def load(cls, keys: torch.Tensor, levels: int = 3, fanout: int = 4) -> KeyPyramid:
        """Build the pyramid bottom-up from `[tokens, key_dim]` keys.

        The leaf is the keys themselves, so the read at the bottom is the exact key and
        the coarse levels only decide where to look. A level's key is the maximum of
        `span` consecutive children, and the span doubles-or-more until one block holds
        the whole sequence or the requested depth is reached.
        """
        if keys.dim() != 2:
            raise ValueError(f"keys must be [tokens, dim], got {tuple(keys.shape)}")
        if bool((keys < 0).any()):
            raise ValueError(
                "keys have negative entries: max pooling is one-sided, so an exact bound "
                "needs non-negative queries and keys (use relu or abs before load)"
            )
        if keys.shape[0] < _MIN_BLOCK:
            raise ValueError(f"{keys.shape[0]} keys is fewer than the {_MIN_BLOCK} needed")
        index = cls(levels=levels, fanout=fanout)
        index._levels = [keys]
        span = 1
        for _ in range(levels):
            if span >= keys.shape[0]:
                break
            span *= max(2, fanout)
            coarse = _pool_max(keys, span)
            index._levels.append(coarse)
            index._spans.append(span)
        #: A pyramid that never pools is an exhaustive scan with extra steps.
        if len(index._levels) < 2:
            raise ValueError(f"{keys.shape[0]} keys cannot be pooled into a level")
        return index

    def search(self, query: torch.Tensor, top_k: int = 4) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `top_k` leaf scores and positions for each row of `query`.

        Descends from the coarsest level: score every coarse key, keep `fanout` of them,
        and score only their children at the next level down. The leaf scores are exact
        dot products against the real keys, so a returned score is the same number an
        exhaustive scan would give; the approximation is only in which keys are seen.

        The query must be non-negative, like the keys. A maximum is an exact bound on a
        dot product only when every factor is non-negative: with a signed query the
        largest coordinate of a child can be its most negative one, and the pooled key
        would lose the peak instead of preserving it.
        """
        if query.dim() != 2:
            raise ValueError(f"query must be [batch, dim], got {tuple(query.shape)}")
        if bool((query < 0).any()):
            raise ValueError(
                "query has negative entries: max pooling is one-sided, so an exact bound "
                "needs non-negative queries and keys (use relu or abs before search)"
            )
        batch = query.shape[0]
        top = self._levels[-1]
        scores = query @ top.T
        keep = min(self.fanout, scores.shape[1])
        _, positions = scores.topk(keep, dim=-1)
        for level in range(len(self._levels) - 2, -1, -1):
            below = self._levels[level]
            #: A coarse key covers `span` original keys; the level below covers
            #: `span_below`, so it holds `span / span_below` of them under each parent.
            span = self._spans[level]
            span_below = self._spans[level - 1] if level > 0 else 1
            ratio = span // span_below
            starts = positions * ratio
            offsets = torch.arange(ratio, device=query.device)
            children = (starts.unsqueeze(-1) + offsets).reshape(batch, keep * ratio)
            children = children.clamp_(0, below.shape[0] - 1)
            gathered = below[children]
            child_scores = torch.einsum("bd,bkd->bk", query, gathered)
            keep = min(self.fanout, child_scores.shape[1])
            _, picked = child_scores.topk(keep, dim=-1)
            positions = children.gather(1, picked)
        leaf = self._levels[0]
        final = torch.einsum("bd,bkd->bk", query, leaf[positions])
        count = min(top_k, final.shape[1])
        scores, order = final.topk(count, dim=-1)
        return scores, positions.gather(1, order)

    def budget(self, bits: int = 4) -> int:
        """Packed bytes for every level, so a claim about memory is arithmetic."""
        total = 0
        for level in self._levels:
            total += level.numel() * bits // 8
        return total


def _pool_max(keys: torch.Tensor, span: int) -> torch.Tensor:
    """Coordinate-wise maximum over `span` consecutive keys, dropping the remainder."""
    tokens = keys.shape[0] // span
    if tokens < 1:
        raise ValueError(f"span={span} is longer than {keys.shape[0]} keys")
    pooled = keys[: tokens * span].reshape(tokens, span, keys.shape[1]).amax(dim=1)
    return pooled
