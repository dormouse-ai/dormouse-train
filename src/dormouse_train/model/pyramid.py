"""A max-pooled key pyramid: coarse-to-fine retrieval without examining every key.

Exhaustive retrieval costs one dot product per token: at 4M tokens with 64-wide keys
that is 256 MFLOP per query, fifteen times the model's own cost. An index avoids most
of it, but a mean-pooled index would blur the one sharp peak a needle case depends on.
A maximum preserves it: the coarse key of a span is the coordinate-wise maximum of its
children, so a peak survives every level.

One query walks the tree best-first: a node is expanded only while its max-pooled
bound can still beat the k-th leaf found, so the answer is the exhaustive top-k. The
cost is data-dependent: tens of scores on a peaked key set, a scan when the bound is
loose.

    index = KeyPyramid.load(keys, levels=3, fanout=4)
    scores, positions = index.search(query, top_k=4)
"""

from __future__ import annotations

import heapq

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

    def search(
        self,
        query: torch.Tensor,
        top_k: int = 4,
        *,
        stats: dict[str, int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the exact `top_k` leaf scores and positions for each row of `query`.

        Best-first over the max-pool tree. A node's pooled dot product is an upper bound
        on every leaf below it, so a node is expanded only while that bound can still
        beat the k-th leaf already found; a leaf's bound is its exact dot product. The
        result is therefore the same top_k an exhaustive scan gives, whatever the data.

        The beam this replaced kept `fanout` candidates at every level. It dropped the
        true branch whenever `fanout` other parents had a larger (looser) pooled bound,
        which on dense keys is almost always: on the eight-leaf case in
        `tests/test_reference_kernels.py` the best leaf's parent ranks fourth of four.
        The cost is now data-dependent: tens of scores on a planted peak, a scan when
        the bound is loose enough that no node can be pruned.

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
        leaves = self._levels[0]
        count = min(top_k, leaves.shape[0])
        scores = query.new_empty(batch, count)
        positions = torch.empty(batch, count, dtype=torch.long, device=query.device)
        comparisons = 0
        for row in range(batch):
            q = query[row]
            top = self._levels[-1]
            bound = q @ top.T
            comparisons += int(bound.numel())
            heap = [
                (-float(value), len(self._levels) - 1, index)
                for index, value in enumerate(bound.tolist())
            ]
            heapq.heapify(heap)
            found = 0
            while heap and found < count:
                negative, level, index = heapq.heappop(heap)
                if level == 0:
                    scores[row, found] = -negative
                    positions[row, found] = index
                    found += 1
                    continue
                below = self._levels[level - 1]
                span = self._spans[level - 1]
                span_below = self._spans[level - 2] if level > 1 else 1
                ratio = span // span_below
                start = index * ratio
                stop = min(start + ratio, below.shape[0])
                if level == 1:
                    stop = min(stop, leaves.shape[0])
                if start >= stop:
                    continue
                children = torch.arange(start, stop, device=query.device)
                child_scores = q @ below[children].T
                comparisons += int(child_scores.numel())
                for value, child in zip(child_scores.tolist(), children.tolist(), strict=True):
                    heapq.heappush(heap, (-float(value), level - 1, int(child)))
        if stats is not None:
            stats["comparisons"] = comparisons
        return scores, positions

    def budget(self, bits: int = 4) -> int:
        """Packed bytes for every level, so a claim about memory is arithmetic."""
        total = 0
        for level in self._levels:
            total += level.numel() * bits // 8
        return total


def _pool_max(keys: torch.Tensor, span: int) -> torch.Tensor:
    """Coordinate-wise maximum over `span` consecutive keys, zero-padding the tail.

    Padding with zero is safe because `load` rejects negative keys: a padded slot can
    never beat a real key at the same coordinate. Dropping the tail instead would make
    every key in it permanently unreachable from the level above.
    """
    tokens = -(-keys.shape[0] // span)
    if tokens < 1:
        raise ValueError(f"span={span} is longer than {keys.shape[0]} keys")
    pad = tokens * span - keys.shape[0]
    if pad:
        keys = torch.cat([keys, keys.new_zeros(pad, keys.shape[1])])
    return keys.reshape(tokens, span, keys.shape[1]).amax(dim=1)
