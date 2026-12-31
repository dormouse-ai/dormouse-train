"""A two-level index: coarse cells decide where to look, leaves are scored exactly.

The pyramid fails because a max-pooled parent is a loose bound: at span 64 the parent
of a planted needle ranks in the bottom half of its level, even when the needle's own
score is a thousand times the field. This index does not summarise the leaf: a leaf is
either in a kept cell or it is not, and every leaf it reads is scored with its real key.

    index = TwoLevelIndex.build(keys, cells=256)
    scores, positions = index.search(query, keep=8, top_k=4)

`cells` centroids are k-means means over the keys, so a query costs `cells` cell scores
plus `keep` cells' worth of exact leaf scores, not one score per key. Recall is the
only approximation, and `keep=cells` makes the search exhaustive.
"""

from __future__ import annotations

import torch

__all__ = ["TwoLevelIndex"]


class TwoLevelIndex:
    """Coarse k-means cells over `[tokens, dim]` keys, exact leaf scoring inside."""

    def __init__(self, keys: torch.Tensor, centroids: torch.Tensor, assign: torch.Tensor) -> None:
        """Hold the leaves, the cell centres, and the inverted list of every cell."""
        self._keys = keys
        self._centroids = centroids
        self._assign = assign
        self._counts = torch.bincount(assign, minlength=centroids.shape[0])
        #: The inverted file: one tensor of leaf ids per cell, so a query reads a cell
        #: in O(cell size) instead of scanning every leaf's assignment.
        order = assign.argsort(stable=True)
        self._lists = torch.split(order, self._counts.tolist())

    @classmethod
    def build(
        cls,
        keys: torch.Tensor,
        cells: int = 256,
        iters: int = 6,
        seed: int = 0,
        cap: int | None = None,
    ) -> TwoLevelIndex:
        """K-means the keys into `cells` cells, cap their size, then invert.

        K-means on near-isotropic keys leaves a few huge cells, and a budget stated in
        cells would then hide the real leaf count. Cells larger than `cap` (default
        `tokens / cells`) are bisected until every cell is at most that size, so
        `keep / cells` of the budget is a true share of the leaves.
        """
        if keys.dim() != 2:
            raise ValueError(f"keys must be [tokens, dim], got {tuple(keys.shape)}")
        if cells < 1:
            raise ValueError(f"cells={cells}: at least one cell")
        cells = min(cells, keys.shape[0])
        cap = max(1, -(-keys.shape[0] // cells)) if cap is None else max(1, cap)
        gen = torch.Generator(device=keys.device.type).manual_seed(seed)
        #: k-means++ on a sample, then Lloyd on every key: a random sample of centres
        #: leaves some cells with no close leaves, and an empty cell still costs a score.
        sample = keys[
            torch.randperm(keys.shape[0], generator=gen, device=keys.device)[
                : min(8192, keys.shape[0])
            ]
        ]
        sample = sample.to(keys.device)
        first = int(torch.randint(sample.shape[0], (1,), generator=gen, device=keys.device))
        cent = sample[first].clone()[None]
        for _ in range(cells - 1):
            far = torch.cdist(sample, cent).min(dim=1).values
            total = far.sum()
            if float(total) <= 0.0:
                pick = int(torch.randint(sample.shape[0], (1,), generator=gen, device=keys.device))
            else:
                u = torch.rand(1, generator=gen, device=keys.device) * total
                pick = int(
                    torch.searchsorted(far.cumsum(0), u).clamp_max(sample.shape[0] - 1).item()
                )
            cent = torch.cat([cent, sample[pick][None]], dim=0)
        for _ in range(iters):
            assign = torch.cdist(keys, cent).argmin(dim=-1)
            sums = torch.zeros_like(cent).index_add_(0, assign, keys)
            counts = torch.bincount(assign, minlength=cells).clamp_min(1).to(keys.dtype)[:, None]
            cent = sums / counts
        assign = torch.cdist(keys, cent).argmin(dim=-1)
        #: Bisect any cell over the cap; its members are relabelled in place.
        counts = torch.bincount(assign, minlength=cent.shape[0])
        while int(counts.max()) > cap:
            big = int(counts.argmax())
            members = (assign == big).nonzero().flatten()
            part = keys[members]
            pair = part[torch.randperm(part.shape[0], generator=gen, device=keys.device)[:2]]
            if pair.shape[0] < 2:
                break
            for _ in range(4):
                side = torch.cdist(part, pair).argmin(dim=-1)
                left, right = part[side == 0], part[side == 1]
                if left.numel() == 0 or right.numel() == 0:
                    break
                pair = torch.stack([left.mean(0), right.mean(0)])
            side = torch.cdist(part, pair).argmin(dim=-1)
            if not bool((side == 0).any()) or not bool((side == 1).any()):
                break
            cent = torch.cat([cent, pair[1][None]], dim=0)
            cent[big] = pair[0]
            assign[members] = torch.where(side == 1, cent.shape[0] - 1, big)
            counts = torch.bincount(assign, minlength=cent.shape[0])
        #: An empty cell would score a query and return nothing; drop it and renumber.
        used = counts > 0
        remap = torch.full((used.numel(),), -1, dtype=torch.long, device=keys.device)
        remap[used] = torch.arange(int(used.sum()), device=keys.device)
        return cls(keys, cent[used], remap[assign])

    @property
    def n_cells(self) -> int:
        """How many non-empty cells a search can probe."""
        return int(self._centroids.shape[0])

    def probe(
        self, query: torch.Tensor, keep: int = 8, *, euclidean: bool = False
    ) -> list[torch.Tensor]:
        """Candidate leaf ids per query row: the leaves under the `keep` nearest cells.

        Cells rank by centre dot product by default, or by euclidean distance to the
        centre when `euclidean` (the ranking `tools/pyramid_ivf.py` measured primary,
        since a loose cell's centre norm makes dot ranking keep the wrong far cell).
        The caller rescores the leaves it wants; returned ids are detached indices.
        """
        if query.dim() != 2:
            raise ValueError(f"query must be [batch, dim], got {tuple(query.shape)}")
        keep = min(keep, self.n_cells)
        if euclidean:
            picked = torch.cdist(query, self._centroids).topk(keep, dim=-1, largest=False).indices
        else:
            picked = (query @ self._centroids.T).topk(keep, dim=-1).indices
        return [torch.cat([self._lists[int(c)] for c in row]) for row in picked]

    def search(
        self,
        query: torch.Tensor,
        keep: int = 8,
        top_k: int = 4,
        *,
        euclidean: bool = False,
        stats: dict[str, int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `top_k` exact leaf scores and positions for each row of `query`.

        `keep` cells are scored by their centre, and only the leaves under them are
        read. Leaf scores are exact dot products, so a returned number is the number
        an exhaustive scan would give; `keep=cells` makes the candidate set every leaf.
        """
        candidates = self.probe(query, keep, euclidean=euclidean)
        out_scores: list[torch.Tensor] = []
        out_positions: list[torch.Tensor] = []
        read = 0
        for row, cand in enumerate(candidates):
            if cand.numel() == 0:
                raise ValueError("a kept cell is empty: rebuild with more keys or fewer cells")
            read += int(cand.numel())
            scores = query[row] @ self._keys[cand].T
            count = min(top_k, scores.shape[0])
            top = scores.topk(count)
            out_scores.append(top.values)
            out_positions.append(cand[top.indices])
        if stats is not None:
            stats["comparisons"] = int(query.shape[0] * self.n_cells + read)
            stats["leaves"] = read
        return torch.stack(out_scores), torch.stack(out_positions)

    def budget(self, bits: int = 4) -> int:
        """Packed bytes: keys at `bits`, one int32 leaf id per cell slot, fp32 centres."""
        return (
            self._keys.numel() * bits // 8 + self._keys.shape[0] * 4 + self._centroids.numel() * 4
        )
