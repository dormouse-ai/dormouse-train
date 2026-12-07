"""Token merging: the kept length, the unmerge shape and the counter."""

from __future__ import annotations

import torch
from dormouse_core.counters import Counters

from dormouse_train.model.token_merge import TokenMerge


def test_merge_removes_the_requested_fraction() -> None:
    """A 0.25 window drops one quarter of its positions and keeps the order."""
    merge = TokenMerge(window=16, ratio=0.25)
    h = torch.randn(2, 32, 8)
    kept, state = merge.merge(h)
    assert kept.shape == (2, 24, 8)
    assert state.removed == 8
    assert state.rate == 0.25
    assert state.src.shape == (2, 32)
    assert state.keep_index.shape == (2, 24)
    assert torch.equal(state.keep_index, torch.sort(state.keep_index, dim=1).values)
    #: A removed position reads a kept index, and the kept indices are unique.
    assert int(state.src.min()) >= 0
    assert int(state.src.max()) < 24
    assert merge.unmerge(kept, state).shape == h.shape


def test_unmerge_keeps_a_kept_position_unchanged() -> None:
    """A position the blocks saw reads itself with weight one."""
    merge = TokenMerge(window=8, ratio=0.5)
    h = torch.randn(1, 8, 4)
    kept, state = merge.merge(h)
    out = merge.unmerge(kept, state)
    kept_rows = state.weight == 1.0
    assert torch.equal(out[kept_rows], state.original[kept_rows])


def test_counter_reports_removed_tokens() -> None:
    """The mechanism must report every merged token, not only run."""
    counters = Counters()
    merge = TokenMerge(window=8, ratio=0.5)
    counters.enable("token_merge", counter="token_merge_pairs", why="test")
    merge.merge(torch.randn(2, 8, 4), counters)
    assert counters.counts["token_merge_pairs"] == 8
    counters.check()
