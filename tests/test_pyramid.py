"""The pyramid must agree with an exhaustive scan on the keys it does see."""

from __future__ import annotations

import torch

from dormouse_train.model.pyramid import KeyPyramid


def test_a_planted_peak_is_found_at_ten_thousand_keys() -> None:
    """The one nonzero key must come back first, and its score must be the exact dot."""
    torch.manual_seed(7)
    keys = torch.randn(10_000, 16).abs() * 0.01
    needle = torch.randn(16).abs()
    keys[7_321] = needle
    index = KeyPyramid.load(keys, levels=3, fanout=4)
    scores, positions = index.search(needle.unsqueeze(0), top_k=1)
    assert int(positions[0, 0]) == 7_321, f"found {int(positions[0, 0])}"
    assert torch.allclose(scores[0, 0], needle @ needle, atol=1e-5)


def test_the_descent_reads_far_fewer_keys_than_a_scan() -> None:
    """On a peaked key set the bound prunes; the count is measured, not estimated."""
    torch.manual_seed(11)
    keys = torch.randn(65_536, 16).abs() * 0.01
    needle = torch.randn(16).abs()
    keys[7_321] = needle
    index = KeyPyramid.load(keys, levels=4, fanout=4)
    stats: dict[str, int] = {}
    _, positions = index.search(needle.unsqueeze(0), top_k=1, stats=stats)
    assert int(positions[0, 0]) == 7_321
    assert stats["comparisons"] < 1_000, stats
    assert stats["comparisons"] < keys.shape[0] // 64


def test_a_needle_in_the_pooling_tail_is_not_dropped() -> None:
    """The last partial span must still reach the level above it."""
    torch.manual_seed(11)
    keys = torch.randn(10_000, 16).abs() * 0.01
    needle = torch.randn(16).abs()
    keys[9_999] = needle
    index = KeyPyramid.load(keys, levels=4, fanout=4)
    _, positions = index.search(needle.unsqueeze(0), top_k=1)
    assert int(positions[0, 0]) == 9_999, f"found {int(positions[0, 0])}"


def test_the_exact_descent_recovers_a_leaf_the_beam_dropped() -> None:
    """The needle's parent is the fifth-best parent, so the old beam could not see it."""
    keys = torch.zeros(64, 2)
    needle = torch.tensor([1.0, 1.0])
    keys[0] = needle
    keys[[1, 2]] = torch.tensor([[1.5, 0.0], [0.0, 1.5]])  # parent score 3.0
    #: Four span-4 parents score 3.8 from two children that each score only 1.9, so the
    #: needle (2.0) is the best leaf yet its parent (3.0) is the fifth-best parent.
    for i in (20, 24, 28, 32):
        keys[i] = torch.tensor([1.9, 0.0])
        keys[i + 1] = torch.tensor([0.0, 1.9])
    index = KeyPyramid.load(keys, levels=3, fanout=4)
    scores, positions = index.search(needle.unsqueeze(0), top_k=1)
    assert int(positions[0, 0]) == 0
    assert torch.allclose(scores[0, 0], needle @ needle)


def test_the_packed_budget_is_arithmetic_not_tensor_bytes() -> None:
    """Four bits per dimension over a padded level, never the fp32 training tensor."""
    keys = torch.randn(4_096, 16).abs()
    index = KeyPyramid.load(keys, levels=2, fanout=4)
    assert index.budget(bits=4) == sum(level.numel() * 4 // 8 for level in index._levels)
    assert index.budget(bits=4) < 4_096 * 16 * 4
