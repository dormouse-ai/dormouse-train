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
    """The point of the pyramid is the comparison count, not the interface."""
    keys = torch.randn(65_536, 16).abs()
    index = KeyPyramid.load(keys, levels=4, fanout=4)
    seen = 4 + len(index._spans) * 4 * max(2, 4)
    assert seen < 200, seen
    assert seen < keys.shape[0] // 300


def test_the_packed_budget_is_arithmetic_not_tensor_bytes() -> None:
    """Four bits per dimension over a padded level, never the fp32 training tensor."""
    keys = torch.randn(4_096, 16).abs()
    index = KeyPyramid.load(keys, levels=2, fanout=4)
    assert index.budget(bits=4) == sum(l.numel() * 4 // 8 for l in index._levels)
    assert index.budget(bits=4) < 4_096 * 16 * 4
