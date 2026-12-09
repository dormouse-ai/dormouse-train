"""The index must return the same number an exhaustive scan gives for every leaf it reads."""

from __future__ import annotations

import torch

from dormouse_train.model.ivf import TwoLevelIndex


def test_keeping_every_cell_is_an_exhaustive_scan() -> None:
    """With keep == cells the candidate set is every leaf, so nothing may differ."""
    torch.manual_seed(3)
    keys = torch.randn(2_048, 16)
    index = TwoLevelIndex.build(keys, cells=32, iters=4)
    query = torch.randn(1, 16)
    scores, positions = index.search(query, keep=int(index._centroids.shape[0]), top_k=4)
    exact = (query @ keys.T).topk(4, dim=-1)
    assert torch.allclose(scores[0], exact.values[0], atol=1e-5)
    assert set(positions[0].tolist()) == set(exact.indices[0].tolist())


def test_a_planted_cluster_is_found_without_reading_every_leaf() -> None:
    """A cell whose leaves share a direction must win; a lone outlier need not."""
    torch.manual_seed(5)
    keys = torch.randn(65_536, 64)
    needle = torch.randn(64)
    keys[10_000:10_032] = needle + 0.01 * torch.randn(32, 64)
    index = TwoLevelIndex.build(keys, cells=256, iters=6)
    stats: dict[str, int] = {}
    _, positions = index.search(needle.unsqueeze(0), keep=4, top_k=1, stats=stats)
    assert int(positions[0, 0]) in range(10_000, 10_032), int(positions[0, 0])
    assert stats["leaves"] < keys.shape[0] // 10, stats


def test_comparisons_count_the_cells_and_the_leaves_actually_read() -> None:
    """The cost report is the number of scores computed, not an estimate."""
    torch.manual_seed(9)
    keys = torch.randn(4_096, 8)
    index = TwoLevelIndex.build(keys, cells=64, iters=4)
    stats: dict[str, int] = {}
    index.search(torch.randn(3, 8), keep=2, top_k=1, stats=stats)
    assert stats["comparisons"] == 3 * int(index._centroids.shape[0]) + stats["leaves"]
    assert stats["leaves"] < 3 * keys.shape[0] // 4


def test_a_cell_over_the_cap_is_split() -> None:
    """Two cells on skewed keys: one holds most of the corpus and must be bisected."""
    torch.manual_seed(13)
    keys = 0.01 * torch.randn(4_096, 16)
    keys[:3_000] += torch.tensor([1.0] + [0.0] * 15)
    index = TwoLevelIndex.build(keys, cells=2, iters=2)
    assert int(index._counts.max()) <= 2_048
    assert index._centroids.shape[0] > 2


def test_identical_keys_leave_no_empty_cell_to_read() -> None:
    """K-means++ cannot separate duplicates; the empty cells are dropped, not searched."""
    keys = torch.ones(512, 8)
    index = TwoLevelIndex.build(keys, cells=32, iters=2)
    assert int((index._counts == 0).sum()) == 0
    _, positions = index.search(torch.ones(1, 8), keep=1, top_k=1)
    assert int(positions[0, 0]) == 0


def test_the_packed_budget_is_arithmetic_not_tensor_bytes() -> None:
    """Four bits per key plus the int32 cell lists; never the fp32 build tensor."""
    keys = torch.randn(4_096, 16)
    index = TwoLevelIndex.build(keys, cells=16, iters=2)
    assert index.budget(bits=4) == (
        4_096 * 16 * 4 // 8 + 4_096 * 4 + int(index._centroids.numel()) * 4
    )
    assert index.budget(bits=4) < 4_096 * 16 * 4
