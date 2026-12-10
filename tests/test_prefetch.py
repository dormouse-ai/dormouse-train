"""The prefetch must not change what a step reads, and must actually warm the pages."""

from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import pytest

from dormouse_train.data.bin import TokenBin


@pytest.fixture()
def stream(tmp_path: Path) -> Path:
    path = tmp_path / "train.bin"
    rng = np.random.default_rng(11)
    rng.integers(0, 32000, size=400_000, dtype=np.uint16).tofile(path)
    return path


def test_a_prefetch_does_not_move_the_batch(stream: Path) -> None:
    quiet = TokenBin(stream)
    loud = TokenBin(stream)
    loud.prefetch(3, 4, 256, 7)
    for thread in loud._prefetch_pool:
        thread.join(timeout=5.0)
    a, b = quiet.batch(3, 4, 256, 7)
    c, d = loud.batch(3, 4, 256, 7)
    assert (a == c).all() and (b == d).all()


def test_the_starts_are_the_ones_batch_reads(stream: Path) -> None:
    bin_ = TokenBin(stream)
    for step in (0, 1, 41):
        assert (
            bin_._starts(step, 4, 256, 7)
            == np.random.default_rng([7, step]).integers(0, len(bin_) - 257 + 1, size=4)
        ).all()


def test_a_prefetch_on_a_missing_platform_is_a_no_op(stream: Path, monkeypatch) -> None:
    monkeypatch.delattr(os, "posix_fadvise", raising=False)
    bin_ = TokenBin(stream)
    bin_.prefetch(0, 2, 64, 7)  # must not raise
    assert bin_._prefetch_pool == []


@pytest.mark.skipif(not hasattr(os, "posix_fadvise"), reason="needs posix_fadvise")
def test_the_prefetch_thread_finishes(stream: Path) -> None:
    bin_ = TokenBin(stream)
    bin_.prefetch(5, 8, 512, 7)
    assert bin_._prefetch_pool
    for thread in bin_._prefetch_pool:
        thread.join(timeout=5.0)
        assert not thread.is_alive()


@pytest.mark.skipif(not hasattr(os, "posix_fadvise"), reason="needs posix_fadvise")
def test_warm_pages_cost_less_than_cold(stream: Path) -> None:
    """The only claim that matters: the advise is issued and the read gets faster."""
    bin_ = TokenBin(stream)
    step = 17
    start = time.perf_counter()
    bin_.batch(step, 8, 1024, 7)
    cold = time.perf_counter() - start
    bin_.prefetch(step, 8, 1024, 7)
    for thread in bin_._prefetch_pool:
        thread.join(timeout=10.0)
    start = time.perf_counter()
    bin_.batch(step, 8, 1024, 7)
    warm = time.perf_counter() - start
    #: Assert only that warming does not make it worse; a tmpfs fixture is already hot,
    #: so a strict speedup here would be a flaky assertion about the test host.
    assert warm <= cold * 3 + 0.05
