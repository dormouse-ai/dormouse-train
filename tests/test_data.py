"""Token batches: shape, dtype, shift, and determinism by `(seed, step)`."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from dormouse_train.data.bin import TokenBin


def write_tokens(tmp_path: Path, count: int = 1000) -> Path:
    """Write `count` distinguishable `uint16` tokens."""
    path = tmp_path / "tokens.bin"
    np.arange(count, dtype=np.uint16).tofile(path)
    return path


def test_len_reads_the_file_size(tmp_path: Path) -> None:
    assert len(TokenBin(write_tokens(tmp_path))) == 1000


def test_batch_shape_dtype_and_shift(tmp_path: Path) -> None:
    x, y = TokenBin(write_tokens(tmp_path)).batch(step=3, batch_size=4, seq_len=8, seed=7)
    assert x.shape == (4, 8)
    assert y.shape == (4, 8)
    assert x.dtype == torch.int64
    assert y.dtype == torch.int64
    # The target is each window shifted one token left.
    assert torch.equal(x[:, 1:], y[:, :-1])


def test_same_seed_and_step_reproduce(tmp_path: Path) -> None:
    first = TokenBin(write_tokens(tmp_path)).batch(step=3, batch_size=4, seq_len=8, seed=7)
    second = TokenBin(write_tokens(tmp_path)).batch(step=3, batch_size=4, seq_len=8, seed=7)
    assert torch.equal(first[0], second[0])
    assert torch.equal(first[1], second[1])


def test_different_steps_differ(tmp_path: Path) -> None:
    tokens = TokenBin(write_tokens(tmp_path))
    x0, _ = tokens.batch(step=0, batch_size=4, seq_len=8, seed=7)
    x1, _ = tokens.batch(step=1, batch_size=4, seq_len=8, seed=7)
    assert not torch.equal(x0, x1)


def test_too_short_file_is_refused(tmp_path: Path) -> None:
    tokens = TokenBin(write_tokens(tmp_path, count=8))
    with pytest.raises(ValueError, match="a window needs 9"):
        tokens.batch(step=0, batch_size=1, seq_len=8, seed=7)


def test_missing_file_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no token file"):
        TokenBin(tmp_path / "absent.bin")
