"""BPB's one anchor: uniform 256 tokens at one byte per token is exactly 8 bits."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from dormouse_core.errors import LoudError

from dormouse_train.config import ModelConfig
from dormouse_train.data.bin import TokenBin
from dormouse_train.eval.bpb import bpb, heldout_bytes_per_token, heldout_loss
from dormouse_train.model.model import DormouseModel

SMALL = ModelConfig(
    layers=1,
    d_model=16,
    n_heads=2,
    n_kv_heads=1,
    head_dim=8,
    d_ffn=32,
    vocab=64,
    seq_len=8,
)


def test_a_uniform_256_token_alphabet_is_eight_bits_per_byte() -> None:
    assert bpb(math.log(256), 1.0) == pytest.approx(8.0)


def test_two_bits_per_byte() -> None:
    assert bpb(math.log(2), 2.0) == pytest.approx(0.5)


def test_zero_bytes_per_token_is_refused() -> None:
    with pytest.raises(LoudError, match="cannot carry any bytes"):
        bpb(1.0, 0.0)


def test_a_non_finite_loss_is_refused() -> None:
    with pytest.raises(LoudError, match="not a finite number"):
        bpb(float("nan"), 4.0)


def test_heldout_loss_averages_its_batches(tmp_path: Path) -> None:
    path = tmp_path / "heldout.bin"
    (np.arange(1000, dtype=np.uint16) % SMALL.vocab).tofile(path)
    tokens = TokenBin(path)
    torch.manual_seed(0)
    model = DormouseModel(SMALL)

    got = heldout_loss(model, tokens, batches=3, batch=2, seq_len=8, seed=7)

    total = 0.0
    seen = 0
    with torch.no_grad():
        for index in range(3):
            x, y = tokens.eval_batch(index, 2, 8)
            total += float(model.loss(x, y)) * x.numel()
            seen += x.numel()
    assert got == pytest.approx(total / seen)


def test_heldout_loss_on_bf16_model_is_not_quantised_to_the_1_512_grid(
    tmp_path: Path,
) -> None:
    path = tmp_path / "heldout.bin"
    (np.arange(4000, dtype=np.uint16) % SMALL.vocab).tofile(path)
    tokens = TokenBin(path)
    torch.manual_seed(0)
    model = DormouseModel(SMALL).to(torch.bfloat16)

    got = heldout_loss(model, tokens, batches=16, batch=2, seq_len=8, seed=7)

    assert math.isfinite(got)
    # 16 batches at 1/32 per-batch bf16 grid would put the mean on 1/512.
    grid = got * 512.0
    assert abs(grid - round(grid)) > 1e-2
    total = 0.0
    seen = 0
    with torch.no_grad():
        for index in range(16):
            x, y = tokens.eval_batch(index, 2, 8)
            logits = model(x)
            ce = F.cross_entropy(logits.float().reshape(-1, SMALL.vocab), y.reshape(-1))
            total += float(ce) * x.numel()
            seen += x.numel()
    assert got == pytest.approx(total / seen, abs=1e-5)


def test_heldout_loss_does_not_depend_on_seed(tmp_path: Path) -> None:
    path = tmp_path / "heldout.bin"
    (np.arange(1000, dtype=np.uint16) % SMALL.vocab).tofile(path)
    tokens = TokenBin(path)
    torch.manual_seed(0)
    model = DormouseModel(SMALL)

    first = heldout_loss(model, tokens, batches=3, batch=2, seq_len=8, seed=1)
    second = heldout_loss(model, tokens, batches=3, batch=2, seq_len=8, seed=999)
    assert first == pytest.approx(second)


def test_eval_windows_tile_the_stream_without_overlap(tmp_path: Path) -> None:
    path = tmp_path / "heldout.bin"
    (np.arange(1000, dtype=np.uint16) % SMALL.vocab).tofile(path)
    tokens = TokenBin(path)
    batches, batch, seq_len = 3, 2, 8
    need = seq_len + 1

    rows = []
    for index in range(batches):
        x, y = tokens.eval_batch(index, batch, seq_len)
        rows.append(torch.cat([x, y[:, -1:]], dim=1))
    covered = torch.cat(rows).reshape(-1)

    assert covered.numel() == batches * batch * need <= len(tokens)
    assert torch.equal(covered, torch.arange(covered.numel()) % SMALL.vocab)


def test_eval_pass_refuses_to_run_past_the_stream(tmp_path: Path) -> None:
    path = tmp_path / "heldout.bin"
    (np.arange(1000, dtype=np.uint16)).tofile(path)
    tokens = TokenBin(path)
    with pytest.raises(ValueError, match="cannot run past"):
        tokens.eval_batch(index=100, batch_size=2, seq_len=8)


def test_heldout_loss_restores_the_caller_mode(tmp_path: Path) -> None:
    path = tmp_path / "heldout.bin"
    (np.arange(1000, dtype=np.uint16) % SMALL.vocab).tofile(path)
    model = DormouseModel(SMALL)
    model.train()
    heldout_loss(model, TokenBin(path), batches=1, batch=2, seq_len=8, seed=7)
    assert model.training
    model.eval()
    heldout_loss(model, TokenBin(path), batches=1, batch=2, seq_len=8, seed=7)
    assert not model.training


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), 0.0, -1.0])
def test_a_denominator_that_cannot_carry_bytes_is_refused(bad: float) -> None:
    with pytest.raises(LoudError):
        bpb(1.0, bad)


def test_a_negative_loss_is_refused() -> None:
    with pytest.raises(LoudError):
        bpb(-5.0, 4.0)


def test_the_heldout_denominator_comes_from_its_own_manifest(tmp_path: Path) -> None:
    stream = tmp_path / "heldout.bin"
    (np.arange(100, dtype=np.uint16)).tofile(stream)
    stream.with_suffix(".bin.json").write_text('{"bytes_per_token": 4.381842}')
    assert heldout_bytes_per_token(stream, 4.529084) == pytest.approx(4.381842)


def test_a_split_without_a_manifest_falls_back(tmp_path: Path) -> None:
    stream = tmp_path / "heldout.bin"
    (np.arange(100, dtype=np.uint16)).tofile(stream)
    assert heldout_bytes_per_token(stream, 4.529084) == pytest.approx(4.529084)


def test_a_manifest_without_a_usable_denominator_is_refused(tmp_path: Path) -> None:
    stream = tmp_path / "heldout.bin"
    (np.arange(100, dtype=np.uint16)).tofile(stream)
    stream.with_suffix(".bin.json").write_text('{"tokens": 100}')
    with pytest.raises(LoudError, match="bytes_per_token"):
        heldout_bytes_per_token(stream, 4.5)
