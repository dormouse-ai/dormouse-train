"""The addressed FFN: row shards stay separate, gradients reach only gathered rows.

Ported out of the engine suite with the mechanism. The harness builds `MemoryFFN`
directly; the two checks that used to go through `Block` are kept by swapping the
addressed FFN into a dense block's `mlp` slot, which is exactly the interface the
branch had to honour.
"""

from __future__ import annotations

import pytest
import torch
from dormouse_core.errors import LoudError
from dormouse_sandbox.memory_ffn import MemoryFFN, usage_stats

from dormouse_train.config import ModelConfig
from dormouse_train.model.block import Block


def _config() -> ModelConfig:
    return ModelConfig(
        layers=2,
        d_model=8,
        n_heads=2,
        n_kv_heads=1,
        head_dim=4,
        d_ffn=4,
        vocab=32,
        seq_len=8,
        weight_qat="none",
    )


def test_a_gather_touches_only_the_addressed_shard() -> None:
    """Each row lives in one parameter; a route must not read a neighbour's block."""
    module = MemoryFFN(8, 4, rows=32, shards=4)
    address = torch.tensor([0, 8, 16, 24])
    weight = torch.ones(4, 1)
    module._gather(address, weight, None).sum().backward()
    for shard, value in enumerate(module.values):
        assert value.grad is not None
        touched = value.grad.abs().sum(dim=-1).nonzero().flatten().tolist()
        assert touched == [0], f"shard {shard} touched rows {touched}"


def test_row_read_has_a_shadow_and_a_scale_gradient() -> None:
    """The ternary read must train the row and its scale, not only the dequantised copy."""
    module = MemoryFFN(8, 4, rows=8, shards=2)
    #: A constant row codes to +1 everywhere, so `Σ grad·code` cannot cancel to zero
    #: by sign, which is what makes the scale-gradient assertion deterministic.
    with torch.no_grad():
        for value in module.values:
            value.fill_(1.0)
    address = torch.tensor([1, 5])
    module._gather(address, torch.ones(2, 1), None).sum().backward()
    for value, scale in zip(module.values, module.scales, strict=True):
        assert value.grad is not None and float(value.grad.abs().sum()) > 0.0
        assert scale.grad is not None and float(scale.grad.abs().sum()) > 0.0


def test_forward_shape_and_usage_counts() -> None:
    """One forward reads four candidates per token and records both counters."""
    module = MemoryFFN(8, 4, rows=32, shards=4)
    x = torch.randn(2, 3, 8)
    y = module(x)
    assert y.shape == x.shape
    assert int(module.usage.sum()) == 2 * 3
    assert int(module.usage_all.sum()) == 2 * 3 * 4
    stats = usage_stats(module.usage)
    assert 0.0 < stats["normalized"] <= 1.0
    assert stats["used"] <= 32


def test_act_before_changes_the_mix() -> None:
    """M and M2 are different functions on the same table and the same address."""
    after = MemoryFFN(8, 4, rows=32, shards=4, act_before=False)
    before = MemoryFFN(8, 4, rows=32, shards=4, act_before=True)
    before.load_state_dict(after.state_dict())
    x = torch.randn(1, 3, 8)
    assert not torch.allclose(after(x), before(x))


def test_rows_zero_is_refused_not_an_empty_table() -> None:
    """`memory_ffn_rows = 0` used to mean the dense control arm; the mechanism refuses it."""
    with pytest.raises(LoudError, match="empty table"):
        MemoryFFN(8, 4, rows=0, shards=1)


def test_block_runs_with_the_addressed_ffn() -> None:
    """The replacement keeps the block's interface, including the second loop pass."""
    block = Block(_config())
    block.mlp = MemoryFFN(8, 4, rows=32, shards=4)
    x = torch.randn(1, 8, 8)
    out, state = block.run(x)
    assert out.shape == x.shape
    assert state is None


def test_route_names_four_rows_in_range() -> None:
    """The exposed router returns the same four candidates the forward reads."""
    module = MemoryFFN(8, 4, rows=32, shards=4)
    address, weight = module.route(torch.randn(2, 3, 8))
    assert address.shape == (2, 3, 4)
    assert weight.shape == (2, 3, 4)
    assert int(address.min()) >= 0 and int(address.max()) < 32
    assert torch.allclose(weight.sum(dim=-1), torch.ones(2, 3))


def test_write_then_read_returns_the_addressed_row() -> None:
    """A write is a row assignment, and a read sees only the rows it names."""
    module = MemoryFFN(8, 4, rows=32, shards=4)
    with torch.no_grad():
        for value in module.values:
            value.zero_()
    vectors = torch.randn(3, 4)
    module.write_rows(torch.tensor([0, 12, 31]), vectors)
    read = module.read_rows(torch.tensor([0, 12, 31]))
    assert read.shape == (3, 4)
    #: The read is the per-row ternary code times the row scale, not the shadow.
    expected = []
    for row in vectors:
        scale = row.abs().mean().clamp_min(1e-8)
        expected.append((row / scale).round().clamp(-1, 1) * scale)
    assert torch.allclose(read, torch.stack(expected), atol=1e-6)
    untouched = module.read_rows(torch.tensor([1, 2]))
    assert float(untouched.abs().sum()) == 0.0
