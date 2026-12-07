"""The addressed FFN: row shards stay separate, gradients reach only gathered rows."""

from __future__ import annotations

import torch

from dormouse_train.config import ModelConfig
from dormouse_train.model.block import Block, SwiGLU
from dormouse_train.model.memory_ffn import MemoryFFN, usage_stats


def _config(rows: int, *, shards: int = 4, act_before: bool = False) -> ModelConfig:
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
        memory_ffn_rows=rows,
        memory_ffn_shards=shards,
        memory_ffn_act_before=act_before,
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


def test_rows_zero_builds_the_dense_ffn() -> None:
    """`memory_ffn_rows = 0` is the control arm, not an empty table."""
    block = Block(_config(0))
    assert isinstance(block.mlp, SwiGLU)


def test_block_runs_with_the_addressed_ffn() -> None:
    """The replacement keeps the block's interface, including the second loop pass."""
    block = Block(_config(32))
    x = torch.randn(1, 8, 8)
    out, state = block.run(x)
    assert out.shape == x.shape
    assert state is None
