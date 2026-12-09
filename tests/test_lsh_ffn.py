"""The LSH-memory arms: a gated read plus routed experts must report what they read.

These are wiring checks, not quality checks. The address is computed, so the only
silent failure is a mechanism that is built and never called; the counters and the
gate histogram are the evidence that it ran.
"""

from __future__ import annotations

import torch
from dormouse_core.counters import Counters

from dormouse_train.config import ModelConfig
from dormouse_train.model.hybrid_ffn import HybridFFN, gate_stats
from dormouse_train.model.moe import MoEFFN
from dormouse_train.model.model import DormouseModel


def _config(**overrides: object) -> ModelConfig:
    """A one-block model small enough to run on CPU in a test."""
    values: dict[str, object] = {
        "layers": 1,
        "d_model": 64,
        "n_heads": 4,
        "n_kv_heads": 2,
        "head_dim": 16,
        "d_ffn": 96,
        "vocab": 256,
        "seq_len": 32,
        "moe_experts": 4,
        "moe_topk": 2,
        "memory_ffn_rows": 256,
        "memory_ffn_shards": 4,
        "memory_ffn_hybrid": True,
    }
    values.update(overrides)
    return ModelConfig(**values)  # type: ignore[arg-type]


def test_the_gate_starts_at_half_and_the_read_and_router_report() -> None:
    """Both branches run, the gate is neutral at step 0, and both counters move."""
    torch.manual_seed(0)
    model = DormouseModel(_config())
    block = model.blocks[0]
    assert isinstance(block.mlp, HybridFFN)
    assert isinstance(block.mlp.base, MoEFFN)
    x = torch.randint(0, 256, (2, 32))
    counts = Counters()
    loss = model.loss(x, x, counters=counts)
    loss.backward()
    tokens = x.numel()
    assert counts.counts["moe_route"] == tokens * 2
    assert counts.counts["memory_ffn_read"] == tokens * 4
    gate = block.mlp
    assert gate.gate_count == tokens * 64
    assert 0.45 < gate_stats(gate.gate_hist, gate.gate_count)["mean"] < 0.55
    assert gate.gate_hist.sum() == tokens * 64
    assert gate.memory.usage_all.sum() == tokens * 4
    assert gate.memory.key_usage_a.sum() == tokens


def test_without_the_gate_the_memory_replaces_the_dense_ffn() -> None:
    """The old replace arm stays the default behaviour and reports its own read."""
    torch.manual_seed(0)
    model = DormouseModel(_config(memory_ffn_hybrid=False, moe_experts=0))
    block = model.blocks[0]
    assert not isinstance(block.mlp, HybridFFN)
    x = torch.randint(0, 256, (1, 32))
    counts = Counters()
    model.loss(x, x, counters=counts)
    assert counts.counts["memory_ffn_read"] == x.numel() * 4


def test_the_finite_check_holds_no_growing_cache_when_the_grad_set_moves() -> None:
    """A sparse MoE changes the gradient total every step; nothing may accumulate.

    The old implementation reused one device buffer keyed by size and the test measured
    that cache. The current one stacks the per-parameter flags into a single host read
    and keeps no module-level state, so the invariant worth testing is that no cache
    appears at all, which the second assertion pins.
    """
    from dormouse_train.train import step as step_module

    before = set(vars(step_module))
    assert bool(step_module._grads_finite([torch.zeros(3)]))
    assert bool(step_module._grads_finite([torch.zeros(7)]))
    assert bool(step_module._grads_finite([torch.zeros(7)] * 3))
    after = set(vars(step_module))
    assert after - before == set(), f"the finite check grew module state: {after - before}"
    assert not hasattr(step_module, "_FINITE")
