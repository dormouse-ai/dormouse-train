"""The LSH-memory arms: a gated read plus routed experts must report what they read.

Ported out of the engine suite with the mechanism: the harness builds the same
`HybridFFN` the block used to build, and calls it directly. The counters and the gate
histogram are still the evidence that the read and the router ran, and the third
engine test that shared this file (the finite-check cache) stayed in the engine.
"""

from __future__ import annotations

import torch
from dormouse_core.counters import Counters
from dormouse_sandbox.hybrid_ffn import HybridFFN, gate_stats
from dormouse_sandbox.memory_ffn import MemoryFFN

from dormouse_train.model.moe import MoEFFN


def _gate() -> HybridFFN:
    """One hybrid FFN over a four-expert router, small enough to run on CPU."""
    torch.manual_seed(0)
    base = MoEFFN(64, 96, experts=4, top_k=2, shared=1, write_std=0.02)
    memory = MemoryFFN(64, 96, rows=256, shards=4, glu=True)
    return HybridFFN(base, memory, 64)


def test_the_gate_starts_at_half_and_the_read_and_router_report() -> None:
    """Both branches run, the gate is neutral at step 0, and both counters move."""
    gate = _gate()
    x = torch.randn(2, 32, 64)
    counts = Counters()
    out = gate(x, counts)
    out.sum().backward()
    tokens = x.shape[0] * x.shape[1]
    assert counts.counts["moe_route"] == tokens * 2
    assert counts.counts["memory_ffn_read"] == tokens * 4
    assert gate.gate_count == tokens * 64
    assert 0.45 < gate_stats(gate.gate_hist, gate.gate_count)["mean"] < 0.55
    assert gate.gate_hist.sum() == tokens * 64
    assert gate.memory.usage_all.sum() == tokens * 4
    assert gate.memory.key_usage_a.sum() == tokens


def test_without_the_gate_the_memory_replaces_the_dense_ffn() -> None:
    """The old replace arm stays the default behaviour and reports its own read."""
    torch.manual_seed(0)
    memory = MemoryFFN(64, 96, rows=256, shards=4)
    x = torch.randn(1, 32, 64)
    counts = Counters()
    memory(x, counts)
    assert counts.counts["memory_ffn_read"] == 32 * 4
