"""Mixture-of-Depths: routing, capacity, the router's gradient, skip semantics, counters.

Moved out of the engine suite with the mechanism. The router and the routed block are
tested directly; the checks are the ones a routed stack fails silently. A router that
selects k tokens but a block that runs all of them, a skipped token that is not
bit-identical to its input, an auxiliary loss that never reaches the router, a
`forward_with_kv`-style interface mismatch: each has a counter or an equality here.
The engine-level tests (a whole DormouseModel with routed blocks, the loop
composition) moved out with the integration.
"""

from __future__ import annotations

import pytest
import torch
from dormouse_core.counters import Counters
from dormouse_core.errors import LoudError
from dormouse_sandbox.mod import MoDBlock, MoDRouter

from dormouse_train.config import ModelConfig

SMALL = dict(
    layers=4,
    d_model=32,
    n_heads=4,
    n_kv_heads=2,
    head_dim=8,
    d_ffn=64,
    vocab=512,
    seq_len=16,
)


def config(**overrides: object) -> ModelConfig:
    """The small stack; capacity is a sandbox argument now, not a config field."""
    return ModelConfig(**{**SMALL, **overrides})  # type: ignore[arg-type]


def test_mod_router_at_capacity_one_is_a_permutation_of_every_token() -> None:
    """Capacity 1.0 routes all `seq` tokens; the index is an order, not a subset."""
    torch.manual_seed(0)
    router = MoDRouter(d_model=16, capacity=1.0)
    h = torch.randn(2, 8, 16)
    index, probability, aux = router(h)
    assert index.shape == (2, 8)
    assert torch.equal(index.sort(dim=1).values, torch.arange(8).expand(2, 8))
    assert probability.shape == (2, 8)
    assert torch.isfinite(aux)


def test_mod_capacity_rounds_to_the_kernel_tile() -> None:
    """A fractional capacity picks `round(C·S)`, then a whole tile, then the window."""
    assert MoDRouter(16, capacity=0.5).plan(10) == 5
    assert MoDRouter(16, capacity=0.3, multiple=4).plan(10) == 4
    assert MoDRouter(16, capacity=0.5, multiple=4).plan(10) == 4
    assert MoDRouter(16, capacity=1.0).plan(10) == 10
    assert MoDRouter(16, capacity=0.1, multiple=8).plan(10) == 8


def test_mod_top_k_matches_the_router_scores() -> None:
    torch.manual_seed(1)
    router = MoDRouter(d_model=16, capacity=0.5)
    h = torch.randn(2, 10, 16)
    index, probability, _ = router(h)
    want = probability.topk(5, dim=1).indices
    assert torch.equal(index, want)
    assert index.unique(dim=1).shape == (2, 5)


def test_mod_auxiliary_loss_reaches_the_router() -> None:
    """The BCE is the router regulariser; a detached target with no gradient is dead."""
    torch.manual_seed(2)
    router = MoDRouter(d_model=16, capacity=0.5)
    h = torch.randn(2, 8, 16)
    _, _, aux = router(h)
    aux.backward()
    grad = router.linear.weight.grad
    assert grad is not None
    assert torch.isfinite(grad).all()
    assert float(grad.abs().sum()) > 0.0


def test_mod_skipped_tokens_are_bit_identical_to_the_input() -> None:
    torch.manual_seed(3)
    block = MoDBlock(config(), "gqa", capacity=0.25)
    x = torch.randn(2, 16, SMALL["d_model"])
    stream, _ = block(x)
    index = block.router(x)[0]
    mask = torch.zeros(2, 16, dtype=torch.bool).scatter(1, index, True)
    assert torch.equal(stream[~mask], x[~mask])
    assert not torch.equal(stream[mask], x[mask])


def test_mod_block_reports_tokens_and_skips() -> None:
    torch.manual_seed(4)
    block = MoDBlock(config(), "gqa", capacity=0.5)
    x = torch.randn(2, 16, SMALL["d_model"])
    counters = Counters()
    block(x, counters)
    assert counters.counts["mod_tokens"] == 2 * 8
    assert counters.counts["mod_skipped"] == 2 * 8


def test_mod_capacity_one_runs_the_block_in_the_original_order() -> None:
    """The dense arm feeds `x` to the block unchanged; top-k is not a permutation."""
    torch.manual_seed(15)
    block = MoDBlock(config(), "gqa", capacity=1.0)
    x = torch.randn(2, 16, SMALL["d_model"])
    with torch.no_grad():
        stream, _ = block(x)
        written = block.block(x)
        _, probability, _ = block.router(x)
    want = x + probability.unsqueeze(-1) * (written - x)
    assert torch.allclose(stream, want, atol=1e-6), (stream - want).abs().max()


def test_mod_kda_refuses_a_window_shorter_than_its_tile() -> None:
    """Rounding to a KDA chunk must fail by name, not reach KDA with a bad length."""
    router = MoDRouter(16, capacity=0.5, multiple=8)
    with pytest.raises(LoudError, match="shorter than the KDA tile"):
        router.plan(4)


def test_mod_kda_runs_the_selected_subset_in_position_order() -> None:
    """A KDA block must see a contiguous chunk, not score order."""
    torch.manual_seed(21)
    block = MoDBlock(config(attn_pattern=("kda",), kda_chunk=8), "kda", capacity=0.5)
    with torch.no_grad():
        block.router.linear.weight.zero_()
        block.router.linear.weight[0, 0] = 1.0
    x = torch.zeros(2, 16, SMALL["d_model"])
    x[:, :, 0] = torch.arange(16, dtype=x.dtype)
    with torch.no_grad():
        stream, _ = block(x)
        index, probability, _ = block.router(x)
    index = torch.sort(index, dim=1).values
    gather = index.unsqueeze(-1).expand(-1, -1, SMALL["d_model"])
    selected = torch.gather(x, 1, gather)
    written = block.block(selected)
    weight = torch.gather(probability, 1, index).unsqueeze(-1)
    want = x.clone().scatter(1, gather, selected + weight * (written - selected))
    assert torch.allclose(stream, want, atol=1e-6), (stream - want).abs().max()
