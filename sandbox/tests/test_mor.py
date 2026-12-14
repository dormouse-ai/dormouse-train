"""Mixture-of-Recursions: the router, the token budget and the fallback path.

Moved out of the engine suite with the mechanism. The pure checks are kept as they
were (balance is the BCE it claims, top-k among active tokens, budget rounding and
refusals, the KDA fallback's position order); the checks that drove a whole
`DormouseModel` (recursion counts, aux losses through the stack, the no-gate
parameter set) moved out with the integration. `run_mor_in_stack` in the sandbox
package is the glue that used to be `DormouseModel._run_mor`.
"""

from __future__ import annotations

import pytest
import torch
from dormouse_core.errors import LoudError
from dormouse_sandbox.mor import MoRRouter, _budget, run_mor, select_by_confidence
from torch.nn import functional as F

from dormouse_train.config import ModelConfig
from dormouse_train.model.block import Block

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
    return ModelConfig(**{**SMALL, **overrides})  # type: ignore[arg-type]


def test_mor_router_balance_is_the_bce_it_claims() -> None:
    torch.manual_seed(7)
    router = MoRRouter(d_model=16, passes=3)
    score = torch.rand(2, 8, requires_grad=True)
    target = (torch.rand(2, 8) > 0.5).to(score.dtype)
    want = F.binary_cross_entropy(score.clamp(1e-6, 1.0 - 1e-6), target)
    assert torch.allclose(router.balance(score, target), want)
    want.backward()
    assert score.grad is not None
    assert float(score.grad.abs().sum()) > 0.0


def test_mor_selects_the_top_k_among_the_active_tokens() -> None:
    score = torch.tensor([[0.9, 0.1, 0.8, 0.2, 0.7]])
    active = torch.tensor([[False, True, True, True, True]])
    index = select_by_confidence(score, active, 2)
    assert index.tolist() == [[2, 4]]


def test_mor_select_refuses_a_budget_outside_the_window() -> None:
    score = torch.rand(1, 4)
    active = torch.ones(1, 4, dtype=torch.bool)
    with pytest.raises(LoudError, match="token budget"):
        select_by_confidence(score, active, 5)
    with pytest.raises(LoudError, match="disagree"):
        select_by_confidence(torch.rand(1, 3), active, 2)


def test_mor_refuses_a_router_that_disagrees_with_the_loop() -> None:
    torch.manual_seed(13)
    window = [Block(config(), "gqa") for _ in range(4)]
    router = MoRRouter(SMALL["d_model"], 3)
    h = torch.randn(2, 16, SMALL["d_model"])
    inputs = [torch.randn(2, 16, SMALL["d_model"]) for _ in window]
    with pytest.raises(LoudError, match="does not match"):
        run_mor(h, window, router, inputs, passes=2)
    with pytest.raises(LoudError, match="first-pass inputs"):
        run_mor(h, window, router, inputs[:-1], passes=3)


def test_mor_budget_rounds_to_the_kda_tile() -> None:
    """A routed KDA subset has to be a whole number of chunks."""
    assert _budget(16, 2, 3, 8) == 8
    assert _budget(16, 3, 3, 8) == 8
    assert _budget(64, 2, 3, 8) == 40
    assert _budget(16, 2, 2, 1) == 8


def test_mor_budget_refuses_a_window_shorter_than_the_tile() -> None:
    with pytest.raises(LoudError, match="shorter than the KDA tile"):
        _budget(4, 2, 2, 8)


def test_mor_kda_fallback_runs_a_whole_chunk_in_position_order() -> None:
    """The fallback re-runs a KDA block on the subset, so order and tiling matter.

    The router scores rise with position, so top-k returns the last eight tokens in
    descending order. The fallback must sort them back to [8..15] before the block,
    or the KDA recurrence runs a scrambled sequence.
    """
    torch.manual_seed(20)
    block = Block(config(attn_pattern=("kda",), kda_chunk=8), "kda")
    router = MoRRouter(SMALL["d_model"], 2)
    with torch.no_grad():
        router.routers[0].weight.zero_()
        router.routers[0].weight[0, 0] = 1.0
    h = torch.zeros(1, 16, SMALL["d_model"])
    h[0, :, 0] = torch.arange(16, dtype=h.dtype)
    got, _, _ = run_mor(h, [block], router, [h], passes=2)
    score = router.score(h, 0)
    picked = torch.sort(
        select_by_confidence(score, torch.ones(1, 16, dtype=torch.bool), 8), dim=1
    ).values
    assert picked.tolist() == [[8, 9, 10, 11, 12, 13, 14, 15]]
    gather = picked.unsqueeze(-1).expand(-1, -1, SMALL["d_model"])
    selected = torch.gather(h, 1, gather)
    written = block(selected)
    weight = torch.gather(score, 1, picked).unsqueeze(-1)
    want = h.clone().scatter(1, gather, selected + weight * (written - selected))
    assert torch.allclose(got, want, atol=1e-6), (got - want).abs().max()
