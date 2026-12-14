"""The cost-penalised objective: the charge reaches the loss, the gates get gradients,
and a closed gate skips the call instead of multiplying by zero.

The failure this file guards is the empty model: the penalty is charged per token, so
the cheapest stack is one stem block by one pass. SelfCost is driven directly here
because the engine no longer wires it.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from dormouse_sandbox.selfcost import SelfCost

KINDS = ["gqa", "gqa", "gqa"]


def _config(**extra: object) -> SimpleNamespace:
    values = dict(
        d_model=32,
        n_heads=4,
        n_kv_heads=2,
        head_dim=8,
        d_ffn=64,
        seq_len=32,
        loop_passes=3,
        loop_start_frac=0.0,
        loop_end_frac=1.0,
        self_cost=0.1,
        self_cost_param_weight=0.0,
        self_cost_loop_weight=1.0,
        self_cost_form="log",
    )
    values.update(extra)
    return SimpleNamespace(**values)


def _cost(**extra: object) -> SelfCost:
    torch.manual_seed(0)
    return SelfCost(_config(**extra), KINDS)  # type: ignore[arg-type]


def _run_all(cost: SelfCost) -> None:
    cost.begin_forward()
    for index in range(1, len(KINDS)):
        cost.block_gate(index, torch.zeros(1))
    for pass_index in range(len(KINDS) - 1):
        cost.pass_gate(pass_index, torch.zeros(1))


def test_the_penalty_is_zero_at_the_reference_and_negative_when_gates_close() -> None:
    """The gate init is the reference; closing slots can only lower the cost."""
    cost = _cost()
    _run_all(cost)
    assert float(cost.log_cost()) == pytest.approx(0.0, abs=1e-6)
    with torch.no_grad():
        cost.logits.fill_(-40.0)
    _run_all(cost)
    assert float(cost.expected()) < 1.0
    assert float(cost.penalty()) < 0.0


def test_every_gate_gets_a_gradient() -> None:
    """A gate that never receives a slope is a switch that cannot learn."""
    cost = _cost()
    _run_all(cost)
    cost.penalty().backward()
    assert cost.logits.grad is not None
    assert torch.isfinite(cost.logits.grad).all()
    assert float(cost.logits.grad.abs().sum()) > 0.0


def test_a_closed_gate_skips_the_slot() -> None:
    """Below one half the mask says do not run: the saving is wall-clock, not a zero."""
    cost = _cost()
    cost.begin_forward()
    with torch.no_grad():
        cost.logits.fill_(-40.0)
    _, run = cost.block_gate(1, torch.zeros(1))
    assert run is False
    assert cost.block_executed(1) is False
    _, run_pass = cost.pass_gate(0, torch.zeros(1))
    assert run_pass is False


def test_full_gates_are_exactly_the_linear_reference() -> None:
    """Every slot on: the linear cost is zero, not a fraction of the reference."""
    cost = _cost(self_cost_form="linear", self_cost_param_weight=1.0)
    _run_all(cost)
    with torch.no_grad():
        cost.logits.fill_(40.0)
    _run_all(cost)
    assert float(cost.expected_cost()) == 0.0


def test_parameter_term_is_charged_once_and_passes_are_half_price() -> None:
    """The reference is `params + 0.5 * passes * window_flops`; the floor is one pass."""
    cost = _cost(self_cost_form="linear", self_cost_param_weight=1.0, self_cost_loop_weight=0.5)
    with torch.no_grad():
        cost.logits.fill_(40.0)
    _run_all(cost)
    params, window, passes = cost._linear_terms()
    want = cost.w_param * params + cost.w_loop * passes * window
    assert float(want) == float(cost.reference_cost)
