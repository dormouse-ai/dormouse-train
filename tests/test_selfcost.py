"""The cost-penalised objective: the charge reaches the loss, the gates get gradients,
and a closed gate skips the call instead of multiplying by zero.

The failure this file guards is the empty model. The penalty is charged per token,
so the cheapest stack is one stem block by one pass, and `executed_frac` is measured
from the hard masks rather than from the probabilities that trained them.
"""

from __future__ import annotations

import torch

from dormouse_train.config import ModelConfig
from dormouse_train.model.model import DormouseModel

BASE = dict(
    layers=3,
    d_model=32,
    n_heads=4,
    n_kv_heads=2,
    head_dim=8,
    d_ffn=64,
    vocab=128,
    seq_len=32,
    loop_passes=3,
    loop_start_frac=0.0,
    loop_end_frac=1.0,
    loop_no_skip=True,
    loop_form="pure",
    loop_pure_norm=True,
    loop_spectral=0.0,
)


def _model(beta: float) -> DormouseModel:
    """A three-block, three-pass stack: one stem plus two gated blocks, two gated passes."""
    torch.manual_seed(0)
    return DormouseModel(ModelConfig(self_cost=beta, **BASE))


def test_the_penalty_is_the_only_difference_between_beta_zero_and_beta_positive() -> None:
    """Same seed, same batch, same gates: the loss moves by exactly the charged cost."""
    x = torch.randint(0, BASE["vocab"], (1, 16))
    y = torch.randint(0, BASE["vocab"], (1, 16))
    torch.manual_seed(0)
    free = _model(0.0)
    torch.manual_seed(0)
    charged = _model(0.1)
    #: The first call anchors the reference cost at the initial gates for both models.
    free.loss(x, y)
    charged.loss(x, y)
    #: A different, identical gate state for both: the forward functions stay equal and
    #: only the charged model's loss carries the penalty.
    assert free.selfcost is not None and charged.selfcost is not None
    with torch.no_grad():
        free.selfcost.logits.fill_(1.0)
        charged.selfcost.logits.fill_(1.0)
    loss_free = float(free.loss(x, y).detach())
    loss_charged = float(charged.loss(x, y).detach())
    assert charged.selfcost.last_penalty < 0.0
    assert abs((loss_charged - loss_free) - charged.selfcost.last_penalty) < 1e-4


def test_the_reference_cost_is_zero_and_closing_a_gate_lowers_it() -> None:
    """At the reference the charge is zero; a hard-closed slot makes it negative."""
    model = _model(0.1)
    assert model.selfcost is not None
    x = torch.randint(0, BASE["vocab"], (1, 16))
    y = torch.randint(0, BASE["vocab"], (1, 16))
    model.loss(x, y)
    assert abs(model.selfcost.last_cost) < 1e-6
    with torch.no_grad():
        model.selfcost.logits.fill_(-10.0)
    model.loss(x, y)
    assert model.selfcost.last_cost < 0.0


def test_measured_anchors_enter_the_cost() -> None:
    """A measured memory/file saving is charged even when the gates do not move."""
    model = _model(0.1)
    assert model.selfcost is not None
    x = torch.randint(0, BASE["vocab"], (1, 16))
    y = torch.randint(0, BASE["vocab"], (1, 16))
    model.loss(x, y)
    model.selfcost.set_cost(mem_mb=100.0, file_mb=10.0, reference=True)
    model.selfcost.set_cost(mem_mb=50.0, file_mb=5.0)
    model.loss(x, y)
    assert model.selfcost.last_cost < -0.4


def test_every_gate_gets_a_gradient_and_the_probabilities_are_in_range() -> None:
    model = _model(0.1)
    x = torch.randint(0, BASE["vocab"], (1, 16))
    y = torch.randint(0, BASE["vocab"], (1, 16))
    loss = model.loss(x, y)
    assert loss.ndim == 0
    loss.backward()
    assert model.selfcost is not None
    summary = model.selfcost.summary()
    assert summary["block_p"][0] == 1.0
    assert len(summary["block_p"]) == 3
    assert len(summary["pass_p"]) == 2
    assert all(0.0 < value < 1.0 for value in summary["block_p"][1:] + summary["pass_p"])
    grads = [model.selfcost.logits.grad]
    assert all(grad is not None for grad in grads)
    assert any(float(grad.abs().sum()) > 0.0 for grad in grads if grad is not None)


def test_a_closed_gate_skips_the_slot_and_the_stem_stays() -> None:
    model = _model(0.1)
    assert model.selfcost is not None
    torch.nn.init.constant_(model.selfcost.logits, -10.0)
    x = torch.randint(0, BASE["vocab"], (1, 16))
    y = torch.randint(0, BASE["vocab"], (1, 16))
    model.loss(x, y)
    summary = model.selfcost.summary()
    assert summary["block_on"] == [True, False, False]
    assert summary["pass_on"] == [False, False]
    assert summary["executed_frac"] < 0.2
    assert summary["executed_frac"] > 0.0
