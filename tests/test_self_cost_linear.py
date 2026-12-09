"""The linear asymmetric cost: zero at the reference, and the parameter term is once.

The preference this guards is "loops over parameters". A pass must be a separate,
cheaper term, and a kept block must be charged once rather than once per pass.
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
    loop_passes=6,
    loop_start_frac=0.0,
    loop_end_frac=1.0,
    loop_no_skip=True,
    loop_form="pure",
    loop_pure_norm=True,
    loop_spectral=0.0,
    self_cost=0.1,
    self_cost_form="linear",
    self_cost_param_weight=1.0,
    self_cost_loop_weight=0.5,
)


def test_full_gates_are_exactly_the_reference() -> None:
    """Every slot on: the cost is zero, not a fraction of the reference."""
    torch.manual_seed(0)
    model = DormouseModel(ModelConfig(**BASE))
    assert model.selfcost is not None
    with torch.no_grad():
        model.selfcost.logits.fill_(40.0)
        model.loss(
            torch.randint(0, 128, (1, 16)), torch.randint(0, 128, (1, 16))
        )
    assert float(model.selfcost.expected_cost()) == 0.0


def test_parameter_term_is_charged_once_and_passes_are_half_price() -> None:
    """The reference is `params + 0.5 * passes * window_flops`; the floor is one pass."""
    torch.manual_seed(0)
    model = DormouseModel(ModelConfig(**BASE))
    cost = model.selfcost
    assert cost is not None
    expected_reference = sum(cost.params) + 0.5 * 6 * cost.window_flops
    assert abs(cost.reference_cost - expected_reference) < 1e-6
    with torch.no_grad():
        cost.logits.fill_(-40.0)
        model.loss(
            torch.randint(0, 128, (1, 16)), torch.randint(0, 128, (1, 16))
        )
    #: One stem block by one pass: params[0] + 0.5 * 1 * flops[0].
    floor = cost.params[0] + 0.5 * cost.flops[0]
    assert abs(float(cost.expected_cost()) - (floor / cost.reference_cost - 1.0)) < 1e-6
