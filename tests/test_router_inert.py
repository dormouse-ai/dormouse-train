"""A one-expert router is dead: the FFN's function must not depend on it.

`configs/train138m.toml` and `train-frozen/configs/cont_v2.toml` run `moe_experts=1`
with `moe_topk=1`. A softmax over one logit is 1.0 for every token, so the top-1 weight
is the constant 1.0 whatever the router computes, and the router's gradient is exactly
zero. The two assertions below are the proof: the module output is bit-identical when
the router weights are replaced with noise, and one backward leaves the router's
gradient at zero while the experts read real gradients. If a future edit gives the
router a live path at one expert (a learned scale on the expert output, a residual
gate), the bit-identity fails and the config has to be decided, not inherited.
Measurements: `research/ROUTER-INERT.md`.
"""

from __future__ import annotations

import torch

from dormouse_train.model.moe import MoEFFN


def _moe() -> MoEFFN:
    torch.manual_seed(0)
    return MoEFFN(64, 128, experts=1, top_k=1, shared=1, write_std=0.02)


def test_one_expert_topk_weight_is_exactly_one_after_a_balance_step() -> None:
    moe = _moe()
    moe.train()
    x = torch.randn(2, 16, 64)
    moe(x)
    #: The load balancer moves the bias toward uniform here; with one expert the bias
    #: is already uniform, so this also pins the second inert path.
    moe.update_balance()
    flat = x.reshape(-1, 64)
    logits = moe.router(flat) + moe.balance_bias
    assert logits.shape[-1] == 1
    assert logits.std().item() > 0.0, "the router must be computing something to be inert"
    weights, chosen = torch.softmax(logits, dim=-1).topk(1, dim=-1)
    weights = weights / weights.sum(dim=-1, keepdim=True)
    assert torch.equal(weights, torch.ones_like(weights))
    assert torch.count_nonzero(chosen) == 0


def test_router_weights_cannot_change_the_output_and_receive_zero_gradient() -> None:
    moe = _moe()
    moe.train()
    x = torch.randn(2, 16, 64)
    out = moe(x)
    with torch.no_grad():
        moe.router.weight.normal_(std=10.0)
    assert torch.equal(moe(x), out)

    moe.zero_grad(set_to_none=True)
    moe(x).pow(2).mean().backward()
    assert moe.router.weight.grad is not None
    assert torch.count_nonzero(moe.router.weight.grad) == 0
    #: Not a vacuous zero: the expert the router "chose" is the trained path.
    expert_grads = [p.grad for p in moe.experts_list[0].parameters() if p.grad is not None]
    assert any(torch.count_nonzero(g) > 0 for g in expert_grads)
