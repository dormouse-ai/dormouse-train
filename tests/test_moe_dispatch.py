"""Fixed-capacity MoE dispatch computes the eager gather's function.

A captured CUDA graph cannot hold `nonzero`'s data-dependent shape: the replay would
read the routing indices the capture saw. The capacity path sorts the assignments and
reads a fixed number of rows per expert, so every launch has the same shape. This test
pins the two paths to the same loss and gradients on one batch, and pins the drop
accounting to zero at the default slack.
"""

from __future__ import annotations

import dataclasses

import torch

from dormouse_train.config import ModelConfig
from dormouse_train.model.model import DormouseModel
from dormouse_train.model.moe import MoEFFN
from dormouse_train.model.tsct import FactorLinear

CONFIG = ModelConfig(
    layers=2,
    d_model=64,
    n_heads=2,
    n_kv_heads=1,
    head_dim=32,
    d_ffn=128,
    vocab=256,
    seq_len=32,
    attn_pattern=(),
    embed_rank=16,
    weight_qat="none",
    lowbit_mode="off",
    activation_store="bf16",
    loop_passes=1,
    moe_experts=4,
    moe_topk=1,
    moe_shared=1,
)


def _batch() -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.randint(
        0, CONFIG.vocab, (2, CONFIG.seq_len), generator=torch.Generator().manual_seed(3)
    )
    return x, (x + 1) % CONFIG.vocab


def _step(config: ModelConfig) -> tuple[float, dict[str, torch.Tensor], int]:
    torch.manual_seed(11)
    model = DormouseModel(config)
    x, y = _batch()
    loss = model.loss(x, y)
    loss.backward()
    grads = {
        name: parameter.grad.detach().clone()
        for name, parameter in model.named_parameters()
        if parameter.grad is not None
    }
    dropped = sum(int(block.mlp.dropped) for block in model.blocks)
    return float(loss.detach()), grads, dropped


def test_capacity_dispatch_matches_the_eager_gather() -> None:
    """One batch, same weights: loss and every gradient agree."""
    eager_loss, eager_grads, _ = _step(CONFIG)
    capacity = dataclasses.replace(CONFIG, moe_dispatch="capacity", moe_capacity=256)
    capacity_loss, capacity_grads, dropped = _step(capacity)

    assert dropped == 0, "the parity batch overflowed the fixed capacity"
    assert abs(eager_loss - capacity_loss) < 1e-4, (
        f"capacity loss {capacity_loss:.7f} against eager {eager_loss:.7f}"
    )
    assert set(eager_grads) == set(capacity_grads)
    worst = max(
        float((value - capacity_grads[name]).abs().max()) for name, value in eager_grads.items()
    )
    assert worst < 1e-5, f"a gradient diverged by {worst:.2e}"


def test_capacity_dispatch_counts_what_it_drops() -> None:
    """A capacity of one slot per expert proves the overflow is counted, not hidden."""
    tight = dataclasses.replace(CONFIG, moe_dispatch="capacity", moe_capacity=1)
    _, _, dropped = _step(tight)
    #: Two rows of 32 tokens over four experts: at least 60 assignments do not fit.
    assert dropped >= 60


def test_single_expert_identity_skips_the_router_exactly() -> None:
    """experts=1/topk=1 with no row droppable is shared+expert, bit for bit.

    The router's softmax over one logit is exactly 1, so dropping the router
    GEMM, the histograms and the weight multiply must not move the output or
    any gradient except the router's own (exactly zero before, `None` now:
    its value cannot reach the output). The hit histograms and the drop
    counter keep their old values, and a capacity too small for the rows
    still takes the dispatch path and counts what it drops.
    """
    import copy

    torch.manual_seed(5)
    module = MoEFFN(
        16, 32, experts=1, top_k=1, shared=1, write_std=0.02, dispatch="capacity", capacity=0
    )
    module.train()
    reference = copy.deepcopy(module)
    x = torch.randn(3, 8, 16, generator=torch.Generator().manual_seed(9))
    out = module(x)
    manual = reference.shared(x.reshape(-1, 16)) + reference.experts_list[0](x.reshape(-1, 16))
    assert float((out - manual.reshape(out.shape)).abs().max().detach()) == 0.0
    out.sum().backward()
    manual.sum().backward()
    assert module.router.weight.grad is None
    for (name, parameter), (_, ref_parameter) in zip(
        module.named_parameters(), reference.named_parameters(), strict=True
    ):
        if name.startswith("router"):
            continue
        assert parameter.grad is not None and ref_parameter.grad is not None, name
        assert float((parameter.grad - ref_parameter.grad).abs().max()) == 0.0, name
    assert module.pending_hits.tolist() == [24.0]
    assert module.expert_hits.tolist() == [24.0]
    assert int(module.dropped) == 0

    tight = MoEFFN(
        16, 32, experts=1, top_k=1, shared=1, write_std=0.02, dispatch="capacity", capacity=2
    )
    tight.train()
    tight(torch.randn(8, 16, generator=torch.Generator().manual_seed(1)))
    assert int(tight.dropped) == 6  # 8 rows, 2 slots: the rest are counted, not read
    assert tight.pending_hits.tolist() == [8.0]


def _mlp_params(model: DormouseModel) -> int:
    return sum(parameter.numel() for parameter in model.blocks[0].mlp.parameters())


def test_moe_rank_factorises_the_shared_expert_and_every_routed_one() -> None:
    """`ffn_tsct_rank` sizes every SwiGLU in the MoE, shared and routed alike.

    A factorised projection at rank `r` stores `r·(in + out)` values (`u` and `v`), so
    one expert at `r` holds `3·r·(d_model + d_ffn)` against the dense
    `3·d_model·d_ffn`; the router stays dense at `d_model·experts` either way.
    """
    rank = 32
    torch.manual_seed(11)
    model = DormouseModel(dataclasses.replace(CONFIG, ffn_tsct_rank=rank))
    factors = [module for module in model.modules() if isinstance(module, FactorLinear)]
    #: Two blocks, shared plus four routed experts, three matrices each.
    assert len(factors) == CONFIG.layers * (CONFIG.moe_experts + CONFIG.moe_shared) * 3
    for block in model.blocks:
        mlp = block.mlp
        assert mlp.shared.gate.rank == rank
        assert all(expert.down.rank == rank for expert in mlp.experts_list)
        want = (CONFIG.moe_experts + CONFIG.moe_shared) * 3 * rank * (
            CONFIG.d_model + CONFIG.d_ffn
        ) + CONFIG.d_model * CONFIG.moe_experts
        assert sum(parameter.numel() for parameter in mlp.parameters()) == want
    x, y = _batch()
    loss = model.loss(x, y)
    loss.backward()
    gate = model.blocks[0].mlp.shared.gate
    assert isinstance(gate, FactorLinear)
    assert gate.u.grad is not None and torch.isfinite(gate.u.grad).all()


def test_moe_rank_zero_keeps_the_dense_state_dict() -> None:
    """Rank 0 is the control: dense `weight` keys, no factor pair, dense parameter count."""
    torch.manual_seed(11)
    model = DormouseModel(CONFIG)
    assert not any(isinstance(module, FactorLinear) for module in model.modules())
    state = model.state_dict()
    assert "blocks.0.mlp.shared.gate.weight" in state
    assert "blocks.0.mlp.experts_list.0.up.weight" in state
    assert not any(key.endswith((".u", ".v")) for key in state)
    dense = 3 * CONFIG.d_model * CONFIG.d_ffn
    want = (CONFIG.moe_experts + CONFIG.moe_shared) * dense + CONFIG.d_model * CONFIG.moe_experts
    assert _mlp_params(model) == want
    ranked = DormouseModel(dataclasses.replace(CONFIG, ffn_tsct_rank=32))
    assert _mlp_params(ranked) < _mlp_params(model)


def test_top_two_capacity_matches_the_eager_gather() -> None:
    """The second expert of a top-2 route arrives through its own slot, not a sum."""
    top2 = dataclasses.replace(CONFIG, moe_topk=2)
    eager_loss, eager_grads, _ = _step(top2)
    capacity = dataclasses.replace(top2, moe_dispatch="capacity", moe_capacity=256)
    capacity_loss, capacity_grads, dropped = _step(capacity)

    assert dropped == 0
    assert abs(eager_loss - capacity_loss) < 1e-4
    worst = max(
        float((value - capacity_grads[name]).abs().max()) for name, value in eager_grads.items()
    )
    assert worst < 1e-5
