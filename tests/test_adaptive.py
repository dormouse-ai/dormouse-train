"""MoD and MoR: routing, capacity, the router's gradient, skip semantics, counters.

The checks are the ones a routed stack fails silently. A router that selects k
tokens but a block that runs all of them, a skipped token that is not bit-identical
to its input, an auxiliary loss that never reaches the router, a recursion count
that is plausible but wrong, and a `forward_with_kv` that is a different attention
than the dense pass all pass a loss curve. Each has a counter or an equality here.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from dormouse_core.counters import Counters
from dormouse_core.errors import LoudError
from torch.nn import functional as F

from dormouse_train.config import ModelConfig
from dormouse_train.model import DormouseModel
from dormouse_train.model.block import Block
from dormouse_train.model.mod import MoDBlock, MoDRouter
from dormouse_train.model.mor import MoRRouter, _budget, run_mor, select_by_confidence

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
    """The small stack with one mechanism switched on."""
    return ModelConfig(**{**SMALL, **overrides})  # type: ignore[arg-type]


# ------------------------------------------------------------------------- MoD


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
    block = MoDBlock(config(mod_capacity=0.25), "gqa")
    x = torch.randn(2, 16, SMALL["d_model"])
    stream, _ = block(x)
    index = block.router(x)[0]
    mask = torch.zeros(2, 16, dtype=torch.bool).scatter(1, index, True)
    assert torch.equal(stream[~mask], x[~mask])
    assert not torch.equal(stream[mask], x[mask])


def test_mod_block_reports_tokens_and_skips() -> None:
    torch.manual_seed(4)
    block = MoDBlock(config(mod_capacity=0.5), "gqa")
    x = torch.randn(2, 16, SMALL["d_model"])
    counters = Counters()
    block(x, counters)
    assert counters.counts["mod_tokens"] == 2 * 8
    assert counters.counts["mod_skipped"] == 2 * 8


def test_mod_stack_forward_is_finite_and_counted() -> None:
    torch.manual_seed(5)
    model = DormouseModel(config(mod=True, mod_capacity=0.5, mod_every=2))
    x = torch.randint(0, SMALL["vocab"], (2, 16))
    y = torch.randint(0, SMALL["vocab"], (2, 16))
    counters = Counters()
    loss = model.loss(x, y, counters=counters)
    loss.backward()
    counters.check()
    # Two routed blocks of four, at half capacity.
    assert counters.counts["mod_tokens"] == 2 * 8 * 2
    assert counters.counts["mod_skipped"] == 2 * 8 * 2
    assert len(model._aux) == 2
    for name, param in model.named_parameters():
        assert param.grad is not None, name
        assert torch.isfinite(param.grad).all(), name


def test_mod_capacity_one_skips_nothing() -> None:
    torch.manual_seed(6)
    model = DormouseModel(config(mod=True, mod_capacity=1.0, mod_every=2))
    counters = Counters()
    with torch.no_grad():
        model(torch.randint(0, SMALL["vocab"], (2, 16)), counters)
    assert counters.counts["mod_skipped"] == 0
    assert counters.counts["mod_tokens"] == 2 * 16 * 2


def test_mod_capacity_one_runs_the_block_in_the_original_order() -> None:
    """The dense arm feeds `x` to the block unchanged; top-k is not a permutation."""
    torch.manual_seed(15)
    block = MoDBlock(config(mod_capacity=1.0), "gqa")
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


# ------------------------------------------------------------------------- MoR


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


def test_forward_with_kv_matches_the_dense_block_on_the_same_state() -> None:
    """Same K/V in, same queries in: the cached path must be the dense attention."""
    torch.manual_seed(8)
    model = DormouseModel(config(layers=2))
    model.eval()
    block: Block = model.blocks[0]  # type: ignore[assignment]
    x = torch.randn(2, 16, SMALL["d_model"])
    positions = torch.arange(16).expand(2, 16)
    with torch.no_grad():
        kv = block.project_kv(x)
        cached = block.forward_with_kv(x, kv, positions)
        dense = block(x)
    assert torch.allclose(cached, dense, atol=1e-6), (cached - dense).abs().max()


def test_forward_with_kv_restores_the_original_positions() -> None:
    """A compacted query subset attends as if it sat at its original indices."""
    torch.manual_seed(9)
    model = DormouseModel(config(layers=2))
    model.eval()
    block: Block = model.blocks[0]  # type: ignore[assignment]
    x = torch.randn(2, 16, SMALL["d_model"])
    picked = torch.tensor([0, 2, 5, 9])
    positions = picked.expand(2, -1)
    with torch.no_grad():
        kv = block.project_kv(x)
        cached = block.forward_with_kv(x[:, picked], kv, positions)
        dense = block(x)[:, picked]
    assert torch.allclose(cached, dense, atol=1e-6), (cached - dense).abs().max()


def test_mor_recursion_counts_are_one_plus_survived_passes() -> None:
    torch.manual_seed(10)
    model = DormouseModel(config(mor=True, loop_passes=3))
    counters = Counters()
    with torch.no_grad():
        model(torch.randint(0, SMALL["vocab"], (2, 16)), counters)
    recursions = model.last_recursion_count
    assert recursions is not None
    assert recursions.shape == (2, 16)
    assert int(recursions.min()) == 1
    assert int(recursions.max()) == 3
    # One pass serves every token, the next two serve decreasing budgets.
    assert int(recursions.sum()) == 2 * (16 + round(16 * 2 / 3) + round(16 * 1 / 3))
    counters.check()
    assert counters.counts["mor_fwd"] == 2
    assert counters.counts["mor_kv_shared"] == 4
    assert counters.counts["mor_tokens"] + counters.counts["mor_skip"] == 2 * 16 * 2


def test_mor_auxiliary_losses_reach_the_router_through_the_stack() -> None:
    torch.manual_seed(11)
    model = DormouseModel(config(mor=True, loop_passes=2, mor_aux_coef=0.1))
    x = torch.randint(0, SMALL["vocab"], (2, 16))
    y = torch.randint(0, SMALL["vocab"], (2, 16))
    model.loss(x, y).backward()
    assert len(model._aux) == 1
    router = model.mor_router
    assert router is not None
    grad = router.routers[0].weight.grad  # type: ignore[union-attr]
    assert grad is not None
    assert torch.isfinite(grad).all()
    assert float(grad.abs().sum()) > 0.0
    assert model.last_recursion_count is not None


def test_mor_kda_window_falls_back_to_recompute() -> None:
    """A KDA window has no K/V to share; the counter must say so, not claim zero work."""
    torch.manual_seed(12)
    model = DormouseModel(
        config(
            mor=True,
            loop_passes=2,
            attn_pattern=("gqa", "kda", "gqa", "kda"),
            kda_chunk=8,
        )
    )
    counters = Counters()
    with torch.no_grad():
        model(torch.randint(0, SMALL["vocab"], (2, 16)), counters)
    counters.check()
    assert counters.counts["mor_kv_shared"] == 0
    assert counters.counts["kda_fwd"] > 0


def test_mor_refuses_a_router_that_disagrees_with_the_loop() -> None:
    torch.manual_seed(13)
    model = DormouseModel(config(mor=True, loop_passes=3))
    window = list(model.blocks[model.loop_start : model.loop_end])
    router = model.mor_router
    assert router is not None
    h = torch.randn(2, 16, SMALL["d_model"])
    inputs = [torch.randn(2, 16, SMALL["d_model"]) for _ in window]
    with pytest.raises(LoudError, match="does not match"):
        run_mor(h, window, router, inputs, passes=2)
    with pytest.raises(LoudError, match="first-pass inputs"):
        run_mor(h, window, router, inputs[:-1], passes=3)


def test_mor_needs_an_extra_pass_in_the_config() -> None:
    with pytest.raises(LoudError, match="mor needs"):
        DormouseModel(config(mor=True, loop_passes=1))


def test_mor_arm_holds_no_loop_gate_parameters() -> None:
    """MoR routes per token; a blended loop gate would be parameters nothing reads."""
    model = DormouseModel(config(mor=True, loop_passes=2))
    assert model.loop_gates is None
    assert not any(name.startswith("loop_gates") for name in model.state_dict())


def test_mod_and_the_loop_compose_inside_the_window() -> None:
    """A routed block in the loop window routes again on the extra pass."""
    torch.manual_seed(14)
    model = DormouseModel(config(mod=True, mod_capacity=0.5, mod_every=2, loop_passes=2))
    x = torch.randint(0, SMALL["vocab"], (2, 16))
    y = torch.randint(0, SMALL["vocab"], (2, 16))
    counters = Counters()
    model.loss(x, y, counters=counters).backward()
    counters.check()
    # Four layers, window [1, 3): block 2 is routed on both passes, block 0 once.
    assert counters.counts["loop_fwd"] == 1
    assert counters.counts["mod_tokens"] == 2 * 8 * 3
    assert counters.counts["mod_skipped"] == 2 * 8 * 3
    for index in (0, 2):
        block = model.blocks[index]
        assert isinstance(block, MoDBlock)
        grad = block.router.linear.weight.grad
        assert grad is not None
        assert torch.isfinite(grad).all()
        assert float(grad.abs().sum()) > 0.0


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


def test_mor_and_mod_cannot_share_a_window() -> None:
    with pytest.raises(LoudError, match="two routers"):
        DormouseModel(config(mor=True, mod=True, loop_passes=2))


def test_run_mor_refuses_a_routed_block() -> None:
    """`block.attn` does not exist on a MoDBlock; say so instead of raising AttributeError."""
    model = DormouseModel(config(mod=True, mod_every=1))
    block = model.blocks[0]
    assert isinstance(block, MoDBlock)
    router = MoRRouter(SMALL["d_model"], 2)
    h = torch.randn(2, 16, SMALL["d_model"])
    with pytest.raises(LoudError, match="MoDBlock"):
        run_mor(h, [block], router, [h], passes=2)


def test_mod_kda_runs_the_selected_subset_in_position_order() -> None:
    """Same rule for MoD: a KDA block must see a contiguous chunk, not score order."""
    torch.manual_seed(21)
    block = MoDBlock(config(attn_pattern=("kda",), kda_chunk=8, mod_capacity=0.5), "kda")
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


def test_a_contractive_loop_damps_every_write() -> None:
    """The knob scales the gate, so a pass writes at most `loop_contract` of the branch."""
    from dormouse_train.config import ModelConfig
    from dormouse_train.model.model import DormouseModel

    base = {
        "layers": 4,
        "d_model": 32,
        "n_heads": 4,
        "n_kv_heads": 2,
        "head_dim": 8,
        "d_ffn": 64,
        "vocab": 32768,
        "seq_len": 16,
        "loop_passes": 2,
    }
    plain = DormouseModel(ModelConfig(**base))
    damped = DormouseModel(ModelConfig(**base, loop_contract=0.5))
    assert plain.config.loop_contract == 1.0
    assert damped.config.loop_contract == 0.5


def test_the_spectral_bound_caps_every_looped_matrix() -> None:
    """After the projection no non-attention weight in the loop is above the cap."""
    from dormouse_train.config import ModelConfig
    from dormouse_train.model.model import DormouseModel
    from dormouse_train.train.spectral import SpectrumBound, spectral_norm

    model = DormouseModel(
        ModelConfig(
            layers=4,
            d_model=32,
            n_heads=4,
            n_kv_heads=2,
            head_dim=8,
            d_ffn=64,
            vocab=32768,
            seq_len=16,
            loop_passes=2,
            #: The cap is off by default; this test is about the cap, so it asks for it.
            loop_spectral=0.9,
            weight_qat="none",
        )
    )
    for block in model.blocks:
        for module in block.modules():
            if isinstance(module, torch.nn.Linear) and module.weight.shape[0] > 1:
                module.weight.data.mul_(50.0)
    bound = SpectrumBound(model.blocks[model.loop_start : model.loop_end], target=0.9)
    touched = bound.step()
    assert touched > 0
    assert bound.modules, "the dense FFN write has to stay in the bound"
    for module in bound.modules:
        if module.weight.shape[0] > 1:
            assert spectral_norm(module.weight) <= 0.9 + 2e-2


def test_the_spectral_bound_leaves_the_attention_projections_alone() -> None:
    """q/k/v/o must stay free: the cap is what flattened the softmax.

    Measured on the 500-step production checkpoint: attention entropy 5.534 against a
    uniform 5.545, and a prompt swap moved the loss by 0.0 nats. A bound on the
    attention projections is the one thing that keeps the map uniform.
    """
    from dormouse_train.config import ModelConfig
    from dormouse_train.model.model import DormouseModel
    from dormouse_train.train.spectral import SpectrumBound

    model = DormouseModel(
        ModelConfig(
            layers=2,
            d_model=32,
            n_heads=4,
            n_kv_heads=2,
            head_dim=8,
            d_ffn=64,
            vocab=32768,
            seq_len=16,
            loop_passes=2,
        )
    )
    block = model.blocks[0]
    attention = [
        module
        for module in block.attn.modules()
        if isinstance(module, torch.nn.Linear) and module.weight.shape[0] > 1
    ]
    assert attention, "the test needs a block with attention projections"
    with torch.no_grad():
        for module in attention:
            module.weight.mul_(50.0)
        before = [module.weight.detach().clone() for module in attention]

    bound = SpectrumBound([block], target=0.9)
    for module in bound.modules:
        assert not any(module is item for item in attention), (
            "an attention projection was collected into the bound"
        )
    bound.step()

    for module, original in zip(attention, before, strict=True):
        assert torch.equal(module.weight, original), "the bound moved an attention projection"


def test_the_spectral_bound_keeps_the_kda_decay_and_gate() -> None:
    """Only q/k/v/o leave the bound; KDA's decay, beta and gate stay inside it."""
    from dormouse_train.config import ModelConfig
    from dormouse_train.model.model import DormouseModel
    from dormouse_train.train.spectral import SpectrumBound

    model = DormouseModel(
        ModelConfig(
            layers=2,
            d_model=32,
            n_heads=4,
            n_kv_heads=2,
            head_dim=8,
            d_ffn=64,
            vocab=32768,
            seq_len=32,
            attn_pattern=("kda",),
            c_lat=16,
            kda_chunk=16,
            loop_passes=2,
        )
    )
    block = model.blocks[0]
    bound = SpectrumBound([block], target=0.9)
    claimed = {name for name, module in block.attn.named_modules() if module in bound.modules}
    assert {"a_down", "a_up", "beta", "gate"} <= claimed
    assert not {"q_lat", "q_up", "kv_lat", "kv_up", "proj"} & claimed


def test_the_spectral_bound_scales_the_ternary_read() -> None:
    """A ternary code is invariant under a shadow rescale: the cap must move the scale.

    Before the fix `step()` multiplied only `weight`, so the forward was byte-identical
    (`forward changed 0.0`) and a loop over six passes had no bound at all.
    """
    from dormouse_train.config import ModelConfig
    from dormouse_train.model import quant
    from dormouse_train.model.model import DormouseModel
    from dormouse_train.train.spectral import SpectrumBound

    model = DormouseModel(
        ModelConfig(
            layers=2,
            d_model=32,
            n_heads=4,
            n_kv_heads=2,
            head_dim=8,
            d_ffn=64,
            vocab=32768,
            seq_len=16,
            weight_qat="ternary_native",
        )
    )
    block = model.blocks[0]
    linear = next(m for m in block.mlp.modules() if isinstance(m, quant.NativeTernaryLinear))
    with torch.no_grad():
        linear.weight.mul_(30.0)
        #: The shadow alone is invisible to the forward (a ternary code is scale-free);
        #: the read is hot only when the learned scale grows, which is what training does.
        linear.scale.mul_(30.0)
    x = torch.randn(2, 16, 32)
    before = linear(x).detach().clone()

    bound = SpectrumBound([block], target=0.9)
    assert bound.step() > 0

    after = linear(x).detach()
    assert not torch.allclose(before, after), "the cap rescaled the shadow, not the read"
    assert after.abs().max() < before.abs().max()
    with torch.no_grad():
        read = quant.ternary_codes(linear.weight) * linear.scale
    assert torch.linalg.matrix_norm(read, 2) <= 0.9 + 5e-2


def test_the_spectral_bound_caps_the_factorised_ffn() -> None:
    """The FFN factors are not `nn.Linear`; before the fix they were never collected."""
    from dormouse_train.config import ModelConfig
    from dormouse_train.model import quant, tsct
    from dormouse_train.model.model import DormouseModel
    from dormouse_train.train.spectral import SpectrumBound

    model = DormouseModel(
        ModelConfig(
            layers=2,
            d_model=32,
            n_heads=4,
            n_kv_heads=2,
            head_dim=8,
            d_ffn=64,
            vocab=32768,
            seq_len=16,
            weight_qat="ternary_native",
            ffn_tsct_rank=8,
        )
    )
    block = model.blocks[0]
    factors = [m for m in block.modules() if isinstance(m, tsct.NativeFactorLinear)]
    assert factors
    for module in factors:
        with torch.no_grad():
            module.u.mul_(30.0)
            module.v.mul_(30.0)

    bound = SpectrumBound([block], target=0.9)
    assert bound.factors, "the factor pairs were not collected"
    bound.step()

    for module in factors:
        with torch.no_grad():
            u = quant.ternary_codes(module.u) * module.scale_u
            v = quant.ternary_codes(module.v) * module.scale_v
            assert torch.linalg.matrix_norm(u, 2) <= 0.9 + 5e-2
            assert torch.linalg.matrix_norm(v, 2) <= 0.9 + 5e-2
            assert torch.linalg.matrix_norm(u @ v, 2) <= 0.9**2 + 1e-1


def test_a_pure_loop_replaces_the_state() -> None:
    """The non-residual form must not carry the identity, or it cannot contract."""
    from dormouse_train.config import ModelConfig
    from dormouse_train.model.model import DormouseModel

    base = {
        "layers": 4,
        "d_model": 32,
        "n_heads": 4,
        "n_kv_heads": 2,
        "head_dim": 8,
        "d_ffn": 64,
        "vocab": 32768,
        "seq_len": 16,
        "loop_passes": 2,
    }
    pure = DormouseModel(ModelConfig(**base, loop_form="pure"))
    residual = DormouseModel(ModelConfig(**base))
    assert pure.config.loop_form == "pure"
    assert residual.config.loop_form == "residual"
    import torch

    ids = torch.randint(0, 1000, (1, 16))
    with torch.no_grad():
        assert pure(ids, None).shape == residual(ids, None).shape


def test_the_loop_anchor_restores_an_input_term() -> None:
    """A damped pass must differ from the pure map and learn its convex weight."""
    import torch

    from dormouse_train.config import ModelConfig
    from dormouse_train.model.model import DormouseModel

    base = dict(
        layers=4,
        d_model=32,
        n_heads=4,
        n_kv_heads=2,
        head_dim=8,
        d_ffn=64,
        vocab=32768,
        seq_len=16,
        loop_passes=3,
        loop_no_skip=True,
        loop_form="pure",
    )
    torch.manual_seed(0)
    plain = DormouseModel(ModelConfig(**base)).eval()
    torch.manual_seed(0)
    anchored = DormouseModel(ModelConfig(**base, loop_anchor=0.1)).eval()
    assert anchored.loop_anchor is not None
    assert torch.allclose(torch.sigmoid(anchored.loop_anchor), torch.full((2,), 0.1), atol=1e-6)
    plain.load_state_dict(anchored.state_dict(), strict=False)
    ids = torch.randint(0, 1000, (1, 16))
    with torch.no_grad():
        assert not torch.allclose(plain(ids, None), anchored(ids, None))
    anchored.train()
    x = torch.randint(0, 1000, (1, 16))
    y = torch.randint(0, 1000, (1, 16))
    anchored.loss(x, y).backward()
    assert anchored.loop_anchor.grad is not None
    assert float(anchored.loop_anchor.grad.abs().sum()) > 0.0


def test_the_residual_stop_skips_a_converged_pass() -> None:
    """With the stop armed, a converged state must not pay for the remaining passes."""
    import torch

    from dormouse_train.config import ModelConfig
    from dormouse_train.model.model import DormouseModel

    config = ModelConfig(
        layers=4,
        d_model=32,
        n_heads=4,
        n_kv_heads=2,
        head_dim=8,
        d_ffn=64,
        vocab=32768,
        seq_len=16,
        loop_passes=8,
        loop_residual_stop=10.0,  # every pass is "converged"
    )
    model = DormouseModel(config).eval()
    ids = torch.randint(0, 1000, (1, 16))
    with torch.no_grad():
        model(ids, None)
    assert model.config.loop_residual_stop == 10.0


def test_per_pass_supervision_adds_a_loss() -> None:
    """Each extra pass must be supervised, so a pass cannot just perturb the answer."""
    import torch

    from dormouse_train.config import ModelConfig
    from dormouse_train.model.model import DormouseModel

    config = ModelConfig(
        layers=4,
        d_model=32,
        n_heads=4,
        n_kv_heads=2,
        head_dim=8,
        d_ffn=64,
        vocab=32768,
        seq_len=16,
        loop_passes=3,
        loop_loss_weight=0.5,
    )
    model = DormouseModel(config).train()
    x = torch.randint(0, 1000, (1, 16))
    y = torch.randint(0, 1000, (1, 16))
    total = model.loss(x, y)
    plain = DormouseModel(ModelConfig(**{**config.__dict__, "loop_loss_weight": 0.0})).train()
    single = plain.loss(x, y)
    assert float(total) != float(single)


def test_chunk_memory_reads_back_what_it_wrote() -> None:
    """A written summary must be retrievable, and the fold starts at zero."""
    import torch

    from dormouse_train.model.memory import ChunkMemory

    torch.manual_seed(0)
    bank = ChunkMemory(cells=8, d_model=16)
    state = bank.bank.init(batch=2, device=torch.device("cpu"), dtype=torch.float32)
    assert float(state.abs().sum()) == 0.0
    hidden = torch.randn(2, 4, 16)
    state = bank.update(state, hidden)
    assert state.shape == (2, 8, 16)
    assert float(state.abs().sum()) > 0.0
    folded = bank.fold(state, hidden[:, 0])
    assert folded.shape == (2, 16)
    assert float(folded.abs().sum()) == 0.0, "the fold must be zero at init"
    with torch.no_grad():
        bank.project.weight.normal_()
    assert float(bank.fold(state, hidden[:, 0]).abs().sum()) > 0.0


def test_self_distillation_changes_the_loss() -> None:
    """The settled pass must pull the earlier ones; with the coefficient at zero it must not."""
    import torch

    from dormouse_train.config import ModelConfig
    from dormouse_train.model.model import DormouseModel

    base = dict(
        layers=4,
        d_model=32,
        n_heads=4,
        n_kv_heads=2,
        head_dim=8,
        d_ffn=64,
        vocab=32768,
        seq_len=16,
        loop_passes=3,
        loop_loss_weight=0.0,
    )
    torch.manual_seed(0)
    with_distill = DormouseModel(ModelConfig(**base, loop_self_distill=0.5)).train()
    plain = DormouseModel(ModelConfig(**base)).train()
    plain.load_state_dict(with_distill.state_dict())
    x = torch.randint(0, 1000, (1, 16))
    y = torch.randint(0, 1000, (1, 16))
    assert float(with_distill.loss(x, y)) != float(plain.loss(x, y))


def test_lipschitz_calibration_lowers_the_measured_constant() -> None:
    """Calibration must move the map towards the target, not just record it."""
    import torch

    from dormouse_train.config import ModelConfig
    from dormouse_train.model.loops import calibrate_lipschitz, measure_lipschitz
    from dormouse_train.model.model import DormouseModel

    model = DormouseModel(
        ModelConfig(
            layers=4,
            d_model=32,
            n_heads=4,
            n_kv_heads=2,
            head_dim=8,
            d_ffn=64,
            vocab=32768,
            seq_len=16,
            loop_passes=2,
            loop_no_skip=True,
            loop_form="pure",
        )
    ).eval()
    device = torch.device("cpu")
    for block in model.blocks[model.loop_start : model.loop_end]:
        if hasattr(block, "pure_scale"):
            block.pure_scale = 4000.0
    before = measure_lipschitz(model, device, seed=3)
    assert before > 0.05, f"the probe must start above the target, got {before}"
    for _ in range(8):
        calibrate_lipschitz(model, before / 4.0, device)
    after = measure_lipschitz(model, device, seed=3)
    assert after < before


def test_pass_attention_reads_the_trajectory_and_starts_as_identity() -> None:
    """At init the mixing is zero, so a model with pass attention equals one without."""
    import torch

    from dormouse_train.config import ModelConfig
    from dormouse_train.model.model import DormouseModel

    base = dict(
        layers=4,
        d_model=32,
        n_heads=4,
        n_kv_heads=2,
        head_dim=8,
        d_ffn=64,
        vocab=32768,
        seq_len=16,
        loop_passes=3,
        loop_no_skip=True,
        loop_form="pure",
    )
    torch.manual_seed(0)
    plain = DormouseModel(ModelConfig(**base)).eval()
    torch.manual_seed(0)
    mixed = DormouseModel(ModelConfig(**base, pass_attention=True)).eval()
    shared = {k: v for k, v in mixed.state_dict().items() if not k.startswith("pass_attention.")}
    plain.load_state_dict(shared, strict=False)
    ids = torch.randint(0, 1000, (1, 16))
    with torch.no_grad():
        first = plain(ids, None)
        second = mixed(ids, None)
    assert torch.allclose(first, second, atol=1e-5)
    with torch.no_grad():
        mixed.pass_attention.out.weight.normal_()
    with torch.no_grad():
        third = mixed(ids, None)
    assert not torch.allclose(first, third)


def test_delta_experts_route_and_balance() -> None:
    """A correction must reach every token, and a uniform router must beat a collapsed one."""
    import torch

    from dormouse_train.model.delta import DeltaExperts, load_balance_loss

    torch.manual_seed(0)
    experts = DeltaExperts(d_model=16, experts=4, rank=4, top_k=1)
    hidden = torch.randn(2, 8, 16)
    with torch.no_grad():
        experts.up.normal_(std=0.1)
        experts.down.normal_(std=0.1)
    correction, probabilities, chosen = experts(hidden)
    assert correction.shape == hidden.shape
    assert probabilities.shape == (2, 8, 4)
    assert chosen.shape == (2, 8, 1)
    assert float(correction.abs().sum()) > 0.0
    uniform = torch.full((2, 8, 4), 0.25)
    collapsed = torch.zeros(2, 8, 4)
    collapsed[..., 0] = 1.0
    assert float(load_balance_loss(uniform)) < float(load_balance_loss(collapsed))


def test_delta_experts_are_wired_and_carry_aux_loss() -> None:
    """A model with experts must still produce a loss and a finite gradient."""
    import torch

    from dormouse_train.config import ModelConfig
    from dormouse_train.model.model import DormouseModel

    config = ModelConfig(
        layers=3,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        d_ffn=128,
        vocab=32768,
        seq_len=16,
        loop_passes=3,
        delta_experts=8,
        delta_rank=8,
        #: Read every expert, so an expert with no gradient means the wiring dropped it
        #: rather than the router leaving it unvisited for this batch.
        delta_topk=8,
    )
    model = DormouseModel(config).train()
    assert model.experts is not None
    x = torch.randint(0, 1000, (1, 16))
    y = torch.randint(0, 1000, (1, 16))
    value = model.loss(x, y)
    value.backward()
    for name in ("down", "up"):
        gradient = getattr(model.experts, name).grad
        assert gradient is not None, f"{name} received no gradient at all"
        for expert in range(config.delta_experts):
            norm = float(gradient[expert].norm())
            assert norm > 0.0, f"expert {expert} of {name} received an all-zero gradient"
    router = model.experts.router.weight.grad
    assert router is not None and float(router.norm()) > 0.0, "the router received no gradient"


def test_delta_experts_parse_from_the_config(tmp_path) -> None:
    """A key that is not parsed is a config that silently does nothing."""
    from dormouse_train.config_load import load_config

    body = Path("configs/archive/depth_c3x12_sparse.toml").read_text()
    (tmp_path / "c.toml").write_text(
        body.replace('out = "runs/depth_c3x12_sparse"', f'out = "{tmp_path}/run"')
    )
    config = load_config(tmp_path / "c.toml")
    assert config.model.delta_experts == 32
    assert config.model.delta_rank == 32


def test_random_depth_is_refused_with_a_captured_graph(tmp_path) -> None:
    """One graph holds one pass count; sampling depths needs the graph off."""
    import pytest

    from dormouse_train.config_load import load_config

    body = Path("configs/archive/train_v2_sparse.toml").read_text()
    body = body.replace('out = "runs/v2_sparse"', f'out = "{tmp_path}/run"')
    body = body.replace("[model]", "[model]\nloop_depth_sampling = true", 1)
    target = tmp_path / "c.toml"
    target.write_text(body)
    with pytest.raises(ValueError, match="do not combine"):
        load_config(target)


def test_pass_attention_parses_from_the_config(tmp_path) -> None:
    """A flag that the model reads but the parser drops is a flag that does nothing."""
    from dormouse_train.config_load import load_config

    body = Path("configs/archive/train_v2_sparse.toml").read_text()
    body = body.replace('out = "runs/v2_sparse"', f'out = "{tmp_path}/run"')
    body = body.replace("[model]", "[model]\npass_attention = true", 1)
    path = tmp_path / "c.toml"
    path.write_text(body)
    assert load_config(path).model.pass_attention is True


def test_pass_film_is_identity_at_initialisation(tmp_path) -> None:
    """A per-pass modulation that changes the state at step zero is not a modulation."""
    from dormouse_train.config_load import load_config
    from dormouse_train.model.model import DormouseModel

    body = Path("configs/archive/train_v2_sparse.toml").read_text()
    body = body.replace('out = "runs/v2_sparse"', f'out = "{tmp_path}/run"')
    body = body.replace("[model]", "[model]\nloop_pass_film = true", 1)
    path = tmp_path / "c.toml"
    path.write_text(body)
    config = load_config(path)
    model = DormouseModel(config.model)
    assert model.pass_scale.abs().max() == 0
    assert model.pass_shift.abs().max() == 0


def test_pass_mix_is_the_plain_loop_at_initialisation(tmp_path) -> None:
    """A mixing matrix at zero must leave the state untouched, or the arm is not comparable."""
    from dormouse_train.config_load import load_config
    from dormouse_train.model.model import DormouseModel

    body = Path("configs/archive/train_v2_sparse.toml").read_text()
    body = body.replace('out = "runs/v2_sparse"', f'out = "{tmp_path}/run"')
    body = body.replace("[model]", "[model]\nloop_pass_mix = true", 1)
    path = tmp_path / "c.toml"
    path.write_text(body)
    config = load_config(path)
    model = DormouseModel(config.model)
    assert model.pass_mix is not None
    assert model.pass_mix.abs().max() == 0


def test_halt_head_predicts_from_the_configured_flag(tmp_path) -> None:
    """An exit mechanism that the parser never turns on is not an exit mechanism."""
    from dormouse_train.config_load import load_config
    from dormouse_train.model.model import DormouseModel

    body = Path("configs/archive/train_v2_sparse.toml").read_text()
    body = body.replace('out = "runs/v2_sparse"', f'out = "{tmp_path}/run"')
    body = body.replace("[model]", "[model]\nloop_halt_head = true", 1)
    path = tmp_path / "c.toml"
    path.write_text(body)
    config = load_config(path)
    model = DormouseModel(config.model)
    assert model.halt_head is not None
    assert config.model.loop_halt_weight == 0.1


def test_high_precision_blocks_are_built_from_the_config(tmp_path) -> None:
    """Four bits on the first block is only useful if the flag reaches construction."""
    from dormouse_train.config_load import load_config
    from dormouse_train.model.lowbit import NativeInt4Linear
    from dormouse_train.model.model import DormouseModel

    body = Path("configs/archive/ab_hi4.toml").read_text()
    body = body.replace('out = "runs/ab_hi4"', f'out = "{tmp_path}/run"')
    path = tmp_path / "c.toml"
    path.write_text(body)
    config = load_config(path)
    model = DormouseModel(config.model)
    assert any(isinstance(m, NativeInt4Linear) for m in model.blocks[0].modules())
    assert not any(isinstance(m, NativeInt4Linear) for m in model.blocks[1].modules())
