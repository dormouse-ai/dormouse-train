"""DeltaExperts under the ternary contract: code reads, STE grads, checkpoint keys, file size.

The failure these guard: the stacked `down`/`up` factors were plain 3-D parameters
the einsum read raw, `native_ternarize` never reached the model-level module, and
the bits bucketing priced them at 16 bits (203.6 MB against a 90 MB budget on arm C).
"""

from __future__ import annotations

import pytest
import torch
from torch.nn import functional as F

from dormouse_train.model.delta import DeltaExperts, _expert_codes
from dormouse_train.model.hbit import quantize_int4
from dormouse_train.model.quant import take_ste_backward


def _global_codes(shadow: torch.Tensor) -> torch.Tensor:
    """The single-matrix ternary code the router's scale was fitted to."""
    threshold = shadow.detach().abs().mean().clamp_min(1e-8)
    return (shadow.detach() / threshold).round().clamp(-1, 1)


def _manual_correction(experts: DeltaExperts, hidden: torch.Tensor) -> torch.Tensor:
    """The forward recomputed from the ternary reads, in the test's own arithmetic."""
    router_read = experts.router.scale.detach() * _global_codes(experts.router.weight)
    logits = F.linear(hidden, router_read)
    probabilities = torch.softmax(logits, dim=-1)
    weights, chosen = probabilities.topk(experts.top_k, dim=-1)
    down_read = experts.down_scale.detach() * _expert_codes(experts.down)
    up_read = experts.up_scale.detach() * _expert_codes(experts.up)
    correction = hidden.new_zeros(hidden.shape)
    for slot in range(experts.top_k):
        index = chosen[..., slot]
        combine = weights[..., slot].unsqueeze(-1)
        low = torch.einsum("bsd,edr->bser", hidden, down_read)
        picked = low.gather(2, index.reshape(*index.shape, 1, 1).expand(-1, -1, 1, experts.rank))
        out = torch.einsum("bsr,erd->bsd", picked.squeeze(2), up_read)
        correction = correction + combine * out
    return correction


def test_delta_ternary_forward_reads_per_expert_codes() -> None:
    torch.manual_seed(0)
    experts = DeltaExperts(16, 4, 4, 1, weight_qat="ternary_native", factor_bits=2)
    assert experts.factor_bits == 2
    assert experts.down_scale.shape == (4, 1, 1)
    assert experts.up_scale.shape == (4, 1, 1)
    hidden = torch.randn(2, 8, 16)
    with torch.no_grad():
        experts.up.normal_(std=0.1)
        experts.down.normal_(std=0.1)
        #: Re-fit the scales to the redrawn shadows, as construction does.
        from dormouse_train.model.delta import _expert_scale

        experts.down_scale.copy_(_expert_scale(experts.down))
        experts.up_scale.copy_(_expert_scale(experts.up))
    correction, _, _ = experts(hidden)
    assert torch.allclose(correction, _manual_correction(experts, hidden), atol=1e-6)
    assert set(_expert_codes(experts.down).unique().tolist()) <= {-1.0, 0.0, 1.0}


def test_delta_per_expert_threshold_is_isolated() -> None:
    """Scaling one expert's shadow must not move another expert's code."""
    torch.manual_seed(1)
    experts = DeltaExperts(16, 4, 4, 1, weight_qat="ternary_native", factor_bits=2)
    before = _expert_codes(experts.down).detach().clone()
    with torch.no_grad():
        experts.down[0].mul_(100.0)
    after = _expert_codes(experts.down)
    assert torch.equal(before[1:], after[1:])
    assert torch.equal(before[0], after[0])


def test_delta_scaling_the_shadow_does_not_move_the_forward() -> None:
    torch.manual_seed(2)
    experts = DeltaExperts(16, 4, 4, 2, weight_qat="ternary_native", factor_bits=2)
    hidden = torch.randn(2, 8, 16)
    before, _, _ = experts(hidden)
    with torch.no_grad():
        experts.down.mul_(1.7)
        experts.up.mul_(0.3)
        experts.router.weight.mul_(2.5)
    after, _, _ = experts(hidden)
    assert torch.equal(before, after)


def test_delta_ternary_grads_reach_router_factors_and_scales() -> None:
    torch.manual_seed(3)
    take_ste_backward()
    experts = DeltaExperts(16, 4, 4, 4, weight_qat="ternary_native", factor_bits=2)
    hidden = torch.randn(2, 8, 16)
    correction, _, _ = experts(hidden)
    correction.sum().backward()
    for name in ("down", "up"):
        grad = getattr(experts, name).grad
        assert grad is not None and torch.isfinite(grad).all(), name
        for expert in range(4):
            assert float(grad[expert].norm()) > 0.0, f"{name} expert {expert} got no gradient"
    router = experts.router.weight.grad
    assert router is not None and float(router.norm()) > 0.0
    assert experts.router.scale.grad is not None and float(experts.router.scale.grad) != 0.0
    for name in ("down_scale", "up_scale"):
        grad = getattr(experts, name).grad
        assert grad is not None and grad.shape == (4, 1, 1), name
        assert torch.isfinite(grad).all() and float(grad.norm()) > 0.0, name
    assert take_ste_backward() > 0


def test_delta_deferred_scale_grads_match_the_direct_backward() -> None:
    """The training step defers scale grads to `scale_grads`; it must match the direct read."""
    from dormouse_train.model import quant

    def build() -> DeltaExperts:
        torch.manual_seed(4)
        return DeltaExperts(16, 4, 4, 4, weight_qat="ternary_native", factor_bits=2)

    hidden = torch.randn(2, 8, 16)
    direct = build()
    direct(hidden)[0].sum().backward()
    deferred = build()
    with quant.deferred_scale():
        deferred(hidden)[0].sum().backward()
        assert quant.scale_grads(deferred) >= 2
    for name in ("down", "up", "down_scale", "up_scale"):
        assert torch.allclose(getattr(deferred, name).grad, getattr(direct, name).grad), name
    assert torch.allclose(deferred.router.weight.grad, direct.router.weight.grad)
    assert torch.allclose(deferred.router.scale.grad, direct.router.scale.grad)


def test_delta_int4_and_dense_arms_keep_their_reads() -> None:
    torch.manual_seed(5)
    hidden = torch.randn(2, 8, 16)
    int4 = DeltaExperts(16, 4, 4, 1, weight_qat="int4_native", factor_bits=4)
    assert int4.factor_bits == 4 and not hasattr(int4, "down_scale")
    from dormouse_train.model.lowbit import int4_quantized as e2m1_read

    logits = F.linear(hidden, e2m1_read(int4.router.weight.detach(), int4.router.levels))
    probabilities = torch.softmax(logits, dim=-1)
    weights, chosen = probabilities.topk(1, dim=-1)
    low = torch.einsum("bsd,edr->bser", hidden, quantize_int4(int4.down.detach()))
    picked = low.gather(2, chosen.reshape(2, 8, 1, 1).expand(-1, -1, 1, 4))
    want = weights[..., 0].unsqueeze(-1) * torch.einsum(
        "bsr,erd->bsd", picked.squeeze(2), quantize_int4(int4.up.detach())
    )
    assert torch.allclose(int4(hidden)[0], want, atol=1e-6)

    dense = DeltaExperts(16, 4, 4, 1)
    assert dense.factor_bits == 0 and not hasattr(dense, "down_scale")
    correction, _, _ = dense(hidden)
    assert correction.shape == hidden.shape


def _small_delta_model(weight_qat: str):
    from dormouse_train.config import ModelConfig
    from dormouse_train.model.model import DormouseModel

    return DormouseModel(
        ModelConfig(
            layers=2,
            d_model=32,
            n_heads=4,
            n_kv_heads=2,
            head_dim=8,
            d_ffn=64,
            vocab=256,
            seq_len=16,
            weight_qat=weight_qat,
            delta_experts=4,
            delta_rank=4,
            delta_topk=2,
        )
    )


def test_delta_checkpoint_round_trip_and_dense_warm_start_keys() -> None:
    """Ternary saves its scales beside the same `down`/`up` keys; dense lacks exactly those."""
    torch.manual_seed(6)
    model = _small_delta_model("ternary_native")
    state = model.state_dict()
    for key in (
        "experts.down",
        "experts.up",
        "experts.down_scale",
        "experts.up_scale",
        "experts.router.scale",
    ):
        assert key in state, key
    restored = _small_delta_model("ternary_native")
    restored.load_state_dict(state)
    x = torch.randint(0, 256, (1, 16))
    assert torch.equal(model(x), restored(x))

    dense = _small_delta_model("none")
    result = model.load_state_dict(dense.state_dict(), strict=False)
    #: Block scales are missing too (dense blocks vs ternary blocks); the delta keys are exact.
    assert {key for key in result.missing_keys if key.startswith("experts.")} == {
        "experts.down_scale",
        "experts.up_scale",
        "experts.router.scale",
    }
    assert not result.unexpected_keys
    assert torch.equal(model.experts.down, dense.experts.down)
    assert torch.equal(model.experts.up, dense.experts.up)


def test_delta_model_loss_is_finite_and_reports_ste() -> None:
    torch.manual_seed(7)
    take_ste_backward()
    model = _small_delta_model("ternary_native").train()
    x = torch.randint(0, 256, (1, 16))
    y = torch.randint(0, 256, (1, 16))
    loss = model.loss(x, y)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.experts.down_scale.grad is not None
    assert float(model.experts.down_scale.grad.norm()) > 0.0
    assert model.experts.router.weight.grad is not None
    assert float(model.experts.router.weight.grad.norm()) > 0.0
    assert take_ste_backward() > 0


def test_delta_file_size_matches_manual_accounting_and_c_fits() -> None:
    """Budget-computed size must equal the manual per-bucket sum (within 1%), and arm C fits."""
    from dormouse_train.model.bits import buckets_of, file_size_mb

    model = _small_delta_model("ternary_native")
    design = buckets_of(model)
    delta_params = model.experts.down.numel() + model.experts.up.numel()
    assert design.low_rank >= delta_params
    computed = file_size_mb(design, weight_bits=2, factor_bits=2)
    manual = (
        (
            design.ternary * 2
            + design.low_rank * 2
            + design.embedding * 4
            + design.embedding_factored * 4
            + design.other * 16
        )
        / 8
        / 1e6
        * 1.03
    )
    assert computed == pytest.approx(manual, rel=0.01)

    from dormouse_train.config_load import load_config
    from dormouse_train.model.model import DormouseModel

    config = load_config("runs/moe_vs_delta/c.toml")
    arm_c = DormouseModel(config.model)
    c_design = buckets_of(arm_c)
    assert c_design.low_rank == 84_934_656
    assert c_design.other < 100_000, "only norms/scales may remain at 16 bits"
    size = file_size_mb(c_design, weight_bits=2, factor_bits=config.model.factor_bits)
    assert size < config.train.max_file_mb
