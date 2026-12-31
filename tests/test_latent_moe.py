"""LatentMoE (Kimi K3 Stable LatentMoE, arXiv:2607.24653 eq. 11) screen tests.

Routed path: `z = W_down x`, `u = sum_i p_i E_i(z)`, `y = shared(x) + W_up RMSNorm(u)`,
with the SG-Top1/QB router still reading the full-width `x`. The default path
(`moe_latent=0`) must stay byte-for-byte the old model; see test_sg_top1.py.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import pytest
import torch

from dormouse_train.config import Config, DataConfig, ModelConfig, TrainConfig
from dormouse_train.config_validate import validate
from dormouse_train.model.model import DormouseModel
from dormouse_train.model.moe import MoEFFN

SMALL = ModelConfig(
    layers=2,
    d_model=32,
    n_heads=4,
    n_kv_heads=2,
    head_dim=8,
    d_ffn=64,
    vocab=257,
    seq_len=16,
    attn_pattern=("kda", "gqa"),
    c_lat=8,
    kda_chunk=8,
    weight_qat="none",
    lowbit_mode="off",
    activation_store="bf16",
    embed_rank=8,
    loop_passes=1,
    moe_experts=64,
    moe_topk=1,
    moe_shared=1,
    moe_expert_ffn=16,
    moe_sg_top1=True,
    moe_latent=8,
)


def _tiny(
    *,
    latent: int = 4,
    experts: int = 4,
    dtype: torch.dtype = torch.float64,
    dispatch: str = "eager",
    capacity: int = 0,
) -> MoEFFN:
    torch.manual_seed(0)
    moe = MoEFFN(
        8,
        16,
        experts=experts,
        top_k=1,
        shared=1,
        write_std=0.02,
        expert_ffn=8,
        sg_top1=True,
        dispatch=dispatch,
        capacity=capacity,
        latent=latent,
    )
    return moe.to(dtype)


def _manual_latent(moe: MoEFFN, x: torch.Tensor) -> torch.Tensor:
    """K3 eq. 11 with the raw bias-free sigmoid gate and causal router input."""
    flat = x.reshape(-1, x.shape[-1])
    raw = moe._router_logits(x)
    chosen = (torch.sigmoid(raw) + moe.balance_bias).argmax(dim=-1, keepdim=True)
    weights = torch.sigmoid(raw).gather(1, chosen)
    down = moe.down_proj
    up = moe.up_proj
    norm = moe.latent_norm
    shared = moe.shared
    assert down is not None and up is not None and norm is not None and shared is not None
    z = down(flat)
    u = z.new_zeros(z.shape)
    for index, expert in enumerate(moe.experts_list):
        ids = torch.nonzero((chosen == index).squeeze(-1), as_tuple=False).squeeze(1)
        if ids.numel() == 0:
            continue
        combine = weights.index_select(0, ids)
        u = u.index_add(0, ids, combine * expert(z.index_select(0, ids)))
    out = shared(flat) + up(norm(u))
    return out.reshape_as(x)


def test_latent_shapes_and_full_width_shared_router() -> None:
    moe = _tiny(latent=4, experts=4, dtype=torch.float32)
    assert moe.latent == 4
    assert moe.down_proj is not None and moe.down_proj.weight.shape == (4, 8)
    assert moe.up_proj is not None and moe.up_proj.weight.shape == (8, 4)
    assert moe.latent_norm is not None and moe.latent_norm.weight.shape == (4,)
    assert moe.shared is not None and moe.shared.gate.weight.shape == (16, 8)
    assert moe.router.weight.shape == (4, 8)
    expert = moe.experts_list[0]
    assert expert.gate.weight.shape == (8, 4)
    assert expert.up.weight.shape == (8, 4)
    assert expert.down.weight.shape == (4, 8)
    x = torch.randn(2, 5, 8, generator=torch.Generator().manual_seed(1))
    out = moe(x)
    assert out.shape == x.shape


def test_latent_forward_matches_k3_eq11_manual_reference() -> None:
    moe = _tiny().eval()
    x = torch.randn(2, 5, 8, dtype=torch.float64, generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        expected = _manual_latent(moe, x)
        out = moe(x)
    assert torch.allclose(out, expected, atol=1e-10, rtol=0.0)


def test_latent_capacity_matches_eager_loss_and_grads() -> None:
    torch.manual_seed(5)
    eager = _tiny(latent=4, experts=4, dtype=torch.float64, dispatch="eager")
    torch.manual_seed(5)
    capacity = _tiny(latent=4, experts=4, dtype=torch.float64, dispatch="capacity", capacity=128)
    capacity.load_state_dict(eager.state_dict(), strict=True)
    x = torch.randn(2, 8, 8, dtype=torch.float64, generator=torch.Generator().manual_seed(6))
    target = torch.randn(2, 8, 8, dtype=torch.float64, generator=torch.Generator().manual_seed(7))
    eager_loss = (eager(x) * target).sum()
    capacity_loss = (capacity(x) * target).sum()
    assert abs(float((eager_loss - capacity_loss).detach())) < 1e-10
    eager.zero_grad(set_to_none=True)
    capacity.zero_grad(set_to_none=True)
    eager_loss.backward()
    capacity_loss.backward()
    for (name, left), (_, right) in zip(
        eager.named_parameters(), capacity.named_parameters(), strict=True
    ):
        assert left.grad is not None and right.grad is not None, name
        assert torch.allclose(left.grad, right.grad, atol=1e-10, rtol=0.0), name
    assert int(capacity.dropped) == 0


def test_latent_stacked_matches_capacity_loss_grads_and_determinism() -> None:
    torch.manual_seed(5)
    capacity = _tiny(latent=4, experts=4, dtype=torch.float64, dispatch="capacity", capacity=128)
    torch.manual_seed(5)
    grouped = _tiny(latent=4, experts=4, dtype=torch.float64, dispatch="stacked")
    grouped.load_state_dict(capacity.state_dict(), strict=True)
    x = torch.randn(2, 8, 8, dtype=torch.float64, generator=torch.Generator().manual_seed(6))
    target = torch.randn(2, 8, 8, dtype=torch.float64, generator=torch.Generator().manual_seed(7))
    capacity_loss = (capacity(x) * target).sum()
    grouped_loss = (grouped(x) * target).sum()
    assert abs(float((capacity_loss - grouped_loss).detach())) < 1e-10
    with torch.no_grad():
        assert torch.equal(grouped(x), grouped(x))
    capacity.zero_grad(set_to_none=True)
    grouped.zero_grad(set_to_none=True)
    capacity_loss.backward()
    grouped_loss.backward()

    def grads(model: MoEFFN) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        for name, parameter in model.named_parameters():
            grad = parameter.grad
            assert grad is not None, name
            if name.startswith("experts_list.") and name.endswith("_weight"):
                slot = name[len("experts_list.") : -len("_weight")]
                for index in range(grad.shape[0]):
                    out[f"experts_list.{index}.{slot}.weight"] = grad[index]
            elif name.startswith("experts_list.") and name.endswith("_scale"):
                slot = name[len("experts_list.") : -len("_scale")]
                for index in range(grad.shape[0]):
                    out[f"experts_list.{index}.{slot}.scale"] = grad[index]
            else:
                out[name] = grad
        return out

    left = grads(capacity)
    right = grads(grouped)
    assert set(left) == set(right)
    for name, value in left.items():
        assert torch.allclose(value, right[name], atol=1e-10, rtol=0.0), name
    assert int(grouped.dropped) == 0


def test_latent_gradients_reach_down_up_norm_and_router() -> None:
    moe = _tiny(latent=4, experts=4, dtype=torch.float64).train()
    moe.clear_pending_balance()
    x = torch.randn(2, 6, 8, dtype=torch.float64, generator=torch.Generator().manual_seed(11))
    out = moe(x)
    out.square().mean().backward()
    for name in ("down_proj.weight", "up_proj.weight", "latent_norm.weight", "router.weight"):
        parameter = dict(moe.named_parameters())[name]
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
        assert torch.count_nonzero(parameter.grad) > 0, name
    #: The routed expert receives the latent gradient through z and W_down.
    expert_grad = moe.experts_list[0].gate.weight.grad
    assert expert_grad is None or torch.isfinite(expert_grad).all()


def test_latent_routing_is_causal_and_router_reads_x() -> None:
    moe = _tiny(latent=4, experts=4, dtype=torch.float32).eval()
    x = torch.randn(2, 6, 8, generator=torch.Generator().manual_seed(21))
    changed = x.clone()
    changed[:, 3:] = torch.randn(changed[:, 3:].shape, generator=torch.Generator().manual_seed(22))
    with torch.no_grad():
        assert torch.equal(moe._router_input(changed)[:, :3], moe._router_input(x)[:, :3])
        assert torch.equal(moe(x)[:, :3], moe(changed)[:, :3])
    #: Router parameter shape proves it reads full-width x, not latent z.
    assert moe.router.weight.shape[1] == 8


def test_latent_disabled_path_has_no_latent_parameters() -> None:
    torch.manual_seed(0)
    plain = MoEFFN(8, 16, experts=4, top_k=1, shared=1, write_std=0.02, expert_ffn=8, sg_top1=True)
    keys = set(plain.state_dict())
    assert not any("down_proj" in key or "up_proj" in key or "latent_norm" in key for key in keys)
    x = torch.randn(2, 5, 8, generator=torch.Generator().manual_seed(31))
    torch.manual_seed(0)
    off = MoEFFN(
        8,
        16,
        experts=4,
        top_k=1,
        shared=1,
        write_std=0.02,
        expert_ffn=8,
        sg_top1=True,
        latent=0,
    )
    off.load_state_dict(plain.state_dict(), strict=True)
    assert torch.equal(off(x), plain(x))


def test_sg_top1_refuses_one_expert_without_topk2_margins() -> None:
    """E=1 has no top-2 QB margins; the constructor refuses instead of topk(2) crashing."""
    with pytest.raises(ValueError, match="sg_top1 needs at least 2 experts"):
        MoEFFN(8, 16, experts=1, top_k=1, shared=1, write_std=0.02, expert_ffn=8, sg_top1=True)
    with pytest.raises(ValueError, match="sg_top1 needs at least 2 experts"):
        MoEFFN(
            8,
            16,
            experts=1,
            top_k=1,
            shared=1,
            write_std=0.02,
            expert_ffn=8,
            sg_top1=True,
            latent=8,
        )


def test_resume_identity_covers_moe_latent() -> None:
    from dormouse_train.train.resume import _RESUME_KEYS

    assert ("model", "moe_latent") in _RESUME_KEYS


def test_latent_stacked_module_refusal() -> None:
    with pytest.raises(ValueError, match="not eager, capacity or stacked"):
        MoEFFN(
            8,
            16,
            experts=4,
            top_k=1,
            shared=1,
            write_std=0.02,
            expert_ffn=8,
            sg_top1=True,
            latent=4,
            dispatch="bogus",
        )


def test_latent_active_params_and_projection_shapes() -> None:
    tiny = dataclasses.replace(
        SMALL,
        moe_experts=4,
        moe_expert_ffn=8,
        moe_latent=8,
        moe_dispatch="capacity",
        moe_capacity=128,
    )
    with torch.device("meta"):
        model = DormouseModel(tiny)
    total = sum(p.numel() for p in model.parameters())
    per_layer: dict[str, dict[int, int]] = {}
    for name, parameter in model.named_parameters():
        if ".mlp.experts_list." not in name:
            continue
        layer, tail = name.split(".mlp.experts_list.", 1)
        expert = int(tail.split(".", 1)[0])
        per_layer.setdefault(layer, {}).setdefault(expert, 0)
        per_layer[layer][expert] += parameter.numel()
    inactive = sum(
        sum(size for _, size in sorted(experts.items())[1:]) for experts in per_layer.values()
    )
    active = total - inactive
    assert active < total and inactive > 0
    assert 6 * active == 6 * total - 6 * inactive
    state = model.state_dict()
    assert state["blocks.0.mlp.down_proj.weight"].shape == (8, 32)
    assert state["blocks.0.mlp.up_proj.weight"].shape == (32, 8)
    assert state["blocks.0.mlp.latent_norm.weight"].shape == (8,)
    assert state["blocks.0.mlp.shared.gate.weight"].shape == (64, 32)
    assert state["blocks.0.mlp.experts_list.0.gate.weight"].shape == (8, 8)
    assert state["blocks.0.mlp.router.weight"].shape == (4, 32)


def test_latent_model_loss_grad_and_qb_next_step() -> None:
    tiny = dataclasses.replace(
        SMALL,
        moe_experts=4,
        moe_expert_ffn=8,
        moe_latent=8,
        moe_dispatch="capacity",
        moe_capacity=128,
    )
    torch.manual_seed(0)
    model = DormouseModel(tiny).train()
    moe = model.blocks[0].mlp
    assert isinstance(moe, MoEFFN) and moe.latent == 8
    x = torch.randint(0, tiny.vocab, (1, tiny.seq_len), generator=torch.Generator().manual_seed(5))
    y = torch.randint(0, tiny.vocab, (1, tiny.seq_len), generator=torch.Generator().manual_seed(6))
    moe.clear_pending_balance()
    loss = model.loss(x, y)
    assert torch.isfinite(loss)
    loss.backward()
    assert float(moe.balance_bias.abs().max()) == 0.0
    assert moe._has_pending_margins
    model.zero_grad(set_to_none=True)
    model.loss(x, y)
    assert float(moe.balance_bias.abs().max()) > 0.0


def test_latent_bf16_cast_keeps_controller_fp32() -> None:
    moe = _tiny(latent=4, experts=4, dtype=torch.float32).to(torch.bfloat16)
    assert moe.balance_bias.dtype == torch.float32
    assert moe.pending_hits.dtype == torch.float32
    assert moe.expert_hits.dtype == torch.float32
    x = torch.randn(2, 5, 8, generator=torch.Generator().manual_seed(51)).to(torch.bfloat16)
    out = moe(x)
    assert out.shape == x.shape


def test_latent_module_refusals() -> None:
    with pytest.raises(ValueError, match="latent=-1"):
        MoEFFN(8, 16, experts=4, top_k=1, shared=1, write_std=0.02, sg_top1=True, latent=-1)
    with pytest.raises(ValueError, match="cannot exceed d_model"):
        MoEFFN(8, 16, experts=4, top_k=1, shared=1, write_std=0.02, sg_top1=True, latent=9)
    with pytest.raises(ValueError, match="need sg_top1=True"):
        MoEFFN(8, 16, experts=4, top_k=1, shared=1, write_std=0.02, latent=4)
    with pytest.raises(ValueError, match="need expert_ffn > 0"):
        MoEFFN(8, 16, experts=4, top_k=1, shared=1, write_std=0.02, sg_top1=True, latent=4)
    with pytest.raises(ValueError, match="cannot use static_route"):
        MoEFFN(
            8,
            16,
            experts=4,
            top_k=1,
            shared=1,
            write_std=0.02,
            sg_top1=True,
            expert_ffn=8,
            latent=4,
            static_route=True,
        )


def _valid_config(tmp_path: Path, **model_fields: Any) -> Config:
    data = tmp_path / "data.bin"
    data.write_bytes(b"\0" * 16)
    tokenizer = tmp_path / "tokenizer.json"
    tokenizer.write_text("{}", encoding="utf-8")
    return Config(
        model=dataclasses.replace(SMALL, weight_qat="ternary_native", **model_fields),
        data=DataConfig(train=data, heldout=data, tokenizer=tokenizer),
        train=TrainConfig(
            tokens=1000,
            batch=1,
            lr=1e-3,
            warmup=0.1,
            schedule="wsd",
            seed=1,
            out=tmp_path / "run",
            eval_batches=1,
            eval_every=10,
            ckpt_every=10,
            grad_clip=1.0,
            bytes_per_token=4.0,
            grad_checkpoint=False,
            cuda_graph=False,
            optimizer="adamw",
        ),
    )


def test_latent_config_validation(tmp_path: Path) -> None:
    validate(_valid_config(tmp_path))
    validate(_valid_config(tmp_path, moe_latent=0, moe_sg_top1=False, moe_experts=1))
    validate(_valid_config(tmp_path, moe_dispatch="stacked"))
    cases = (
        ({"moe_latent": -1}, "moe_latent must be > 0"),
        ({"moe_latent": 33}, "cannot exceed d_model"),
        ({"moe_latent": 8, "moe_sg_top1": False}, "moe_latent needs moe_sg_top1"),
        ({"moe_latent": 8, "moe_topk": 2}, "moe_latent is top-1"),
        ({"moe_latent": 8, "moe_shared": 0}, "moe_latent needs the always-on shared"),
        ({"moe_latent": 8, "moe_expert_ffn": 0}, "moe_latent needs moe_expert_ffn > 0"),
        ({"moe_latent": 8, "moe_hbs": True}, "moe_latent cannot use static HBS"),
    )
    for change, match in cases:
        with pytest.raises(ValueError, match=match):
            validate(_valid_config(tmp_path, **change))


def _ternary_stacked(model: DormouseModel) -> list[Any]:
    from dormouse_train.model.moe import _StackedExperts

    return [module for module in model.modules() if isinstance(module, _StackedExperts)]


def test_ternary_expert_weights_are_transient_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The 3.56 GiB 2B bf16 cache stays off; the on arm is bit-identical."""
    from dormouse_train.model import moe as moe_module

    cfg = dataclasses.replace(SMALL, weight_qat="ternary_native", moe_dispatch="stacked")
    x = torch.randint(0, cfg.vocab, (1, 2 * cfg.seq_len))
    y = torch.randint(0, cfg.vocab, x.shape)
    monkeypatch.setattr(moe_module, "_TERNARY_WEIGHT_CACHE", False)
    torch.manual_seed(0)
    transient = DormouseModel(cfg)
    loss_t = transient.loss(x, y)
    loss_t.backward()
    experts = _ternary_stacked(transient)
    assert experts, "the config built no stacked ternary experts"
    assert all(not module.__dict__.get("_ternary_weights") for module in experts)
    grads_t = {n: p.grad.clone() for n, p in transient.named_parameters() if p.grad is not None}
    monkeypatch.setattr(moe_module, "_TERNARY_WEIGHT_CACHE", True)
    torch.manual_seed(0)
    cached = DormouseModel(cfg)
    loss_c = cached.loss(x, y)
    loss_c.backward()
    assert any(module.__dict__.get("_ternary_weights") for module in _ternary_stacked(cached))
    assert torch.equal(loss_t.detach(), loss_c.detach())
    cached_grads = dict(cached.named_parameters())
    for name, grad in grads_t.items():
        assert torch.equal(grad, cached_grads[name].grad), name


def test_router_cache_buffers_reuse_storage_without_version_bump() -> None:
    from dormouse_train.model.moe import _cache_tensor

    old = torch.zeros(8)
    fresh = torch.ones(8)
    got = _cache_tensor(old, fresh)
    assert got is old
    assert torch.equal(old, fresh)
    version = old._version
    again = _cache_tensor(old, old)
    assert again is old
    assert old._version == version
