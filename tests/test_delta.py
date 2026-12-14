"""Delta experts: routing reaches every token, the balance term prefers uniform, grads flow."""

from __future__ import annotations

from pathlib import Path

import torch

from dormouse_train.model.delta import DeltaExperts, load_balance_loss


def test_delta_experts_route_and_balance() -> None:
    """A correction must reach every token, and a uniform router must beat a collapsed one."""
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


def test_every_expert_receives_a_gradient() -> None:
    """Read every expert, so an all-zero gradient means the routing dropped it."""
    torch.manual_seed(0)
    experts = DeltaExperts(d_model=16, experts=4, rank=4, top_k=4)
    hidden = torch.randn(2, 8, 16)
    experts(hidden)[0].sum().backward()
    for name in ("down", "up"):
        gradient = getattr(experts, name).grad
        assert gradient is not None, f"{name} received no gradient at all"
        for expert in range(4):
            assert float(gradient[expert].norm()) > 0.0, f"expert {expert} of {name} got zero"
    router = experts.router.weight.grad
    assert router is not None and float(router.norm()) > 0.0, "the router received no gradient"


def test_delta_experts_are_wired_and_carry_aux_loss() -> None:
    """A model with experts must still produce a loss and a finite gradient."""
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

    text = Path("configs/production.toml").read_text(encoding="utf-8")
    text = text.replace('out = "runs/defaults"', f'out = "{tmp_path}/run"')
    target = tmp_path / "c.toml"
    target.write_text(text, encoding="utf-8")
    config = load_config(target)
    assert config.model.delta_experts == 32
    assert config.model.delta_rank == 32
