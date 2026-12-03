"""EGGROLL: analytic gradient, forward-only, ternarity, determinism, LoRA."""

from __future__ import annotations

import math

import pytest
import torch
from torch import nn

from dormouse_train.model.quant import (
    NativeTernaryLinear,
    scale_for_rms,
    ternarized,
)
from dormouse_train.posttrain.es import EGGROLL, ESConfig, ternary_flip_fraction


def quadratic(matrix: torch.Tensor, target: torch.Tensor) -> float:
    """Reward to maximise: minus one half the mean squared distance to `target`."""
    return -0.5 * float((matrix - target).square().mean())


def test_estimate_matches_the_analytic_quadratic_gradient() -> None:
    torch.manual_seed(3)
    matrix = torch.randn(4, 3)
    target = torch.randn(4, 3)
    # One draw is noisy: a rank-2 sketch has far fewer effective directions than
    # its population, so unbiasedness is checked over many seeds, not one draw.
    total = torch.zeros_like(matrix)
    draws = 64
    for seed in range(draws):
        config = ESConfig(population=1024, sigma=0.5, alpha=0.1, rank=2, seed=seed)
        engine = EGGROLL(config, {"matrix": matrix})
        gradient, result = engine.estimate(lambda: quadratic(matrix, target))
        total += gradient["matrix"]
        assert len(result.rewards) == config.population
        #: The population is scored at `M + sigma E`, so the mean reward sits below the
        #: base value by sigma^2/2 * E||E||^2/numel = sigma^2/2 for a unit-variance E.
        base_reward = quadratic(matrix, target)
        assert math.isclose(result.mean_reward, base_reward - config.sigma**2 / 2, abs_tol=0.02)
    # d/dM [-0.5 mean(M - T)^2] = -(M - T) / numel
    want = -(matrix - target) / matrix.numel()
    mean = total / draws
    assert float((mean - want).abs().max()) < 0.03
    assert float((mean - want).norm() / want.norm()) < 0.12


def test_steps_descend_the_quadratic() -> None:
    torch.manual_seed(4)
    matrix = torch.randn(3, 3)
    target = torch.zeros(3, 3)
    config = ESConfig(population=512, sigma=0.5, alpha=1.0, rank=2, seed=5)
    engine = EGGROLL(config, {"matrix": matrix})
    start = float((matrix - target).square().sum())
    for step in range(200):
        engine.step(lambda: quadratic(matrix, target), step=step)
    assert float((matrix - target).square().sum()) < 0.05 * start


def test_sigma_alpha_population_and_rank_are_validated() -> None:
    good = torch.zeros(4, 4)
    for field, value in (
        ("population", 0),
        ("sigma", 0.0),
        ("sigma", -1.0),
        ("alpha", 0.0),
        ("rank", 0),
        ("seed", -1),
    ):
        with pytest.raises(ValueError, match=field):
            ESConfig(**{field: value})
    with pytest.raises(ValueError, match="rank"):
        EGGROLL(ESConfig(rank=5), {"w": good})
    with pytest.raises(ValueError, match="2-D"):
        EGGROLL(ESConfig(), {"w": torch.zeros(4)})
    with pytest.raises(ValueError, match="at least one"):
        EGGROLL(ESConfig(), {})


def test_evaluation_never_enables_grad_or_writes_a_gradient() -> None:
    parameter = nn.Parameter(torch.randn(3, 2))
    engine = EGGROLL(ESConfig(population=5, sigma=0.1, alpha=0.1, rank=2), {"w": parameter})
    grad_enabled: list[bool] = []

    def reward() -> float:
        grad_enabled.append(torch.is_grad_enabled())
        return -float((parameter**2).sum())

    engine.step(reward)
    assert grad_enabled == [False] * 5
    assert parameter.grad is None


def test_same_seed_replays_the_same_population_and_update() -> None:
    target = torch.zeros(3, 2)
    matrix = torch.tensor([[1.0, -2.0], [0.5, 0.25], [-1.0, 3.0]])
    config = ESConfig(population=6, sigma=0.05, alpha=0.1, rank=2, seed=17)
    first = EGGROLL(config, {"w": matrix.clone()})
    first_matrix = first.parameters["w"]
    first_result = first.step(lambda: quadratic(first_matrix, target))
    replay = EGGROLL(config, {"w": matrix.clone()})
    replay_matrix = replay.parameters["w"]
    replay_result = replay.step(lambda: quadratic(replay_matrix, target))
    assert first_result.rewards == replay_result.rewards
    assert torch.equal(first.parameters["w"], replay_matrix)

    other = EGGROLL(
        ESConfig(population=6, sigma=0.05, alpha=0.1, rank=2, seed=18),
        {"w": matrix.clone()},
    )
    other_result = other.step(lambda: quadratic(other.parameters["w"], target))
    assert other_result.rewards != first_result.rewards


def test_a_raising_reward_leaves_every_parameter_at_the_base() -> None:
    """A member that raises must not leave the population's perturbation in place."""
    torch.manual_seed(6)
    first = torch.randn(4, 3)
    second = torch.randn(3, 2)
    before = {name: value.clone() for name, value in (("a", first), ("b", second))}
    engine = EGGROLL(
        ESConfig(population=8, sigma=0.1, alpha=0.1, rank=2),
        {"a": first, "b": second},
    )
    calls = 0

    def reward() -> float:
        nonlocal calls
        calls += 1
        if calls > 1:
            raise RuntimeError("reward exploded")
        return 0.0

    with pytest.raises(RuntimeError, match="reward exploded"):
        engine.step(reward)
    assert calls == 2
    for name, parameter in engine.parameters.items():
        assert torch.equal(parameter, before[name]), name


def test_small_sigma_flips_few_ternary_codes() -> None:
    torch.manual_seed(0)
    shadow = torch.randn(64, 64) * 0.02
    small = ternary_flip_fraction(shadow, 1e-4 * torch.randn_like(shadow))
    large = ternary_flip_fraction(shadow, 1e-2 * torch.randn_like(shadow))
    assert small < 0.02
    assert large > small


def test_ternary_forward_stays_finite_under_a_step() -> None:
    torch.manual_seed(1)
    layer = NativeTernaryLinear(16, 8)
    x = torch.randn(2, 16)
    target = torch.randn(2, 8)
    engine = EGGROLL(
        ESConfig(population=4, sigma=1e-4, alpha=1e-4, rank=2),
        {"weight": layer.weight},
    )

    def reward() -> float:
        return -float((layer(x) - target).square().mean())

    engine.step(reward)
    assert torch.isfinite(layer(x)).all()
    codes = (layer.weight / layer.weight.abs().mean()).round().clamp(-1, 1)
    assert set(torch.unique(codes).tolist()) <= {-1.0, 0.0, 1.0}


def test_bf16_shadow_survives_a_step() -> None:
    shadow = (torch.randn(16, 16) * 0.02).to(torch.bfloat16)
    engine = EGGROLL(
        ESConfig(population=3, sigma=1e-4, alpha=1e-5, rank=2),
        {"w": shadow},
    )
    engine.step(lambda: -float(shadow.float().square().sum()))
    assert shadow.dtype == torch.bfloat16
    assert torch.isfinite(shadow).all()
    # The ternary read must still be one of the three codes at the new shadow.
    codes = (shadow.float() / shadow.float().abs().mean()).round().clamp(-1, 1)
    assert set(torch.unique(codes).tolist()) <= {-1.0, 0.0, 1.0}
    assert ternarized(shadow, scale_for_rms(shadow)).shape == shadow.shape


def test_lora_variant_moves_only_the_adapters() -> None:
    torch.manual_seed(2)
    base = torch.randn(8, 8)
    base_before = base.clone()
    left = torch.randn(8, 2) * 0.1
    right = torch.zeros(8, 2)
    x = torch.randn(4, 8)
    target = x @ (base + torch.eye(8) * 0.2).T
    config = ESConfig(population=64, sigma=0.02, alpha=0.05, rank=2, seed=9)
    engine = EGGROLL(config, {"left": left, "right": right})

    def reward() -> float:
        weight = base + (left @ right.transpose(0, 1)) / math.sqrt(2)
        return -0.5 * float((x @ weight.T - target).square().sum())

    engine.step(reward)
    assert torch.equal(base, base_before)
    assert right.abs().sum() > 0.0
    assert left.grad is None
    assert right.grad is None
