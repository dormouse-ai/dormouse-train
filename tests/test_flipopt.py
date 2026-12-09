"""FlipOpt's rule against a hand-computed trajectory and its AdamW arm against torch.

The flip rule is arithmetic, not a training result: a constant gradient must push the
evidence toward that gradient, and a code changes only when the evidence crosses the
threshold with the opposite sign. The reversal counter is checked on a sequence that
returns to the code it left, because that is the thrash signal the run reports.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import torch
from test_trainer import MODEL, tiny_config
from torch import nn

from dormouse_train.model.model import DormouseModel
from dormouse_train.optim import FlipOpt, build_flip


def flip_arm(
    parameter: nn.Parameter,
    *,
    gamma: float = 0.5,
    tau: float = 0.5,
    budget: int = 0,
    cautious: bool = False,
) -> FlipOpt:
    """One ternary parameter under the plain flip rule, with no continuous groups."""
    return FlipOpt(
        [
            {
                "params": [parameter],
                "flip": True,
                "lr": 0.0,
                "weight_decay": 0.0,
                "flip_gamma": gamma,
                "flip_tau": tau,
                "flip_budget": budget,
                "flip_cautious": cautious,
            }
        ]
    )


def test_a_constant_gradient_flips_only_after_the_threshold() -> None:
    parameter = nn.Parameter(torch.zeros(4))
    optimizer = flip_arm(parameter, gamma=0.5, tau=0.5)
    for _ in range(2):
        parameter.grad = torch.ones_like(parameter)
        optimizer.step()
    # e = 0.5 then 0.75; the second step is the first one above tau=0.5*mean|g|=0.5.
    assert torch.equal(parameter.detach(), torch.ones_like(parameter))
    parameter.grad = torch.ones_like(parameter)
    optimizer.step()
    assert torch.equal(parameter.detach(), torch.ones_like(parameter))
    stats = optimizer.take_stats()
    assert stats["flips"] == 4


def test_a_reversal_is_counted_when_the_code_returns() -> None:
    parameter = nn.Parameter(torch.zeros(4))
    optimizer = flip_arm(parameter, gamma=0.5, tau=0.5)
    for _ in range(2):
        parameter.grad = torch.ones_like(parameter)
        optimizer.step()
    for _ in range(2):
        parameter.grad = -torch.ones_like(parameter)
        optimizer.step()
    assert torch.equal(parameter.detach(), -torch.ones_like(parameter))
    for _ in range(3):
        parameter.grad = torch.ones_like(parameter)
        optimizer.step()
    assert torch.equal(parameter.detach(), torch.ones_like(parameter))
    record = optimizer.stats()
    assert record["flips"] == 12
    # 0 -> +1, +1 -> -1, -1 -> +1: only the last move returns to the code it left.
    assert record["reversals"] == 4


def test_the_budget_keeps_the_largest_evidence() -> None:
    parameter = nn.Parameter(torch.zeros(8))
    optimizer = flip_arm(parameter, gamma=0.0, tau=0.01, budget=3)
    parameter.grad = torch.arange(1.0, 9.0)
    optimizer.step()
    expected = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
    assert torch.equal(parameter.detach(), expected)
    assert optimizer.take_stats()["flips"] == 3


def test_cautious_requires_the_gradient_to_agree_with_the_evidence() -> None:
    parameter = nn.Parameter(torch.zeros(4))
    optimizer = flip_arm(parameter, gamma=0.5, tau=0.01, cautious=True)
    # The first step has no evidence yet, so the cautious gate blocks it. The second
    # agrees with the half-step of evidence and flips; the third reverses the gradient
    # against the evidence and must not flip.
    parameter.grad = torch.ones_like(parameter)
    optimizer.step()
    assert torch.equal(parameter.detach(), torch.zeros_like(parameter))
    parameter.grad = torch.ones_like(parameter)
    optimizer.step()
    assert torch.equal(parameter.detach(), torch.ones_like(parameter))
    assert optimizer.take_stats()["flips"] == 4
    parameter.grad = -torch.ones_like(parameter)
    optimizer.step()
    assert torch.equal(parameter.detach(), torch.ones_like(parameter))
    assert optimizer.take_stats()["flips"] == 0


def test_the_adamw_arm_matches_torch() -> None:
    generator = torch.Generator().manual_seed(4)
    start = torch.randn(12, 8, generator=generator)
    mine = nn.Parameter(start.clone())
    theirs = nn.Parameter(start.clone())
    ours = FlipOpt(
        [{"params": [mine], "weight_decay": 0.1}],
        lr=1e-3,
        betas=(0.9, 0.999),
    )
    reference = torch.optim.AdamW([theirs], lr=1e-3, betas=(0.9, 0.999), weight_decay=0.1)
    for _ in range(5):
        grad = torch.randn(12, 8, generator=generator)
        mine.grad = grad.clone()
        theirs.grad = grad.clone()
        ours.step()
        reference.step()
    error = float((mine.detach() - theirs.detach()).norm() / theirs.detach().norm())
    assert error <= 1e-6, f"AdamW arm differs by {error:.2e}"


def test_build_flip_routes_every_code_slot_and_scale(tmp_path: Path) -> None:
    model = DormouseModel(dataclasses.replace(MODEL, weight_qat="ternary_native"))
    config = tiny_config(tmp_path)
    config = dataclasses.replace(config, train=dataclasses.replace(config.train, optimizer="flip"))
    optimizer = build_flip(model, config)
    assert isinstance(optimizer, FlipOpt)
    flip_groups = [group for group in optimizer.param_groups if group.get("flip")]
    scale_groups = [group for group in optimizer.param_groups if group.get("flip_scale")]
    assert len(flip_groups) == 1 and flip_groups[0]["params"]
    assert len(scale_groups) == 1 and scale_groups[0]["params"]
    # Every registered ternary shadow is owned by exactly one flip group.
    registered = {
        id(shadow)
        for module in model.modules()
        for shadow, _scale in getattr(module, "_code_slots", {}).values()
    }
    routed = {id(parameter) for parameter in flip_groups[0]["params"]}
    assert registered == routed
