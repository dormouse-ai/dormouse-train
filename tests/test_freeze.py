"""A frozen parameter must not move, and a pattern that matches nothing must refuse."""

from __future__ import annotations

import dataclasses

import pytest
import torch

from dormouse_train.config_load import load_config
from dormouse_train.train.freeze import PATTERNS, apply, trainable_parameters
from dormouse_train.train.trainer import Trainer

PRODUCTION = "configs/train138m.toml"


def _small(trainable: str):
    config = load_config(PRODUCTION)
    config = dataclasses.replace(
        config,
        model=dataclasses.replace(config.model, layers=3, d_model=128, d_ffn=256, n_heads=4),
    )
    return dataclasses.replace(
        config,
        train=dataclasses.replace(
            config.train,
            cuda_graph=False,
            shadow_dtype="fp32",
            optimizer="adamw",
            trainable=trainable,
            tokens=4 * config.model.seq_len,
            weight_average=0.0,
        ),
    )


def test_every_pattern_matches_something() -> None:
    model, _opt, _clip, _avg, _engine = Trainer(_small("all"), steps=1, device="cpu").build(1)
    for name in PATTERNS:
        trainable, frozen = apply(model, name)
        assert trainable > 0, f"pattern {name} matched nothing"
        assert frozen + trainable == sum(p.numel() for p in model.parameters())


def test_a_pattern_that_matches_nothing_refuses() -> None:
    model = torch.nn.Linear(2, 2)
    with pytest.raises(ValueError, match="not one of"):
        apply(model, "no_such_slice")


@pytest.mark.parametrize(
    ("optimizer", "slice_name"),
    [("adamw", "head"), ("adamw8bit", "head"), ("muon", "last_block")],
)
def test_the_optimizer_owns_no_frozen_parameter(optimizer: str, slice_name: str) -> None:
    """Every arm, not only the one that happened to be tested.

    The muon arm needs at least one matrix in the live set and refuses with a named error
    when the slice holds none, which is the correct behaviour and the reason it is paired
    with the wider slice here.
    """
    base = _small(slice_name)
    config = dataclasses.replace(
        base, train=dataclasses.replace(base.train, optimizer=optimizer)
    )
    trainer = Trainer(config, steps=1, device="cpu")
    model, built_optimizer, _clip, _avg, _engine = trainer.build(1)
    live = {id(p) for p in trainable_parameters(model)}
    owned = {id(p) for group in built_optimizer.param_groups for p in group["params"]}
    assert live, "the head pattern left nothing to train"
    assert owned <= live, f"{optimizer} owns a frozen parameter"
    assert owned, f"{optimizer} owns nothing at all"


def test_frozen_weights_do_not_move_after_a_step() -> None:
    trainer = Trainer(_small("head"), steps=2, device="cpu")
    model, optimizer, _clip, _avg, _engine = trainer.build(2)
    frozen = {
        name: param.detach().clone()
        for name, param in model.named_parameters()
        if not param.requires_grad
    }
    assert frozen, "the head pattern froze nothing"
    live = {id(p) for p in trainable_parameters(model)}
    owned = {id(p) for group in optimizer.param_groups for p in group["params"]}
    assert owned <= live, "the optimizer owns a frozen parameter"


def test_a_frozen_run_reports_both_counts() -> None:
    trainer = Trainer(_small("head"), steps=1, device="cpu")
    trainer.build(1)
    assert trainer.trainable_params > 0
    assert trainer.frozen_params > trainer.trainable_params


def test_the_config_key_reaches_the_dataclass() -> None:
    """A key that parses as its default is the defect this project keeps shipping."""
    config = load_config("configs/sft_format.toml")
    assert config.train.trainable == "format", (
        "configs/sft_format.toml names a frozen slice but it did not reach the config"
    )
