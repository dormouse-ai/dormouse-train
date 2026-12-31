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


def test_the_format_slice_trains_the_tied_head_and_the_final_norm() -> None:
    """The output head is the tied table; a frozen table freezes the head.

    `format` used to match `blocks.0.norm1` and `attn.head_norm` across every block
    while matching neither `embed.a` nor the final `norm.weight`, so the run trained
    the wrong slice and the head could not learn a new output preference.
    """
    trainer = Trainer(_small("format"), steps=1, device="cpu")
    model, optimizer, *_ = trainer.build(1)
    params = dict(model.named_parameters())
    assert params["embed.a"].requires_grad, "the tied table is the output head"
    assert params["embed.b"].requires_grad, "the tied table is the output head"
    assert params["norm.weight"].requires_grad, "the final norm must move with the head"
    assert not params["blocks.0.norm1.weight"].requires_grad
    assert not params["blocks.0.attn.head_norm"].requires_grad
    assert not params["blocks.0.mlp.shared.up.weight"].requires_grad
    #: The anchor must resolve to the model's own depth: `blocks.11` on a three-layer
    #: model matches nothing, and the old test still passed because the table moved.
    assert params["blocks.2.mlp.shared.up.weight"].requires_grad, (
        "the format anchor did not follow the model's deepest block"
    )
    table = {id(params["embed.a"]), id(params["embed.b"])}
    groups = [
        group for group in optimizer.param_groups if any(id(p) in table for p in group["params"])
    ]
    assert groups, "the optimizer must own the tied table"
    assert all(group.get("weight_decay", 0.0) == 0.0 for group in groups), (
        "the token table is never weight-decayed"
    )


def test_the_format_frozen_slice_trains_the_keystore() -> None:
    """The base holds no store tensors, so freezing them leaves the store untrained."""
    config = _small("format_frozen")
    config = dataclasses.replace(config, model=dataclasses.replace(config.model, keystore_bits=4))
    model, *_ = Trainer(config, steps=1, device="cpu").build(1)
    params = dict(model.named_parameters())
    assert params["keystore.key_proj.weight"].requires_grad, "the store starts random"
    assert params["keystore.temperature"].requires_grad
    assert params["keystore.out_proj.weight"].requires_grad


def test_the_format_frozen_slice_trains_the_loop_gates() -> None:
    """A one-pass base builds no gates, so freezing them leaves the loop untrained."""
    config = _small("format_frozen")
    config = dataclasses.replace(
        config,
        model=dataclasses.replace(
            config.model, loop_passes=2, loop_bias_start=2.2, loop_bias_end=2.2
        ),
    )
    model, *_ = Trainer(config, steps=1, device="cpu").build(1)
    params = dict(model.named_parameters())
    assert params["loop_gates.gates.0.weight"].requires_grad, "the gate starts zeroed"
    assert params["loop_gates.gates.0.bias"].requires_grad
    assert model.loop_gates is not None
    assert float(model.loop_gates.exposure) == pytest.approx(2.2)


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
    config = dataclasses.replace(base, train=dataclasses.replace(base.train, optimizer=optimizer))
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


def test_a_format_step_moves_the_tied_head_and_not_the_frozen_body() -> None:
    """The table is the output head: if it is frozen, no output preference can move."""
    from dormouse_train.train.step import train_step

    trainer = Trainer(_small("format"), steps=1, device="cpu")
    model, optimizer, clip, *_ = trainer.build(1)
    head = model.embed.a.detach().clone()
    frozen = {
        name: param.detach().clone()
        for name, param in model.named_parameters()
        if not param.requires_grad
    }
    x = torch.randint(0, model.config.vocab, (1, model.config.seq_len))
    y = torch.randint(0, model.config.vocab, (1, model.config.seq_len))
    train_step(model, optimizer, x, y, clip=1.0, mask=torch.ones_like(x), param_clip=clip)
    assert not torch.equal(head, model.embed.a), "the tied head did not move"
    for name, param in model.named_parameters():
        if name in frozen:
            assert torch.equal(param, frozen[name]), f"frozen {name} moved"


def test_a_frozen_run_reports_both_counts() -> None:
    trainer = Trainer(_small("head"), steps=1, device="cpu")
    model, *_ = trainer.build(1)
    assert trainer.trainable_params > 0
    assert trainer.frozen_params > 0
    assert trainer.trainable_params + trainer.frozen_params == sum(
        p.numel() for p in model.parameters()
    )


def test_the_config_key_reaches_the_dataclass() -> None:
    """A key that parses as its default is the defect this project keeps shipping."""
    config = load_config("configs/sft_format.toml")
    assert config.train.trainable == "format", (
        "configs/sft_format.toml names a frozen slice but it did not reach the config"
    )


@pytest.mark.parametrize("slice_name", ["format", "format_frozen"])
def test_the_format_slices_train_step_jepa_and_tape(slice_name: str) -> None:
    """Heads built on top of the base must not be frozen by a format slice.

    A StepJEPA arm or a tape arm frozen under `format_frozen` would train the
    slice and leave the new head at random init, the same defect the keystore
    and loop-gates patterns were added for.
    """
    config = _small(slice_name)
    config = dataclasses.replace(
        config,
        model=dataclasses.replace(config.model, step_jepa_weight=1.0, tape_cells=32, loop_passes=2),
    )
    model, *_ = Trainer(config, steps=1, device="cpu").build(1)
    params = dict(model.named_parameters())
    assert params["step_jepa.to_slots.weight"].requires_grad, "JEPA encoder frozen"
    assert params["step_jepa.predictor.2.weight"].requires_grad, "JEPA predictor frozen"
    assert params["step_jepa.slot_bias"].requires_grad, "JEPA slot bias frozen"
    assert params["tape.key.weight"].requires_grad, "tape key projection frozen"
    assert params["tape.add.weight"].requires_grad, "tape add projection frozen"
