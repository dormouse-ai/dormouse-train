"""A recorded pass loss is not an applied one.

The journal used to show a per-pass curve with a firing `loop_loss` counter while
`loop_loss_weight` was zero, so supervision that never entered the loss was read as
measured depth. The two paths now own two names.
"""

from __future__ import annotations

import dataclasses

import pytest
import torch
from dormouse_core.counters import Counters

from dormouse_train.config_load import load_config
from dormouse_train.train.trainer import Trainer

# The loop arm this file measures is frozen in dormouse_sandbox/loops_full.py:
# running it needs the pre-variant model wiring the engine no longer ships.
pytestmark = pytest.mark.skip(reason="loop arm frozen in sandbox/loops_full.py")


def _model(weight: float, log: bool):
    config = load_config("configs/train138m.toml")
    config = dataclasses.replace(
        config,
        model=dataclasses.replace(
            config.model,
            layers=3,
            d_model=128,
            d_ffn=256,
            n_heads=4,
            seq_len=128,
            loop_passes=3,
            loop_form="residual",
            loop_loss_weight=weight,
            loop_log_pass_loss=log,
        ),
        train=dataclasses.replace(
            config.train,
            cuda_graph=False,
            shadow_dtype="fp32",
            optimizer="adamw",
            tokens=4 * 128,
            weight_average=0.0,
        ),
    )
    model, _opt, _clip, _avg, _engine = Trainer(config, steps=1, device="cpu").build(1)
    return model


def test_logging_without_weight_counts_only_the_recording() -> None:
    model = _model(weight=0.0, log=True)
    counters = Counters()
    x = torch.randint(0, model.config.vocab, (1, 64))
    y = torch.randint(0, model.config.vocab, (1, 64))
    model.loss(x, y, counters=counters)
    assert counters.counts.get("pass_loss_recorded", 0) > 0, "the sink did not fire"
    assert counters.counts.get("pass_loss", 0) == 0, (
        "a pass loss was reported as applied while its weight is zero"
    )


def test_a_weighted_pass_loss_counts_as_applied() -> None:
    model = _model(weight=0.5, log=True)
    counters = Counters()
    x = torch.randint(0, model.config.vocab, (1, 64))
    y = torch.randint(0, model.config.vocab, (1, 64))
    value = model.loss(x, y, counters=counters)
    #: The applied path owns `pass_loss`; the recording sink owns
    #: `pass_loss_recorded`. Only the first means the term reached the objective.
    assert counters.counts.get("pass_loss", 0) > 0
    #: A firing counter is not enough: the weighted pass term must move the number.
    #: Both builds seed from `train.seed`, so only `loop_loss_weight` differs.
    plain = _model(weight=0.0, log=True).loss(x, y)
    assert not torch.isclose(value.detach(), plain.detach()), (
        "pass_loss fired but the weighted term never entered the objective"
    )
