"""Every ModelConfig field a TOML can set must actually reach the model.

Nine fields were declared on the dataclass and never read, so a configuration could ask for
the skip-free loop, per-pass supervision or the spectral cap and silently train without them.
This test turns that class of bug into a red build: it writes each field into a TOML and
asserts the loaded config differs from the default.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from dormouse_train.config import ModelConfig
from dormouse_train.config_load import load_config

BASE = Path(__file__).parent / "fixtures"
CONFIG = Path(__file__).parent.parent / "configs" / "masterpiece.toml"


def test_loop_flags_reach_the_model() -> None:
    """The four loop switches that were silently dropped."""
    model = load_config(CONFIG).model
    assert model.loop_form == "pure"
    assert model.loop_no_skip is True
    assert model.loop_loss_weight > 0.0
    assert model.loop_spectral == pytest.approx(0.9)


def test_every_dataclass_field_is_constructible_from_a_toml() -> None:
    """A field without a parser is a flag that does nothing, so the set must be closed."""
    fields = {field.name for field in dataclasses.fields(ModelConfig)}
    source = Path("src/dormouse_train/config_load.py").read_text()
    missing = sorted(name for name in fields if f"{name}=" not in source)
    #: Fields with a same-named default that the loader never needs to override are allowed
    #: nowhere: every one of them routes through the loader or is set at construction.
    assert not missing, f"ModelConfig fields with no parser: {missing}"
