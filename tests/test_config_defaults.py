"""An omitted key loads with the value the loader declares for it.

Restored from the f9c `test_an_absent_key_gets_the_dataclass_default`, adapted to
the M8 loader semantics: five keys carry a `LOADER_DEFAULTS` legacy value that
deliberately differs from the dataclass default, `data.dtype` is required by the
loader despite its dataclass default, and `train.shadow_dtype` omitted loads as
the dataclass default `fp32` (naming `fp32` in a file is refused elsewhere).
Every other omitted key must load as the dataclass default, and a field with no
default must be refused by both. The loader overrides are pinned by value here,
so a silent change to `LOADER_DEFAULTS`/`EXTRA_REQUIRED` fails this file.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from dormouse_train.config import AntiHallucConfig, DataConfig, ModelConfig, TrainConfig
from dormouse_train.config_load import EXTRA_REQUIRED, LOADER_DEFAULTS, load_config

#: Every table the loader fills, keyed by its TOML name.
_TABLES: dict[str, type] = {
    "model": ModelConfig,
    "data": DataConfig,
    "train": TrainConfig,
    "antihalluc": AntiHallucConfig,
}

#: The pin: M8 legacy file shape. Keep in step with `config_load.LOADER_DEFAULTS`.
_PINNED_LOADER_DEFAULTS = {
    ("model", "weight_qat"): "ternary_native",
    ("model", "activation_store"): "bf16",
    ("model", "loop_spectral"): 1.0,
    ("train", "cuda_graph"): False,
    ("train", "pack_docs"): 1,
}


def test_loader_default_overrides_are_the_pinned_legacy_shape() -> None:
    assert LOADER_DEFAULTS == _PINNED_LOADER_DEFAULTS
    assert EXTRA_REQUIRED == {("data", "dtype"): "data.dtype"}


def _default_fields() -> list[tuple[str, dataclasses.Field]]:
    """Every field of every table, so a new field is covered without editing this test."""
    return [(table, field) for table, cls in _TABLES.items() for field in dataclasses.fields(cls)]


def _sentinel(field: dataclasses.Field) -> object:
    """A value of the field's own type, so the loader must parse it."""
    if field.type == "bool":
        return field.default is not True
    if field.type == "int":
        return 12345
    if field.type == "float":
        return 0.125
    if field.type == "str":
        return f"sentinel-{field.name}"
    if field.type in ("Path", "Path | None"):
        return f"/tmp/sentinel-{field.name}"
    if field.type == "tuple[str, ...]":
        return ["sentinel"]
    raise AssertionError(f"{field.name}: add a sentinel for type {field.type!r}")


def _toml_value(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, list):
        return "[" + ", ".join(_toml_value(item) for item in value) + "]"
    if isinstance(value, str):
        return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'
    return repr(value)


def _render_config(omit: tuple[str, str]) -> str:
    """A complete TOML with every field set, minus the one key under test."""
    blocks = []
    for table, cls in _TABLES.items():
        row = {field.name: _sentinel(field) for field in dataclasses.fields(cls)}
        if omit[0] == table:
            del row[omit[1]]
        body = "".join(f"{key} = {_toml_value(value)}\n" for key, value in row.items())
        blocks.append(f"[{table}]\n{body}")
    return "\n".join(blocks)


_DEFAULT_FIELDS = _default_fields()


@pytest.mark.parametrize(
    ("table", "field"),
    _DEFAULT_FIELDS,
    ids=[f"{table}.{field.name}" for table, field in _DEFAULT_FIELDS],
)
def test_an_absent_key_gets_the_dataclass_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, table: str, field: dataclasses.Field
) -> None:
    """The loader and the schema must not disagree about an omitted key.

    Enumerates the dataclasses, writes a TOML with that one key missing, and
    demands the declared value: the dataclass default, or the pinned
    `LOADER_DEFAULTS` legacy value where M8 declares one. A field with no
    default (or one the loader requires via `EXTRA_REQUIRED`) must be refused.
    """
    monkeypatch.setattr("dormouse_train.config_load.validate", lambda config: None)
    path = tmp_path / f"{table}-{field.name}.toml"
    path.write_text(_render_config((table, field.name)), encoding="utf-8")
    key = (table, field.name)
    no_default = field.default is dataclasses.MISSING and (
        field.default_factory is dataclasses.MISSING
    )
    if key in EXTRA_REQUIRED or no_default:
        with pytest.raises(ValueError, match="missing"):
            load_config(path)
        return
    expected = LOADER_DEFAULTS.get(key, field.default)
    if expected is dataclasses.MISSING:
        expected = field.default_factory()
    loaded = getattr(getattr(load_config(path), table), field.name)
    assert loaded == expected, (
        f"{table}.{field.name}: an absent key loads as {loaded!r}, "
        f"but the declared default is {expected!r} "
        f"(dataclass default {field.default!r})"
    )
