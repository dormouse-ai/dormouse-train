"""Read one TOML file into the config dataclasses, refusing what cannot run.

The schema lives in `config.py`; this module is the parser. Loading is driven by
`dataclasses.fields`, so every declared field is read by construction: a field
with no parser cannot be written, because the dispatch below covers every type
the schema uses and refuses the rest. Two legacy shapes stay explicit:
`LOADER_DEFAULTS` (values a file that predates a key loads with, differing from
the dataclass default) and `train.shadow_dtype` (an omitted key keeps the legacy
fp32 default; naming fp32 in a file is refused).
"""

from __future__ import annotations

import dataclasses
import tomllib
from pathlib import Path
from typing import Any

from dormouse_core.errors import LoudError

from .config import (
    AntiHallucConfig,
    Config,
    DataConfig,
    ModelConfig,
    TrainConfig,
)
from .config_validate import validate

__all__ = ["load_config"]

TABLES: dict[str, type[Any]] = {
    "model": ModelConfig,
    "data": DataConfig,
    "train": TrainConfig,
    "antihalluc": AntiHallucConfig,
}

#: Values an omitted key loads with when the dataclass default is the newer shape.
LOADER_DEFAULTS: dict[tuple[str, str], Any] = {
    ("model", "weight_qat"): "ternary_native",
    ("model", "activation_store"): "bf16",
    ("model", "loop_spectral"): 1.0,
    ("train", "cuda_graph"): False,
    ("train", "pack_docs"): 1,
}

#: Required keys beyond the fields that carry no dataclass default (`data.dtype`
#: declares a default for direct construction but every shipped file states it).
EXTRA_REQUIRED: dict[tuple[str, str], str] = {("data", "dtype"): "data.dtype"}


def _field(table: dict[str, object], section: str, key: str) -> object:
    if key not in table:
        raise ValueError(f"config: missing {section}.{key}")
    return table[key]


def _int(table: dict[str, object], section: str, key: str) -> int:
    value = _field(table, section, key)
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"config: {section}.{key} must be an integer, got {value!r}")
    return value


def _float(table: dict[str, object], section: str, key: str) -> float:
    value = _field(table, section, key)
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"config: {section}.{key} must be a number, got {value!r}")
    return float(value)


def _str(table: dict[str, object], section: str, key: str) -> str:
    value = _field(table, section, key)
    if not isinstance(value, str):
        raise ValueError(f"config: {section}.{key} must be a string, got {value!r}")
    return value


def _bool(table: dict[str, object], section: str, key: str) -> bool:
    value = _field(table, section, key)
    if not isinstance(value, bool):
        raise ValueError(f"config: {section}.{key} must be true or false, got {value!r}")
    return value


def _str_list(table: dict[str, object], section: str, key: str) -> tuple[str, ...]:
    value = _field(table, section, key)
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"config: {section}.{key} must be an array of strings, got {value!r}")
    return tuple(value)


def _path(table: dict[str, object], section: str, key: str) -> Path:
    return Path(_str(table, section, key))


def _optional_path(table: dict[str, object], section: str, key: str) -> Path | None:
    value = table.get(key)
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"config: {section}.{key} must be a string, got {value!r}")
    return Path(value)


def _shadow_dtype(train: dict[str, object]) -> str:
    """The master-weight store: bf16 in the product, fp32 only as an omitted legacy key."""
    if "shadow_dtype" not in train:
        return "fp32"
    value = _str(train, "train", "shadow_dtype")
    if value == "fp32":
        raise LoudError(
            "train.shadow_dtype='fp32' is not a product mode",
            "the product stores bf16 master weights and needs optimizer='adamw8bit'; "
            "fp32 is a test-local reference and cannot be selected by a config",
        )
    return value


_READERS = {
    "int": _int,
    "float": _float,
    "bool": _bool,
    "str": _str,
    "Path": _path,
    "Path | None": _optional_path,
    "tuple[str, ...]": _str_list,
}


def _build(cls: type[Any], table: dict[str, object], section: str) -> Any:
    """Construct one section dataclass, reading every declared field from the table."""
    kwargs: dict[str, Any] = {}
    for fld in dataclasses.fields(cls):
        key = (section, fld.name)
        if key == ("train", "shadow_dtype"):
            kwargs[fld.name] = _shadow_dtype(table)
            continue
        if fld.name in table:
            reader = _READERS.get(str(fld.type))
            if reader is None:
                raise ValueError(
                    f"config: {section}.{fld.name} has no TOML reader for {fld.type!r}"
                )
            kwargs[fld.name] = reader(table, section, fld.name)
        elif (
            fld.default is dataclasses.MISSING and fld.default_factory is dataclasses.MISSING
        ) or key in EXTRA_REQUIRED:
            raise ValueError(f"config: missing {section}.{fld.name}")
        elif key in LOADER_DEFAULTS:
            kwargs[fld.name] = LOADER_DEFAULTS[key]
        # Otherwise the dataclass default applies.
    return cls(**kwargs)


def load_config(path: str | Path) -> Config:
    """Read one TOML file and refuse anything the trainer cannot use."""
    source = Path(path)
    if not source.exists():
        raise ValueError(f"config does not exist: {source}")
    raw = tomllib.loads(source.read_text(encoding="utf-8"))
    _refuse_unknown(raw)
    sections: dict[str, Any] = {}
    for name in ("model", "data", "train"):
        value = raw.get(name)
        if not isinstance(value, dict):
            raise ValueError(f"config: missing [{name}] table")
        sections[name] = _build(TABLES[name], value, name)
    anti_value = raw.get("antihalluc", {})
    if not isinstance(anti_value, dict):
        raise ValueError("config: [antihalluc] must be a table")
    sections["antihalluc"] = _build(AntiHallucConfig, anti_value, "antihalluc")
    config = Config(**sections)
    validate(config)
    return config


def _refuse_unknown(raw: dict[str, object]) -> None:
    """Refuse a key no table declares: a typo must not become a silent no-op."""
    unknown_tables = sorted(set(raw) - set(TABLES))
    if unknown_tables:
        raise LoudError(
            f"config: unknown table(s) {', '.join(unknown_tables)}",
            f"the file declares {', '.join(TABLES)}",
        )
    declared = {name: {fld.name for fld in dataclasses.fields(cls)} for name, cls in TABLES.items()}
    for name, allowed in declared.items():
        table = raw.get(name)
        if not isinstance(table, dict):
            continue
        extra = sorted(set(table) - allowed)
        if extra:
            owners = [
                other for other, keys in declared.items() if other != name and set(extra) & keys
            ]
            if owners:
                escape = f"{', '.join(extra)} is declared under [{owners[0]}], not [{name}]"
            else:
                escape = f"[{name}] declares: {', '.join(sorted(allowed))}"
            raise LoudError(f"config: unknown key(s) in [{name}]: {', '.join(extra)}", escape)
