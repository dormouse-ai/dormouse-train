"""Read one TOML file into the config dataclasses, refusing what cannot run.

Loading is driven by `dataclasses.fields`, so every declared field is read by
construction: the dispatch covers every type the schema uses and refuses the rest. Two
legacy shapes stay explicit: `LOADER_DEFAULTS` (values a file that predates a key loads
with, differing from the dataclass default) and `train.shadow_dtype` (an omitted key keeps
the legacy fp32 default; naming fp32 in a file is refused).
"""

from __future__ import annotations

import dataclasses
import tomllib
from collections.abc import Callable
from pathlib import Path
from typing import Any

from dormouse_core.errors import LoudError

from .config import Config, DataConfig, ModelConfig, TrainConfig
from .config_validate import MOVED_TABLES, refuse_moved, validate

__all__ = ["load_config"]

TABLES: dict[str, type[Any]] = {
    "model": ModelConfig,
    "data": DataConfig,
    "train": TrainConfig,
}

#: Values an omitted key loads with when the dataclass default is the newer shape.
LOADER_DEFAULTS: dict[tuple[str, str], Any] = {
    ("model", "weight_qat"): "ternary_native",
    ("model", "activation_store"): "bf16",
    ("train", "cuda_graph"): False,
    ("train", "pack_docs"): 1,
}

#: Required keys beyond the fields that carry no dataclass default (`data.dtype`
#: declares one for direct construction, but every shipped file states it).
EXTRA_REQUIRED: dict[tuple[str, str], str] = {("data", "dtype"): "data.dtype"}


def _field(table: dict[str, object], section: str, key: str) -> object:
    if key not in table:
        raise ValueError(f"config: missing {section}.{key}")
    return table[key]


#: TOML type -> (predicate, the type named in the refusal, the constructor to store it).
_KINDS: dict[str, tuple[Callable[[Any], bool], str, Callable[[Any], Any]]] = {
    "int": (lambda v: isinstance(v, int) and not isinstance(v, bool), "an integer", lambda v: v),
    "float": (
        lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
        "a number",
        float,
    ),
    "bool": (lambda v: isinstance(v, bool), "true or false", lambda v: v),
    "str": (lambda v: isinstance(v, str), "a string", lambda v: v),
    "Path": (lambda v: isinstance(v, str), "a string", Path),
    "tuple[str, ...]": (
        lambda v: isinstance(v, list) and all(isinstance(item, str) for item in v),
        "an array of strings",
        tuple,
    ),
}


def _read(kind: str, table: dict[str, object], section: str, key: str) -> object:
    """Read one key and prove its TOML type before the dataclass sees it."""
    value = _field(table, section, key)
    check, expected, convert = _KINDS[kind]
    if not check(value):
        raise ValueError(f"config: {section}.{key} must be {expected}, got {value!r}")
    return convert(value)


def _optional_path(table: dict[str, object], section: str, key: str) -> Path | None:
    value = table.get(key)
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"config: {section}.{key} must be a string, got {value!r}")
    return Path(value)


def _shadow_dtype(train: dict[str, object]) -> str:
    """Master-weight store: bf16 in the product; an omitted key keeps the legacy fp32."""
    if "shadow_dtype" not in train:
        return "fp32"
    value = _field(train, "train", "shadow_dtype")
    if not isinstance(value, str):
        raise ValueError(f"config: train.shadow_dtype must be a string, got {value!r}")
    if value == "fp32":
        raise LoudError(
            "train.shadow_dtype='fp32' is not a product mode",
            "the product stores bf16 master weights and needs optimizer='adamw8bit'; "
            "fp32 is a test-local reference and cannot be selected by a config",
        )
    return value


def _build(cls: type[Any], table: dict[str, object], section: str) -> Any:
    """Construct one section dataclass, reading every declared field from the table."""
    kwargs: dict[str, Any] = {}
    for fld in dataclasses.fields(cls):
        key = (section, fld.name)
        kind = str(fld.type)
        if key == ("train", "shadow_dtype"):
            kwargs[fld.name] = _shadow_dtype(table)
        elif fld.name in table:
            if kind == "Path | None":
                kwargs[fld.name] = _optional_path(table, section, fld.name)
            elif kind in _KINDS:
                kwargs[fld.name] = _read(kind, table, section, fld.name)
            else:
                raise ValueError(
                    f"config: {section}.{fld.name} has no TOML reader for {fld.type!r}"
                )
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
    config = Config(**sections)
    validate(config)
    return config


def _refuse_unknown(raw: dict[str, object]) -> None:
    """Refuse a key no table declares: a typo must not become a silent no-op."""
    unknown_tables = sorted(set(raw) - set(TABLES))
    if unknown_tables:
        moved = [MOVED_TABLES[name] for name in unknown_tables if name in MOVED_TABLES]
        if moved:
            raise LoudError(
                f"config: {moved[0]} was moved to sandbox; the engine no longer ships it",
                "the implementation and its tests live in sandbox/",
            )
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
            refuse_moved(name, extra)
            owners = [
                other for other, keys in declared.items() if other != name and set(extra) & keys
            ]
            if owners:
                escape = f"{', '.join(extra)} is declared under [{owners[0]}], not [{name}]"
            else:
                escape = f"[{name}] declares: {', '.join(sorted(allowed))}"
            raise LoudError(f"config: unknown key(s) in [{name}]: {', '.join(extra)}", escape)
