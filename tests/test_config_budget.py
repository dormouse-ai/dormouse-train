"""Every config that declares a file budget must fit it before the first step.

The size is measured on the modules a ``torch.device("meta")`` build creates, so the check
costs no real memory and fails a design that misses its budget at init. The arithmetic is
the trainer's own: ``weight_bits_for`` is the gate, not a copy of it.

A config whose external artifact is absent from this checkout (a gitignored corpus, a
``/mnt`` shard, a tokenizer, a checkpoint) is skipped with the reason; that is an
environment gap, not a budget failure. The shipped surface is eleven cap-bearing configs,
about half a minute of meta builds. ``configs/archive/`` is the retired surface and is never
scanned.
"""

from __future__ import annotations

import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from dormouse_core.errors import LoudError

from dormouse_train.config_load import load_config
from dormouse_train.model.bits import buckets_of, file_size_mb, weight_bits_for
from dormouse_train.model.model import DormouseModel

ROOT = Path(__file__).resolve().parents[1]
#: The shipped surface only: `glob`, not `rglob`, so `configs/archive/` is never scanned.
CONFIGS = sorted((ROOT / "configs").glob("*.toml"))
ARCHIVE = ROOT / "configs" / "archive"

#: A config with no declared cap is not a budgeted design; it is not this test's business.
BUDGETED = [
    path
    for path in CONFIGS
    if float(tomllib.loads(path.read_text()).get("train", {}).get("max_file_mb", 0.0)) > 0
]

#: A config that refuses at load cannot be sized, so its budget is a recorded gap, never a
#: silent skip. Every entry names the refusal; a new one without an entry fails the suite.
UNBUDGETED: dict[str, str] = {
    "keystore_k0.toml": "train.shadow_dtype='fp32' is not a product mode",
    "keystore_k1.toml": "train.shadow_dtype='fp32' is not a product mode",
}

#: Only these mean "an external artifact is absent from this checkout" (FileNotFoundError
#: or `validate` refusing a data path that is not on this machine). `LoudError` is a
#: config refusal, not an environment gap, so it must fail the suite rather than skip.
SKIPPABLE = (OSError, ValueError)
BUDGETED = [
    path for path in BUDGETED if path.relative_to(ROOT / "configs").as_posix() not in UNBUDGETED
]

#: Module-scoped lazy build: a real model is built once per config and never at collection.
_SIZES: dict[Path, float] = {}


def _size_mb(path: Path) -> float:
    if path not in _SIZES:
        config = load_config(path)
        with torch.device("meta"):
            model = DormouseModel(config.model)
        _SIZES[path] = file_size_mb(
            buckets_of(model),
            weight_bits=weight_bits_for(config.model.weight_qat),
            factor_bits=config.model.factor_bits,
        )
    return _SIZES[path]


def _budget(path: Path) -> tuple[float, float]:
    """The declared cap and the built size; a missing config artifact may skip."""
    try:
        config = load_config(path)
    except SKIPPABLE as exc:
        pytest.skip(f"{path.name}: {type(exc).__name__}: {exc}")
    cap = config.train.max_file_mb
    #: The build is the subject: a refusal or a crash here fails the suite, never skips.
    size = _size_mb(path)
    return cap, size


@pytest.mark.parametrize("path", BUDGETED, ids=[path.name for path in BUDGETED])
def test_a_config_fits_its_declared_file_budget(path: Path) -> None:
    cap, size = _budget(path)
    assert size <= cap, (
        f"{path.name} ships {size:.3f} MB, over its {cap:.1f} MB budget; "
        "lower ffn_tsct_rank, narrow the embeddings, or fix the factor width"
    )


def test_only_a_missing_config_artifact_may_skip(monkeypatch) -> None:
    def missing(_path: Path) -> None:
        raise FileNotFoundError("absent corpus")

    monkeypatch.setattr(sys.modules[__name__], "load_config", missing)
    with pytest.raises(pytest.skip.Exception, match="absent corpus"):
        _budget(Path("absent.toml"))


def test_a_config_refusal_is_not_a_skip(monkeypatch) -> None:
    def refused(_path: Path) -> None:
        raise LoudError("train.shadow_dtype='fp32' is not a product mode", "use bf16")

    monkeypatch.setattr(sys.modules[__name__], "load_config", refused)
    with pytest.raises(LoudError, match="shadow_dtype"):
        _budget(Path("refused.toml"))


def _stub_config(monkeypatch) -> None:
    """The skip policy is the subject here, not a real config's artifacts."""
    monkeypatch.setattr(
        sys.modules[__name__],
        "load_config",
        lambda _path: SimpleNamespace(train=SimpleNamespace(max_file_mb=1.0)),
    )


def test_a_build_failure_is_not_a_skip(monkeypatch) -> None:
    def broken(_path: Path) -> float:
        raise RuntimeError("build bug")

    _stub_config(monkeypatch)
    monkeypatch.setattr(sys.modules[__name__], "_size_mb", broken)
    with pytest.raises(RuntimeError, match="build bug"):
        _budget(BUDGETED[0])


def test_a_named_size_refusal_is_not_a_skip(monkeypatch) -> None:
    """The narrowing covers `load_config` only; the same type from the build must raise."""

    def broken(_path: Path) -> float:
        raise ValueError("size refusal")

    _stub_config(monkeypatch)
    monkeypatch.setattr(sys.modules[__name__], "_size_mb", broken)
    with pytest.raises(ValueError, match="size refusal"):
        _budget(BUDGETED[0])


def test_every_unbudgeted_config_is_refused_for_the_recorded_reason() -> None:
    scanned = {path.relative_to(ROOT / "configs").as_posix() for path in CONFIGS}
    assert set(UNBUDGETED) <= scanned, set(UNBUDGETED) - scanned
    for name, reason in UNBUDGETED.items():
        path = ROOT / "configs" / name
        assert path.exists(), name
        with pytest.raises(LoudError, match=reason):
            load_config(path)


def test_the_archive_is_not_scanned() -> None:
    archived = sorted(ARCHIVE.glob("*.toml"))
    assert archived, "the archive is empty; the shipped-surface split would be vacuous"
    assert not set(CONFIGS) & set(archived)


#: The paths a config must be able to open before its first step.
PATH_KEYS = ("train", "heldout", "tokenizer", "replay", "base_heldout")


@pytest.mark.parametrize("path", CONFIGS, ids=[path.name for path in CONFIGS])
def test_a_shipped_config_points_at_data_that_exists(path: Path) -> None:
    """A shipped config may name external corpora; an absent corpus skips.

    A missing file inside a directory that exists is drift and still fails.
    """
    data = tomllib.loads(path.read_text())["data"]
    absent = []
    for key in PATH_KEYS:
        value = data.get(key)
        if not isinstance(value, str):
            continue
        target = Path(value)
        target = target if target.is_absolute() else ROOT / target
        if not target.is_file():
            absent.append((f"{key}={value}", target))
    if not absent:
        return
    external = [name for name, target in absent if not target.parent.exists()]
    if external:
        pytest.skip(f"{path.name}: external data directory absent: " + "; ".join(external))
    drift = [f"{name} -> {target}" for name, target in absent]
    assert not drift, f"{path.name} names data that is not on this machine: " + "; ".join(drift)
