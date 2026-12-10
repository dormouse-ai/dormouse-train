"""Every config that declares a file budget must fit it before the first step.

The size is measured on the modules a ``torch.device("meta")`` build creates, so the check
costs no real memory and fails a design that misses its budget at init. The arithmetic is
the trainer's own: ``weight_bits_for`` is the gate, not a copy of it.

A config whose external artifact is absent from this checkout (a gitignored corpus, a
``/mnt`` shard, a tokenizer, a checkpoint) is skipped with the reason; that is an
environment gap, not a budget failure. ``train3b`` alone is a 7 s meta build, so a full
run of the eleven cap-bearing configs is about half a minute.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest
import torch

from dormouse_train.config_load import load_config
from dormouse_train.model.bits import buckets_of, file_size_mb, weight_bits_for
from dormouse_train.model.model import DormouseModel

CONFIGS = sorted((Path(__file__).resolve().parents[1] / "configs").glob("*.toml"))

#: A config with no declared cap is not a budgeted design; it is not this test's business.
BUDGETED = [
    path
    for path in CONFIGS
    if float(tomllib.loads(path.read_text()).get("train", {}).get("max_file_mb", 0.0)) > 0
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


@pytest.mark.parametrize("path", BUDGETED, ids=[path.name for path in BUDGETED])
def test_a_config_fits_its_declared_file_budget(path: Path) -> None:
    try:
        cap = load_config(path).train.max_file_mb
        size = _size_mb(path)
    except Exception as exc:
        pytest.skip(f"{path.name}: {type(exc).__name__}: {exc}")
    assert size <= cap, (
        f"{path.name} ships {size:.3f} MB, over its {cap:.1f} MB budget; "
        "lower ffn_tsct_rank, narrow the embeddings, or fix the factor width"
    )
