"""Fixtures for the external mix corpus, when this checkout has it.

The corpus lives outside the repository (a sibling worktree with multi-GB `.bin`
files), so CI skips the real-data tests while a developer checkout that has it
runs them.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

#: The sibling worktree that holds `data-100m/` and `data-sft/`.
CORPUS = Path(__file__).resolve().parents[2] / "wt" / "arch-csa-hca"


@pytest.fixture(scope="session")
def corpus() -> Path:
    """Return the corpus root, skipping the real-data tests when it is absent."""
    if not (CORPUS / "data-100m" / "train.bin.json").exists():
        pytest.skip(f"external mix corpus is not checked out at {CORPUS}")
    return CORPUS


#: Tests build `Trainer` objects that would otherwise take the machine's GPU claim and
#: then refuse the next one, or refuse outright because the pretrain holds it. Sharing is
#: deliberate here and only here.
os.environ.setdefault("DORMOUSE_ALLOW_SHARED", "1")


@pytest.fixture(autouse=True)
def _restore_global_quant_state() -> object:
    """Put the module-level quantiser switches back after every test.

    `quant.set_code_cache` and friends are process globals, and a test that turns the
    cache off leaves it off for every later test. That is not a test defect: it made a
    trainer run fail its own report check with "code_cache: enabled but never reported"
    in the full suite while passing alone, because the mechanism had been disabled by an
    earlier test rather than by the run.
    """
    from dormouse_train.model import lowbit_mm, packed, quant

    missing = object()
    width = getattr(quant, "_width", missing)
    saved = (
        quant._code_cache,
        quant._THRESHOLD_MODE,
        quant._step_cache,
        quant._deferred,
        quant._ste_backward,
        lowbit_mm._MODE,
        lowbit_mm._BWD,
        dict(lowbit_mm._STATS),
        packed._packed,
    )
    yield None
    (
        quant._code_cache,
        quant._THRESHOLD_MODE,
        quant._step_cache,
        quant._deferred,
        quant._ste_backward,
        lowbit_mm._MODE,
        lowbit_mm._BWD,
        lowbit_mm._STATS,
        packed._packed,
    ) = saved
    if width is missing:
        quant.__dict__.pop("_width", None)
    else:
        quant._width = width
