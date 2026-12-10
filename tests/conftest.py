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
