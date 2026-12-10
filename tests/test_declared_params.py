"""The slide quotes a parameter count; this pins it to the code that builds the model.

`configs/train138m.toml` used to carry a hand formula (`~138,412,032`) that counted
one FFN per block and a 25M dense embedding. The real model builds `moe_shared=1`
plus `moe_experts=1`, i.e. two SwiGLU FFNs per block, and a factored embedding, so
the measured count is 191,351,292. The deck reads its number from `metrics.json`,
which must agree with what `DormouseModel` actually constructs.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from dormouse_train.config_load import load_config
from dormouse_train.model.model import DormouseModel

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "train138m.toml"
#: The site is a sibling checkout (`wt/site`); CI does not carry it, so the checked-in
#: fixture is the copy that is always readable and the live file is a second opinion.
METRICS = ROOT.parent / "wt" / "site" / "data" / "metrics.json"
FIXTURE = Path(__file__).resolve().parent / "fixtures" / "metrics.json"

MEASURED = 191_351_292


def _measured() -> int:
    """Build the production model and sum every parameter tensor it holds."""
    return sum(p.numel() for p in DormouseModel(load_config(CONFIG).model).parameters())


def test_train138m_builds_the_measured_parameter_count() -> None:
    assert _measured() == MEASURED


def _declared(path: Path) -> int:
    entries = json.loads(path.read_text(encoding="utf-8"))["entries"]
    entry = next(e for e in entries if e["id"] == "parameters")
    value = entry["value"]
    return int(value) if isinstance(value, int) else int(str(value).replace(",", ""))


def test_metrics_fixture_quotes_the_same_parameter_count() -> None:
    """The checked-in copy cannot skip in CI; a stale number fails here."""
    assert _declared(FIXTURE) == _measured()


def test_metrics_json_quotes_the_same_parameter_count() -> None:
    """When the site checkout exists, the live deck reaches `parameters` must also agree.

    The old test skipped here in CI, which is exactly where the number went stale
    unnoticed; the fixture above now runs unconditionally.
    """
    if not METRICS.exists():
        pytest.skip(f"site checkout is absent at {METRICS}")
    assert _declared(METRICS) == _measured()
