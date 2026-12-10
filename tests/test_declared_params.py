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
#: The site is a sibling checkout (`wt/site`); CI does not carry it.
METRICS = ROOT.parent / "wt" / "site" / "data" / "metrics.json"

MEASURED = 191_351_292


def _measured() -> int:
    """Build the production model and sum every parameter tensor it holds."""
    return sum(p.numel() for p in DormouseModel(load_config(CONFIG).model).parameters())


def test_train138m_builds_the_measured_parameter_count() -> None:
    assert _measured() == MEASURED


def test_metrics_json_quotes_the_same_parameter_count() -> None:
    if not METRICS.exists():
        pytest.skip(f"site checkout is absent at {METRICS}")
    entries = json.loads(METRICS.read_text(encoding="utf-8"))["entries"]
    entry = next(e for e in entries if e["id"] == "parameters")
    value = entry["value"]
    declared = int(value) if isinstance(value, int) else int(str(value).replace(",", ""))
    assert declared == _measured()
