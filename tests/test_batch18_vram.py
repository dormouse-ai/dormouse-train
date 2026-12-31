"""Batch 18 VRAM invariants: lowbit prepare keeps only int8 codes + fp4 packs."""

from __future__ import annotations

from typing import Any

import pytest
import torch
from torch import nn

from dormouse_train.model import lowbit_mm


def test_prepare_drops_the_typed_bf16_code_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    """`prepare` publishes int8 codes and fp4 packs, never a second bf16 code copy."""
    module = nn.Module()
    shadow = nn.Parameter(torch.ones((8, 16), dtype=torch.bfloat16))
    scale = nn.Parameter(torch.tensor(0.02, dtype=torch.bfloat16))
    module._lowbit_slots = {"w": (shadow, False)}  # type: ignore[attr-defined]
    monkeypatch.setattr(lowbit_mm, "_module_scale", lambda m, slot: scale)
    monkeypatch.setattr(lowbit_mm, "_weight_scale", lambda *a, **k: torch.zeros(1))

    prev_mode, prev_bwd = lowbit_mm.mode(), lowbit_mm.backward_mode()
    try:
        lowbit_mm.set_mode("fp4")
        lowbit_mm.set_backward("dw")
        lowbit_mm.prepare(module)
    finally:
        lowbit_mm.set_mode(prev_mode)
        lowbit_mm.set_backward(prev_bwd)

    reads: dict[str, Any] = module._reads  # type: ignore[attr-defined]
    assert "lowbit/t/w" in reads
    assert "lowbit/w/fp4/w" in reads
    assert not any(key.startswith("lowbit/c/") for key in reads), sorted(reads)
    assert reads["lowbit/t/w"][2].dtype == torch.int8
