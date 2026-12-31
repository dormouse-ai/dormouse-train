"""A helper that filters tensors by shape must refuse to drop the table.

`niah_sft.load_compatible` exists to widen a KDA state, where a per-block projection
legitimately changes shape. A dropped embedding or head is not that: the tool would score
a randomly initialised table and report the number as the model's.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import torch

from dormouse_train.config import ModelConfig
from dormouse_train.model.model import DormouseModel


def _helper():
    path = Path(__file__).parent.parent / "tools" / "niah_sft.py"
    spec = importlib.util.spec_from_file_location("niah_sft_under_test", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module.load_compatible


def _model() -> DormouseModel:
    return DormouseModel(
        ModelConfig(
            layers=3,
            d_model=64,
            n_heads=4,
            n_kv_heads=2,
            head_dim=16,
            d_ffn=128,
            vocab=512,
            seq_len=32,
            embed_rank=16,
        )
    )


def test_a_wrong_embedding_shape_is_refused() -> None:
    model = _model()
    state = {k: v.clone() for k, v in model.state_dict().items()}
    state["embed.a"] = torch.zeros(5, 3)
    with pytest.raises(ValueError, match="not a per-block width change"):
        _helper()(model, state)


def test_a_block_shape_change_is_still_allowed() -> None:
    model = _model()
    state = {k: v.clone() for k, v in model.state_dict().items()}
    block = next(name for name in state if name.startswith("blocks.0."))
    state[block] = torch.zeros(3, 3)
    dropped = _helper()(model, state)
    assert block in dropped, dropped
