"""Every SFT builder must encode role markers with `tools/sft_encode.py`."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from dormouse_train.data.sft import assistant_mask

ROOT = Path(__file__).resolve().parents[1]
TOKENIZER = ROOT / "tokenizer32k.json"


def _builder():
    path = ROOT / "tools" / "build_sft_mix.py"
    spec = importlib.util.spec_from_file_location("build_sft_mix", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_mix_builder_uses_the_marker_preserving_encoder() -> None:
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    text = "<|user|>hello<|end|><|assistant|>\nThe answer.<|end|>"
    assistant_ids = tokenizer.encode("<|assistant|>", add_special_tokens=False).ids
    end_ids = tokenizer.encode("<|end|>", add_special_tokens=False).ids
    raw = tokenizer.encode(text, add_special_tokens=False).ids
    assert not assistant_mask(
        np.asarray(raw, dtype=np.uint16), assistant_ids=assistant_ids, end_ids=end_ids
    ).any(), "the fixture must expose the raw-tokenizer boundary fusion"

    ids = _builder().encode_document(tokenizer, text)
    mask = assistant_mask(
        np.asarray(ids, dtype=np.uint16), assistant_ids=assistant_ids, end_ids=end_ids
    )
    assert int(mask.sum()) > 0, "the builder must keep the assistant turn visible"
