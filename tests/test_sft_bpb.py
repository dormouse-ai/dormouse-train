"""SFT BPB divides assistant nats by assistant bytes, not by the stream's."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer

from dormouse_train.data.sft import SFTBin, render_chat
from tools.sft_encode import encode_chat

TOKENIZER = Path(__file__).resolve().parents[1] / "tokenizer32k.json"


def test_sft_bytes_per_token_comes_from_the_supervised_mask(tmp_path: Path) -> None:
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    text = render_chat(
        [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "hello " * 50},
            {"role": "assistant", "content": "Hi there."},
        ]
    )
    ids = np.asarray(encode_chat(tokenizer, text), dtype=np.uint16)
    path = tmp_path / "heldout.bin"
    ids.tofile(path)
    stream = SFTBin.from_tokenizer(path, TOKENIZER)
    seq_len = len(ids) - 1
    _, targets, mask = stream.eval_batch(0, 1, seq_len)
    supervised = targets[mask.bool()].numpy()
    manual = sum(len(tokenizer.decode([int(token)]).encode()) for token in supervised) / int(
        mask.sum()
    )
    assert stream.eval_bytes_per_token(batches=1, batch=1, seq_len=seq_len) == pytest.approx(manual)
    stream_bpt = len(text.encode()) / len(ids)
    assert stream.eval_bytes_per_token(batches=1, batch=1, seq_len=seq_len) != pytest.approx(
        stream_bpt, rel=0.1
    ), "the stream denominator includes the prompt and must not be reused"


def test_an_empty_supervised_mask_raises_instead_of_zero_bytes_per_token() -> None:
    """Zero supervised tokens has no bytes/token; 0.0 would become a BPB divisor."""

    class EmptyMask(SFTBin):
        def __init__(self) -> None:
            self._bin = SimpleNamespace(path=Path("empty.bin"))
            self._tokenizer = object()

        def eval_batch(self, index: int, batch_size: int, seq_len: int):
            zeros = torch.zeros(1, 2, dtype=torch.long)
            return zeros, zeros, zeros

    with pytest.raises(ValueError, match="supervised mask"):
        EmptyMask().eval_bytes_per_token(batches=1, batch=1, seq_len=2)
