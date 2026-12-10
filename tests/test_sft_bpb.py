"""SFT BPB divides assistant nats by assistant bytes, not by the stream's."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer

from dormouse_train.data.sft import SFTBin, render_chat, token_bytes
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
    manual = token_bytes(tokenizer, supervised) / int(mask.sum())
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


def test_the_per_token_bytes_equal_the_documents_bytes() -> None:
    """A byte-level token's length is its characters mapped back, not a decode round trip.

    `decode([token]).encode()` turns a token holding part of a multi-byte character into
    a replacement character and counts three bytes for it. Measured on a Japanese string
    that is 54 bytes against 24 real ones, so every BPB over such a document was low.
    """
    from tokenizers import Tokenizer

    from dormouse_train.data.sft import token_bytes

    path = Path(__file__).resolve().parents[1] / "tokenizer32k_special.json"
    tokenizer = Tokenizer.from_file(str(path))
    for text in ("hello", "привет мир", "日本語のテキスト", "café ☕", "a\x00b"):
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        assert token_bytes(tokenizer, ids) == len(text.encode()), text
        naive = sum(len(tokenizer.decode([int(i)]).encode()) for i in ids)
        assert naive >= token_bytes(tokenizer, ids), text


def test_sft_bytes_per_token_is_exact_on_split_non_ascii(tmp_path: Path) -> None:
    """The SFT denominator uses the tokens' real bytes, not a decode round trip.

    `decoder` on a token holding part of a multi-byte character yields U+FFFD (three
    bytes), so `eval_bytes_per_token` reported too many bytes for every non-ASCII
    document and BPB was deflated. The expected total below is the documented text's
    own UTF-8 bytes plus the stop marker's, counted without any per-token decode.
    """
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    content = "Привет, мир! €100 — café"  # 38 UTF-8 bytes; "€" splits across two ids
    text = render_chat([{"role": "assistant", "content": content}])
    ids = np.asarray(encode_chat(tokenizer, text), dtype=np.uint16)
    path = tmp_path / "heldout.bin"
    ids.tofile(path)
    stream = SFTBin.from_tokenizer(path, TOKENIZER)
    seq_len = len(ids) - 1
    _, targets, mask = stream.eval_batch(0, 1, seq_len)
    supervised = targets[mask.bool()].numpy()
    expected_total = len(content.encode()) + len(b"<|end|>")
    assert token_bytes(tokenizer, supervised) == expected_total
    assert stream.eval_bytes_per_token(batches=1, batch=1, seq_len=seq_len) == pytest.approx(
        expected_total / int(mask.sum())
    )
