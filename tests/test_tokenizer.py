"""Tokenizer load and round trip on the JSON format the data was built with."""

from __future__ import annotations

from pathlib import Path

import pytest
from tokenizers import Tokenizer as HFTokenizer
from tokenizers import decoders, models, pre_tokenizers, trainers

from dormouse_train.data.tokenizer import Tokenizer

SAMPLE = "hello world, привет мир 12345. The quick brown fox jumps over the lazy dog. "


def write_tokenizer(tmp_path: Path) -> Path:
    """Train a small byte-level BPE and save it as the same JSON format."""
    inner = HFTokenizer(models.BPE())
    inner.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    inner.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=400, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()
    )
    inner.train_from_iterator([SAMPLE * 100], trainer)
    path = tmp_path / "tokenizer.json"
    path.write_text(inner.to_str(), encoding="utf-8")
    return path


def test_round_trip_of_about_200_tokens(tmp_path: Path) -> None:
    tokenizer = Tokenizer.from_json(write_tokenizer(tmp_path))
    text = (SAMPLE * 30).strip()
    ids = tokenizer.encode(text)
    assert len(ids) >= 200
    assert tokenizer.decode(ids) == text


def test_missing_tokenizer_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no tokenizer"):
        Tokenizer.from_json(tmp_path / "absent.json")
