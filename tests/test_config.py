"""Config parsing and the refusals that run before the first step."""

from __future__ import annotations

from pathlib import Path

import pytest

from dormouse_train.config import load_config


def write_config(tmp_path: Path, *, seq_len: int = 128, vocab: int = 32768) -> Path:
    """Write a complete config whose data paths exist."""
    train = tmp_path / "train.bin"
    heldout = tmp_path / "heldout.bin"
    tokenizer = tmp_path / "tokenizer.json"
    train.write_bytes(b"\0" * 16)
    heldout.write_bytes(b"\0" * 16)
    tokenizer.write_text("{}", encoding="utf-8")
    config = tmp_path / "config.toml"
    config.write_text(
        f"""
[model]
layers = 2
d_model = 64
n_heads = 4
n_kv_heads = 2
head_dim = 16
d_ffn = 256
vocab = {vocab}
seq_len = {seq_len}

[data]
train = "{train}"
heldout = "{heldout}"
tokenizer = "{tokenizer}"
dtype = "uint16"

[train]
tokens = 1_000_000
batch = 2
lr = 1e-3
warmup = 0.01
schedule = "wsd"
seed = 7
out = "runs/test"
eval_batches = 4
eval_every = 500
ckpt_every = 500
grad_clip = 1.0
bytes_per_token = 4.5
grad_checkpoint = false
""",
        encoding="utf-8",
    )
    return config


def test_load_config_parses_every_field(tmp_path: Path) -> None:
    config = load_config(write_config(tmp_path))
    assert (config.model.layers, config.model.d_model) == (2, 64)
    assert (config.model.n_heads, config.model.n_kv_heads) == (4, 2)
    assert config.model.seq_len == 128
    assert config.model.vocab == 32768
    assert config.data.train.name == "train.bin"
    assert config.data.heldout.name == "heldout.bin"
    assert config.data.tokenizer.name == "tokenizer.json"
    assert config.data.dtype == "uint16"
    assert config.train.tokens == 1_000_000
    assert config.train.batch == 2
    assert config.train.lr == 1e-3
    assert config.train.schedule == "wsd"
    assert config.train.seed == 7
    assert config.train.out == Path("runs/test")
    assert config.train.eval_batches == 4
    assert config.train.eval_every == 500
    assert config.train.ckpt_every == 500
    assert config.train.grad_clip == 1.0
    assert config.train.bytes_per_token == 4.5
    assert config.train.grad_checkpoint is False


def test_seq_len_zero_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="seq_len must be > 0"):
        load_config(write_config(tmp_path, seq_len=0))


def test_wrong_vocab_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="vocab must be 32768"):
        load_config(write_config(tmp_path, vocab=32000))


def test_missing_data_path_is_refused(tmp_path: Path) -> None:
    config = write_config(tmp_path).read_text(encoding="utf-8")
    config = config.replace("train.bin", "absent.bin")
    path = tmp_path / "missing.toml"
    path.write_text(config, encoding="utf-8")
    with pytest.raises(ValueError, match=r"data\.train does not exist"):
        load_config(path)


def test_missing_file_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="config does not exist"):
        load_config(tmp_path / "absent.toml")
