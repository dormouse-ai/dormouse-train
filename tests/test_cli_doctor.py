"""`dorm doctor` must print every data violation and exit non-zero on any."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

from dormouse_train import cli

CONFIG = """
[model]
layers = 2
d_model = 64
n_heads = 2
n_kv_heads = 1
head_dim = 32
d_ffn = 128
vocab = 32768
seq_len = 64

[data]
train = "{train}"
heldout = "{heldout}"
tokenizer = "{tokenizer}"
dtype = "uint16"

[train]
tokens = 1000
batch = 1
lr = 1e-3
warmup = 0.0
schedule = "constant"
seed = 1
out = "{out}"
eval_batches = 1
eval_every = 1
ckpt_every = 1
grad_clip = 1.0
bytes_per_token = 4.0
grad_checkpoint = false
"""


def wordlevel(path: Path) -> Path:
    """A real tokenizer whose ids decode to known text."""
    tokenizer = Tokenizer(
        WordLevel(
            {"[UNK]": 0, "a": 1, "bb": 2, "ccc": 3, "<|end|>": 4, "x": 5},
            unk_token="[UNK]",
        )
    )
    path.write_text(tokenizer.to_str())
    return path


def stream(
    path: Path,
    tokenizer: Path,
    *,
    eos_every: int | None = 100,
    manifest_tokens: int | None = None,
    bytes_per_token: float | None = None,
) -> Path:
    """Write a 10k-token stream plus its manifest."""
    ids = np.full(10_000, 5, dtype=np.uint16)
    if eos_every is not None:
        ids[::eos_every] = 4
    ids.tofile(path)
    loaded = Tokenizer.from_file(str(tokenizer))
    measured = len(loaded.decode(ids.tolist(), skip_special_tokens=False).encode()) / ids.size
    manifest = {
        "tokens": ids.size if manifest_tokens is None else manifest_tokens,
        "dtype": "uint16",
        "bytes_per_token": measured if bytes_per_token is None else bytes_per_token,
        "tokenizer_sha": hashlib.sha256(tokenizer.read_bytes()).hexdigest(),
        "source_share": {"all": 1.0},
    }
    path.with_suffix(path.suffix + ".json").write_text(json.dumps(manifest))
    return path


def write_config(tmp_path: Path, train: Path, heldout: Path, tokenizer: Path) -> Path:
    config = tmp_path / "train.toml"
    config.write_text(
        CONFIG.format(
            train=train,
            heldout=heldout,
            tokenizer=tokenizer,
            out=tmp_path / "run",
        )
    )
    return config


def test_a_clean_stream_exits_zero(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    tokenizer = wordlevel(tmp_path / "tokenizer.json")
    train = stream(tmp_path / "train.bin", tokenizer)
    heldout = stream(tmp_path / "heldout.bin", tokenizer)
    code = cli.main(["doctor", "--config", str(write_config(tmp_path, train, heldout, tokenizer))])
    printed = capsys.readouterr().out
    assert code == 0, printed
    assert "manifest ok" in printed
    assert "eos ok" in printed


def test_a_bad_manifest_exits_one(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    tokenizer = wordlevel(tmp_path / "tokenizer.json")
    train = stream(tmp_path / "train.bin", tokenizer, manifest_tokens=9_000)
    heldout = stream(tmp_path / "heldout.bin", tokenizer)
    code = cli.main(["doctor", "--config", str(write_config(tmp_path, train, heldout, tokenizer))])
    printed = capsys.readouterr().out
    assert code == 1, printed
    assert "tokens" in printed


def test_a_stream_without_eos_exits_one(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    tokenizer = wordlevel(tmp_path / "tokenizer.json")
    train = stream(tmp_path / "train.bin", tokenizer)
    heldout = stream(tmp_path / "heldout.bin", tokenizer, eos_every=None)
    code = cli.main(["doctor", "--config", str(write_config(tmp_path, train, heldout, tokenizer))])
    printed = capsys.readouterr().out
    assert code == 1, printed
    assert "eos" in printed


def test_a_wrong_bytes_per_token_exits_one(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The merged corpus shipped 2.821304 where its stream measures 3.881055."""
    tokenizer = wordlevel(tmp_path / "tokenizer.json")
    train = stream(tmp_path / "train.bin", tokenizer, bytes_per_token=1.0)
    heldout = stream(tmp_path / "heldout.bin", tokenizer)
    code = cli.main(["doctor", "--config", str(write_config(tmp_path, train, heldout, tokenizer))])
    printed = capsys.readouterr().out
    assert code == 1, printed
    assert "bytes_per_token" in printed


def test_a_drifting_tokenizer_exits_one(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A bin built with the special markers must not be read by the base vocabulary."""
    built_with = wordlevel(tmp_path / "built.json")
    config_uses = tmp_path / "config.json"
    config_uses.write_text(built_with.read_text().replace('"version"', '"version" '))
    train = stream(tmp_path / "train.bin", built_with)
    heldout = stream(tmp_path / "heldout.bin", built_with)
    code = cli.main(
        ["doctor", "--config", str(write_config(tmp_path, train, heldout, config_uses))]
    )
    printed = capsys.readouterr().out
    assert code == 1, printed
    assert "tokenizer_sha" in printed


def test_the_real_100m_config_is_known_bad(
    corpus: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = cli.main(["doctor", "--config", "configs/train_100m_gqa.toml"])
    printed = capsys.readouterr().out
    assert code == 1, printed
    assert "eos" in printed


def test_the_old_sft_corpus_is_known_bad(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A manifest that claims more tokens than the file holds must fail the doctor.

    The v2 corpus was rebuilt with a correct held-out manifest, so the fixture writes the
    old shape: 100M claimed for a 1M-token file.
    """
    tokenizer = wordlevel(tmp_path / "tokenizer.json")
    stream_path = tmp_path / "heldout.bin"
    (np.arange(1000, dtype=np.uint16)).tofile(stream_path)
    stream_path.with_suffix(".bin.json").write_text('{"tokens": 1000000, "bytes_per_token": 4.0}')
    monkeypatch.setattr(cli, "load_config", cli.load_config)
    config = cli.load_config(Path("configs/train_100m_sft_v2.toml"))
    object.__setattr__(config.data, "heldout", stream_path)
    object.__setattr__(config.data, "tokenizer", tokenizer)
    code = cli._doctor(config)
    printed = capsys.readouterr().out
    assert code == 1, printed
    assert "tokens" in printed
