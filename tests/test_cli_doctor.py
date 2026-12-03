"""`dorm doctor` must print every data violation and exit non-zero on any."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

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


def stream(path: Path, *, eos_every: int | None = 100, manifest_tokens: int | None = None) -> Path:
    """Write a 10k-token stream plus its manifest."""
    ids = np.full(10_000, 7, dtype=np.uint16)
    if eos_every is not None:
        ids[::eos_every] = 4
    ids.tofile(path)
    manifest = {
        "tokens": ids.size if manifest_tokens is None else manifest_tokens,
        "dtype": "uint16",
        "bytes_per_token": 4.0,
        "tokenizer_sha": "abc123",
        "source_share": {"all": 1.0},
    }
    path.with_suffix(path.suffix + ".json").write_text(json.dumps(manifest))
    return path


def write_config(tmp_path: Path, train: Path, heldout: Path) -> Path:
    tokenizer = tmp_path / "tokenizer.json"
    tokenizer.write_text("{}")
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
    train = stream(tmp_path / "train.bin")
    heldout = stream(tmp_path / "heldout.bin")
    code = cli.main(["doctor", "--config", str(write_config(tmp_path, train, heldout))])
    printed = capsys.readouterr().out
    assert code == 0, printed
    assert "manifest ok" in printed
    assert "eos ok" in printed


def test_a_bad_manifest_exits_one(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    train = stream(tmp_path / "train.bin", manifest_tokens=9_000)
    heldout = stream(tmp_path / "heldout.bin")
    code = cli.main(["doctor", "--config", str(write_config(tmp_path, train, heldout))])
    printed = capsys.readouterr().out
    assert code == 1, printed
    assert "tokens" in printed


def test_a_stream_without_eos_exits_one(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    train = stream(tmp_path / "train.bin")
    heldout = stream(tmp_path / "heldout.bin", eos_every=None)
    code = cli.main(["doctor", "--config", str(write_config(tmp_path, train, heldout))])
    printed = capsys.readouterr().out
    assert code == 1, printed
    assert "eos" in printed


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
    stream = tmp_path / "heldout.bin"
    (np.arange(1000, dtype=np.uint16)).tofile(stream)
    stream.with_suffix(".bin.json").write_text('{"tokens": 1000000, "bytes_per_token": 4.0}')
    monkeypatch.setattr(cli, "load_config", cli.load_config)
    config = cli.load_config(Path("configs/train_100m_sft_v2.toml"))
    object.__setattr__(config.data, "heldout", stream)
    code = cli._doctor(config)
    printed = capsys.readouterr().out
    assert code == 1, printed
    assert "tokens" in printed
