"""The code identity a run must carry: the source tree stamped on its checkpoint.

A checkpoint holds the config but not the code. On 2026-12-10 the live tree was one
commit's `src/` on another commit's tree, with an untracked module and a compiled
extension whose mapped file was already `(deleted)`. The journal named the corpus and
nothing about the code, so the run could not be rebuilt from the repository. These
tests pin the checkpoint field, the load refusal and the CLI flag that accepts drift.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest
import torch
from dormouse_core.errors import LoudError
from dormouse_core.journal import Journal

from dormouse_train import cli
from dormouse_train.config import Config, DataConfig, ModelConfig, TrainConfig
from dormouse_train.model.model import DormouseModel
from dormouse_train.train.checkpoint import load, save
from dormouse_train.train.code_identity import tree_sha256

SMALL = ModelConfig(
    layers=1,
    d_model=16,
    n_heads=2,
    n_kv_heads=1,
    head_dim=8,
    d_ffn=32,
    vocab=64,
    seq_len=8,
)


def tiny_config(tmp_path: Path, model: ModelConfig = SMALL) -> Config:
    """A two-step CPU run whose data files exist, small enough for the suite."""
    data = tmp_path / "data"
    data.mkdir(exist_ok=True)
    train = data / "train.bin"
    (np.arange(4096, dtype=np.uint16) % model.vocab).tofile(train)
    heldout = data / "heldout.bin"
    (np.arange(1024, dtype=np.uint16) % model.vocab).tofile(heldout)
    return Config(
        model=model,
        data=DataConfig(
            train=train,
            heldout=heldout,
            tokenizer=data / "tokenizer.json",
            dtype="uint16",
        ),
        train=TrainConfig(
            tokens=2 * 2 * model.seq_len,
            batch=2,
            lr=1e-3,
            warmup=0.0,
            schedule="wsd",
            seed=7,
            out=tmp_path / "run",
            eval_batches=1,
            eval_every=1,
            ckpt_every=1,
            grad_clip=1.0,
            bytes_per_token=4.0,
            grad_checkpoint=False,
            cuda_graph=False,
            pack_docs=1,
        ),
    )


def test_a_checkpoint_carries_the_code_it_ran(tmp_path: Path) -> None:
    torch.manual_seed(0)
    model = DormouseModel(SMALL)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    code = {"tree_sha256": tree_sha256(), "head": "abc123", "dirty": True}
    path = save(
        tmp_path / "ckpt.pt",
        model=model,
        optimizer=optimizer,
        step=0,
        config=tiny_config(tmp_path),
        code=code,
    )

    checkpoint = load(path, allow_code_drift=True)
    assert checkpoint.code == code


def test_load_refuses_a_mismatched_tree_unless_allowed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    torch.manual_seed(1)
    model = DormouseModel(SMALL)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    saved = {
        "tree_sha256": "0" * 64,
        "head": "deadbeef",
        "dirty": False,
    }
    path = save(
        tmp_path / "ckpt.pt",
        model=model,
        optimizer=optimizer,
        step=0,
        config=tiny_config(tmp_path),
        code=saved,
    )

    #: A different tree is warned about, not fatal: this project edits its own engine
    #: between runs, so a fatal check would make every resume impossible. The strict
    #: arm is explicit, and it names both trees.
    with pytest.raises(LoudError, match="allow-code-drift") as error:
        load(path, allow_code_drift=False)
    assert "deadbeef" in str(error.value)
    assert "0" * 64 in str(error.value)

    checkpoint = load(path)
    named = capsys.readouterr().out
    assert "deadbeef" in named
    assert "0" * 64 in named
    assert checkpoint.code == saved


def test_cli_train_refuses_code_drift_without_the_flag_and_journals_it_with(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base = tiny_config(tmp_path)
    torch.manual_seed(0)
    model = DormouseModel(SMALL)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    saved = {"tree_sha256": "0" * 64, "head": "deadbeef", "dirty": False}
    init = save(
        tmp_path / "init.pt", model=model, optimizer=optimizer, step=0, config=base, code=saved
    )
    config = dataclasses.replace(base, train=dataclasses.replace(base.train, init_from=init))
    monkeypatch.setattr(cli, "load_config", lambda path: config)
    with pytest.raises(LoudError, match="allow-code-drift"):
        cli.main(["train", "--config", "unused.toml", "--device", "cpu", "--steps", "1"])

    allowed = dataclasses.replace(
        config, train=dataclasses.replace(config.train, out=tmp_path / "run2")
    )
    monkeypatch.setattr(cli, "load_config", lambda path: allowed)
    assert (
        cli.main(
            [
                "train",
                "--config",
                "unused.toml",
                "--device",
                "cpu",
                "--steps",
                "1",
                "--allow-code-drift",
            ]
        )
        == 0
    )
    records = Journal.open(allowed.train.out / "run.jsonl").records
    starts = [record for record in records if record["kind"] == "start"]
    assert starts and starts[0]["allow_code_drift"] is True
