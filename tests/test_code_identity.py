"""The code identity a run must carry: the source tree, the imports, the config hash.

A checkpoint holds the config but not the code. On 2026-12-10 the live tree was one
commit's `src/` on another commit's tree, with an untracked module and a compiled
extension whose mapped file was already `(deleted)`. The journal named the corpus and
nothing about the code, so the run could not be rebuilt from the repository. These
tests pin the record, the checkpoint field, the load refusal and the row clamp that a
resume recomputed from the resumed weights.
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
from dormouse_train.optim import rowlr
from dormouse_train.optim.eightbit import AdamW8Bit
from dormouse_train.train.checkpoint import load, save
from dormouse_train.train.code_identity import tree_sha256
from dormouse_train.train.trainer import Trainer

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

#: A table with the grown rows `rowlr.configure` expects. Only the shape matters.
GROWN = dataclasses.replace(SMALL, vocab=rowlr.GROWN_VOCAB + 5, embed_rank=2)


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


def test_a_run_writes_code_identity_as_the_second_record(tmp_path: Path) -> None:
    config = tiny_config(tmp_path)
    Trainer(config, steps=2, device="cpu").run()

    records = Journal.open(config.train.out / "run.jsonl").records
    assert [record["kind"] for record in records[:2]] == ["start", "code_identity"]
    record = records[1]
    assert len(record["tree"]["sha256"]) == 64
    assert record["git"]["head"]
    for name in ("dormouse_train", "dormouse_core", "dormouse_kernels"):
        assert Path(record["imports"][name]).is_dir(), name
    assert len(record["config"]["canonical_sha256"]) == 64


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


def test_row_cap_survives_save_and_a_changed_median_refuses(tmp_path: Path) -> None:
    torch.manual_seed(2)
    config = tiny_config(tmp_path, GROWN)
    model = DormouseModel(GROWN)
    optimizer = AdamW8Bit(model.parameters(), lr=1e-3, mode="loop")
    rowlr.configure(optimizer, model, 1e-5)
    cap = optimizer.row_cap
    median = optimizer.row_median
    assert cap == pytest.approx(median)

    path = save(
        tmp_path / "ckpt.pt",
        model=model,
        optimizer=optimizer,
        step=0,
        config=config,
    )
    checkpoint = load(path, allow_code_drift=True)
    assert checkpoint.optimizer["row"] == pytest.approx(
        {"row_from": rowlr.GROWN_VOCAB, "row_cap": cap, "row_median": median}
    ) or checkpoint.optimizer["row"] == {
        "row_from": rowlr.GROWN_VOCAB,
        "row_cap": cap,
        "row_median": median,
    }

    #: The resumed weights moved the trained rows' median by more than 1%.
    with torch.no_grad():
        model.embed.a[: rowlr.GROWN_VOCAB].mul_(2.0)
    resumed = AdamW8Bit(model.parameters(), lr=1e-3, mode="loop")
    rowlr.configure(resumed, model, 1e-5)
    resumed.load_state_dict(checkpoint.optimizer)
    assert resumed.row_cap == pytest.approx(cap)

    with pytest.raises(LoudError, match="row cap") as error:
        rowlr.restore(resumed, model)
    assert "saved" in str(error.value)

    report = rowlr.restore(resumed, model, allow_drift=True)
    assert report is not None and report["accepted"] is True
    assert resumed.row_cap == pytest.approx(cap)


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
