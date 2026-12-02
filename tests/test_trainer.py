"""The loop on a tiny CPU model: step events, eval BPB, checkpoint, resume."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from dormouse_train.config import Config, DataConfig, ModelConfig, TrainConfig
from dormouse_train.train.checkpoint import load
from dormouse_train.train.trainer import Trainer

MODEL = ModelConfig(
    layers=2,
    d_model=32,
    n_heads=4,
    n_kv_heads=2,
    head_dim=8,
    d_ffn=64,
    vocab=256,
    seq_len=16,
)


def tiny_config(tmp_path: Path, *, name: str = "run", steps: int = 4) -> Config:
    """A four-step config over deterministic tokens written next to the run."""
    data = tmp_path / "data"
    data.mkdir(exist_ok=True)
    train = data / "train.bin"
    (np.arange(4096, dtype=np.uint16) % MODEL.vocab).tofile(train)
    heldout = data / "heldout.bin"
    (np.arange(1024, dtype=np.uint16) % MODEL.vocab).tofile(heldout)
    return Config(
        model=MODEL,
        data=DataConfig(
            train=train,
            heldout=heldout,
            tokenizer=data / "tokenizer.json",
            dtype="uint16",
        ),
        train=TrainConfig(
            tokens=steps * 2 * MODEL.seq_len,
            batch=2,
            lr=1e-3,
            warmup=0.0,
            schedule="wsd",
            seed=7,
            out=tmp_path / name,
            eval_batches=1,
            eval_every=1,
            ckpt_every=1,
            grad_clip=1.0,
            bytes_per_token=4.0,
            grad_checkpoint=True,
        ),
    )


def records(config: Config) -> list[dict[str, object]]:
    """Read the journal of one run."""
    path = config.train.out / "run.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def step_losses(config: Config) -> list[float]:
    """The loss of every `step` event, in order."""
    return [float(r["loss"]) for r in records(config) if r["kind"] == "step"]


def test_two_steps_write_journal_checkpoint_and_bpb(tmp_path: Path) -> None:
    config = tiny_config(tmp_path)
    Trainer(config, steps=2, device="cpu").run()

    assert load(config.train.out / "ckpt.pt").step == 2
    steps = [r for r in records(config) if r["kind"] == "step"]
    assert [r["step"] for r in steps] == [0, 1]
    for record in steps:
        assert float(record["step_s"]) >= 0.0
        assert float(record["tok_s"]) > 0.0
        assert int(record["tokens"]) == config.train.batch * MODEL.seq_len

    evals = [r for r in records(config) if r["kind"] == "eval"]
    assert evals and evals[-1]["step"] == 1
    assert 0.0 < float(evals[-1]["bpb"]) < 16.0


def test_resume_continues_the_same_trajectory(tmp_path: Path) -> None:
    full_config = tiny_config(tmp_path, name="full")
    split_config = tiny_config(tmp_path, name="split")

    Trainer(full_config, steps=4, device="cpu").run()
    Trainer(split_config, steps=2, device="cpu").run()
    resumed = Trainer(split_config, steps=4, device="cpu", resume=True)
    assert resumed.resume
    resumed.run()

    assert step_losses(split_config) == pytest.approx(step_losses(full_config), abs=1e-6)
    assert [r["step"] for r in records(split_config) if r["kind"] == "step"] == [0, 1, 2, 3]
    assert load(split_config.train.out / "ckpt.pt").step == 4
