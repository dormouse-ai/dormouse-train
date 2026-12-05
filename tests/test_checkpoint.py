"""Checkpoint round trip: model, optimizer moments, step and config survive a save."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from dormouse_core.errors import LoudError

from dormouse_train.config import Config, DataConfig, ModelConfig, TrainConfig
from dormouse_train.model.model import DormouseModel
from dormouse_train.train.checkpoint import VERSION, load, save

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


def tiny_config(tmp_path: Path) -> Config:
    """A config whose paths exist, so `dataclasses.asdict` has real Paths to store."""
    train = tmp_path / "train.bin"
    train.write_bytes(b"\0" * 64)
    heldout = tmp_path / "heldout.bin"
    heldout.write_bytes(b"\0" * 64)
    return Config(
        model=SMALL,
        data=DataConfig(
            train=train,
            heldout=heldout,
            tokenizer=tmp_path / "tokenizer.json",
            dtype="uint16",
        ),
        train=TrainConfig(
            tokens=256,
            batch=2,
            lr=1e-3,
            warmup=0.0,
            schedule="wsd",
            seed=7,
            out=tmp_path / "run",
            eval_batches=1,
            eval_every=10,
            ckpt_every=10,
            grad_clip=1.0,
            bytes_per_token=4.0,
            grad_checkpoint=False,
        ),
    )


def test_round_trip_restores_weights_and_moments(tmp_path: Path) -> None:
    torch.manual_seed(0)
    model = DormouseModel(SMALL)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x = torch.randint(0, SMALL.vocab, (2, 8))
    y = torch.randint(0, SMALL.vocab, (2, 8))
    model.loss(x, y).backward()
    optimizer.step()

    path = save(
        tmp_path / "ckpt.pt",
        model=model,
        optimizer=optimizer,
        step=1,
        config=tiny_config(tmp_path),
    )
    checkpoint = load(path)

    assert checkpoint.version == VERSION
    assert checkpoint.step == 1
    assert checkpoint.config["model"]["layers"] == 1
    assert checkpoint.optimizer["state"], "AdamW moments must be in the file"

    restored = DormouseModel(SMALL)
    restored.load_state_dict(checkpoint.model)
    for name, param in model.named_parameters():
        assert torch.equal(param, dict(restored.named_parameters())[name]), name

    restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=1e-3)
    restored_optimizer.load_state_dict(checkpoint.optimizer)
    assert restored_optimizer.state_dict()["state"]


def test_a_failed_save_leaves_the_previous_checkpoint_readable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A crash mid-`torch.save` must not truncate the file the run resumes from."""
    torch.manual_seed(1)
    model = DormouseModel(SMALL)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    path = save(
        tmp_path / "ckpt.pt",
        model=model,
        optimizer=optimizer,
        step=3,
        config=tiny_config(tmp_path),
    )

    def broken(obj: object, target: object, *args: object, **kwargs: object) -> None:
        Path(str(target)).write_bytes(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr("dormouse_train.train.checkpoint.torch.save", broken)
    with pytest.raises(OSError, match="disk full"):
        save(
            path,
            model=model,
            optimizer=optimizer,
            step=4,
            config=tiny_config(tmp_path),
        )

    assert load(path).step == 3
    assert [p.name for p in tmp_path.glob("*.tmp")] == []


def test_missing_checkpoint_is_refused(tmp_path: Path) -> None:
    with pytest.raises(LoudError, match="no checkpoint at"):
        load(tmp_path / "absent.pt")


def test_an_unknown_version_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "ckpt.pt"
    torch.save({"version": VERSION + 1}, path)
    with pytest.raises(LoudError, match="this trainer reads"):
        load(path)


def test_a_checkpoint_loads_with_the_safe_loader(tmp_path: Path) -> None:
    """A shared checkpoint must not be able to run code; paths travel as strings."""
    import torch

    from dormouse_train.train.checkpoint import save

    model = DormouseModel(SMALL)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    path = save(
        tmp_path / "ckpt.pt", model=model, optimizer=optimizer, step=3, config=tiny_config(tmp_path)
    )
    payload = torch.load(path, map_location="cpu", weights_only=True)
    assert payload["step"] == 3
    assert all(not hasattr(value, "read_text") for value in payload["config"].values())


def test_realigning_restores_name_order(tmp_path) -> None:
    """A checkpoint written under a different construction order must be repaired by name."""
    import torch
    from torch import nn

    from dormouse_train.train.checkpoint import Checkpoint, realign_optimizer

    class Reordered(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.norm = nn.Linear(4, 4, bias=False)
            self.embed = nn.Embedding(8, 4)

    model = Reordered()
    # saved order: embed then norm; current order: norm then embed
    saved = {"embed.weight": torch.zeros(8, 4), "norm.weight": torch.zeros(4, 4)}
    ckpt = Checkpoint(
        version=2,
        step=1,
        config={},
        model=saved,
        param_names=["embed.weight", "norm.weight"],
        optimizer={
            "state": {0: {"exp_avg": torch.zeros(8, 4)}, 1: {"exp_avg": torch.zeros(4, 4)}},
            "param_groups": [{"params": [0, 1]}],
        },
    )
    model.norm.weight.data.zero_()
    moved = realign_optimizer(ckpt, model)
    assert moved == 2
    order = [name for name, _ in model.named_parameters()]
    assert order == ["norm.weight", "embed.weight"]
    assert tuple(ckpt.optimizer["state"][order.index("embed.weight")]["exp_avg"].shape) == (8, 4)
