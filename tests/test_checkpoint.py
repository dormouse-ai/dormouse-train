"""Checkpoint round trip: model, optimizer moments, step and config survive a save."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import torch
from dormouse_core.errors import LoudError

from dormouse_train.config import Config, DataConfig, ModelConfig, TrainConfig
from dormouse_train.model.model import DormouseModel
from dormouse_train.train.checkpoint import (
    VERSION,
    Checkpoint,
    load,
    realign_optimizer,
    save,
    warm_start,
)
from dormouse_train.train.gradclip import PerParamClip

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
            cuda_graph=False,
            pack_docs=1,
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


def test_an_empty_checkpoint_is_refused_by_name(tmp_path: Path) -> None:
    path = tmp_path / "empty.pt"
    path.write_bytes(b"")
    with pytest.raises(LoudError, match=rf"{path} is empty"):
        load(path)


def test_a_truncated_checkpoint_is_corruption_not_a_version_one_file(tmp_path: Path) -> None:
    model = DormouseModel(SMALL)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    path = save(
        tmp_path / "ckpt.pt", model=model, optimizer=optimizer, step=3, config=tiny_config(tmp_path)
    )
    size = path.stat().st_size
    with path.open("r+b") as handle:
        handle.truncate(int(size * 0.6))
    with pytest.raises(LoudError, match=rf"{path} is corrupt") as error:
        load(path)
    assert "version 1" not in str(error.value)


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


def test_the_gradient_clip_state_is_in_the_checkpoint(tmp_path: Path) -> None:
    """The decaying reference and the counters, not only the weights, must round trip."""
    torch.manual_seed(3)
    model = DormouseModel(SMALL)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    clip = PerParamClip(model.parameters(), multiple=2.0)
    parameter = next(model.parameters())
    parameter.grad = torch.full_like(parameter, 2.0)
    clip()
    parameter.grad = torch.full_like(parameter, 100.0)
    clip()
    assert int(clip.scaled) == 1

    path = save(
        tmp_path / "ckpt.pt",
        model=model,
        optimizer=optimizer,
        step=2,
        config=tiny_config(tmp_path),
        clip=clip.state(),
    )
    checkpoint = load(path)
    assert checkpoint.param_clip is not None

    restored = PerParamClip(model.parameters(), multiple=2.0)
    restored.load_state(checkpoint.param_clip)
    moved = [
        (before, after)
        for before, after in zip(clip.average, restored.average, strict=True)
        if before is not None
    ]
    assert moved, "the clipped parameter's reference did not travel"
    for before, after in moved:
        assert after is not None
        assert torch.equal(before, after)
    assert int(restored.scaled) == int(clip.scaled)


def test_realigning_restores_name_order(tmp_path) -> None:
    """A checkpoint written under a different construction order must be repaired by name."""
    import torch
    from torch import nn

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
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    moved = realign_optimizer(ckpt, model, optimizer)
    assert moved == 2
    order = [name for name, _ in model.named_parameters()]
    assert order == ["norm.weight", "embed.weight"]
    assert tuple(ckpt.optimizer["state"][order.index("embed.weight")]["exp_avg"].shape) == (8, 4)


def test_realigning_follows_the_optimizer_group_order(tmp_path: Path) -> None:
    """Swapped parameter groups must get their own moments, not their neighbours'."""
    torch.manual_seed(2)
    layered = replace(SMALL, layers=2)
    model = DormouseModel(layered)
    params = list(model.parameters())
    half = len(params) // 2
    optimizer = torch.optim.AdamW([{"params": params[:half]}, {"params": params[half:]}], lr=1e-3)
    for index, param in enumerate(params):
        param.grad = torch.full_like(param, float(index + 1))
    optimizer.step()
    before = {
        name: optimizer.state[param]["exp_avg"].clone() for name, param in model.named_parameters()
    }
    path = save(
        tmp_path / "ckpt.pt",
        model=model,
        optimizer=optimizer,
        step=1,
        config=replace(tiny_config(tmp_path), model=layered),
    )

    resumed = DormouseModel(layered)
    checkpoint = load(path)
    resumed.load_state_dict(checkpoint.model)
    resumed_params = list(resumed.parameters())
    resumed_optimizer = torch.optim.AdamW(
        [{"params": resumed_params[half:]}, {"params": resumed_params[:half]}], lr=1e-3
    )
    moved = realign_optimizer(checkpoint, resumed, resumed_optimizer)
    resumed_optimizer.load_state_dict(checkpoint.optimizer)

    wrong = [
        name
        for name, param in resumed.named_parameters()
        if not torch.equal(resumed_optimizer.state[param]["exp_avg"], before[name])
    ]
    assert wrong == [], f"{len(wrong)} of {len(before)} parameters got another's moment: {wrong}"
    assert moved == len(before)


def test_realigning_refuses_a_changed_name_set() -> None:
    """A checkpoint whose names no longer match must not resume with shifted moments."""
    from torch import nn

    class Pair(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.a = nn.Linear(2, 2, bias=False)
            self.b = nn.Linear(2, 2, bias=False)

    model = Pair()
    ckpt = Checkpoint(
        version=VERSION,
        step=1,
        config={},
        model={},
        param_names=["a.weight"],
        optimizer={
            "state": {0: {"exp_avg": torch.zeros(2, 2)}},
            "param_groups": [{"params": [0]}],
        },
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    with pytest.raises(LoudError, match="do not match"):
        realign_optimizer(ckpt, model, optimizer)


def test_resume_identity_covers_the_table_shape() -> None:
    """A vocabulary change must be refused before the weights are touched.

    A 32768 config resumed a 32773 checkpoint past the identity check and failed later
    inside a raw `load_state_dict`; two checkpoints differing only in the correction
    head's width were accepted and died at the head.
    """
    from dormouse_train.train.resume import _RESUME_KEYS

    for key in (("model", "vocab"), ("model", "format_rank"), ("model", "format_vocab")):
        assert key in _RESUME_KEYS, f"{key} is not part of the resume identity"


def test_a_vocabulary_mismatch_is_refused(tmp_path) -> None:
    import dataclasses

    from dormouse_train.config_load import load_config
    from dormouse_train.train.resume import _changed_config

    config = load_config("configs/train138m.toml")

    #: The checkpoint stores the config as nested dicts, so the test compares the same
    #: shape the identity check reads.
    saved = dataclasses.asdict(config)
    saved["model"] = dict(saved["model"])
    saved["model"]["vocab"] = 32773
    changed = _changed_config(saved, config)
    assert any("vocab" in name for name in changed), changed


FACTORED = replace(SMALL, embed_rank=4)


def test_warm_start_accepts_a_missing_format_head() -> None:
    """The base has no `head.*`; a zero `up` keeps the correction exact at step 0."""
    torch.manual_seed(0)
    base = DormouseModel(FACTORED)
    target = DormouseModel(replace(FACTORED, format_rank=8, format_vocab=72))
    warm_start(target, base.state_dict())
    assert torch.equal(target.embed.a, base.embed.a)
    assert torch.count_nonzero(target.head.up.weight) == 0


def test_warm_start_accepts_a_missing_keystore() -> None:
    """The base has no `keystore.*`; a fresh mechanism may be absent from the base."""
    torch.manual_seed(0)
    base = DormouseModel(FACTORED)
    target = DormouseModel(replace(FACTORED, keystore_bits=4))
    warm_start(target, base.state_dict())
    assert target.keystore is not None
    assert torch.equal(target.embed.a, base.embed.a)


def test_warm_start_refuses_an_unexpected_key() -> None:
    torch.manual_seed(0)
    model = DormouseModel(FACTORED)
    state = model.state_dict()
    state["mystery.weight"] = torch.zeros(1)
    with pytest.raises(LoudError, match="unexpected"):
        warm_start(model, state)


def test_warm_start_refuses_a_missing_table_factor() -> None:
    torch.manual_seed(0)
    model = DormouseModel(FACTORED)
    state = model.state_dict()
    state.pop("embed.a")
    with pytest.raises(LoudError, match="missing"):
        warm_start(model, state)
