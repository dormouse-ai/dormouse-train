"""Checkpoint round trip: model, optimizer moments, step and config survive a save."""

from __future__ import annotations

import fcntl
import json
import os
import subprocess
import sys
import time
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
    copy_atomic,
    load,
    realign_optimizer,
    save,
    truncate_journal,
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


def test_a_step_marker_that_disagrees_is_refused(tmp_path: Path) -> None:
    """`ckpt.step` at 59 beside weights at 999 is not one save, and neither is trusted.

    Two saves interleaved their renames and produced exactly that pair; a resume from
    it silently replayed 940 steps.
    """
    model = DormouseModel(SMALL)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    path = save(
        tmp_path / "ckpt.pt",
        model=model,
        optimizer=optimizer,
        step=999,
        config=tiny_config(tmp_path),
    )
    (tmp_path / "ckpt.step").write_text("59", encoding="utf-8")
    with pytest.raises(LoudError, match="step 999") as error:
        load(path)
    assert "says 59" in str(error.value)


def test_a_one_step_marker_difference_is_tolerated(tmp_path: Path) -> None:
    """The marker is written after the weights; a crash may leave it one step ahead."""
    model = DormouseModel(SMALL)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    path = save(
        tmp_path / "ckpt.pt",
        model=model,
        optimizer=optimizer,
        step=10,
        config=tiny_config(tmp_path),
    )
    (tmp_path / "ckpt.step").write_text("11", encoding="utf-8")
    assert load(path).step == 10


def test_truncate_keeps_a_record_appended_during_the_rewrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A concurrent append must survive: the old code rewrote the live file and lost it.

    The hook appends exactly between the read the old code did and its `os.replace`,
    which is the window the audit measured: 4000 written, 809 kept, 3191 lost.
    """
    from dormouse_train.train import checkpoint as module

    path = tmp_path / "run.jsonl"
    path.write_text(
        "".join(json.dumps({"kind": "step", "step": index}) + "\n" for index in range(10)),
        encoding="utf-8",
    )
    real = module.Journal
    done = {"value": False}

    class Racing:
        @classmethod
        def open(cls, target: str | Path) -> object:
            journal = real.open(target)
            if not done["value"]:
                done["value"] = True
                with Path(target).open("a", encoding="utf-8") as handle:
                    handle.write(
                        json.dumps({"kind": "step", "step": 5, "note": "concurrent"}) + "\n"
                    )
            return journal

    monkeypatch.setattr(module, "Journal", Racing)
    truncate_journal(path, 8)
    monkeypatch.undo()

    records = real.open(path).records
    assert sorted(int(record["step"]) for record in records) == [0, 1, 2, 3, 4, 5, 5, 6, 7]
    assert [record for record in records if record.get("note") == "concurrent"], (
        "the record appended during the rewrite was discarded"
    )


def test_truncate_keeps_every_byte_and_the_reader_drops_the_replayed_steps(
    tmp_path: Path,
) -> None:
    """Nothing is renamed or rewritten; the boundary is one record inside the file."""
    from dormouse_core.journal import Journal

    path = tmp_path / "run.jsonl"
    path.write_text(
        "".join(json.dumps({"kind": "step", "step": index}) + "\n" for index in range(10)),
        encoding="utf-8",
    )
    truncate_journal(path, 8)

    raw = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [record["step"] for record in raw[:-1]] == list(range(10)), (
        "truncation deleted records from disk"
    )
    assert raw[-1] == {"kind": "resume", "step": 8}
    assert [record["step"] for record in Journal.open(path).records] == list(range(8))


def test_a_crash_during_truncation_leaves_the_journal_readable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A kill between the two filesystem operations must not orphan the chain.

    The earlier design moved `run.jsonl` aside and created the head afterwards; a kill
    in that window left no journal at all (140 bytes orphaned in a segment) and the next
    resume started fresh. Here the only operation is an append, and a killed append
    leaves the records before it untouched.
    """
    from dormouse_core.journal import Journal

    from dormouse_train.train import checkpoint as module

    path = tmp_path / "run.jsonl"
    path.write_text(
        "".join(json.dumps({"kind": "step", "step": index}) + "\n" for index in range(10)),
        encoding="utf-8",
    )
    real_write = os.write

    def dying(fd: int, data: bytes) -> int:
        if data.startswith(b'{"kind": "resume"'):
            raise OSError("killed")
        return real_write(fd, data)

    monkeypatch.setattr(module.os, "write", dying)
    with pytest.raises(OSError, match="killed"):
        truncate_journal(path, 8)
    monkeypatch.undo()

    assert path.exists(), "the journal disappeared in the window"
    assert [record["step"] for record in Journal.open(path).records] == list(range(10)), (
        "the journal was orphaned or lost records"
    )


def test_the_checkpoint_copy_is_atomic(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A reader of `ckpt_stepN.pt` must see the old copy or the whole new one."""
    from dormouse_train.train import checkpoint as module

    source = tmp_path / "ckpt.pt"
    source.write_bytes(b"whole")
    destination = tmp_path / "ckpt_step1.pt"
    destination.write_bytes(b"old")

    def broken(origin: object, target: object, *args: object, **kwargs: object) -> None:
        Path(str(target)).write_bytes(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(module.shutil, "copy2", broken)
    with pytest.raises(OSError, match="disk full"):
        copy_atomic(source, destination)
    assert destination.read_bytes() == b"old"
    assert [item.name for item in tmp_path.iterdir() if "tmp" in item.name] == []


_RACER = """\
import sys, time
from pathlib import Path

go, done, target = (Path(item) for item in sys.argv[1:4])
while not go.exists():
    time.sleep(0.001)
with target.open("a", encoding="utf-8") as handle:
    handle.write('{"kind": "step", "step": 5, "note": "racer"}\\n')
done.write_text("x")
"""


def test_a_writer_that_opens_the_head_never_loses_or_corrupts_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The head must never be observable empty.

    Two processes: the writer appends a record the moment it can open the path, and the
    truncation appends its marker. Creating the head first and writing the marker into it
    afterwards let the writer land at offset 0 and the marker overwrite the record; the
    test forces exactly that interleaving. Appending the marker leaves the writer's
    record in place either way.
    """
    from dormouse_core.journal import Journal

    from dormouse_train.train import checkpoint as module

    path = tmp_path / "run.jsonl"
    path.write_text(
        "".join(json.dumps({"kind": "step", "step": index}) + "\n" for index in range(10)),
        encoding="utf-8",
    )
    go = tmp_path / "go"
    done = tmp_path / "done"
    script = tmp_path / "racer.py"
    script.write_text(_RACER, encoding="utf-8")
    child = subprocess.Popen([sys.executable, str(script), str(go), str(done), str(path)])
    real_write = os.write
    triggered = {"value": False}

    def coordinated(fd: int, data: bytes) -> int:
        if not triggered["value"] and data.startswith(b'{"kind": "resume"'):
            triggered["value"] = True
            go.write_text("x", encoding="utf-8")
            for _ in range(3000):
                if done.exists():
                    break
                time.sleep(0.001)
        return real_write(fd, data)

    monkeypatch.setattr(module.os, "write", coordinated)
    try:
        truncate_journal(path, 8)
    finally:
        child.wait(timeout=30)
    assert triggered["value"], "the test never reached the marker write"
    first = path.read_text(encoding="utf-8").splitlines()[0]
    assert json.loads(first) == {"kind": "step", "step": 0}, (
        "the head was replaced; the original first record is gone"
    )
    records = Journal.open(path).records
    assert sorted(
        int(record["step"]) for record in records if record.get("note") != "racer"
    ) == list(range(8))
    assert [int(record["step"]) for record in records if record.get("note") == "racer"] == [5], (
        "the record written while the head was being created was lost"
    )


def test_the_checkpoint_copy_is_written_under_the_save_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The copy must be made while the directory lock is held, or it can hold another save."""
    from dormouse_train.train import checkpoint as module

    seen: dict[str, bool] = {}
    real = module.copy_atomic

    def spy(source: str | Path, destination: str | Path) -> Path:
        handle = os.open(Path(destination).parent, os.O_RDONLY)
        try:
            with pytest.raises(BlockingIOError):
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            seen["locked"] = True
        finally:
            os.close(handle)
        return real(source, destination)

    monkeypatch.setattr(module, "copy_atomic", spy)
    model = DormouseModel(SMALL)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    destination = tmp_path / "ckpt_step3.pt"
    save(
        tmp_path / "ckpt.pt",
        model=model,
        optimizer=optimizer,
        step=3,
        config=tiny_config(tmp_path),
        copy_to=destination,
    )
    assert seen.get("locked"), "the copy ran outside the save's directory lock"
    assert load(destination).step == 3


def test_load_holds_the_directory_lock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A load must not read the weights between a save's two publishes."""
    from dormouse_train.train import checkpoint as module

    model = DormouseModel(SMALL)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    path = save(
        tmp_path / "ckpt.pt",
        model=model,
        optimizer=optimizer,
        step=3,
        config=tiny_config(tmp_path),
    )
    real_load = module.torch.load
    seen: dict[str, bool] = {}

    def spy(source: str | Path, *args: object, **kwargs: object) -> object:
        handle = os.open(Path(source).parent, os.O_RDONLY)
        try:
            with pytest.raises(BlockingIOError):
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            seen["locked"] = True
        finally:
            os.close(handle)
        return real_load(source, *args, **kwargs)

    monkeypatch.setattr(module.torch, "load", spy)
    assert load(path).step == 3
    assert seen.get("locked"), "load read the weights without the directory lock"


def test_a_failed_step_stamp_leaves_the_previous_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Weights are published before the marker; a marker failure must roll the pair back."""
    from dormouse_train.train import checkpoint as module

    model = DormouseModel(SMALL)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    path = save(
        tmp_path / "ckpt.pt",
        model=model,
        optimizer=optimizer,
        step=3,
        config=tiny_config(tmp_path),
    )
    real_replace = os.replace

    def failing(source: str | Path, destination: str | Path) -> None:
        if str(source).endswith(".ckpt.step.tmp"):
            raise OSError("disk full")
        real_replace(source, destination)

    monkeypatch.setattr(module.os, "replace", failing)
    with pytest.raises(OSError, match="disk full"):
        save(path, model=model, optimizer=optimizer, step=10, config=tiny_config(tmp_path))
    monkeypatch.undo()
    assert load(path).step == 3
    assert [item.name for item in tmp_path.iterdir() if item.name.endswith(".bak")] == []


def test_resume_identity_covers_the_table_shape() -> None:
    """A vocabulary change must be refused before the weights are touched.

    A 32768 config resumed a 32773 checkpoint past the identity check and failed later
    inside a raw `load_state_dict`; two checkpoints differing only in the correction
    head's width were accepted and died at the head.
    """
    from dormouse_train.train.resume import _RESUME_KEYS

    for key in (("model", "vocab"), ("model", "format_rank"), ("model", "format_vocab")):
        assert key in _RESUME_KEYS, f"{key} is not part of the resume identity"


FACTORED = replace(SMALL, embed_rank=4)


def test_warm_start_accepts_a_missing_format_head() -> None:
    """The base has no `head.*`; a zero `up` keeps the correction exact at step 0."""
    torch.manual_seed(0)
    base = DormouseModel(FACTORED)
    target = DormouseModel(replace(FACTORED, format_rank=8, format_vocab=72))
    warm_start(target, base.state_dict())
    assert torch.equal(target.embed.a, base.embed.a)
    assert torch.count_nonzero(target.head.up.weight) == 0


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


def test_warm_start_accepts_a_missing_keystore() -> None:
    """A base trained without a store warm-starts a keystore arm."""
    torch.manual_seed(0)
    base = DormouseModel(SMALL)
    target = DormouseModel(SMALL)
    target.prepare_keystore(2, SMALL.seq_len)
    warm_start(target, base.state_dict())


def test_a_stamp_from_the_running_tree_loads_strict(tmp_path: Path) -> None:
    from dormouse_train.train.code_identity import tree_sha256

    torch.manual_seed(0)
    model = DormouseModel(SMALL)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    path = save(
        tmp_path / "ckpt.pt",
        model=model,
        optimizer=optimizer,
        step=1,
        config=tiny_config(tmp_path),
        code={"tree_sha256": tree_sha256(), "head": "x", "dirty": False},
    )
    assert load(path, allow_code_drift=False).step == 1


def test_drift_after_a_tracked_file_changes_refuses_strict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Replica matrix: mutate a tracked file, strict load refuses, allowed passes."""
    from dormouse_train.train import checkpoint as checkpoint_module
    from dormouse_train.train.code_identity import tree_sha256

    replica = tmp_path / "replica"
    replica.mkdir()
    tracked = replica / "module.py"
    tracked.write_text("X = 1\n", encoding="utf-8")
    for argv in (
        ["init", "-q"],
        ["add", "module.py"],
        ["-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "init"],
    ):
        subprocess.run(["git", *argv], cwd=replica, check=True, capture_output=True)

    torch.manual_seed(0)
    model = DormouseModel(SMALL)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    path = save(
        tmp_path / "ckpt.pt",
        model=model,
        optimizer=optimizer,
        step=1,
        config=tiny_config(tmp_path),
        code={"tree_sha256": tree_sha256(replica), "head": "x", "dirty": False},
    )
    monkeypatch.setattr(checkpoint_module, "tree_sha256", lambda: tree_sha256(replica))
    assert load(path, allow_code_drift=False).step == 1

    tracked.write_text("X = 2\n", encoding="utf-8")
    with pytest.raises(LoudError, match="allow-code-drift"):
        load(path, allow_code_drift=False)
    assert load(path, allow_code_drift=True).step == 1


def test_an_old_checkpoint_without_optional_keys_loads_strict(tmp_path: Path) -> None:
    """Old-format compat: no code/rng/clip/structure keys still loads, code is None."""
    torch.manual_seed(0)
    model = DormouseModel(SMALL)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    config = tiny_config(tmp_path)
    path = save(
        tmp_path / "ckpt.pt",
        model=model,
        optimizer=optimizer,
        step=1,
        config=config,
        code={"tree_sha256": "0" * 64, "head": "x", "dirty": False},
        rng={"torch": torch.get_rng_state()},
    )
    raw = torch.load(path, map_location="cpu", weights_only=True)
    for key in ("code", "rng", "param_clip", "structure", "model_average"):
        raw.pop(key, None)
    old = tmp_path / "old" / "ckpt.pt"
    old.parent.mkdir()
    torch.save(raw, old)

    checkpoint = load(old, allow_code_drift=False)
    assert checkpoint.step == 1
    assert checkpoint.code is None
    assert checkpoint.rng is None
