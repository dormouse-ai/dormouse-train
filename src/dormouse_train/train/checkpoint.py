"""One checkpoint file: version, step, config and both state dicts.

`ckpt.pt` is a single artifact because a model without its optimizer state resumes as
a different run: AdamW's moments are part of the trajectory, not a cache. The `step`
is the number of completed optimizer steps, so resuming continues at `step` and asks
`TokenBin` for the same windows the interrupted run would have seen.

The version is checked on load. A checkpoint written before the schema changed is
refused by name instead of being half-restored.
"""

from __future__ import annotations

import dataclasses
import json
import os
import pickle
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import torch
from dormouse_core.errors import LoudError
from dormouse_core.journal import Journal
from torch import nn

from ..config import Config

__all__ = ["FILENAME", "VERSION", "Checkpoint", "load", "save", "truncate_journal"]

#: Bump when the payload's meaning changes; old files are then refused.
#: 2: the config travels as plain data so `weights_only=True` can read the file.
VERSION = 2

#: The file name inside the run's output directory.
FILENAME = "ckpt.pt"


@dataclass(frozen=True)
class Checkpoint:
    """A loaded checkpoint, already mapped to CPU."""

    version: int
    step: int
    config: dict[str, Any]
    model: dict[str, Any]
    optimizer: dict[str, Any]


def save(
    path: str | Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    step: int,
    config: Config,
) -> Path:
    """Write `ckpt.pt`, creating its directory; return the path written."""
    target = Path(path)
    if step < 0:
        raise LoudError(f"step={step} is negative", "count completed optimizer steps")
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": VERSION,
        "step": step,
        "config": _plain(dataclasses.asdict(config)),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
    }
    # Write beside the target, then rename: a crash mid-write leaves the previous
    # checkpoint whole instead of a truncated file the run cannot resume from.
    handle, name = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")
    os.close(handle)
    temporary = Path(name)
    try:
        torch.save(payload, temporary)
        #: A health check must not load 900 MB of weights to learn the step, so the step
        #: is stamped beside the checkpoint. Both files are written beside their target
        #: and renamed, so a crash cannot leave a step newer than its checkpoint.
        stamp = target.parent / "ckpt.step"
        stamp_tmp = target.parent / f".{stamp.name}.tmp"
        stamp_tmp.write_text(str(step), encoding="utf-8")
        os.replace(temporary, target)
        os.replace(stamp_tmp, stamp)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return target


def truncate_journal(path: str | Path, step: int) -> None:
    """Drop journal events at or after `step` so a resume does not repeat them.

    A crash can journal step N after its checkpoint is written; resuming from the
    checkpoint then re-runs N and would append it a second time.
    """
    target = Path(path)
    if not target.exists():
        return
    keep = [record for record in Journal.open(target).records if not _at_or_after(record, step)]
    text = "".join(json.dumps(record, sort_keys=True) + "\n" for record in keep)
    handle, name = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")
    os.close(handle)
    temporary = Path(name)
    try:
        temporary.write_text(text, encoding="utf-8")
        os.replace(temporary, target)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _at_or_after(record: dict[str, Any], step: int) -> bool:
    """True when the event belongs to a step the resumed run will write again."""
    recorded = record.get("step")
    return isinstance(recorded, int) and recorded >= step


def _plain(value: Any) -> Any:
    """Recursively turn a config into tensors, primitives and containers only.

    `weights_only=True` refuses anything else, and a `Path` in the payload is enough to
    make a checkpoint unreadable by the safe loader. Paths travel as strings.
    """
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def load(path: str | Path) -> Checkpoint:
    """Read `ckpt.pt`, refusing a missing file or an unknown version."""
    source = Path(path)
    if not source.exists():
        raise LoudError(
            f"no checkpoint at {source}",
            "train first, or pass the path the run wrote",
        )
    #: `weights_only=True` refuses pickled classes, so a shared checkpoint cannot execute
    #: code on load; the payload holds only tensors and primitives. A version-1 file
    #: stores `Path` objects and fails here, which is reported as a migration, not as a
    #: pickle traceback.
    try:
        raw = cast(dict[str, Any], torch.load(source, map_location="cpu", weights_only=True))
    except (pickle.UnpicklingError, RuntimeError) as exc:
        raise LoudError(
            f"checkpoint {source} stores python objects (version 1 payload)",
            "convert it with tools/migrate_checkpoint.py, or retrain: the safe loader "
            "refuses pickled classes on purpose",
        ) from exc
    version = raw.get("version")
    if version != VERSION:
        raise LoudError(
            f"checkpoint {source} has version {version!r}, this trainer reads {VERSION}",
            "run tools/migrate_checkpoint.py on it: the optimizer state is compatible, "
            "the payload layout is not",
        )
    return Checkpoint(
        version=cast(int, version),
        step=cast(int, raw["step"]),
        config=cast(dict[str, Any], raw["config"]),
        model=cast(dict[str, Any], raw["model"]),
        optimizer=cast(dict[str, Any], raw["optimizer"]),
    )


def _optimizer_order(names: list[str], dims: dict[str, int]) -> list[str]:
    """The order AdamW sees: decayed matrices first, then tables, gains and biases."""
    decayed = {
        n
        for n in names
        if dims[n] == 2 and not n.endswith("embed.weight") and not n.endswith("bias")
    }
    return [n for n in names if n in decayed] + [n for n in names if n not in decayed]


def realign_optimizer(ckpt: Checkpoint, model: nn.Module) -> int:
    """Reindex the saved optimizer state by parameter *name*.

    The state is indexed by the optimizer's position, and `ckpt.model` also carries
    buffers, so neither the state_dict order nor the raw index can be trusted after a
    change in construction order. Match by name over the parameters the model still has:
    anything else is a buffer and never had a moment. Returns how many slots moved.
    """
    current_dims = {name: int(param.dim()) for name, param in model.named_parameters()}
    current = _optimizer_order(list(current_dims), current_dims)
    saved_dims = {
        name: int(tensor.dim()) for name, tensor in ckpt.model.items() if name in current_dims
    }
    saved = _optimizer_order(list(saved_dims), saved_dims)
    if saved == current:
        return 0
    position = {name: index for index, name in enumerate(current)}
    mapping = {old: position[name] for old, name in enumerate(saved) if name in position}
    moved = sum(1 for old, new in mapping.items() if old != new)
    state = ckpt.optimizer.get("state", {})
    if state:
        ckpt.optimizer["state"] = {mapping.get(int(k), int(k)): v for k, v in state.items()}
    for group in ckpt.optimizer.get("param_groups", []):
        group["params"] = [mapping.get(int(i), int(i)) for i in group.get("params", [])]
    return moved
