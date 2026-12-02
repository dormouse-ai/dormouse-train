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
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import torch
from dormouse_core.errors import LoudError
from torch import nn

from ..config import Config

__all__ = ["FILENAME", "VERSION", "Checkpoint", "load", "save"]

#: Bump when the payload's meaning changes; old files are then refused.
VERSION = 1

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
        "config": dataclasses.asdict(config),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
    }
    torch.save(payload, target)
    return target


def load(path: str | Path) -> Checkpoint:
    """Read `ckpt.pt`, refusing a missing file or an unknown version."""
    source = Path(path)
    if not source.exists():
        raise LoudError(
            f"no checkpoint at {source}",
            "train first, or pass the path the run wrote",
        )
    raw = cast(dict[str, Any], torch.load(source, map_location="cpu", weights_only=False))
    version = raw.get("version")
    if version != VERSION:
        raise LoudError(
            f"checkpoint {source} has version {version!r}, this trainer reads {VERSION}",
            "retrain from scratch: the older payload's step and state layout differ",
        )
    return Checkpoint(
        version=cast(int, version),
        step=cast(int, raw["step"]),
        config=cast(dict[str, Any], raw["config"]),
        model=cast(dict[str, Any], raw["model"]),
        optimizer=cast(dict[str, Any], raw["optimizer"]),
    )
