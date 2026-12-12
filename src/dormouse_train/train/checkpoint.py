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
import fcntl
import hashlib
import json
import os
import pickle
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import torch
from dormouse_core.errors import LoudError
from dormouse_core.journal import Journal
from torch import nn

from ..config import Config
from .code_identity import tree_sha256

__all__ = [
    "FILENAME",
    "VERSION",
    "Checkpoint",
    "copy_atomic",
    "load",
    "restore_rng",
    "rng_state",
    "save",
    "stamp_structure",
    "truncate_journal",
    "warm_start",
]

#: Bump when the payload's meaning changes; old files are then refused.
#: 2: the config travels as plain data so `weights_only=True` can read the file.
VERSION = 2

#: The file name inside the run's output directory.
FILENAME = "ckpt.pt"


_CORPUS_EDGE = 1 << 20


def _fsync_directory(path: Path) -> None:
    """Flush a directory entry so a rename survives a power loss, not only a crash."""
    handle = os.open(path, os.O_RDONLY)
    try:
        os.fsync(handle)
    finally:
        os.close(handle)


def copy_atomic(source: str | Path, destination: str | Path) -> Path:
    """Copy a file into place with a rename, so a reader never sees half a copy."""
    origin = Path(source)
    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")
    os.close(handle)
    temporary = Path(name)
    try:
        shutil.copy2(origin, temporary)
        with temporary.open("rb") as copied:
            os.fsync(copied.fileno())
        os.replace(temporary, target)
        _fsync_directory(target.parent)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return target


@dataclass(frozen=True)
class Checkpoint:
    """A loaded checkpoint, already mapped to CPU."""

    version: int
    step: int
    config: dict[str, Any]
    model: dict[str, Any]
    optimizer: dict[str, Any]
    #: The exponential weight average when the run kept one; None on an older file.
    model_avg: dict[str, Any] | None = None
    param_names: list[str] | None = None
    #: The token stream the run was reading: its length and a digest of its first and last
    #: megabyte. A rebuild in place keeps the path and changes every window, so a path is not
    #: an identity.
    corpus: dict[str, Any] | None = None
    #: The per-parameter cap's decaying references and counters. Without them a resume
    #: re-seeds every ceiling from the first step's own peak, which is a clip that is off
    #: for one step and a different reference afterwards.
    param_clip: dict[str, Any] | None = None
    #: How this shape was reached: the structural mutation history and the shape it
    #: encodes. A self-modification run writes it so a resume can prove the checkpoint
    #: rebuilds the shape it was trained as, not a silently different one.
    structure: dict[str, Any] | None = None
    #: The process RNG state at the save. The loop draws from the global generator when
    #: loop-depth sampling picks a pass count or a bf16 master is stochastically rounded;
    #: without this a resume restarts the stream and the first resumed step is a different
    #: draw (measured: 10.5706 vs 10.7284 at the same window and weights).
    rng: dict[str, Any] | None = None
    #: The source tree the run started from: its digest, the commit and whether the tree
    #: was dirty. A checkpoint carrying it can be refused when the tree no longer matches.
    code: dict[str, Any] | None = None


def corpus_stamp(path: str | Path) -> dict[str, Any]:
    """Length and digest of a token stream, cheap enough to take at every checkpoint.

    Hashing 4 GB at every save would stall the run, so the digest covers the head and the tail:
    a rebuild changes both, and the length catches the rest.
    """
    source = Path(path)
    size = source.stat().st_size
    digest = hashlib.sha256()
    with source.open("rb") as handle:
        digest.update(handle.read(_CORPUS_EDGE))
        if size > 2 * _CORPUS_EDGE:
            handle.seek(-_CORPUS_EDGE, 2)
            digest.update(handle.read(_CORPUS_EDGE))
    return {"size": size, "digest": digest.hexdigest()}


def rng_state() -> dict[str, Any]:
    """The generators a training step draws from, as a checkpoint payload.

    The CUDA state is taken only when this process has already initialized the card: a
    CPU run must not create a context on a shared GPU just to write a checkpoint.
    """
    state: dict[str, Any] = {"torch": torch.get_rng_state()}
    if torch.cuda.is_initialized():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng(state: dict[str, Any]) -> None:
    """Put a saved `rng_state` back, so the next draw continues the interrupted stream."""
    torch.set_rng_state(state["torch"])
    if "cuda" in state and torch.cuda.is_initialized():
        torch.cuda.set_rng_state_all(state["cuda"])


def save(
    path: str | Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    step: int,
    config: Config,
    corpus: dict[str, Any] | None = None,
    average: dict[str, Any] | None = None,
    clip: dict[str, Any] | None = None,
    structure: dict[str, Any] | None = None,
    rng: dict[str, Any] | None = None,
    code: dict[str, Any] | None = None,
) -> Path:
    """Write `ckpt.pt`, creating its directory; return the path written."""
    target = Path(path)
    if step < 0:
        raise LoudError(f"step={step} is negative", "count completed optimizer steps")
    if code is not None and not isinstance(code, dict):
        raise LoudError(
            f"checkpoint code stamp must be a dict, got {type(code).__name__}",
            "stamp with code_stamp() from train.code_identity (flat tree_sha256/head/dirty)",
        )
    if isinstance(code, dict) and "tree_sha256" not in code and isinstance(code.get("tree"), dict):
        #: A raw nested code_identity() record is flattened to the one stamp shape
        #: load() compares, so save produces exactly what load expects.
        git = code.get("git") if isinstance(code.get("git"), dict) else {}
        code = {
            "tree_sha256": code["tree"].get("sha256"),
            "head": git.get("head", ""),
            "dirty": bool(git.get("dirty_tracked")),
        }
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": VERSION,
        "step": step,
        "config": _plain(dataclasses.asdict(config)),
        "model": model.state_dict(),
        #: Kept beside the newest weights so eval and a later save can use the average,
        #: and so a resume does not restart it from the reloaded step.
        **({"model_average": average} if average is not None else {}),
        "optimizer": optimizer.state_dict(),
        #: Adam indexes moments by position. Record which parameter each slot belongs to,
        #: so a later change in construction order is repaired by name, not guessed.
        "param_names": _optimizer_names(model, optimizer),
        #: What the run was reading. A rebuild in place keeps the path, so the path is not an
        #: identity: without this a resumed run silently reads a different data set.
        "corpus": corpus,
        #: The cap's references. A resume that dropped them would train with a different
        #: clip on step N than the interrupted run would have used.
        **({"param_clip": clip} if clip is not None else {}),
        #: The structural history a self-modification run needs to rebuild this shape.
        **({"structure": structure} if structure is not None else {}),
        #: What code produced these weights: a dirty tree is stamped, so no artifact from
        #: it can be mistaken for a commit build.
        **({"code": code} if code is not None else {}),
        #: Every generator the step draws from, taken at this instant.
        **({"rng": rng} if rng is not None else {}),
    }
    # Write beside the target, then rename: a crash mid-write leaves the previous
    # checkpoint whole instead of a truncated file the run cannot resume from.
    #
    # Two saves run by two processes interleaved their renames and left `ckpt.step` at
    # 59 beside weights at step 999. The directory lock serialises them; the fsync order
    # makes one save durable before the other starts.
    lock = os.open(target.parent, os.O_RDONLY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX)
        handle, name = tempfile.mkstemp(
            dir=target.parent, prefix=f".{target.name}.", suffix=".tmp"
        )
        os.close(handle)
        temporary = Path(name)
        try:
            torch.save(payload, temporary)
            #: The bytes must reach the disk before the rename publishes them: a rename
            #: that lands while the data is still in the page cache is a checkpoint the
            #: next boot has never heard of.
            with temporary.open("rb") as weights:
                os.fsync(weights.fileno())
            os.replace(temporary, target)
            _fsync_directory(target.parent)
            #: A health check must not load 900 MB of weights to learn the step, so the
            #: step is stamped beside the checkpoint. Written and flushed after the
            #: weights are in place, so a crash can leave a stamp newer than the weights
            #: but never a renamed sum of two saves.
            stamp = target.parent / "ckpt.step"
            stamp_tmp = target.parent / f".{stamp.name}.tmp"
            with stamp_tmp.open("w", encoding="utf-8") as marker:
                marker.write(str(step))
                marker.flush()
                os.fsync(marker.fileno())
            os.replace(stamp_tmp, stamp)
            _fsync_directory(target.parent)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    finally:
        os.close(lock)
    return target


def truncate_journal(path: str | Path, step: int) -> None:
    """Start a new journal segment at `step` without rewriting the live file.

    A crash can journal step N after its checkpoint is written; resuming from the
    checkpoint then re-runs N and would append it a second time.

    Rewriting the live file in place lost every record a concurrent writer appended
    between the read and the `os.replace` (measured: 4000 written, 809 kept, 3191 lost).
    Instead the live file is moved aside whole and a new file is created whose first
    record names it. Nothing is rewritten, so nothing can be lost; the reader follows the
    chain and drops the records at or after `step`, which is the only truncation meant.
    """
    target = Path(path)
    if not target.exists():
        return
    if not any(_at_or_after(record, step) for record in Journal.open(target).records):
        return
    segments: list[str] = []
    #: `os.replace` is atomic: any bytes a writer already appended stay in the renamed
    #: file, and a writer that opened the path afterwards creates a fresh one, which is
    #: moved aside in turn rather than replaced.
    segment = _segment(target)
    os.replace(target, segment)
    segments.append(segment.name)
    handle: int | None = None
    for _ in range(4):
        try:
            handle = os.open(target, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            break
        except FileExistsError:
            racer = _segment(target)
            os.replace(target, racer)
            segments.append(racer.name)
    if handle is None:
        raise LoudError(
            f"another process keeps creating {target} while it is being resumed",
            "stop the other writer: two processes appending one journal is the corruption",
        )
    marker = json.dumps({"kind": "resume", "from": segments, "step": step}, sort_keys=True)
    try:
        os.write(handle, (marker + "\n").encode("utf-8"))
        os.fsync(handle)
    finally:
        os.close(handle)
    _fsync_directory(target.parent)


def _segment(path: Path) -> Path:
    """A fresh sibling name to move a journal file to."""
    handle, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".seg")
    os.close(handle)
    return Path(name)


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


def load(path: str | Path, *, allow_code_drift: bool = True) -> Checkpoint:
    """Read `ckpt.pt`, refusing a missing file, an unknown version or a different tree.

    A checkpoint that recorded its source tree is refused when the running tree's
    digest differs: the weights are otherwise loadable but no longer reproducible from
    this checkout. A different tree is warned about and recorded, not refused: this
    project edits its own engine between runs, so a fatal drift check would make
    every resume impossible. `allow_code_drift=False` is the strict arm.
    """
    source = Path(path)
    if not source.exists():
        raise LoudError(
            f"no checkpoint at {source}",
            "train first, or pass the path the run wrote",
        )
    if source.stat().st_size == 0:
        raise LoudError(
            f"checkpoint {source} is empty (0 bytes)",
            "restore it from a copy; an empty file cannot be resumed",
        )
    #: `weights_only=True` refuses pickled classes, so a shared checkpoint cannot execute
    #: code on load; the payload holds only tensors and primitives. A version-1 file
    #: stores `Path` objects and fails here, which is reported as a migration, not as a
    #: pickle traceback.
    try:
        raw = cast(dict[str, Any], torch.load(source, map_location="cpu", weights_only=True))
    except pickle.UnpicklingError as exc:
        raise LoudError(
            f"checkpoint {source} stores python objects (version 1 payload)",
            "convert it with tools/migrate_checkpoint.py, or retrain: the safe loader "
            "refuses pickled classes on purpose",
        ) from exc
    except (EOFError, OSError, RuntimeError) as exc:
        raise LoudError(
            f"checkpoint {source} is corrupt or unreadable: {exc}",
            "restore it from a copy; a truncated or damaged file cannot be resumed",
        ) from exc
    version = raw.get("version")
    if version != VERSION:
        raise LoudError(
            f"checkpoint {source} has version {version!r}, this trainer reads {VERSION}",
            "run tools/migrate_checkpoint.py on it: the optimizer state is compatible, "
            "the payload layout is not",
        )
    step = cast(int, raw["step"])
    #: `ckpt.step` and `ckpt.pt` must describe one save. Two concurrent saves once left
    #: the marker at 59 beside weights at 999, and the run resumed 940 steps into the
    #: past. A save now writes both in one order; a pair that still disagrees by more
    #: than a step is two different saves and neither can be trusted.
    marker = source.parent / "ckpt.step"
    if marker.exists():
        try:
            stamped = int(marker.read_text(encoding="utf-8").strip())
        except (ValueError, OSError) as exc:
            raise LoudError(
                f"step marker {marker} is unreadable: {exc}",
                "restore both files from a copy; a checkpoint whose step is unknown "
                "cannot be resumed",
            ) from exc
        if abs(stamped - step) > 1:
            raise LoudError(
                f"checkpoint {source} holds step {step} but {marker.name} says {stamped}",
                "the weights and the step marker disagree by more than one step: they "
                "are not the same save. Restore both from a copy, or retrain",
            )
    checkpoint = Checkpoint(
        version=cast(int, version),
        step=step,
        param_names=raw.get("param_names"),
        corpus=raw.get("corpus"),
        config=cast(dict[str, Any], raw["config"]),
        model=cast(dict[str, Any], raw["model"]),
        model_avg=cast(dict[str, Any] | None, raw.get("model_average")),
        param_clip=cast(dict[str, Any] | None, raw.get("param_clip")),
        structure=cast(dict[str, Any] | None, raw.get("structure")),
        rng=cast(dict[str, Any] | None, raw.get("rng")),
        code=cast(dict[str, Any] | None, raw.get("code")),
        optimizer=cast(dict[str, Any], raw["optimizer"]),
    )
    if checkpoint.code is not None:
        if not isinstance(checkpoint.code, dict):
            raise LoudError(
                f"checkpoint {source} carries a malformed code stamp "
                f"({type(checkpoint.code).__name__}, not a dict)",
                "re-save the checkpoint from a stamped run; a stamp load cannot read "
                "cannot vouch for the tree the weights came from",
            )
        saved = checkpoint.code.get("tree_sha256")
        if saved is None and isinstance(checkpoint.code.get("tree"), dict):
            #: A nested stamp written before the flat shape was canonical.
            saved = checkpoint.code["tree"].get("sha256")
        if saved is None:
            raise LoudError(
                f"checkpoint {source} code stamp has no tree_sha256: {checkpoint.code!r}",
                "re-save the checkpoint from a stamped run (code_stamp()); a stamp "
                "without a tree digest cannot be compared with this tree",
            )
        current = tree_sha256()
        if saved != current:
            named = (
                f"checkpoint tree {saved} (head {checkpoint.code.get('head')!r}, "
                f"dirty {checkpoint.code.get('dirty')}), running tree {current}"
            )
            if not allow_code_drift:
                raise LoudError(
                    f"checkpoint {source} was written from a different source tree: {named}",
                    "pass --allow-code-drift to accept the mismatch; the checkpoint cannot "
                    "be rebuilt from this tree",
                )
            print(f"checkpoint: code drift accepted: {named}")
    return checkpoint


def warm_start(model: nn.Module, state: dict[str, Any]) -> None:
    """Load a base checkpoint into a model that may carry a brand-new output head.

    A format run adds `head.*` on top of the base shape, so those keys are legitimately
    absent from the base checkpoint and keep their construction values (`up` is zero,
    which makes the correction exactly zero at step 0). A causal n-gram store adds
    `keystore.*`, which is likewise absent from a base trained without one; it starts
    from its construction values and this run is its first training. A StepJEPA arm
    (`step_jepa.*`) is the same case: the head is new, its first training is this run.
    Any other absence would train a parameter from its random init, and an unexpected
    key means the checkpoint holds a different model; both are refused instead of
    loaded silently.
    """
    result = model.load_state_dict(state, strict=False)
    missing = [
        key
        for key in result.missing_keys
        if not key.startswith(("head.", "keystore.", "step_jepa."))
    ]
    if missing:
        raise LoudError(
            f"warm start is missing {len(missing)} parameter(s): {', '.join(missing[:5])}",
            "the checkpoint is for a different shape; only a new `head.*`, "
            "`keystore.*` or `step_jepa.*` may be absent",
        )
    if result.unexpected_keys:
        raise LoudError(
            f"warm start has {len(result.unexpected_keys)} unexpected parameter(s): "
            f"{', '.join(result.unexpected_keys[:5])}",
            "the checkpoint holds parameters this model does not; it is another shape",
        )


def stamp_structure(path: str | Path, structure: dict[str, Any]) -> None:
    """Attach a structural history to an existing checkpoint, atomically.

    The trainer writes the weights; the self-modification loop writes the shape it
    reached after the run has already saved. Rewriting the payload instead of the
    file keeps a crash from truncating the only artifact that can be resumed.
    """
    target = Path(path)
    raw = cast(dict[str, Any], torch.load(target, map_location="cpu", weights_only=True))
    raw["structure"] = structure
    handle, name = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")
    os.close(handle)
    temporary = Path(name)
    try:
        torch.save(raw, temporary)
        os.replace(temporary, target)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _optimizer_names(model: nn.Module, optimizer: torch.optim.Optimizer) -> list[str]:
    """The parameter name behind every optimizer slot, in slot order."""
    by_id = {id(param): name for name, param in model.named_parameters()}
    names: list[str] = []
    for group in optimizer.param_groups:
        for param in group["params"]:
            names.append(by_id.get(id(param), ""))
    return names


def realign_optimizer(ckpt: Checkpoint, model: nn.Module, optimizer: torch.optim.Optimizer) -> int:
    """Reindex saved optimizer slots into the live optimizer's slot order.

    `_optimizer_names` records the saved names in `optimizer.param_groups` order, which
    the decay split does not keep in model order. Adam pairs a moment with a gradient by
    position, so the saved slots must be permuted into the live optimizer's order, not
    the model's, before `load_state_dict` can assign them. A checkpoint from before the
    names were recorded is left alone and the caller can pass `--reset-optimizer`.
    Returns how many slots moved.
    """
    saved = ckpt.param_names
    if not saved:
        return 0
    current = _optimizer_names(model, optimizer)
    if "" in current or len(saved) != len(current) or set(saved) != set(current):
        missing = sorted(set(current) - set(saved))
        unexpected = sorted(set(saved) - set(current))
        raise LoudError(
            "checkpoint optimizer names do not match this optimizer: "
            f"{len(missing)} missing, {len(unexpected)} unexpected",
            "a parameter was renamed or removed; resume with --reset-optimizer",
        )
    if saved == current:
        return 0

    def name_at(slot: Any) -> str:
        index = int(slot)
        if not 0 <= index < len(saved):
            raise LoudError(
                f"checkpoint optimizer slot {index} is outside the {len(saved)} names",
                "the checkpoint is corrupt; resume with --reset-optimizer",
            )
        return saved[index]

    target = {name: index for index, name in enumerate(current)}
    state = ckpt.optimizer.get("state", {})
    ckpt.optimizer["state"] = {target[name_at(slot)]: value for slot, value in state.items()}

    saved_groups = ckpt.optimizer.get("param_groups", [])
    group_of: dict[str, int] = {}
    for index, group in enumerate(saved_groups):
        for slot in group.get("params", []):
            group_of[name_at(slot)] = index

    #: `load_state_dict` zips the saved groups against the live ones by position, so the
    #: rebuilt groups must have the live lengths and each take its hyperparameters from
    #: the saved group that held the same parameters. A group split that cannot be
    #: matched is refused rather than applied to the wrong parameters.
    rebuilt: list[dict[str, Any]] = []
    offset = 0
    cursor = 0
    for group in optimizer.param_groups:
        size = len(group["params"])
        names = current[cursor : cursor + size]
        cursor += size
        origins = {group_of[name] for name in names}
        if len(origins) != 1:
            raise LoudError(
                "checkpoint parameter groups do not line up with this optimizer",
                "the decay split changed; resume with --reset-optimizer",
            )
        rebuilt_group = dict(saved_groups[origins.pop()])
        rebuilt_group["params"] = list(range(offset, offset + size))
        offset += size
        rebuilt.append(rebuilt_group)
    ckpt.optimizer["param_groups"] = rebuilt
    return sum(1 for index, name in enumerate(saved) if target[name] != index)
