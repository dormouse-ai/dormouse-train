"""Print what a run will actually do, and refuse to start when it is not what was measured.

Builds the model on `meta` (no allocation), counts the parameters it actually holds, diffs
them against the number on the deck, lists every mechanism as on or off, and refuses before
the prompt when the config, the checkpoint, the tree or the disk contradict the run.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, TextIO

import torch
from dormouse_core.errors import LoudError
from dormouse_core.journal import Journal

from .config import Config, ModelConfig, TrainConfig
from .config_load import load_config
from .config_validate import _tokenizer_size, check_data_paths
from .data.manifest import check_manifest
from .model.model import DormouseModel
from .train.checkpoint import FILENAME
from .train.gpulock import CLAIM

__all__ = ["MIN_FREE_GB", "ROOT", "preflight"]

#: The checkout this command runs from; git identity and the site reference hang off it.
ROOT = Path(__file__).resolve().parents[2]

#: The site's measured numbers; a config the source names must build the same count.
REFERENCE = Path("wt") / "site" / "data" / "metrics.json"

#: Refuse a run that would fill the disk before its first checkpoint.
#: 6: one 2.6 GB checkpoint plus the 5.2 GB atomic save peak needs ~5.5 GB; the
#: 650M v3 pretrain had 17 GB free, the MoE latent run 8.1 GB free. 12/20 blocked
#: runs for no measured reason.
MIN_FREE_GB = 6.0

#: A comment that names one of these and does not negate it claims the mechanism.
_NEGATED = ("off", "disabled", "without", "not ", "control", "except", "no ", "skip", "zero")

Mechanism = tuple[str, tuple[str, ...], Callable[[ModelConfig, TrainConfig], tuple[bool, Any]]]

#: Every mechanism the confirmation names, on or off. The three scalars that turn a
#: mechanism on all have an off value that is not `False` (0 or -1), so each carries its
#: own predicate rather than a truthiness test.
MECHANISMS: tuple[Mechanism, ...] = (
    ("weight_qat", ("weight_qat",), lambda m, t: (m.weight_qat != "none", m.weight_qat)),
    ("lowbit_mode", ("lowbit_mode",), lambda m, t: (m.lowbit_mode != "off", m.lowbit_mode)),
    ("cuda_graph", ("cuda_graph",), lambda m, t: (bool(t.cuda_graph), t.cuda_graph)),
    ("loop_passes", ("loop_passes",), lambda m, t: (m.loop_passes > 1, m.loop_passes)),
    ("scan", ("loop_scan",), lambda m, t: (bool(m.loop_scan), m.loop_scan)),
    ("moe_shared", ("moe_shared",), lambda m, t: (m.moe_shared > 0, m.moe_shared)),
    ("moe_experts", ("moe_experts",), lambda m, t: (m.moe_experts > 0, m.moe_experts)),
    (
        "moe_sg_top1",
        ("moe_sg_top1",),
        lambda m, t: (bool(m.moe_sg_top1), m.moe_sg_top1),
    ),
    (
        "moe_aux_alpha",
        ("moe_aux_alpha",),
        lambda m, t: (m.moe_aux_alpha > 0.0, m.moe_aux_alpha),
    ),
    (
        "moe_latent",
        ("moe_latent",),
        lambda m, t: (m.moe_latent > 0, m.moe_latent),
    ),
    (
        "ffn_wide_swiglu",
        ("ffn_wide_swiglu",),
        lambda m, t: (bool(m.ffn_wide_swiglu), m.ffn_wide_swiglu),
    ),
    (
        "activation_store",
        ("activation_store",),
        lambda m, t: (m.activation_store != "bf16", m.activation_store),
    ),
    ("param_clip", ("param_clip",), lambda m, t: (t.param_clip > 0.0, t.param_clip)),
)


def _git(args: Sequence[str], root: Path) -> str | None:
    """One git query's stdout, or None when git cannot answer it."""
    try:
        proc = subprocess.run(
            ["git", "-C", str(root), *args], capture_output=True, text=True, check=False
        )
    except OSError:
        return None
    return proc.stdout if proc.returncode == 0 else None


def _git_state(root: Path) -> tuple[str, list[str]]:
    """The commit the code is, and every path that differs from it."""
    head = (_git(["rev-parse", "HEAD"], root) or "").strip()
    status = _git(["status", "--porcelain"], root)
    if status is None:
        return head or "unknown (not a git checkout)", []
    return head or "unknown (no commit yet)", [line for line in status.splitlines() if line.strip()]


def _reference(root: Path) -> dict[str, Any] | None:
    """The `parameters` entry from the site's metrics.json, or None when absent."""
    path = root.parent / REFERENCE
    try:
        entries = json.loads(path.read_text(encoding="utf-8")).get("entries")
    except (OSError, ValueError):
        return None
    if not isinstance(entries, list):
        return None
    return next((e for e in entries if isinstance(e, dict) and e.get("id") == "parameters"), None)


def _declared_config(entry: dict[str, Any]) -> str | None:
    """The config the reference names as its source, if it names one."""
    source = entry.get("source")
    if not isinstance(source, str):
        return None
    match = re.search(r"configs/([A-Za-z0-9_.-]+\.toml)", source)
    return match.group(1) if match else None


def _fits(path: Path) -> int:
    """Free bytes at `path`, or at its nearest existing parent."""
    probe = path
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    try:
        return shutil.disk_usage(probe).free
    except OSError:
        return 0


def _claim_holder() -> str | None:
    """The bytes of the card's claim when another process holds its lock."""
    try:
        fd = os.open(CLAIM, os.O_RDWR)
    except OSError:
        return None
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return os.pread(fd, 4096, 0).decode("utf-8", "replace").strip() or "held (mid-write)"
        fcntl.flock(fd, fcntl.LOCK_UN)
        return None
    finally:
        os.close(fd)


def _claimed_off(raw: str, tokens: Sequence[str]) -> str | None:
    """A comment line that names one of `tokens` and does not negate it, if any."""
    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped.startswith("#"):
            continue
        comment = stripped.lstrip("#").strip().lower()
        if any(token in comment for token in tokens) and not any(
            word in comment for word in _NEGATED
        ):
            return stripped
    return None


def _write_journal(config: Config, block: str, identity: dict[str, Any]) -> None:
    """Append the block to the run journal, the record the run actually happened."""
    Journal.open(config.train.out / "run.jsonl").write("preflight", text=block, **identity)


def preflight(
    config_path: str | Path,
    *,
    yes: bool = False,
    allow_dirty: bool = False,
    stream: TextIO | None = None,
    root: Path | None = None,
) -> int:
    """Print the block, refuse what contradicts the run, then ask; 0 only on proceed."""
    out = stream if stream is not None else sys.stdout
    base = (root if root is not None else ROOT).resolve()
    path = Path(config_path).resolve()
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as error:
        print(f"preflight: {error}", file=out)
        return 2

    head, dirty = _git_state(base)
    lines: list[str] = [
        f"preflight: {path}",
        f"  config sha256: {hashlib.sha256(raw.encode('utf-8')).hexdigest()}",
        f"  git HEAD: {head}" + (" (DIRTY)" if dirty and not allow_dirty else ""),
    ]
    if dirty and allow_dirty:
        lines.append("  git: dirty tree allowed; the list below is journalled with the block")
    lines.extend(f"    {entry}" for entry in dirty)

    try:
        config = load_config(path)
        check_data_paths(config)
    except (ValueError, LoudError) as error:
        print("\n".join(lines), file=out)
        print("refusals:", file=out)
        print(f"  - config refused: {error}", file=out)
        return 2
    model, data, train = config.model, config.data, config.train

    try:
        with torch.device("meta"):
            parameters = sum(p.numel() for p in DormouseModel(model).parameters())
    except Exception as error:
        print("\n".join(lines) + f"\n  model build failed: {error}", file=out)
        return 2

    refusal: list[str] = []
    reference = _reference(base)
    lines.append(f"  parameters: {parameters:,} (summed from the module built on meta)")
    if reference is None:
        lines.append(f"  metrics.json: absent at {base.parent / REFERENCE} (diff skipped)")
    else:
        declared = int(reference.get("value", 0))
        named = _declared_config(reference)
        if named is None or named != path.name:
            lines.append(
                f"  metrics.json: {declared:,} for {named or 'an unnamed config'}; "
                f"not this config (diff skipped)"
            )
        else:
            match = "match" if declared == parameters else "MISMATCH"
            lines.append(f"  metrics.json: {declared:,} ({match})")
            if declared != parameters:
                refusal.append(
                    f"metrics.json declares {declared:,} parameters, the module builds "
                    f"{parameters:,}: the published number no longer describes this config"
                )

    on: list[str] = []
    off: list[str] = []
    for name, tokens, predicate in MECHANISMS:
        enabled, value = predicate(model, train)
        if enabled:
            on.append(f"  {name} = {value}")
            continue
        off.append(f"  {name} = off")
        claim = _claimed_off(raw, tokens)
        if claim is not None:
            refusal.append(f"{name} is off but the comment claims it: {claim!r}")
    lines.append("mechanisms ON:")
    lines.extend(on or ["  (none)"])
    lines.append("mechanisms OFF:")
    lines.extend(off)

    per_step = train.batch * model.seq_len * train.pack_docs * train.accum
    steps = train.tokens // per_step if per_step else 0
    lines.extend(
        [
            "run:",
            f"  tokens = {train.tokens:,}",
            f"  steps = {steps:,} (batch {train.batch} x seq_len {model.seq_len:,} x "
            f"pack_docs {train.pack_docs} x accum {train.accum} = {per_step:,} tokens/step)",
            f"  lr = {train.lr:g} (warmup {train.warmup:g}, schedule {train.schedule})",
            f"  out = {train.out}",
        ]
    )
    if train.init_from is None:
        lines.append("  init_from = none")
    else:
        exists = train.init_from.exists()
        lines.append(f"  init_from = {train.init_from} ({'exists' if exists else 'MISSING'})")
        if not exists:
            refusal.append(f"init_from {train.init_from} does not exist")
    resume = train.out / FILENAME
    lines.append(
        f"  resume = checkpoint at {resume}"
        if resume.exists()
        else f"  resume = no checkpoint at {resume}"
    )
    tokenizer_size = _tokenizer_size(data.tokenizer)
    vocab = "match" if tokenizer_size == 0 or model.vocab >= tokenizer_size else "MISMATCH"
    lines.append(
        f"  vocab = {model.vocab:,} vs tokenizer {tokenizer_size:,} ({vocab})"
        if tokenizer_size
        else f"  vocab = {model.vocab:,} (tokenizer size unreadable)"
    )
    if tokenizer_size and model.vocab < tokenizer_size:
        refusal.append(
            f"model.vocab={model.vocab:,} cannot index tokenizer ids up to {tokenizer_size - 1:,}"
        )

    streams: list[tuple[str, Path, bool]] = [
        ("train", data.train, True),
        ("heldout", data.heldout, True),
    ]
    if data.replay is not None:
        streams.append(("replay", data.replay, False))
    if data.base_heldout is not None:
        streams.append(("base_heldout", data.base_heldout, False))
    data_dirs = {path.parent for _, path, _ in streams}
    free_out = _fits(train.out)
    free_data = min(_fits(directory) for directory in data_dirs)
    lines.extend(
        [
            "resources:",
            f"  disk out: {free_out / 1e9:.1f} GB free at {train.out}",
            f"  disk data: {free_data / 1e9:.1f} GB free for {len(data_dirs)} data path(s)",
            f"  gpu claim: {_claim_holder() or 'free'}",
        ]
    )
    if free_out < MIN_FREE_GB * 1e9:
        refusal.append(f"disk at out has {free_out / 1e9:.1f} GB, under {MIN_FREE_GB:.0f} GB")
    if free_data < MIN_FREE_GB * 1e9:
        refusal.append(
            f"disk under the data paths has {free_data / 1e9:.1f} GB, under {MIN_FREE_GB:.0f} GB"
        )

    lines.append("corpus:")
    for label, stream_path, primary in streams:
        try:
            size = stream_path.stat().st_size
        except OSError:
            size = 0
        report = check_manifest(stream_path, tokenizer=data.tokenizer if primary else None)
        declared_tokens = report.tokens if report.tokens is not None else 0
        verdict = "ok" if report.ok else "BAD"
        lines.append(
            f"  data.{label} = {stream_path} ({size:,} B, manifest {declared_tokens:,} tokens "
            f"vs {report.actual_tokens:,} from size, {verdict})"
        )
        lines.extend(f"    {violation}" for violation in report.violations)

    if dirty and not allow_dirty:
        refusal.append(
            f"the tree is dirty ({len(dirty)} path(s)): a run from uncommitted code cannot "
            "be reproduced from the HEAD the journal records. Commit first, or pass "
            "--allow-dirty to record the dirty list and proceed"
        )

    block = "\n".join(lines) + "\n"
    print(block, end="", file=out)
    if refusal:
        print("refusals:", file=out)
        print("".join(f"  - {line}\n" for line in refusal), end="", file=out)
        return 2
    identity: dict[str, Any] = {
        "config": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "head": head,
        "dirty": dirty,
        "parameters": parameters,
    }
    if not yes:
        print("Proceed? [y/N] ", end="", file=out)
        out.flush()
        if sys.stdin.readline().strip() not in ("y", "Y"):
            print("aborted: not confirmed", file=out)
            return 2
    _write_journal(config, block, identity)
    return 0
