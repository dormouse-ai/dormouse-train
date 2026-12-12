"""Manifest schema + identity digests (ECOSYSTEM.md sec. 3.1, PR1-style).

Local minimal digests, stdlib only: config_sha over canonical JSON,
tree_sha256 over this package's .py files (not PR1 whole-tree identity),
mix sha over input file shas. Validation recomputes every recorded sha.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
import tomllib
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
REQUIRED_FIELDS = (
    "schema_version",
    "stage",
    "producer",
    "inputs",
    "data",
    "seed",
    "counters",
    "topology",
    "parent_manifests",
    "gates",
    "outputs",
    "created_at",
)
MARKERS = ("failed", "stopped", "done")  # priority order for disk-derived state
# ECOSYSTEM 3.1 producer subfields: presence required (legacy manifests missing
# git_head are rejected by design; deps values may be the literal "unknown").
REQUIRED_PRODUCER_FIELDS = (
    "entry",
    "git_head",
    "tree_sha256",
    "config_sha256",
    "dirty",
    "deps",
)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_sha(obj: Any) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def tree_sha256(pkg_dir: Path | None = None) -> str:
    """Minimal code-identity digest over this conveyor package's .py files."""
    base = Path(__file__).resolve().parent if pkg_dir is None else pkg_dir
    h = hashlib.sha256()
    for path in sorted(base.glob("*.py")):
        h.update(path.name.encode())
        h.update(path.read_bytes())
    return h.hexdigest()


def mix_sha256(inputs: Sequence[Path]) -> str:
    """Data-sha placeholder: hash of the input file shas (ECOSYSTEM 3.1 data)."""
    h = hashlib.sha256()
    for path in inputs:
        h.update(file_sha256(path).encode())
    return h.hexdigest()


def load_config(path: Path) -> dict[str, Any]:
    text = path.read_bytes()
    if path.suffix == ".toml":
        data: Any = tomllib.loads(text.decode())
    elif path.suffix == ".json":
        data = json.loads(text)
    else:
        raise ValueError(f"config must be .toml or .json, got {path}")
    if not isinstance(data, dict):
        raise ValueError("config root must be a table/object")
    return data


def deadline_epoch(spec: str | int | float, *, now: float | None = None) -> float:
    """Epoch for 'now'/epoch/HH:MM next-occurrence/ISO (night_supervisor.sh rule)."""
    current = time.time() if now is None else float(now)
    if isinstance(spec, (int, float)):
        return float(spec)
    text = str(spec).strip()
    if text == "now":
        return current
    if text.isdigit():
        return float(text)
    hour_minute = text.split(":")
    if len(hour_minute) == 2 and all(p.isdigit() for p in hour_minute):
        hour, minute = int(hour_minute[0]), int(hour_minute[1])
        if not (0 <= hour <= 23 and 0 <= minute <= 59):
            raise ValueError(f"bad deadline spec: {spec!r}")
        base = datetime.fromtimestamp(current).astimezone()
        cand = base.replace(hour=hour, minute=minute, second=0, microsecond=0).timestamp()
        return cand + 86400 if cand <= current else cand
    parsed = datetime.fromisoformat(f"{text[:-1]}+00:00" if text.endswith("Z") else text)
    return (parsed if parsed.tzinfo is not None else parsed.astimezone()).timestamp()


def parse_gpu_free_mib(text: str, index: int = 0) -> int | None:
    """Strict int parse; garbage/negative/missing -> None = not usable (F5)."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not 0 <= index < len(lines):
        return None
    try:
        value = int(lines[index])
    except ValueError:
        return None
    return value if value >= 0 else None


def iso(epoch: float) -> str:
    return datetime.fromtimestamp(epoch).astimezone().isoformat(timespec="seconds")


def _git(args: Sequence[str], root: Path) -> str | None:
    try:
        proc = subprocess.run(
            ["git", *args], cwd=str(root), capture_output=True, text=True, timeout=10, check=False
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return proc.stdout.strip() if proc.returncode == 0 else None


def producer_identity(config_sha: str) -> dict[str, Any]:
    root = Path(__file__).resolve().parents[3]
    head = _git(["rev-parse", "HEAD"], root)
    status = _git(["status", "--porcelain"], root)
    return {
        "entry": "python -m dormouse_train.conveyor",
        "git_head": head or "unknown",
        "tree_sha256": tree_sha256(),
        "config_sha256": config_sha,
        "dirty": status.splitlines()[:1000] if status else [],
        "deps": {"dormouse-core": "unknown", "dormouse-kernels": "unknown"},
    }


def atomic_write(path: Path, text: str) -> None:
    """Write tmp, fsync file, os.replace, fsync parent dir (Q6 durability).

    Policy: fsync failure RAISES OSError, never silently swallowed. Callers
    treat markers/manifests as authoritative truth (F2), so proceeding after
    a failed fsync would record state that may not survive a crash. LoudError
    is deliberately not used: this package is stdlib-only by design, and
    OSError is the loud stdlib signal (the one derived-data caller,
    merged.jsonl in core.run_conveyor, already suppresses OSError explicitly).
    A failed file fsync leaves the previous destination untouched (replace
    never runs); a failed dir fsync raises after the rename committed —
    disk-derived state stays truth and resume remains safe.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / (path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    dir_fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def stage_state(run_dir: Path, stage: str) -> str:
    """Disk-derived state (F2): first present marker in priority order, else pending."""
    for kind in MARKERS:
        if (run_dir / "markers" / f"{stage}.{kind}").is_file():
            return kind
    return "pending"


def entry(run_dir: Path, path: Path) -> dict[str, Any]:
    """Files inside run_dir are stored run-relative (relocation-safe, F1);
    external inputs keep their absolute path (legacy/external fallback)."""
    try:
        shown = str(path.resolve().relative_to(run_dir.resolve()))
    except ValueError:
        shown = str(path)
    return {"path": shown, "sha256": file_sha256(path), "bytes": path.stat().st_size}


def _resolve(run_dir: Path, shown: str) -> Path:
    p = Path(shown)
    return p if p.is_absolute() else run_dir / p


def validate_manifest(
    manifest_path: Path, run_dir: Path, *, config_sha: str, tree_sha: str
) -> list[str]:
    """Schema (ECOSYSTEM 3.1) + recompute checks. Returns error strings."""
    errors: list[str] = []
    try:
        doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return [f"{manifest_path}: unreadable ({exc})"]
    for field in REQUIRED_FIELDS:
        if field not in doc:
            errors.append(f"{manifest_path}: missing field {field}")
    if errors:
        return errors
    if doc["schema_version"] != SCHEMA_VERSION:
        errors.append(f"{manifest_path}: schema_version {doc['schema_version']!r}")
    producer = doc["producer"]
    if not isinstance(producer, dict):
        errors.append(f"{manifest_path}: producer must be an object")
        return errors
    for field in REQUIRED_PRODUCER_FIELDS:
        if field not in producer:
            errors.append(f"{manifest_path}: producer missing field {field}")
    if not isinstance(producer.get("git_head"), str) or not producer.get("git_head"):
        errors.append(f"{manifest_path}: producer.git_head must be a non-empty string")
    if producer.get("config_sha256") != config_sha:
        errors.append(f"{manifest_path}: config_sha256 mismatch")
    if producer.get("tree_sha256") != tree_sha:
        errors.append(f"{manifest_path}: tree_sha256 mismatch")
    if not isinstance(producer.get("dirty"), list):
        errors.append(f"{manifest_path}: producer.dirty must be a list")
    # F1: resolve against the manifest's own run dir (<run>/<stage>/manifest.json
    # -> parent.parent), never the caller's original location; absolute stored
    # paths (legacy manifests, external inputs) fall back to themselves.
    base = manifest_path.resolve().parent.parent
    for section in ("inputs", "outputs"):
        for row in doc[section]:
            target = _resolve(base, row["path"])
            if not target.is_file():
                errors.append(f"{manifest_path}: {section} missing {row['path']}")
            elif file_sha256(target) != row["sha256"] or target.stat().st_size != row["bytes"]:
                errors.append(f"{manifest_path}: {section} sha/bytes mismatch {row['path']}")
    for gate in doc["gates"]:
        if gate.get("result") not in ("pass", "fail") or not gate.get("evidence"):
            errors.append(f"{manifest_path}: gate row malformed {gate!r}")
        elif not _resolve(base, str(gate["evidence"])).is_file():
            errors.append(f"{manifest_path}: gate evidence missing {gate['evidence']}")
    return errors


def validate_run(run_dir: Path, config: Mapping[str, Any], stage_names: Sequence[str]) -> list[str]:
    """Validate every stage manifest under run_dir against config + current tree."""
    config_sha, tree_sha = canonical_sha(dict(config)), tree_sha256()
    errors: list[str] = []
    for name in stage_names:
        manifest = run_dir / name / "manifest.json"
        state = stage_state(run_dir, name)
        if state == "done" and not manifest.is_file():
            errors.append(f"{name}: done marker but no manifest")
        elif manifest.is_file():
            errors.extend(
                validate_manifest(manifest, run_dir, config_sha=config_sha, tree_sha=tree_sha)
            )
    return errors


def merge_journals(run_dir: Path, stage_names: Sequence[str]) -> Path:
    """Concat per-stage journal.jsonl rows, tagging stage+rank; dup key = error."""
    out_path = run_dir / "merged.jsonl"
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, Any, Any]] = set()
    for stage in stage_names:
        journal = run_dir / stage / "journal.jsonl"
        if not journal.is_file():
            continue
        for line in journal.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{journal}: journal row is not an object")
            key = (stage, row.get("step"), row.get("kind"))
            if key in seen:
                raise ValueError(f"duplicate journal row {key} at merge")
            seen.add(key)
            rows.append({"rank": row.get("rank", 0), **row, "stage": stage})
    run_dir.mkdir(parents=True, exist_ok=True)
    atomic_write(out_path, "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    return out_path
