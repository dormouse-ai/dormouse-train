"""Manifest schema + identity digests (ECOSYSTEM.md sec. 3.1, PR1-style).

Local minimal digests, stdlib only: config_sha over canonical JSON,
tree_sha256 over this package's .py files (not PR1 whole-tree identity),
mix sha over input file shas. Validation recomputes every recorded sha.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import time
import tomllib
import uuid
from collections.abc import Mapping, Sequence
from contextlib import suppress
from datetime import datetime, timedelta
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
REQUIRED_PRODUCER_FIELDS = ("entry", "git_head", "tree_sha256", "config_sha256", "dirty", "deps")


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


def _finite_nonnegative(value: Any, label: str) -> float:
    """Finite non-negative float or ValueError (M10 #2): bool/nan/inf/negative rejected;
    float(10**400)/float("9"*400) overflow -> ValueError, never leaked OverflowError.
    """
    try:
        out = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a finite non-negative number, got {value!r}") from exc
    if isinstance(value, bool) or not math.isfinite(out) or out < 0:
        raise ValueError(f"{label} must be a finite non-negative number, got {value!r}")
    return out


def deadline_epoch(spec: str | int | float, *, now: float | None = None) -> float:
    """Epoch for 'now'/epoch/HH:MM next-occurrence/ISO (night_supervisor.sh rule)."""
    current = time.time() if now is None else _finite_nonnegative(now, "now")
    if isinstance(spec, (int, float)):  # bool lands here; _finite_nonnegative rejects it
        return _finite_nonnegative(spec, "deadline")
    text = str(spec).strip()
    if text == "now":
        return current
    if text.isdigit():
        return _finite_nonnegative(text, "deadline")
    hour_minute = text.split(":")
    if len(hour_minute) == 2 and all(p.isdigit() for p in hour_minute):
        hour, minute = int(hour_minute[0]), int(hour_minute[1])
        if not (0 <= hour <= 23 and 0 <= minute <= 59):
            raise ValueError(f"bad deadline spec: {spec!r}")
        # Calendar-safe (M10 #2): mktime tm_isdst=-1 resolves the wall time per local date;
        # +86400/fixed-offset astimezone go 1h off at DST. Gap/ambiguous times normalize via mktime.
        lt = time.localtime(current)
        cand = time.mktime((lt.tm_year, lt.tm_mon, lt.tm_mday, hour, minute, 0, 0, 0, -1))
        if cand <= current:
            nd = datetime(lt.tm_year, lt.tm_mon, lt.tm_mday) + timedelta(days=1)
            cand = time.mktime((nd.year, nd.month, nd.day, hour, minute, 0, 0, 0, -1))
        return cand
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

    Policy: fsync failure RAISES OSError, never silently swallowed; markers/manifests are
    authoritative truth (F2), so proceeding could record state a crash would lose. LoudError
    deliberately unused: stdlib-only package, OSError is the loud stdlib signal (the one
    derived-data caller already suppresses it). File-fsync fail leaves dest untouched;
    dir-fsync fail raises after rename committed, disk-derived state stays truth on resume.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    # WAVE1B M10 #3: unique tmp per call (pid + uuid4 hex) so concurrent writers never
    # share a tmp path; leftovers are swept at run_conveyor start (sweep_stale_tmps).
    tmp = path.parent / f"{path.name}.{os.getpid()}.{uuid.uuid4().hex[:16]}.tmp"
    try:
        with tmp.open("w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except Exception:
        with suppress(OSError):
            tmp.unlink(missing_ok=True)
        raise
    dir_fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def sweep_stale_tmps(run_dir: Path) -> None:
    """Best-effort: remove atomic_write `*.tmp` leftovers under run_dir; all errors ignored."""
    try:
        candidates = list(run_dir.rglob("*.tmp"))
    except OSError:
        return
    for cand in candidates:
        with suppress(OSError):
            if cand.is_file():
                cand.unlink(missing_ok=True)


def stage_state(run_dir: Path, stage: str) -> str:
    """Disk-derived state (F2): first present marker in priority order, else pending."""
    for kind in MARKERS:
        if (run_dir / "markers" / f"{stage}.{kind}").is_file():
            return kind
    return "pending"


def entry(run_dir: Path, path: Path) -> dict[str, Any]:
    """Run-files stored run-relative (relocation-safe, F1); external inputs keep absolute.

    KNOWN-LIMIT (M10 #6): outputs escaping run_dir (symlinked out_file/stage_dir) also fall
    back to absolute; validate_manifest flags outputs resolving outside the manifest's own
    tree root, so a relocated copy fails loudly instead of silently reading the original.
    """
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
    if not isinstance(doc, dict):
        return [f"{manifest_path}: manifest root must be an object"]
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
    # WAVE1B M10 #1: deps non-empty str ("unknown" passes) or non-empty dict; blank/non-str fails.
    for field in ("git_head", "entry"):
        val = producer.get(field)
        if not isinstance(val, str) or not val.strip():
            errors.append(f"{manifest_path}: producer.{field} must be a non-empty string")
    deps = producer.get("deps")
    if not ((isinstance(deps, dict) and deps) or (isinstance(deps, str) and deps.strip())):
        errors.append(f"{manifest_path}: producer.deps must be a non-empty string or object")
    if producer.get("config_sha256") != config_sha:
        errors.append(f"{manifest_path}: config_sha256 mismatch")
    if producer.get("tree_sha256") != tree_sha:
        errors.append(f"{manifest_path}: tree_sha256 mismatch")
    if not isinstance(producer.get("dirty"), list):
        errors.append(f"{manifest_path}: producer.dirty must be a list")
    # F1: resolve against the manifest's own run dir (parent.parent), not the caller's
    # location; absolute stored paths (legacy/external inputs) fall back to themselves.
    base = manifest_path.resolve().parent.parent
    for section in ("inputs", "outputs"):
        rows = doc[section]
        if not isinstance(rows, list):
            errors.append(f"{manifest_path}: {section} must be a list")
            continue
        for row in rows:
            if (
                not isinstance(row, dict)
                or not isinstance(row.get("path"), str)
                or "sha256" not in row
                or "bytes" not in row
            ):
                errors.append(f"{manifest_path}: {section} row malformed {row!r}")
                continue
            target = _resolve(base, row["path"])
            # WAVE1B M10 #6: outputs must live inside this manifest's own tree root;
            # external inputs exempt (may legitimately live outside run_dir).
            if section == "outputs":
                try:
                    target.resolve().relative_to(base.resolve())
                except ValueError:
                    errors.append(
                        f"{manifest_path}: outputs path resolves outside run tree {row['path']}"
                    )
            if not target.is_file():
                errors.append(f"{manifest_path}: {section} missing {row['path']}")
            elif file_sha256(target) != row["sha256"] or target.stat().st_size != row["bytes"]:
                errors.append(f"{manifest_path}: {section} sha/bytes mismatch {row['path']}")
    gates = doc["gates"]
    if not isinstance(gates, list):
        errors.append(f"{manifest_path}: gates must be a list")
        return errors
    for gate in gates:
        if (
            not isinstance(gate, dict)
            or gate.get("result") not in ("pass", "fail")
            or not gate.get("evidence")
        ):
            errors.append(f"{manifest_path}: gate row malformed {gate!r}")
        elif not _resolve(base, str(gate["evidence"])).is_file():
            errors.append(f"{manifest_path}: gate evidence missing {gate['evidence']}")
    return errors


def done_manifest_errors(manifest_path: Path, *, allow_empty_inputs: bool) -> list[str]:
    """Truncation rule (M10 #4): done stages need non-empty outputs, and non-empty inputs
    unless chain head with no config inputs. Failed-stage [] outputs are legitimate;
    unreadable manifests return [] (validate_manifest already reports those)."""
    try:
        doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    if not isinstance(doc, dict):
        return []
    errors: list[str] = []
    for key, allowed in (("outputs", False), ("inputs", allow_empty_inputs)):
        rows = doc.get(key)
        if not allowed and (not isinstance(rows, list) or not rows):
            errors.append(f"{manifest_path}: done stage {key} must be a non-empty list")
    return errors


def validate_run(run_dir: Path, config: Mapping[str, Any], stage_names: Sequence[str]) -> list[str]:
    """Validate every stage manifest under run_dir against config + current tree."""
    config_sha, tree_sha = canonical_sha(dict(config)), tree_sha256()
    errors: list[str] = []
    for idx, name in enumerate(stage_names):
        manifest = run_dir / name / "manifest.json"
        state = stage_state(run_dir, name)
        if state == "done" and not manifest.is_file():
            errors.append(f"{name}: done marker but no manifest")
        elif manifest.is_file():
            errors.extend(
                validate_manifest(manifest, run_dir, config_sha=config_sha, tree_sha=tree_sha)
            )
            if state == "done":
                allow = idx == 0 and not config.get("inputs")
                errors.extend(done_manifest_errors(manifest, allow_empty_inputs=allow))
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
