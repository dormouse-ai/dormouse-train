"""The code a run actually executed, not the commit someone believed it was.

On 2026-12-10 `runs/cont_v2/run.jsonl` recorded the corpus and the config knobs but not
the source: the live tree was one commit's `src/` on another commit's tree, with an
untracked `rowlr.py`, a vendored `_deps/` on `PYTHONPATH`, and a mapped extension whose
file was already `(deleted)`. The checkpoint could not be rebuilt from the repository
and nothing in the artifact said so.

This module takes one measurement at the start of a run: the commit and branch, the
working blob of every tracked file (so a dirty tree is named, not hidden), the untracked
modules that were actually imported, a digest over the sorted `path:blob` list, the
config file and its parsed dataclass, the import roots, and the hash of every project
compiled extension. The record is cheap: the checkout's tracked files are ~20 MB, and
one pass over them is a few tens of milliseconds.
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch

__all__ = ["CODE_EXTENSIONS", "code_identity", "default_root", "tree_sha256"]

#: A compiled extension's suffixes; the live tree's `(deleted)` mapping is one of these.
CODE_EXTENSIONS = (".so", ".pyd", ".dylib")


def default_root() -> Path:
    """The checkout `dormouse_train` is imported from, or its installed package dir."""
    here = Path(__file__).resolve()
    try:
        top = subprocess.run(
            ["git", "-C", str(here.parent), "rev-parse", "--show-toplevel"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
    except OSError:
        top = ""
    if top:
        return Path(top)
    #: `.../src/dormouse_train/train/code_identity.py`; the repository holds `src/`.
    candidate = here.parents[3]
    return candidate if (candidate / "pyproject.toml").is_file() else here.parent


def _git(root: Path, *args: str) -> str | None:
    """Run one git query; None when git or the repository is unavailable."""
    try:
        result = subprocess.run(
            ["git", "-C", str(root), *args],
            capture_output=True,
            check=False,
        )
    except OSError:
        return None
    return result.stdout.decode("utf-8", "replace") if result.returncode == 0 else None


def _blob(path: Path) -> str:
    """The git blob id of a file's current bytes, or `missing` if it cannot be read."""
    try:
        data = path.read_bytes()
    except OSError:
        return "missing"
    digest = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data)
    return digest.hexdigest()


def _head_blobs(root: Path) -> dict[str, str]:
    """Every path in `HEAD` and its blob id; empty when the repository has no commit."""
    raw = _git(root, "ls-tree", "-r", "-z", "HEAD")
    blobs: dict[str, str] = {}
    for entry in (raw or "").split("\0"):
        if not entry:
            continue
        meta, _, path = entry.partition("\t")
        parts = meta.split()
        if len(parts) >= 3:
            blobs[path] = parts[2]
    return blobs


def _tracked(root: Path) -> list[str]:
    raw = _git(root, "ls-files", "-z") or ""
    return [path for path in raw.split("\0") if path]


def _imported_files(root: Path, tracked: set[str]) -> list[dict[str, str]]:
    """Source files under the checkout that were imported but are not in the index."""
    found: dict[str, str] = {}
    for module in list(sys.modules.values()):
        name = getattr(module, "__file__", None)
        if not isinstance(name, str) or not name.endswith(".py"):
            continue
        path = Path(name).resolve()
        try:
            relative = path.relative_to(root)
        except ValueError:
            continue
        key = str(relative)
        if key not in tracked:
            found[key] = _blob(path)
    return [{"path": path, "blob": blob} for path, blob in sorted(found.items())]


def _project_roots(root: Path, package_dirs: list[Path]) -> list[Path]:
    roots = [root]
    for entry in os.environ.get("PYTHONPATH", "").split(os.pathsep):
        if entry:
            roots.append(Path(entry).resolve())
    roots.extend(package_dirs)
    return roots


def _extensions(roots: list[Path]) -> list[dict[str, Any]]:
    """Hash every imported compiled extension that lives under a project root."""
    found: dict[str, dict[str, Any]] = {}
    for module in list(sys.modules.values()):
        name = getattr(module, "__file__", None)
        if not isinstance(name, str) or not name.endswith(CODE_EXTENSIONS):
            continue
        path = Path(name).resolve()
        if not any(path.is_relative_to(root) for root in roots):
            continue
        if not path.exists():
            #: A rebuilt-in-place extension leaves the live mapping pointing at an
            #: unlinked inode: name it, so the unpinned binary is visible in the run.
            found[str(path)] = {"path": str(path), "sha256": None, "deleted": True}
            continue
        found[str(path)] = {
            "path": str(path),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    return [found[path] for path in sorted(found)]


def _package_dir(name: str) -> Path:
    """The imported package's directory, or the one import would resolve to."""
    module = sys.modules.get(name)
    file = getattr(module, "__file__", None)
    if file:
        return Path(file).resolve().parent
    try:
        spec = importlib.util.find_spec(name)
    except (ImportError, ValueError):
        return Path("")
    origin = getattr(spec, "origin", None) if spec is not None else None
    return Path(origin).resolve().parent if origin else Path("")


def _canonical(value: Any) -> Any:
    """JSON-safe: paths as strings, tuples as arrays, as `_plain` does for checkpoints."""
    if isinstance(value, Path):
        return str(value)
    if dataclasses.is_dataclass(value):
        return _canonical(dataclasses.asdict(value))  # type: ignore[arg-type]
    if isinstance(value, dict):
        return {key: _canonical(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    return value


def _scan(root: Path, tracked: list[str]) -> dict[str, Any]:
    """The shared measurement: head, branch, dirty list, untracked imports, tree digest."""
    head = (_git(root, "rev-parse", "HEAD") or "").strip()
    branch = (_git(root, "rev-parse", "--abbrev-ref", "HEAD") or "").strip()
    head_blobs = _head_blobs(root)
    dirty: list[dict[str, str]] = []
    entries: dict[str, str] = {}
    for relative in tracked:
        blob = _blob(root / relative)
        entries[relative] = blob
        if head_blobs.get(relative) != blob:
            dirty.append({"path": relative, "blob": blob})
    untracked = _imported_files(root, set(tracked))
    for item in untracked:
        entries[item["path"]] = item["blob"]
    joined = "\n".join(f"{path}:{entries[path]}" for path in sorted(entries))
    return {
        "head": head,
        "branch": branch,
        "dirty_tracked": dirty,
        "untracked_imported": untracked,
        "tree_sha256": hashlib.sha256(joined.encode()).hexdigest(),
    }


def tree_sha256(root: Path | None = None) -> str:
    """The digest of the checkout's code, as a run start or a checkpoint load sees it."""
    base = (root or default_root()).resolve()
    digest: str = _scan(base, _tracked(base))["tree_sha256"]
    return digest


def code_identity(
    config: Any,
    *,
    config_path: str | Path | None = None,
    device: torch.device | str | None = None,
    root: Path | None = None,
) -> dict[str, Any]:
    """One JSON record of the code, the config and the imports behind a run."""
    base = (root or default_root()).resolve()
    scan = _scan(base, _tracked(base))
    package_dirs = {
        name: _package_dir(name) for name in ("dormouse_train", "dormouse_core", "dormouse_kernels")
    }
    path = Path(config_path).resolve() if config_path is not None else None
    canonical = json.dumps(
        _canonical(config), sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    return {
        "git": {
            "head": scan["head"],
            "branch": scan["branch"],
            "dirty_tracked": scan["dirty_tracked"],
            "untracked_imported": scan["untracked_imported"],
        },
        "tree": {"sha256": scan["tree_sha256"]},
        "config": {
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest() if path else None,
            "canonical_sha256": hashlib.sha256(canonical).hexdigest(),
        },
        "imports": {
            "PYTHONPATH": [
                entry for entry in os.environ.get("PYTHONPATH", "").split(os.pathsep) if entry
            ],
            **{name: str(directory) for name, directory in package_dirs.items()},
            "extensions": _extensions(_project_roots(base, list(package_dirs.values()))),
        },
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "device": str(device or ("cuda" if torch.cuda.is_available() else "cpu")),
        "cuda": torch.version.cuda,
    }
