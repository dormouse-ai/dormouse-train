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
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch
from dormouse_core.errors import LoudError

__all__ = ["CODE_EXTENSIONS", "code_identity", "code_stamp", "default_root", "tree_sha256"]

#: A compiled extension's suffixes; the live tree's `(deleted)` mapping is one of these.
CODE_EXTENSIONS = (".so", ".pyd", ".dylib")

#: Directory names never walked for files or extensions: version-control internals,
#: the virtualenv, and bytecode caches (the set `_walk` already used).
_EXCLUDED_DIRS = {".git", ".venv", "__pycache__"}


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


def _noise(relative: str) -> bool:
    """Cache files a run creates by reading code; never part of the tree's identity."""
    return "__pycache__" in Path(relative).parts or relative.endswith((".pyc", ".pyo"))


def _others(root: Path) -> list[str]:
    """Untracked, unignored files on disk: the index-free half of the file set.

    Combined with the tracked list, the set a digest reads is a function of the
    files present, not of `git add`/`git rm --cached` state: staging a file moves
    it between the two lists, removing it from the index leaves it in this one.
    """
    raw = _git(root, "ls-files", "--others", "--exclude-standard", "-z") or ""
    return [path for path in raw.split("\0") if path and not _noise(path)]


def _walk(root: Path) -> list[str]:
    """Filesystem fallback for a non-repository root: every file under it, minus caches."""
    found: list[str] = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(root)
        if any(part in _EXCLUDED_DIRS for part in relative.parts):
            continue
        if path.suffix in {".pyc", ".pyo"}:
            continue
        found.append(str(relative))
    return sorted(found)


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
    #: `_package_dir` returns `Path("")` for an unimportable package; `"."` would
    #: resolve to the caller's cwd and make the digest cwd-dependent, so drop it.
    roots.extend(path for path in package_dirs if str(path) not in {"", "."})
    kept: list[Path] = []
    for candidate in roots:
        resolved = candidate.resolve()
        if not resolved.is_dir():
            continue
        if any(resolved.is_relative_to(kept_root) for kept_root in kept):
            continue  # nested under a kept root: that root's walk already covers it
        kept.append(resolved)
    return kept


def _extensions(roots: list[Path]) -> list[dict[str, Any]]:
    """Hash every compiled extension file under the roots, imported or not.

    Filesystem enumeration, not the imported set: folding only imported `.so`
    files made the digest depend on the process's import state (importing
    triton/model added `.venv/.../libtriton.so` to an otherwise identical
    tree). Same root enumeration `_walk` uses, `.venv` excluded entirely:
    site-packages binaries are pinned by `uv.lock`, which is itself digested
    as a tracked file, so excluding them loses no drift signal while keeping
    the digest a function of the tree. Safe-side change from the previous
    design: an unimported repo-owned `.so` is now visible too (previously
    only imported extensions contributed). Measured on this checkout: the
    walk plus content hashing is milliseconds (no non-`.venv` extensions
    present), far under any budget that would force a names-only fallback.
    """
    found: dict[str, dict[str, Any]] = {}
    for root in roots:
        if ".venv" in root.parts:
            continue  # a root inside the venv is site-packages: pinned by uv.lock
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(name for name in dirnames if name not in _EXCLUDED_DIRS)
            for name in filenames:
                if not name.endswith(CODE_EXTENSIONS):
                    continue
                path = Path(dirpath, name).resolve()
                if ".venv" in path.parts:
                    continue  # symlink into the venv: still site-packages, still pinned
                try:
                    digest = hashlib.sha256(path.read_bytes()).hexdigest()
                except OSError:
                    found[str(path)] = {"path": str(path), "sha256": None, "deleted": True}
                    continue
                found[str(path)] = {"path": str(path), "sha256": digest}
    for module in list(sys.modules.values()):
        #: The one import-state input left, deliberately: a rebuilt-in-place
        #: extension leaves the live mapping pointing at an unlinked inode
        #: with no file left to enumerate. Name it `deleted`, as before; this
        #: can only fire on an already-drifted tree, and only toward refusal.
        name = getattr(module, "__file__", None)
        if not isinstance(name, str) or not name.endswith(CODE_EXTENSIONS):
            continue
        path = Path(name).resolve()
        if ".venv" in path.parts or not any(path.is_relative_to(root) for root in roots):
            continue
        if str(path) not in found and not path.exists():
            found[str(path)] = {"path": str(path), "sha256": None, "deleted": True}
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
    if isinstance(value, float) and not math.isfinite(value):
        #: `allow_nan=False` below would crash a launch on a TOML `inf`; name it instead.
        return str(value)
    if isinstance(value, (set, frozenset)):
        return sorted((_canonical(item) for item in value), key=repr)
    if dataclasses.is_dataclass(value):
        return _canonical(dataclasses.asdict(value))  # type: ignore[arg-type]
    if isinstance(value, dict):
        return {key: _canonical(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    return value


def _scan(root: Path) -> dict[str, Any]:
    """The shared measurement: head, branch, dirty list, untracked imports, tree digest.

    The digest reads file contents only: tracked paths (a deleted one still
    names itself `missing`) unioned with untracked unignored files on disk, so
    the index and the import state cannot move it. Untracked imports are still
    reported for the journal record. Compiled extension files under the roots
    contribute their content hash (filesystem enumeration, `.venv` excluded;
    see `_extensions`), so a rebuilt `.so` changes the digest the load-time
    check compares, imported or not.
    """
    head = (_git(root, "rev-parse", "HEAD") or "").strip()
    branch = (_git(root, "rev-parse", "--abbrev-ref", "HEAD") or "").strip()
    head_blobs = _head_blobs(root)
    tracked = [path for path in _tracked(root) if not _noise(path)]
    present = _others(root)
    if not tracked and not present and _git(root, "rev-parse", "--git-dir") is None:
        present = _walk(root)
    dirty: list[dict[str, str]] = []
    entries: dict[str, str] = {}
    for relative in tracked:
        blob = _blob(root / relative)
        entries[relative] = blob
        if head_blobs.get(relative) != blob:
            dirty.append({"path": relative, "blob": blob})
    for relative in present:
        entries.setdefault(relative, _blob(root / relative))
    package_dirs = [
        _package_dir(name) for name in ("dormouse_train", "dormouse_core", "dormouse_kernels")
    ]
    extensions = _extensions(_project_roots(root, package_dirs))
    ext_lines: list[str] = []
    for ext in extensions:
        try:
            shown = str(Path(ext["path"]).relative_to(root))
        except ValueError:
            shown = str(ext["path"])
        ext_lines.append(f"ext:{shown}:{ext.get('sha256') or 'deleted'}")
    if not entries and not ext_lines:
        raise LoudError(
            f"no source files found under {root}: an empty tree has no code identity",
            "run from a checkout that contains source files; refusing to stamp the "
            "hash of nothing, which every other empty tree would share",
        )
    untracked = _imported_files(root, set(tracked))
    lines = [f"{path}:{entries[path]}" for path in sorted(entries)]
    joined = "\n".join(lines + sorted(ext_lines))
    return {
        "head": head,
        "branch": branch,
        "dirty_tracked": dirty,
        "untracked_imported": untracked,
        "extensions": extensions,
        "tree_sha256": hashlib.sha256(joined.encode()).hexdigest(),
    }


def tree_sha256(root: Path | None = None) -> str:
    """The digest of the checkout's code, as a run start or a checkpoint load sees it.

    A function of file contents (extension files included, enumerated from
    the filesystem) only: identical trees digest identically whatever was
    imported or staged. An empty file set raises `LoudError` instead of
    colliding on `sha256("")`.
    """
    base = (root or default_root()).resolve()
    digest: str = _scan(base)["tree_sha256"]
    return digest


def code_stamp(root: Path | None = None) -> dict[str, Any]:
    """The flat checkpoint stamp `load()` compares: digest, commit, dirty flag.

    This is the one canonical stamp shape. `code_identity()`'s nested record is
    for the journal; `checkpoint.save` flattens it if handed one, and this
    producer never creates the nested form.
    """
    base = (root or default_root()).resolve()
    scan = _scan(base)
    return {
        "tree_sha256": scan["tree_sha256"],
        "head": scan["head"],
        "dirty": bool(scan["dirty_tracked"]),
    }


def code_identity(
    config: Any,
    *,
    config_path: str | Path | None = None,
    device: torch.device | str | None = None,
    root: Path | None = None,
) -> dict[str, Any]:
    """One JSON record of the code, the config and the imports behind a run."""
    base = (root or default_root()).resolve()
    scan = _scan(base)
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
            "extensions": scan["extensions"],
        },
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "device": str(device or ("cuda" if torch.cuda.is_available() else "cpu")),
        "cuda": torch.version.cuda,
    }
