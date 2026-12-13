"""Convert a version-1 checkpoint to the version-2 payload.

Version 2 stores the config as plain data so `torch.load(weights_only=True)` can read the
file, which means a shared checkpoint cannot execute code. A version-1 file keeps `Path`
objects, and the safe loader refuses it.

This reads the old file with `weights_only=True` plus a `PosixPath` allowlist (the only
non-primitive global a Linux v1 file carries), converts the config, and writes the new
payload beside it. Any other global is refused; there is no unsafe fallback.

    python tools/migrate_checkpoint.py runs/flagship_100m_loop2/ckpt.pt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path, PosixPath

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dormouse_train.train.checkpoint import VERSION, _plain


def migrate(path: Path, *, keep: bool = False) -> Path:
    """Rewrite one checkpoint in the version-2 layout and verify it loads safely."""
    with torch.serialization.safe_globals([PosixPath]):
        raw = torch.load(path, map_location="cpu", weights_only=True)
    payload = {
        "version": VERSION,
        "step": raw["step"],
        "config": _plain(raw["config"]),
        "model": raw["model"],
        "optimizer": raw["optimizer"],
    }
    target = path if not keep else path.with_suffix(".v1.pt")
    temporary = path.with_suffix(".migrating.pt")
    torch.save(payload, temporary)
    check = torch.load(temporary, map_location="cpu", weights_only=True)
    if check["version"] != VERSION:
        raise SystemExit(f"converted file reports version {check['version']}, expected {VERSION}")
    if keep:
        path.rename(target)
    temporary.replace(path)
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoints", nargs="+", type=Path)
    parser.add_argument("--keep", action="store_true", help="keep the old file as .v1.pt")
    args = parser.parse_args()
    for checkpoint in args.checkpoints:
        migrate(checkpoint, keep=args.keep)
        print(f"migrated {checkpoint}")


if __name__ == "__main__":
    main()
