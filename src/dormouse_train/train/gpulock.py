"""One card, one run.

A second training process on the same card cost the first about twenty percent of
its throughput, and prompt text did not hold. The claim file's bytes are for humans;
ownership is a `flock(LOCK_EX)` held open for the process lifetime, because a kernel
lock has no read-then-write window: exactly one process holds it, a dead process
releases it, and no unlink can detach it. Tests and short CPU arms set
`DORMOUSE_ALLOW_SHARED=1`. A multi-rank launch claims one file per card, keyed by the
probed device; without a key the base file is used.
"""

from __future__ import annotations

import atexit
import fcntl
import os
import time
from pathlib import Path

from dormouse_core.errors import LoudError

__all__ = ["CLAIM", "claim", "release"]

CLAIM = Path(os.environ.get("DORMOUSE_GPU_CLAIM", "~/.dormouse-gpu-holder")).expanduser()

#: The descriptor whose lock makes this process the owner; None when it owns nothing.
_HELD: int | None = None
#: The device key that descriptor was claimed for; a second, different key is a bug.
_HELD_KEY: str | None = None


def _record(fd: int) -> str:
    """The bytes currently in the claim, read without moving the file's offset."""
    try:
        return os.pread(fd, 4096, 0).decode("utf-8", "replace").strip()
    except OSError:
        return ""


def _alive(pid: int) -> bool:
    """Whether `pid` is a live process, without signalling it."""
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _cmdline(pid: int) -> str:
    try:
        return Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode()
    except OSError:
        return ""


def _is_trainer(pid: int) -> bool:
    """Whether the live `pid` is a dormouse trainer, not a reused pid."""
    words = _cmdline(pid).split()
    return any(
        Path(word).name in {"dorm", "dorm-train", "dormouse_train"} or "dormouse_train" in word
        for word in words
    )


def _owner_note(record: str) -> str:
    """Who the bytes say owns the card, and how old that claim is."""
    parts = record.split()
    if not parts:
        return "the claim names no pid (another process is in the middle of claiming it)"
    try:
        pid = int(parts[0])
    except ValueError:
        return f"the claim is unreadable ({record[:120]!r})"
    claimed_at = 0.0
    if len(parts) > 1:
        try:
            claimed_at = float(parts[1])
        except ValueError:
            claimed_at = 0.0
    note = f"pid {pid}"
    if not _alive(pid):
        note += " (no such process: the claim is held by an unnamed process)"
    elif not _is_trainer(pid):
        note += f" ({_cmdline(pid).strip()[:120] or 'no command line'}; not a trainer)"
    if claimed_at <= 0:
        note += ", claimed before the start time was recorded"
    else:
        note += f", claimed {max(0.0, time.time() - claimed_at):.0f}s ago"
    return note


def _claim_path(device_key: str | None) -> Path:
    """The claim file for one card: the base path, suffixed by the device key when known."""
    if not device_key:
        return CLAIM
    return CLAIM.with_name(f"{CLAIM.name}.{device_key}")


def _refusal(record: str, path: Path) -> str:
    return (
        f"the card is held by {_owner_note(record)}: one card runs one training job, and "
        f"sharing it costs about twenty percent of the first run's throughput. Stop that "
        f"process; if it is not a trainer, delete {path} (the timestamp says when the "
        f"claim was written and a claim older than its holder's process is stale); or set "
        f"DORMOUSE_ALLOW_SHARED=1 to share deliberately."
    )


def claim(out_dir: str | Path, device_key: str | None = None) -> None:
    """Record this process as the card's owner, or refuse.

    A claim from a dead process is taken over silently (the kernel dropped its lock);
    a live lock is a refusal naming the owner's pid. `device_key` selects the card's
    file; omitting it keeps the base file world=1 runs and tools use. Holding one key
    and asking for another is a bug and is refused.
    """
    global _HELD, _HELD_KEY
    if os.environ.get("DORMOUSE_ALLOW_SHARED") == "1":
        return
    if _HELD is not None:
        #: Already ours: a second flock on another descriptor would block against the
        #: first and the process would refuse itself. A *different* key means the
        #: caller thinks it owns two cards; refuse rather than silently drop one.
        if device_key != _HELD_KEY:
            raise LoudError(
                f"this process already holds the claim for device {_HELD_KEY!r}, "
                f"asked for {device_key!r}",
                "one training process owns exactly one card; split the ranks"
                " into separate processes",
            )
        return
    path = _claim_path(device_key)
    fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        #: Another live process holds the lock. Its bytes were written after the lock
        #: was taken, so an empty read here means that process is mid-write, not stale.
        record = _record(fd)
        os.close(fd)
        raise RuntimeError(_refusal(record, path)) from None
    except BaseException:
        os.close(fd)
        raise
    #: The lock is ours. Whatever the file held was a claim whose process is gone (or a
    #: foreign pid that never held a lock); it is a crash artifact, not an owner.
    payload = f"{os.getpid()} {time.time():.0f} {Path(out_dir)}\n"
    try:
        os.ftruncate(fd, 0)
        os.lseek(fd, 0, os.SEEK_SET)
        os.write(fd, payload.encode())
        os.fsync(fd)
    except BaseException:
        os.close(fd)
        raise
    _HELD = fd
    _HELD_KEY = device_key
    atexit.register(release)


def release() -> None:
    """Drop this process's claim; a no-op when it owns nothing.

    The file is emptied, not unlinked: unlinking while a waiter holds the old inode
    lets the waiter and a third process own different files at the same path.
    """
    global _HELD, _HELD_KEY
    if _HELD is None:
        return
    fd, _HELD = _HELD, None
    _HELD_KEY = None
    try:
        # ponytail: the truncate happens before LOCK_UN, so a claimant that loses the
        # lock in that window is refused with "the claim names no pid". That is
        # fail-closed for microseconds: it cannot start a second run, and the next
        # attempt succeeds once the lock drops. Unlocking first would let a claimant
        # write its payload and then be wiped by this truncate, which is worse.
        os.ftruncate(fd, 0)
        os.fsync(fd)
        fcntl.flock(fd, fcntl.LOCK_UN)
    except OSError:
        pass
    finally:
        os.close(fd)
