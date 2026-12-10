"""One card, one run.

Every time a second training process shared the card this session it cost the first one
about twenty percent of its throughput, and twice it cost a measurement that then could
not be trusted. Prompt text did not hold, so the rule is enforced where it is cheap to
check: a claim file next to the home directory names the process that owns the card, and
a second *different* run refuses to start until that process is gone.

Tests and short CPU arms set `DORMOUSE_ALLOW_SHARED=1`; a run that shares on purpose says
so.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

__all__ = ["CLAIM", "claim", "release"]

CLAIM = Path(os.environ.get("DORMOUSE_GPU_CLAIM", "~/.dormouse-gpu-holder")).expanduser()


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


def claim(out_dir: str | Path) -> None:
    """Record this process as the card's owner, or refuse.

    A stale claim from a dead process is taken over silently: a crash must not wedge the
    next run. A live claim held by another training process is a refusal with the pid, so
    the message says who to stop rather than "busy".
    """
    if os.environ.get("DORMOUSE_ALLOW_SHARED") == "1":
        return
    me = os.getpid()
    if CLAIM.exists():
        try:
            pid = int(CLAIM.read_text().split()[0])
        except (ValueError, IndexError, OSError):
            #: An empty claim is the window between exclusive create and the write that
            #: fills it. Reading it as stale let a second process delete a live claim:
            #: two of eight won one round of a barrier test. Only a claim that has stayed
            #: empty past a grace period is treated as a crash artifact.
            try:
                age = time.time() - CLAIM.stat().st_mtime
            except OSError:
                age = 0.0
            if age < 60.0:
                raise RuntimeError(
                    f"the card is being claimed right now ({CLAIM} is empty and {age:.1f}s "
                    "old): another process is in the middle of claiming it"
                ) from None
            pid = 0
        if pid and pid != me and _alive(pid):
            cmdline = ""
            try:
                cmdline = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode()
            except OSError:
                pass
            raise RuntimeError(
                f"the card is held by pid {pid} ({cmdline.strip()[:120]}): one card runs "
                f"one training job, and sharing it costs about twenty percent of the "
                f"first run's throughput. Stop that process, or set "
                f"DORMOUSE_ALLOW_SHARED=1 to share deliberately. Claim file: {CLAIM}"
            )
    #: Exclusive create, not write: eight processes started together all read "absent"
    #: and all wrote, so six of eight trained on one card in every round of a barrier
    #: test. `O_EXCL` makes exactly one win and the rest read the winner's claim.
    payload = f"{me} {time.time():.0f} {Path(out_dir)}\n"
    for attempt in range(3):
        try:
            handle = os.open(CLAIM, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            #: Someone won the race between the read above and this create.
            try:
                pid = int(CLAIM.read_text().split()[0])
            except (ValueError, IndexError, OSError):
                pid = 0
            if pid and pid != me and _alive(pid):
                raise RuntimeError(
                    f"the card is held by pid {pid}: another process claimed it while this "
                    f"one was starting. Claim file: {CLAIM}"
                ) from None
            if attempt == 2:
                raise
            #: A stale claim from a dead process: remove it and try again.
            try:
                CLAIM.unlink()
            except OSError:
                pass
            continue
        with os.fdopen(handle, "w") as file:
            file.write(payload)
        #: Read the claim back and confirm it names this process. The exclusive create is
        #: correct, but a takeover path can still replace the file underneath a winner;
        #: a post-condition makes that impossible to miss, because only the process whose
        #: pid is in the file may train.
        try:
            if int(CLAIM.read_text().split()[0]) != me:
                raise RuntimeError(
                    f"another process claimed the card while this one was writing: "
                    f"{CLAIM} now names someone else. Refusing to train."
                )
        except (ValueError, IndexError, OSError) as exc:
            raise RuntimeError(f"the claim at {CLAIM} is unreadable after writing: {exc}") from exc
        break
    #: A process that ends without releasing leaves a claim whose pid is dead, which the
    #: next run takes over; this only makes the common path tidy.
    import atexit

    atexit.register(release)


def release() -> None:
    """Drop the claim if this process owns it; a no-op otherwise."""
    try:
        pid = int(CLAIM.read_text().split()[0])
    except (ValueError, IndexError, OSError):
        return
    if pid == os.getpid():
        try:
            CLAIM.unlink()
        except OSError:
            pass
