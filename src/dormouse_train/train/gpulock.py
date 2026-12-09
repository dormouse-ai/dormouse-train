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
    CLAIM.write_text(f"{me} {time.time():.0f} {Path(out_dir)}\n")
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
