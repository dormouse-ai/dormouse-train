"""Turn SIGTERM into a checkpointed stop rather than a hard kill.

A SIGTERM used to end the process wherever it was, falling back to the last
periodic save. The handler only sets a flag; the loop checks it at the top of each
step, saves, and returns normally, so journal, checkpoint and exit code agree.
"""

from __future__ import annotations

import signal
from types import FrameType

__all__ = ["Flag", "armed"]

_REQUESTS: list[int] = []


class Flag:
    """A one-way request to stop, set from a signal handler."""

    def __init__(self) -> None:
        """Start unset, with no signal installed."""
        self.reason: int | None = None

    def request(self, signum: int) -> None:
        """Record the first request; a second signal is ignored so cleanup can run."""
        if self.reason is None:
            self.reason = int(signum)

    @property
    def set(self) -> bool:
        """Whether a stop has been requested."""
        return self.reason is not None

    def name(self) -> str:
        """The signal's name, for the journal line."""
        if self.reason is None:
            return "none"
        try:
            return signal.Signals(self.reason).name
        except ValueError:
            return str(self.reason)


def armed(flag: Flag) -> None:
    """Install handlers for SIGTERM and SIGINT that set `flag` instead of dying.

    A second signal still stops the process because the handler records only the first.
    """

    def handler(signum: int, _frame: FrameType | None) -> None:
        flag.request(signum)

    for signum in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(signum, handler)
        except (ValueError, OSError):
            #: Not the main thread, or a platform without the signal: the run simply
            #: keeps the old behaviour rather than failing to start.
            continue
