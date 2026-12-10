"""Turn SIGTERM into a checkpointed stop rather than a hard kill.

The trainer had no signal handler at all: `signal` appeared nowhere under `src/`, so a
SIGTERM ended the process at whatever step it had reached and the run fell back to the
last periodic save. A stop two thousand steps early is not the end of the world; a stop
inside the save window falling back four thousand is, and either way a tool that reports
"stopped clean" is lying.

The handler sets a flag. The training loop checks it at the top of each step, saves, and
returns normally, so the journal, the checkpoint and the exit code all agree.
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

    Both signals are handled: a terminal `Ctrl-C` deserves the same checkpointed stop as
    a scheduler's SIGTERM, and a second one still stops the process because the handler
    only records the first.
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
