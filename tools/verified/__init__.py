"""Procedurally generated tasks whose answers are exact and cheap to check.

Every task is a `Task`: a prompt, a worked target, and the seed that produced it.
The target is never a copy of the prompt; it is the trace of the rule being exercised.
"""

from __future__ import annotations

from .tasks import KINDS, Task, make_task
from .verify import VerificationError, verify

__all__ = ["KINDS", "Task", "VerificationError", "make_task", "verify"]
