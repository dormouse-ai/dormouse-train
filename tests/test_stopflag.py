"""A signalled stop must be a checkpointed stop.

The trainer had no signal handler, so SIGTERM killed the process and the run fell back to
the last periodic save; a tool that then reported "stopped clean" was describing nothing.
"""

from __future__ import annotations

import os
import signal

import pytest

from dormouse_train.train.stopflag import Flag, armed


def test_the_handler_records_rather_than_kills() -> None:
    flag = Flag()
    armed(flag)
    assert flag.set is False
    os.kill(os.getpid(), signal.SIGTERM)
    assert flag.set is True
    assert flag.name() == "SIGTERM"


def test_the_first_signal_wins_and_a_second_is_ignored() -> None:
    flag = Flag()
    flag.request(signal.SIGTERM.value)
    flag.request(signal.SIGINT.value)
    assert flag.name() == "SIGTERM"


def test_an_unset_flag_names_none() -> None:
    assert Flag().name() == "none"


def test_the_trainer_owns_a_flag_and_checks_it() -> None:
    """The mechanism must be wired, not just available."""
    import inspect

    from dormouse_train.train import trainer as trainer_module

    source = inspect.getsource(trainer_module)
    assert "self.stop = _StopFlag()" in source
    assert "if self.stop.set:" in source
    assert 'journal.write("stop"' in source
