"""A signalled stop must be a checkpointed stop.

The trainer had no signal handler, so SIGTERM killed the process and the run fell back to
the last periodic save; a tool that then reported "stopped clean" was describing nothing.
"""

from __future__ import annotations

import os
import signal
from pathlib import Path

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


def test_the_trainer_stops_at_the_next_boundary_and_saves_it(tmp_path: Path) -> None:
    """A raised flag must end in a checkpoint and a `stop` journal line, not a hard kill."""
    from dormouse_core.journal import Journal
    from test_trainer import tiny_config

    from dormouse_train.train.checkpoint import load
    from dormouse_train.train.trainer import Trainer

    config = tiny_config(tmp_path, name="stop", steps=3)
    trainer = Trainer(config, steps=3, device="cpu")
    assert trainer.stop.set is False, "a run must start unstopped"
    trainer.stop.request(signal.SIGTERM.value)
    trainer.run()

    records = Journal.open(config.train.out / "run.jsonl").records
    stops = [record for record in records if record["kind"] == "stop"]
    assert len(stops) == 1
    assert stops[0]["step"] == 0, "the flag was only read after the step's work"
    assert stops[0]["signal"] == "SIGTERM"
    assert stops[0]["saved"] is True
    assert load(config.train.out / "ckpt.pt").step == 0
    assert not [record for record in records if record["kind"] == "step"], (
        "the loop trained through the raised flag"
    )
