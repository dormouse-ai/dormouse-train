"""A stop rate over zero judged turns is unknown, and `no_room` is not a judged turn."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("stop_rate", ROOT / "tools" / "stop_rate.py")
assert SPEC and SPEC.loader
stop_rate = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = stop_rate
SPEC.loader.exec_module(stop_rate)


class _Engine:
    """The `Engine` surface `measure` reads, with a scripted stop decision per turn."""

    checkpoint_path = Path("runs/fake/ckpt.pt")
    model_id = "fake"
    step = 7
    stop_text = "<|end|>"
    seq_len = 8

    def __init__(self, stops: list[bool]) -> None:
        self._stops = list(stops)

    def prompt_ids(self, messages: list[dict[str, str]]) -> list[int]:
        #: The prompt text is a digit string, so a test can set the context length.
        return [1] * int(messages[0]["content"])

    def generate(self, ids: list[int], budget: int) -> tuple[list[int], str, int, str]:
        stopped = self._stops.pop(0)
        return [4], "stop" if stopped else "length", 1, "model" if stopped else "budget"


def test_no_room_turns_are_excluded_and_counted_separately() -> None:
    engine = _Engine([True])
    report = stop_rate.measure(
        engine,
        [{"id": "a", "text": "2"}, {"id": "b", "text": "9"}],
        limit=16,
    )
    assert report["prompts"] == 2
    assert report["no_room"] == 1
    assert report["judged"] == 1
    assert report["stopped"] == 1
    assert report["rate"] == 1.0


def test_stop_rate_with_no_judged_turn_is_unknown() -> None:
    engine = _Engine([])
    report = stop_rate.measure(engine, [{"id": "a", "text": "9"}], limit=16)
    assert report["judged"] == 0
    assert report["no_room"] == 1
    assert report["rate"] is None
