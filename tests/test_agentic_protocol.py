"""One tool result, one string: training, evaluation and the live server agree.

Training rendered `Tool result (exit None):\nnull` when the event recorded no exit, and
the live server rendered `Tool result:\n...` with no exit at all. Both are now the same
integer line the corpus carries. An exit that cannot be recovered drops the document
instead of inventing a header the live harness never sends.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest
from dormouse_core.errors import LoudError

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools" / "agentic"
sys.path.insert(0, str(TOOLS))

import protocol  # noqa: E402


def _module(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


sft = _module("agentic_sft_exit", TOOLS / "sft.py")
evaluate = _module("agentic_evaluate_exit", TOOLS / "evaluate.py")
serve = _module("serve_openai_exit", ROOT / "tools" / "serve_openai.py")

TASK = {"id": "t", "prompt": "list the files", "files": {}, "split": "train", "family": "list"}
OUTPUT = "a.csv\nb.csv"


def _messages(
    tmp_path: Path,
    exit_code: int | None,
    output: str | None = OUTPUT,
    tool: str = "shell",
) -> list[dict[str, str]] | None:
    state: dict[str, object] = {"status": "completed", "input": {"command": "ls"}}
    if output is not None:
        state["output"] = output
    if exit_code is not None:
        state["metadata"] = {"metadata": {"exit": exit_code}}
    line = {"type": "tool_use", "part": {"tool": tool, "state": state}}
    events = tmp_path / "events.jsonl"
    events.write_text(json.dumps(line) + "\n")
    record = {"task": "t", "rollout": 0, "resolved": True, "events": str(events)}
    return sft.messages_for(record, TASK)


def test_live_sft_and_eval_render_the_same_tool_result(tmp_path: Path) -> None:
    """Same (exit, output) pair, same bytes, and the corpus carries those bytes."""
    expected = "Tool result (exit 3):\n" + OUTPUT
    live = serve.render_messages([{"role": "tool", "content": OUTPUT, "exit_code": 3}])
    assert serve.render_messages is protocol.render_messages
    assert live == [{"role": "user", "content": expected}]
    assert sft.render_tool_result(3, OUTPUT) == expected
    assert evaluate.result_turn(3, OUTPUT) == {"role": "user", "content": expected}
    messages = _messages(tmp_path, 3)
    assert messages is not None
    assert expected in sft.render_chat(messages)


def test_a_non_shell_result_recovers_the_evaluator_exit(tmp_path: Path) -> None:
    """`status` is the same outcome `evaluate._tool_text` turns into 0 for a write."""
    messages = _messages(tmp_path, None, output="Created file successfully: out.txt", tool="write")
    assert messages is not None
    assert evaluate.result_turn(0, "Created file successfully: out.txt") in messages


def test_a_live_tool_message_without_an_exit_code_is_refused() -> None:
    """A missing field is named, never rendered as a sentinel the corpus never saw."""
    with pytest.raises(LoudError, match="exit_code"):
        serve.render_messages([{"role": "tool", "content": OUTPUT}])


def test_an_unrecoverable_exit_drops_the_document_not_none_or_null(tmp_path: Path) -> None:
    """A shell call the harness refused before running has no exit to recover."""
    with pytest.raises(sft._MissingExit):
        _messages(tmp_path, None, output=None)
    live = serve.render_messages([{"role": "tool", "content": OUTPUT, "exit_code": 0}])
    assert "None" not in live[0]["content"]
    assert "\nnull" not in live[0]["content"]
