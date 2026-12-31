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
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


sft = _module("agentic_sft_exit", TOOLS / "sft.py")
evaluate = _module("agentic_evaluate_exit", TOOLS / "evaluate.py")
serve = _module("serve_openai_exit", ROOT / "tools" / "serve_openai.py")

TASK = {"id": "t", "prompt": "list the files", "files": {}, "split": "train", "family": "list"}
OUTPUT = "a.csv\nb.csv"
#: The only tool-result shape the TUI sends (demo-tui/src/episode.ts:151):
#: `content: \`exit ${result.exitCode}\n${result.output}\``. The exit is inside the content.
TUI_OUTPUT = "a.csv\nb.csv\n"
TUI_CONTENT = "exit 2\n" + TUI_OUTPUT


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


def test_the_exit_code_field_is_used_when_present() -> None:
    live = serve.render_messages([{"role": "tool", "content": OUTPUT, "exit_code": 3}])
    assert live == [{"role": "user", "content": "Tool result (exit 3):\n" + OUTPUT}]


def test_the_tui_exit_prefix_is_parsed_and_stripped() -> None:
    """The TUI writes `exit N\n<output>` as the content; the model must not see it twice."""
    live = serve.render_messages([{"role": "tool", "tool_call_id": "c1", "content": TUI_CONTENT}])
    assert live == [{"role": "user", "content": "Tool result (exit 2):\n" + TUI_OUTPUT}]


def test_neither_an_exit_code_nor_a_prefix_is_refused() -> None:
    """Naming both accepted forms is the whole refusal; no sentinel, no guess."""
    with pytest.raises(LoudError) as caught:
        serve.render_messages([{"role": "tool", "content": OUTPUT}])
    named = str(caught.value)
    assert "exit_code" in named
    assert "exit N" in named


def test_the_tui_message_round_trips_to_the_sft_turn(tmp_path: Path) -> None:
    """Build the message the TUI builds: the trained turn is byte-identical."""
    rendered = serve.render_messages(
        [{"role": "tool", "tool_call_id": "c1", "content": TUI_CONTENT}]
    )[0]["content"]
    messages = _messages(tmp_path, 2, output=TUI_OUTPUT)
    assert messages is not None
    assert messages[3] == {"role": "user", "content": rendered}
    assert rendered in sft.render_chat(messages)


def test_an_unrecoverable_exit_drops_the_document_not_none_or_null(tmp_path: Path) -> None:
    """A shell call the harness refused before running has no exit to recover."""
    with pytest.raises(sft._MissingExit):
        _messages(tmp_path, None, output=None)
    live = serve.render_messages([{"role": "tool", "content": OUTPUT, "exit_code": 0}])
    assert "None" not in live[0]["content"]
    assert "\nnull" not in live[0]["content"]
