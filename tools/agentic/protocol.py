"""The one chat/tool protocol shared by the server, the corpus and the trainer.

`render_chat` from `dormouse_train.data.sft` is the only template. This module only
decides what goes *inside* a turn: a tool call is a literal `<tool_call>` block whose
payload is `{"name": ..., "arguments": ...}`, and a tool result is a user turn with a
`Tool result` header. The SFT builder and the OpenAI server both call these functions,
so a trajectory produced by any harness is valid training text for the model the server
serves.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence

from dormouse_core.errors import LoudError

__all__ = [
    "STRUCTURAL_MARKERS",
    "SYSTEM",
    "TOOLS",
    "parse_tool_call",
    "render_messages",
    "render_tool_result",
    "serialize_tool_call",
]

#: The delimiters a rendered turn is built from, spelled once. Each is exactly one id in
#: `tokenizer32k_atomic.json`; `tests/test_structural_tokens.py` refuses a tokenizer where
#: any is not, because a marker split across ids is a call or a stop the model must spell
#: right over several decisions instead of one.
TOOL_CALL_OPEN = "<tool_call>"
TOOL_CALL_CLOSE = "</tool_call>"
THINK_OPEN = "<|think|>"
THINK_CLOSE = "<|/think|>"
ROLE_SYSTEM = "<|system|>"
ROLE_USER = "<|user|>"
ROLE_ASSISTANT = "<|assistant|>"
ROLE_END = "<|end|>"
ROLE_TOOL = "<|tool|>"

#: The one list a tokenizer is generated from (`tools/build_tokenizer.py`). The order is
#: also the id order: a marker added here is appended after the last existing row, so the
#: four rows the live tokenizer already carries keep 32768-32771 and the five new markers
#: take 32773-32777. Never reorder: ids are a checkpoint contract, not a preference.
#: `<|result|>` is retired: the row stays dead at 32772 and the id is never reused.
STRUCTURAL_MARKERS: tuple[str, ...] = (
    ROLE_USER,
    ROLE_ASSISTANT,
    ROLE_END,
    ROLE_TOOL,
    TOOL_CALL_OPEN,
    TOOL_CALL_CLOSE,
    ROLE_SYSTEM,
    THINK_OPEN,
    THINK_CLOSE,
)

TOOLS = {
    "shell": {"command": "the shell command to run"},
    "read": {
        "filePath": "path to read",
        "offset": "optional 1-based line",
        "limit": "optional lines",
    },
    "write": {"filePath": "path to write", "content": "full file content"},
    "edit": {"filePath": "path", "oldString": "exact text", "newString": "replacement"},
    "glob": {"pattern": "glob pattern", "path": "optional directory"},
    "grep": {"pattern": "regex", "path": "optional directory", "include": "optional glob"},
    "list": {"path": "directory"},
}

SYSTEM = (
    "You are a terminal agent working in the current directory. Every path you pass to a "
    "tool is relative to that directory; never use absolute paths. Use the shell tool to "
    "inspect and change files. Reply with one tool call at a time, in exactly this form "
    'and nothing else: <tool_call>{"name":"shell","arguments":{"command":"ls"}}</tool_call>. '
    "Never put a tool call in a markdown fence. After a tool result, call another tool or "
    "reply with exactly DONE when the task is complete."
)

_CALL = re.compile(
    re.escape(TOOL_CALL_OPEN) + r"\s*(\{.*?\})\s*" + re.escape(TOOL_CALL_CLOSE), re.DOTALL
)
#: The TUI puts the exit inside the content (demo-tui/src/episode.ts:151): `exit 1\n<output>`.
_EXIT_PREFIX = re.compile(r"^exit (-?\d+)\n")


def serialize_tool_call(name: str, arguments: Mapping[str, object]) -> str:
    """Render one call as the exact text an assistant turn carries."""
    payload = {"name": name, "arguments": dict(arguments)}
    return TOOL_CALL_OPEN + json.dumps(payload, ensure_ascii=False) + TOOL_CALL_CLOSE


def parse_tool_call(text: str) -> tuple[str, dict[str, object]] | None:
    """Return the first well-formed call in `text`, or None.

    A malformed block is not a call: the server must return a text turn so the harness
    sees a model that failed to call a tool, not a fabricated success.
    """
    for match in _CALL.finditer(text):
        try:
            payload = json.loads(match.group(1))
        except ValueError:
            continue
        if not isinstance(payload, dict):
            continue
        name = payload.get("name")
        arguments = payload.get("arguments")
        if isinstance(name, str) and name and isinstance(arguments, dict):
            return name, arguments
    return None


def render_tool_result(exit_code: int, output: str) -> str:
    """The one user turn a tool result becomes, shared by training, evaluation, serving.

    An exit that is not an integer has no header: render `None` and the corpus carries a
    dialect the harness never sends.
    """
    if not isinstance(exit_code, int) or isinstance(exit_code, bool):
        raise LoudError(
            "a tool result has no integer exit_code, so its header cannot be rendered",
            "pass the exit code as an integer; there is no header without it",
        )
    return f"Tool result (exit {exit_code}):\n{output}"


def _tool_text(message: Mapping[str, object]) -> str:
    """Flatten an OpenAI tool result into the user turn the model reads.

    The exit code is accepted from either place the wire uses, in this order: an integer
    `exit_code` field, or the `exit N\n` prefix the TUI actually writes into the content.
    A parsed prefix is stripped so the model reads `Tool result (exit N):` and the output,
    not the exit twice. A message with neither is refused: a sentinel would be a dialect
    the model never saw.
    """
    content = message.get("content", "")
    if isinstance(content, list):
        content = "".join(
            str(part.get("text", "")) for part in content if isinstance(part, Mapping)
        )
    text = "" if content is None else str(content)
    exit_code = message.get("exit_code")
    if isinstance(exit_code, int) and not isinstance(exit_code, bool):
        return render_tool_result(exit_code, text)
    match = _EXIT_PREFIX.match(text)
    if match is not None:
        return render_tool_result(int(match.group(1)), text[match.end() :])
    raise LoudError(
        "a live tool result carries neither an integer exit_code field nor an 'exit N\\n' "
        "content prefix",
        "send exit_code as an integer, or content 'exit 2\\n<output>' the way the TUI writes it",
    )


def render_messages(messages: Sequence[Mapping[str, object]]) -> list[dict[str, str]]:
    """Convert OpenAI chat messages into the roles `render_chat` accepts.

    Assistant tool_calls are appended to the assistant content as `<tool_call>` blocks,
    in call order, so a live request and a training document cannot drift. Tool turns
    become user turns: the training template has three roles and a tool result is
    information the model must read, not a privileged role.
    """
    out: list[dict[str, str]] = []
    for message in messages:
        role = str(message.get("role", ""))
        if role == "tool":
            out.append({"role": "user", "content": _tool_text(message)})
            continue
        if role not in {"system", "user", "assistant"}:
            continue
        content = message.get("content", "")
        if isinstance(content, list):
            content = "".join(
                str(part.get("text", "")) for part in content if isinstance(part, Mapping)
            )
        text = "" if content is None else str(content)
        if role == "assistant":
            calls = message.get("tool_calls") or []
            blocks = []
            for call in calls:
                if not isinstance(call, Mapping):
                    continue
                function = call.get("function") or {}
                if not isinstance(function, Mapping):
                    continue
                name = function.get("name")
                raw = function.get("arguments", "{}")
                try:
                    arguments = json.loads(raw) if isinstance(raw, str) else raw
                except ValueError:
                    arguments = {}
                if isinstance(name, str) and isinstance(arguments, dict):
                    blocks.append(serialize_tool_call(name, arguments))
            if blocks:
                text = (text + "\n" if text.strip() else "") + "\n".join(blocks)
        out.append({"role": role, "content": text})
    return out
