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

__all__ = [
    "MISSING_EXIT",
    "SYSTEM",
    "TOOLS",
    "parse_tool_call",
    "render_messages",
    "render_tool_result",
    "serialize_tool_call",
]

#: A harness may record a tool result without an exit code. It still has to print an
#: integer: `None` became the literal `null` in training, while evaluation can only ever
#: emit an integer. -1 is outside every code the evaluation tools return (0, 1, 124).
MISSING_EXIT = -1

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

_CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


def serialize_tool_call(name: str, arguments: Mapping[str, object]) -> str:
    """Render one call as the exact text an assistant turn carries."""
    payload = {"name": name, "arguments": dict(arguments)}
    return "<tool_call>" + json.dumps(payload, ensure_ascii=False) + "</tool_call>"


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
    """The one user turn a tool result becomes, shared by training, evaluation, serving."""
    return f"Tool result (exit {exit_code}):\n{output}"


def _tool_text(message: Mapping[str, object]) -> str:
    """Flatten an OpenAI tool result into the user turn the model reads.

    The exit code travels as an `exit_code` field when the client sends one; a client
    that does not (OpenCode does not) renders the same `MISSING_EXIT` sentinel the SFT
    builder writes, so the live prompt cannot drift from the corpus.
    """
    content = message.get("content", "")
    if isinstance(content, list):
        content = "".join(
            str(part.get("text", "")) for part in content if isinstance(part, Mapping)
        )
    exit_code = message.get("exit_code")
    if not isinstance(exit_code, int) or isinstance(exit_code, bool):
        exit_code = MISSING_EXIT
    return render_tool_result(exit_code, str(content))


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
