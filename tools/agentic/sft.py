"""Build the agentic SFT bin from successful, stopped trajectories.

Only `resolved` trajectories from the train task split are supervised. The assistant turns
are the tool calls the harness actually executed and the final `DONE`; tool results become
user turns, because the training template has exactly three roles. `render_chat` is the
only renderer, and `assistant_mask` from the training loader measures the supervised share
after tokenization, so the reported fraction is the fraction the trainer will use.

    python tools/agentic/sft.py --label bonsai

The held-out task trajectories are written to `heldout.bin` and never enter `train.bin`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from protocol import SYSTEM, render_tool_result, serialize_tool_call  # noqa: E402
from sft_encode import encode_chat as _encode  # noqa: E402

from dormouse_train.data.sft import (  # noqa: E402
    ASSISTANT,
    END,
    assistant_mask,
    render_chat,
)

__all__ = ["build"]

RESERVED = ("<|system|>", "<|user|>", "<|assistant|>", "<|end|>")

#: Every rollout ran in its own teacher workspace. The model must never see that path:
#: at inference the workspace is different, and an absolute path learned here is dead.
_WORKSPACE = re.compile(r"/tmp/opencode/agentic/ws/[^/\s]+/[^/\s]+/r\d+")
_RELATIVE = re.compile(r"(?<![\w.])\./")
#: A trajectory that still carries any absolute path is not a transferable demonstration.
_ABSOLUTE = re.compile(r"(?<![\w.])/(?:home|tmp|mnt|Users|root|opt|var|usr)/")


def _relative(text: str) -> str:
    """Rewrite a teacher workspace path to a path relative to the run directory."""
    text = _WORKSPACE.sub(".", text)
    return _RELATIVE.sub("", text)


def _arguments(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Normalise one call's arguments; drop the harness-only `workdir` key."""
    cleaned: dict[str, Any] = {}
    for key, value in arguments.items():
        if key == "workdir":
            continue
        cleaned[key] = _value(value)
    return cleaned


def _value(value: Any) -> Any:
    if isinstance(value, str):
        return _relative(value)
    if isinstance(value, dict):
        return {key: _value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_value(item) for item in value]
    return value


def _clean(text: str) -> str:
    """A tool result must not smuggle a role marker into the training stream."""
    for marker in RESERVED:
        text = text.replace(marker, marker.replace("|", " |"))
    return text


def _events(path: Path) -> list[dict[str, Any]]:
    items = []
    for line in path.read_text(errors="replace").splitlines():
        try:
            item = json.loads(line)
        except ValueError:
            continue
        if isinstance(item, dict):
            items.append(item)
    return items


class _MissingExit(Exception):
    """A tool result whose exit the event does not record; its document is dropped."""


def _tool_exit(part: dict[str, Any]) -> int | None:
    """The exit the event records, or the one its shape determines.

    Non-shell tools are not a subprocess: `evaluate._tool_text` returns 0 for a completed
    operation and 1 for a refused one, and the event records that same outcome as
    `status`. Reading it back is recovery of the evaluator's own convention.
    """
    state = part.get("state") or {}
    metadata = state.get("metadata") or {}
    inner = metadata.get("metadata") or {}
    value = inner.get("exit", metadata.get("exit"))
    if isinstance(value, int):
        return value
    if part.get("tool") != "shell" and state.get("status") in {"completed", "error"}:
        return 0 if state.get("status") == "completed" else 1
    return None


def messages_for(record: dict[str, Any], task: dict[str, Any]) -> list[dict[str, str]] | None:
    """Replay one event stream as the exact chat the model is trained to produce.

    The final turn is normalised to `DONE`: a resolved task with an unstopped stream is
    still a task the trainer should learn to end, and the harness ends on text without a
    tool call. A trajectory with no executed tool call is not agentic training data.
    """
    events = _events(Path(record["events"]))
    turns: list[dict[str, str]] = [{"role": "system", "content": SYSTEM}]
    turns.append({"role": "user", "content": _relative(task["prompt"])})
    calls = 0
    pending_text: list[str] = []
    for event in events:
        kind = event.get("type")
        part = event.get("part") or {}
        if kind == "text":
            text = part.get("text")
            if isinstance(text, str) and text.strip():
                pending_text.append(text.strip())
        elif kind == "tool_use":
            state = part.get("state") or {}
            name = part.get("tool")
            arguments = state.get("input")
            if not isinstance(name, str) or not isinstance(arguments, dict):
                continue
            if state.get("status") not in {"completed", "error"}:
                continue
            content = "\n".join(pending_text)
            # A tool call may not open the assistant turn with `<`: the tokenizer fuses
            # the marker's `>` with that `<`, and `assistant_mask` then loses the whole
            # turn (only `DONE` was supervised, 1.9 % instead of the true share). A short
            # lead-in keeps the boundary token separate and is also what the harness sees.
            if not content or content.startswith("<"):
                content = "Running the command.\n" + content
            block = serialize_tool_call(name, _arguments(name, arguments))
            turns.append({"role": "assistant", "content": content + "\n" + block})
            pending_text = []
            output = state.get("output")
            #: An absent output is not JSON `null`: a rejected call has nothing to say, and
            #: the literal `null` is a token shape the evaluation tools never send.
            if output is None:
                output = ""
            elif not isinstance(output, str):
                output = json.dumps(output, ensure_ascii=False)
            output = _relative(output)
            exit_code = _tool_exit(part)
            #: A shell call the harness refused before running (`providerResult.executed`
            #: false) has no exit anywhere in the event. Inventing one would train on a
            #: header the live harness, which ran the command, can never send: drop it.
            if exit_code is None:
                raise _MissingExit
            turns.append(
                {
                    "role": "user",
                    "content": _clean(render_tool_result(exit_code, output[:4000])),
                }
            )
            calls += 1
    if calls == 0:
        return None
    turns.append({"role": "assistant", "content": "DONE"})
    return turns


def _task_identity(task: dict[str, Any]) -> str:
    """The seeded task is prompt plus initial workspace; the prompt alone is template-shared."""
    body = task["prompt"] + "\0" + json.dumps(task.get("files", {}), sort_keys=True)
    return hashlib.sha256(body.encode()).hexdigest()


def build(
    label: str, out: Path, tasks_path: Path, tokenizer_path: Path | None = None
) -> dict[str, Any]:
    tasks = {
        row["id"]: row
        for row in (
            json.loads(line) for line in tasks_path.read_text().splitlines() if line.strip()
        )
    }
    heldout_identity = {
        _task_identity(task) for task in tasks.values() if task["split"] == "heldout"
    }
    train_identity = {_task_identity(task) for task in tasks.values() if task["split"] == "train"}
    leaked_identity = heldout_identity & train_identity
    index = out / "trajectories" / f"{label}.jsonl"
    records = [json.loads(line) for line in index.read_text().splitlines() if line.strip()]
    unique: dict[Any, dict[str, Any]] = {}
    for record in records:
        key = record.get("events") or (record.get("task"), record.get("rollout"))
        unique[key] = record
    records = list(unique.values())
    from tokenizers import Tokenizer

    tokenizer_path = tokenizer_path or ROOT.parent / "app" / "tokenizer32k.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    assistant_ids = tokenizer.encode(ASSISTANT, add_special_tokens=False).ids
    end_ids = tokenizer.encode(END, add_special_tokens=False).ids

    train_ids: list[int] = []
    hold_ids: list[int] = []
    train_bytes = 0
    hold_bytes = 0
    docs: list[dict[str, Any]] = []
    hold_docs: list[dict[str, Any]] = []
    skipped = {
        "unresolved": 0,
        "no_call": 0,
        "no_task": 0,
        "empty": 0,
        "duplicate": 0,
        "heldout_leak": 0,
        "absolute_path": 0,
        "missing_exit": 0,
    }
    seen_text: set[str] = set()

    for record in records:
        task = tasks.get(record.get("task"))
        if task is None:
            skipped["no_task"] += 1
            continue
        if not record.get("resolved"):
            skipped["unresolved"] += 1
            continue
        if task["split"] == "train" and _task_identity(task) in heldout_identity:
            skipped["heldout_leak"] += 1
            continue
        try:
            messages = messages_for(record, task)
        except _MissingExit:
            skipped["missing_exit"] += 1
            continue
        if messages is None:
            skipped["no_call"] += 1
            continue
        text = render_chat(messages)
        if _ABSOLUTE.search(text):
            skipped["absolute_path"] += 1
            continue
        digest = hashlib.sha256(text.encode()).hexdigest()
        if digest in seen_text:
            skipped["duplicate"] += 1
            continue
        seen_text.add(digest)
        ids = _encode(tokenizer, text)
        if not ids:
            skipped["empty"] += 1
            continue
        target = train_ids if task["split"] == "train" else hold_ids
        target.extend(ids)
        if task["split"] == "train":
            train_bytes += len(text.encode())
        else:
            hold_bytes += len(text.encode())
        entry = {
            "task": task["id"],
            "rollout": record["rollout"],
            "family": task["family"],
            "documents": 1,
            "tokens": len(ids),
            "events": record["events"],
        }
        (docs if task["split"] == "train" else hold_docs).append(entry)

    def write(name: str, ids: list[int]) -> tuple[int, int]:
        array = np.asarray(ids, dtype=np.uint16)
        (out / name).write_bytes(array.tobytes())
        mask = assistant_mask(array, assistant_ids=assistant_ids, end_ids=end_ids)
        return int(array.size), int(mask.sum())

    if not train_ids:
        raise SystemExit(f"no resolved train trajectories in {index}")
    train_tokens, supervised = write("train.bin", train_ids)
    hold_tokens, hold_supervised = write("heldout.bin", hold_ids) if hold_ids else (0, 0)
    token_sha = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
    teacher = "Bonsai 2.5 27B (local llama-server, 8092)" if label.startswith("bonsai") else label
    train_bpt = round(train_bytes / max(1, train_tokens), 6)
    meta = {
        "label": label,
        "kind": "agentic-sft",
        "distillation": True,
        "teacher": teacher,
        "format": "render_chat turns, uint16",
        "dtype": "uint16",
        "tokens": train_tokens,
        "supervised_tokens": supervised,
        "supervised_fraction": round(supervised / max(1, train_tokens), 4),
        "documents": len(docs),
        "heldout_tokens": hold_tokens,
        "heldout_supervised_tokens": hold_supervised,
        #: Each file's own measurement. The train manifest used the held-out split's
        #: ratio here, which is a denominator from another stream (2.821304 against the
        #: train stream's 2.912054 on the first agentic corpus).
        "bytes_per_token": train_bpt,
        "sources": [
            {
                "name": label,
                "license": "internal",
                "tokens": train_tokens,
                "documents": len(docs),
                "bytes_per_token": train_bpt,
                "distillation": True,
                "teacher": teacher,
            }
        ],
        "heldout_documents": len(hold_docs),
        "heldout_tasks": sum(1 for task in tasks.values() if task["split"] == "heldout"),
        "tokenizer": str(tokenizer_path),
        "tokenizer_sha": token_sha,
        "skipped": skipped,
        "heldout_identity_overlap": len(leaked_identity),
        "documents_meta": docs,
        "heldout_documents_meta": hold_docs,
    }
    (out / "train.bin.json").write_text(json.dumps(meta, indent=1))
    heldout_meta = {
        **meta,
        "tokens": hold_tokens,
        "supervised_tokens": hold_supervised,
        "supervised_fraction": round(hold_supervised / max(1, hold_tokens), 4),
        "documents": len(hold_docs),
        "documents_meta": hold_docs,
        "bytes_per_token": round(hold_bytes / max(1, hold_tokens), 6),
        "sources": [
            {
                **meta["sources"][0],
                "tokens": hold_tokens,
                "documents": len(hold_docs),
                "bytes_per_token": round(hold_bytes / max(1, hold_tokens), 6),
            }
        ],
    }
    (out / "heldout.bin.json").write_text(json.dumps(heldout_meta, indent=1))
    for label, count, supervised_count in (
        ("train", train_tokens, supervised),
        ("heldout", hold_tokens, hold_supervised),
    ):
        if supervised_count > count:
            raise SystemExit(f"{label}: {supervised_count} supervised > {count} tokens")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", default="bonsai")
    parser.add_argument("--out", type=Path, default=ROOT / "data-agentic")
    parser.add_argument(
        "--tasks", type=Path, default=ROOT / "data-agentic" / "tasks" / "tasks.jsonl"
    )
    parser.add_argument("--tokenizer", type=Path, default=ROOT.parent / "app" / "tokenizer32k.json")
    args = parser.parse_args()
    meta = build(args.label, args.out, args.tasks, args.tokenizer)
    print(json.dumps({k: v for k, v in meta.items() if not k.endswith("_meta")}, indent=1))


if __name__ == "__main__":
    main()
