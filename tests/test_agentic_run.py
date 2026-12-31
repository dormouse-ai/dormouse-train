"""Loop and timeout guards for the isolated OpenCode runner."""

from __future__ import annotations

import importlib.util
import json
import os
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("agentic_run", ROOT / "tools" / "agentic" / "run.py")
assert SPEC and SPEC.loader
run_mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(run_mod)

EVAL_SPEC = importlib.util.spec_from_file_location(
    "agentic_evaluate", ROOT / "tools" / "agentic" / "evaluate.py"
)
assert EVAL_SPEC and EVAL_SPEC.loader
EVAL_MOD = importlib.util.module_from_spec(EVAL_SPEC)
EVAL_SPEC.loader.exec_module(EVAL_MOD)


def test_evaluate_module_imports() -> None:
    assert EVAL_MOD.MAX_IDENTICAL_CALLS == 3
    assert EVAL_MOD.NO_PROGRESS_STEPS == 5


def test_closed_calls_needs_a_close_after_a_tool_result() -> None:
    """A first-turn close is not evidence: the model had seen no result yet."""
    assert not EVAL_MOD.closed_after_result([])
    assert not EVAL_MOD.closed_after_result(['<tool_call>{"command": "ls"}</tool_call>'])
    assert EVAL_MOD.closed_after_result(["<tool_call>{}</tool_call>", "done</tool_call>"])
    assert not EVAL_MOD.closed_after_result(["<tool_call>{}", "still open"])


def test_pass_two_on_a_one_pass_model_refuses() -> None:
    """A gated loop has no trained gate for a pass the checkpoint never ran."""
    from dormouse_core.errors import LoudError

    from dormouse_train.config import ModelConfig
    from dormouse_train.model import DormouseModel

    model = DormouseModel(
        ModelConfig(
            layers=2,
            d_model=64,
            n_heads=4,
            n_kv_heads=2,
            head_dim=16,
            d_ffn=128,
            vocab=512,
            seq_len=32,
        )
    )
    with pytest.raises(LoudError, match="passes=2 > trained 1"):
        EVAL_MOD.AgentSession(model, max_seq=32, batch=1, passes=2)


def test_resumed_totals_cover_every_line_in_the_label_file(tmp_path: Path) -> None:
    """`episodes` is the whole label file, not this session's rows."""
    label = tmp_path / "sft1.jsonl"
    rows = [
        {"task": "a", "sample": 0, "resolved": True},
        {"task": "b", "sample": 0, "resolved": False},
        {"task": "b", "sample": 1, "resolved": True},
    ]
    label.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    done_pairs, episodes, resolved = EVAL_MOD.summary_totals(label)
    assert done_pairs == {("a", 0), ("b", 0), ("b", 1)}
    assert episodes == len(label.read_text().splitlines())
    assert resolved == 2

    #: A resumed session appends one more line; the totals still describe the file.
    with label.open("a") as sink:
        sink.write(json.dumps({"task": "c", "sample": 0, "resolved": False}) + "\n")
    _, episodes, resolved = EVAL_MOD.summary_totals(label)
    assert episodes == len(label.read_text().splitlines())
    assert resolved == 2


def test_families_cover_the_whole_label_file_not_only_this_session(tmp_path: Path) -> None:
    """`meta["families"]` and `meta["episodes"]` must describe the same set."""
    label = tmp_path / "sft1.jsonl"
    rows = [
        {"task": "a", "family": "files", "sample": 0, "resolved": True},
        {"task": "a", "family": "files", "sample": 1, "resolved": False},
        {"task": "b", "family": "shell", "sample": 0, "resolved": False},
    ]
    label.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    tasks = [
        {"id": "a", "family": "files"},
        {"id": "b", "family": "shell"},
        {"id": "c", "family": "shell"},
    ]
    stats = EVAL_MOD.family_totals(label, tasks)
    assert stats["files"] == {
        "episodes": 2,
        "resolved": 1,
        "tasks": 1,
        "tasks_resolved_any": 1,
    }
    assert stats["shell"] == {
        "episodes": 1,
        "resolved": 0,
        "tasks": 2,
        "tasks_resolved_any": 0,
    }
    assert sum(entry["episodes"] for entry in stats.values()) == len(label.read_text().splitlines())

    with label.open("a") as sink:
        sink.write(
            json.dumps({"task": "c", "family": "shell", "sample": 0, "resolved": True}) + "\n"
        )
    stats = EVAL_MOD.family_totals(label, tasks)
    assert stats["shell"]["episodes"] == 2
    assert stats["shell"]["tasks_resolved_any"] == 1


def test_score_events_counts_repeated_calls() -> None:
    events = [
        {
            "type": "tool_use",
            "part": {
                "tool": "read",
                "state": {"status": "completed", "input": {"path": "x"}},
            },
        }
        for _ in range(4)
    ] + [
        {
            "type": "tool_use",
            "part": {
                "tool": "shell",
                "state": {"status": "completed", "input": {"command": "ls"}},
            },
        }
    ]
    scored = run_mod.score_events(events)
    assert scored["valid_tool_calls"] == 5
    assert scored["repeated_calls"] == 3
    assert scored["max_identical_run"] == 4


def _fake_opencode(tmp_path: Path, lines: list[str]) -> Path:
    binary = tmp_path / "bin" / "opencode"
    binary.parent.mkdir()
    body = "#!/bin/sh\n" + "".join(f"printf '%s\\n' '{line}'\n" for line in lines)
    binary.write_text(body + "sleep 30\n")
    binary.chmod(0o755)
    return binary


def _call(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    max_repeats: int,
    no_progress_steps: int,
    timeout: int,
) -> tuple[object, str | None, float]:
    monkeypatch.setenv("PATH", str(tmp_path / "bin") + os.pathsep + os.environ["PATH"])
    workspace = tmp_path / "ws"
    workspace.mkdir()
    return run_mod._run_agent(
        "prompt",
        workspace,
        tmp_path / "config.json",
        "local/test",
        tmp_path / "data",
        timeout,
        "runner",
        max_repeats,
        no_progress_steps,
    )


def test_timeout_fires_and_kills_the_group(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_opencode(tmp_path, [])
    started = time.time()
    result, error, seconds = _call(
        tmp_path, monkeypatch, max_repeats=3, no_progress_steps=5, timeout=1
    )
    assert error == "timeout after 1s"
    assert result is None
    assert seconds < 10
    assert time.time() - started < 10


def test_repeated_call_cap_fires(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    line = json.dumps(
        {
            "type": "tool_use",
            "part": {
                "tool": "read",
                "state": {"status": "completed", "input": {"path": "x"}},
            },
        }
    )
    _fake_opencode(tmp_path, [line, line, line])
    result, error, seconds = _call(
        tmp_path, monkeypatch, max_repeats=3, no_progress_steps=5, timeout=30
    )
    assert error == "repeated identical tool call 3 times"
    assert result is not None
    assert seconds < 10


def test_no_progress_cap_fires(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lines = [
        json.dumps(
            {
                "type": "tool_use",
                "part": {
                    "tool": "read",
                    "state": {"status": "completed", "input": {"path": f"x{index}"}},
                },
            }
        )
        for index in range(5)
    ]
    _fake_opencode(tmp_path, lines)
    result, error, seconds = _call(
        tmp_path, monkeypatch, max_repeats=0, no_progress_steps=5, timeout=30
    )
    assert error == "no file change for 5 steps"
    assert result is not None
    assert seconds < 10
