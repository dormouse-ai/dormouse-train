"""The agentic shell is confined to its workspace, and says so when it is not.

`bash -c` with a `cwd` leaked `~/.ssh` and `/etc/hostname`. These tests pin the two
promises of `sandbox.py`: the child cannot leave the workspace, and a host without
bubblewrap reports `sandboxed=False` instead of pretending.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools" / "agentic"
sys.path.insert(0, str(TOOLS))

import sandbox  # noqa: E402

SPEC = importlib.util.spec_from_file_location("agentic_run", TOOLS / "run.py")
assert SPEC and SPEC.loader
run_mod = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = run_mod
SPEC.loader.exec_module(run_mod)

EVAL_SPEC = importlib.util.spec_from_file_location("agentic_evaluate", TOOLS / "evaluate.py")
assert EVAL_SPEC and EVAL_SPEC.loader
EVAL_MOD = importlib.util.module_from_spec(EVAL_SPEC)
sys.modules[EVAL_SPEC.name] = EVAL_MOD
EVAL_SPEC.loader.exec_module(EVAL_MOD)

needs_bwrap = pytest.mark.skipif(not sandbox.bwrap_works(), reason="bwrap is not installed")


def _run(box: sandbox.Sandbox, workspace: Path, command: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        box.wrap(["bash", "-c", command]),
        cwd=workspace,
        env=box.env(),
        capture_output=True,
        text=True,
        timeout=30,
    )


def _workspace(tmp_path: Path) -> Path:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    return workspace


def test_bwrap_works_is_false_without_the_binary(monkeypatch: pytest.MonkeyPatch) -> None:
    """The `needs_bwrap` marker keys off this, so an absent bwrap skips, never fails."""
    monkeypatch.setattr(sandbox.shutil, "which", lambda name: None)
    sandbox.bwrap_works.cache_clear()
    try:
        assert sandbox.bwrap_works() is False
    finally:
        sandbox.bwrap_works.cache_clear()


def test_sandboxed_flag_follows_availability(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(sandbox, "bwrap_works", lambda: False)
    assert sandbox.Sandbox(tmp_path).sandboxed is False
    monkeypatch.setattr(sandbox, "bwrap_works", lambda: True)
    box = sandbox.Sandbox(tmp_path)
    assert box.sandboxed is True
    assert box.wrap(["bash", "-c", "true"])[0] == "bwrap"


def test_fallback_still_runs_but_is_marked_unconfined(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(sandbox, "bwrap_works", lambda: False)
    box = sandbox.Sandbox(tmp_path)
    done = _run(box, tmp_path, "echo hi")
    assert done.returncode == 0
    assert done.stdout.strip() == "hi"


def test_env_is_an_allowlist_not_a_copy(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("OPENCODE_API_KEY", "hunter2")
    env = sandbox.Sandbox(tmp_path).env({"OPENCODE_CONFIG": "/cfg.json"})
    assert "OPENCODE_API_KEY" not in env
    assert env["OPENCODE_CONFIG"] == "/cfg.json"
    assert "PATH" in env


@needs_bwrap
def test_home_is_empty_so_ssh_keys_are_unreachable(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    done = _run(sandbox.Sandbox(workspace), workspace, "ls ~/.ssh")
    assert done.returncode != 0
    assert "id_ed25519" not in done.stdout + done.stderr


@needs_bwrap
def test_read_outside_the_workspace_fails(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    secret = tmp_path / "secret.txt"
    secret.write_text("s3cret\n")
    box = sandbox.Sandbox(workspace)
    done = _run(box, workspace, f"cat {secret}")
    assert done.returncode != 0
    assert "s3cret" not in done.stdout + done.stderr
    assert _run(box, workspace, "cat /etc/hostname").returncode != 0


@needs_bwrap
def test_write_outside_the_workspace_fails(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    #: `/tmp` and `/home` are private tmpfs mounts, so a write there touches no host
    #: file; the runtime tree is read-only, which is what makes the exit code nonzero.
    outside = Path("/usr/local/agentic-escape.txt")
    assert not outside.exists(), "refusing to test against a path that already exists"
    done = _run(sandbox.Sandbox(workspace), workspace, f"touch {outside}")
    assert done.returncode != 0
    assert not outside.exists()


@needs_bwrap
def test_a_legitimate_task_still_succeeds(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    (workspace / "checker.py").write_text(
        "from pathlib import Path\nassert Path('out.txt').read_text().strip() == 'ok'\n"
    )
    done = _run(sandbox.Sandbox(workspace), workspace, "echo ok > out.txt && python3 checker.py")
    assert done.returncode == 0, done.stderr
    assert (workspace / "out.txt").read_text().strip() == "ok"


@needs_bwrap
def test_evaluate_shell_tool_uses_the_sandbox(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    secret = tmp_path / "secret.txt"
    secret.write_text("s3cret\n")
    box = sandbox.Sandbox(workspace)
    exit_code, output = EVAL_MOD._tool_text("shell", {"command": f"cat {secret}"}, workspace, box)
    assert exit_code != 0
    assert "s3cret" not in output


def _fake_opencode(tmp_path: Path) -> Path:
    binary = tmp_path / "bin" / "opencode"
    binary.parent.mkdir()
    event = json.dumps({"type": "text", "part": {"text": "done"}})
    binary.write_text(f"#!/bin/sh\necho ok > out.txt\nprintf '%s\\n' '{event}'\n")
    binary.chmod(0o755)
    return binary


def test_run_one_journals_the_real_confinement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_opencode(tmp_path)
    monkeypatch.setenv("PATH", str(tmp_path / "bin") + os.pathsep + os.environ["PATH"])
    for name, value in {
        "WORKSPACES": tmp_path / "ws",
        "DATA": tmp_path / "data",
        "RECORDS": tmp_path / "records",
        "XDG_CONFIG": tmp_path / "xdg-config",
        "XDG_CACHE": tmp_path / "xdg-cache",
        "XDG_STATE": tmp_path / "xdg-state",
    }.items():
        monkeypatch.setattr(run_mod, name, value)
    task = {
        "id": "tiny-1",
        "family": "write",
        "split": "train",
        "prompt": "write out.txt",
        "files": {},
        "checker": "test -f out.txt",
    }

    honest = run_mod.run_one(
        task, 0, label="l", config=tmp_path / "config.json", model="local/test", timeout=60, runs=1
    )
    assert honest["sandboxed"] is sandbox.bwrap_works()
    assert honest["resolved"] is True

    monkeypatch.setattr(sandbox, "bwrap_works", lambda: False)
    fallback = run_mod.run_one(
        task, 1, label="l", config=tmp_path / "config.json", model="local/test", timeout=60, runs=1
    )
    assert fallback["sandboxed"] is False
    assert fallback["resolved"] is True


def test_runner_help_still_imports() -> None:
    done = subprocess.run(
        [sys.executable, str(TOOLS / "run.py"), "--help"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.returncode == 0, done.stderr


def test_glob_pattern_cannot_escape_the_workspace(tmp_path: Path) -> None:
    """A pattern is a second path: an absolute one read `~/.ssh` key names."""
    workspace = _workspace(tmp_path)
    secret = tmp_path / "secret.txt"
    secret.write_text("s3cret\n")
    code, output = EVAL_MOD._tool_text("glob", {"pattern": str(secret)}, workspace)
    assert code != 0
    assert "workspace" in output
    code, output = EVAL_MOD._tool_text("glob", {"pattern": "../*.txt"}, workspace)
    assert code != 0
    code, output = EVAL_MOD._tool_text("glob", {"pattern": "sub/**/../../../*.txt"}, workspace)
    assert "secret.txt" not in output


def test_task_file_names_cannot_escape_the_workspace(tmp_path: Path) -> None:
    """A task bundle is data from outside; `../` must not write the host."""
    workspace = tmp_path / "ws"
    workspace.mkdir()
    with pytest.raises(ValueError, match="escapes the workspace"):
        run_mod._write_files(workspace, {"../escaped.txt": "x"})
    assert not (tmp_path / "escaped.txt").exists()
    run_mod._write_files(workspace, {"ok.txt": "y"})
    assert (workspace / "ok.txt").read_text() == "y"


def test_the_shell_tool_goes_through_the_sandbox_wrapper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without bwrap the wrapper is identity, but it must still be the call path."""
    workspace = _workspace(tmp_path)
    seen: list[list[str]] = []
    real_wrap = sandbox.Sandbox.wrap

    def record(self: sandbox.Sandbox, argv: list[str]) -> list[str]:
        seen.append(argv)
        return real_wrap(self, argv)

    monkeypatch.setattr(sandbox.Sandbox, "wrap", record)
    monkeypatch.setattr(sandbox, "bwrap_works", lambda: False)
    code, output = EVAL_MOD._tool_text("shell", {"command": "echo hi"}, workspace)
    assert seen == [["bash", "-c", "echo hi"]]
    assert code == 0
    assert output.strip() == "hi"


def test_the_evaluator_loads_the_checkpoint_with_weights_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The evaluation loader is the second place a published file could execute."""
    tasks = tmp_path / "tasks.jsonl"
    tasks.write_text(json.dumps({"id": "t", "split": "heldout"}) + "\n")
    seen: dict[str, object] = {}

    def fake_load(path: object, **kwargs: object) -> object:
        seen.update(kwargs)
        raise RuntimeError("stop after the loader")

    monkeypatch.setattr(EVAL_MOD.torch, "load", fake_load)
    monkeypatch.setattr(EVAL_MOD, "load_config", lambda _: object())
    monkeypatch.setattr(
        sys,
        "argv",
        ["evaluate.py", "--tasks", str(tasks), "--out", str(tmp_path / "out")],
    )
    with pytest.raises(RuntimeError, match="stop after the loader"):
        EVAL_MOD.main()
    assert seen.get("weights_only") is True
