"""Run the isolated OpenCode against one task, check it exactly, and score the trace.

The harness never judges the work. The task's checker is the only verdict, and it runs in
the task workspace after OpenCode exits. Each rollout keeps its event stream, stderr,
checker output and a one-line score record, so a failed rollout is as inspectable as a
passing one.

    python tools/agentic/run.py --config /tmp/opencode/lo-config/opencode.json \
        --label bonsai --model local/bonsai --runs 4 --workers 4

Isolation: every rollout gets its own XDG data directory and uses `--standalone`, so no
rollout can read or write the user's OpenCode database, sessions or config.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import itertools
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

__all__ = ["Job", "main", "run_one"]

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from sandbox import Sandbox  # noqa: E402

TASKS = ROOT / "data-agentic" / "tasks" / "tasks.jsonl"
RUNS = Path("/tmp/opencode/agentic")
WORKSPACES = RUNS / "ws"
DATA = RUNS / "oc-data"
RECORDS = ROOT / "data-agentic" / "trajectories"
CONFIG = Path("/tmp/opencode/lo-config/opencode.json")
XDG_CONFIG = Path("/tmp/opencode/lo-xdg")
XDG_CACHE = Path("/tmp/opencode/lo-cache")
XDG_STATE = Path("/tmp/opencode/lo-state")


def _write_files(root: Path, files: dict[str, str]) -> None:
    """Write a task's fixture files under `root`, refusing anything that leaves it.

    A task file is data, but a name like `../../../tmp/x` escaped the workspace and wrote
    outside it; a task bundle is therefore a trust boundary, and the names are confined
    the same way the tool paths are.
    """
    base = root.resolve()
    for name, text in files.items():
        path = (base / name).resolve()
        if path != base and base not in path.parents:
            raise ValueError(f"task file {name!r} escapes the workspace")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


def _load_events(path: Path) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    if not path.exists():
        return events
    for line in path.read_text(errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except ValueError:
            continue
        if isinstance(item, dict):
            events.append(item)
    return events


def _call_key(part: dict[str, Any]) -> tuple[str, str] | None:
    """A completed tool call reduced to the identity a loop detector compares."""
    state = part.get("state") or {}
    tool = part.get("tool")
    if state.get("status") != "completed" or not isinstance(tool, str):
        return None
    try:
        arguments = json.dumps(state.get("input"), sort_keys=True, ensure_ascii=False)
    except (TypeError, ValueError):
        arguments = repr(state.get("input"))
    return tool, arguments


def _workspace_fingerprint(root: Path) -> str:
    """Cheap change detector: path, size and mtime of every file."""
    digest = hashlib.sha256()
    try:
        paths = sorted(root.rglob("*"))
    except OSError:
        return ""
    for path in paths:
        if not path.is_file():
            continue
        try:
            stat = path.stat()
        except OSError:
            continue
        digest.update(str(path.relative_to(root)).encode())
        digest.update(f"{stat.st_size}:{stat.st_mtime_ns}".encode())
    return digest.hexdigest()


def _tool_exit(part: dict[str, Any]) -> int | None:
    state = part.get("state") or {}
    metadata = state.get("metadata") or {}
    inner = metadata.get("metadata") or {}
    value = inner.get("exit", metadata.get("exit"))
    return value if isinstance(value, int) else None


def score_events(events: list[dict[str, Any]]) -> dict[str, Any]:
    """Extract exactly what the report and the SFT builder need from one event stream."""
    steps = 0
    tool_calls: list[dict[str, Any]] = []
    texts: list[str] = []
    reasons: list[str] = []
    tokens_in = 0
    tokens_out = 0
    for event in events:
        kind = event.get("type")
        part = event.get("part") or {}
        if kind == "step_start":
            steps += 1
        elif kind == "step_finish":
            reason = part.get("reason")
            if isinstance(reason, str):
                reasons.append(reason)
            tokens = part.get("tokens") or {}
            tokens_in += int(tokens.get("input") or 0)
            tokens_out += int(tokens.get("output") or 0)
        elif kind == "tool_use":
            state = part.get("state") or {}
            tool_calls.append(
                {
                    "tool": part.get("tool"),
                    "input": state.get("input"),
                    "output": state.get("output"),
                    "exit": _tool_exit(part),
                    "status": state.get("status"),
                }
            )
        elif kind == "text":
            text = part.get("text")
            if isinstance(text, str):
                texts.append(text)
    valid = [
        call
        for call in tool_calls
        if isinstance(call.get("tool"), str)
        and isinstance(call.get("input"), dict)
        and call.get("status") == "completed"
    ]
    keys = [
        (str(call["tool"]), json.dumps(call["input"], sort_keys=True, ensure_ascii=False))
        for call in valid
    ]
    max_identical = 0
    run = 1
    for previous, current in itertools.pairwise(keys):
        if previous == current:
            run += 1
            max_identical = max(max_identical, run)
        else:
            run = 1
    duplicated = sum(keys.count(key) - 1 for key in set(keys))
    return {
        "steps": steps,
        "tool_calls": tool_calls,
        "texts": texts,
        "reasons": reasons,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "valid_tool_calls": len(valid),
        "repeated_calls": duplicated,
        "max_identical_run": max_identical,
        "stopped": bool(reasons) and reasons[-1] == "stop",
    }


def _run_agent(
    prompt: str,
    workspace: Path,
    config: Path,
    model: str,
    data_home: Path,
    timeout: int,
    agent: str | None = None,
    max_repeats: int = 3,
    no_progress_steps: int = 5,
    sandbox: Sandbox | None = None,
) -> tuple[subprocess.CompletedProcess[str] | None, str | None, float]:
    #: A model that can run `env` reads every secret in the parent's environment. The
    #: child gets an allowlist rather than a copy, so a steered model finds nothing to
    #: print; anything the run genuinely needs is named here. The same sandbox keeps it
    #: out of the host filesystem; `sandboxed` is recorded so a fallback is visible.
    sandbox = sandbox or Sandbox(workspace)
    env = sandbox.env(
        {
            "OPENCODE_CONFIG": str(config),
            "XDG_DATA_HOME": str(data_home),
            "XDG_CONFIG_HOME": str(XDG_CONFIG),
            "XDG_CACHE_HOME": str(XDG_CACHE),
            "XDG_STATE_HOME": str(XDG_STATE),
            "OPENCODE_DISABLE_FREE_MODELS": "1",
            "DORMOUSE_KDA_FLA": "1",
            # subprocess' cwd does not rewrite PWD; OpenCode resolves the session
            # directory from it. A wrong PWD made an early probe write into the repo.
            "PWD": str(workspace),
            "OLDPWD": str(workspace),
        }
    )
    command = [
        "opencode",
        "--standalone",
        "run",
        "--format",
        "json",
        "--auto",
        "--model",
        model,
        "--title",
        f"agentic-{workspace.name}",
        prompt,
    ]
    if agent:
        command[5:5] = ["--agent", agent]
    started = time.time()
    process = subprocess.Popen(
        sandbox.wrap(command),
        cwd=workspace,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
        start_new_session=True,
    )
    stdout_lines: list[str] = []
    stderr_lines: list[str] = []
    stop_error: list[str] = []

    def kill() -> None:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)

    def watch() -> None:
        """Kill a live loop: repeated call or five steps with no file change."""
        last_key: tuple[str, str] | None = None
        repeat_run = 0
        last_fingerprint = _workspace_fingerprint(workspace)
        unchanged = 0
        assert process.stdout is not None
        for line in process.stdout:
            stdout_lines.append(line)
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if not isinstance(event, dict) or event.get("type") != "tool_use":
                continue
            key = _call_key(event.get("part") or {})
            if key is None:
                continue
            if key == last_key:
                repeat_run += 1
            else:
                last_key = key
                repeat_run = 1
            fingerprint = _workspace_fingerprint(workspace)
            if fingerprint == last_fingerprint:
                unchanged += 1
            else:
                last_fingerprint = fingerprint
                unchanged = 0
            reason = None
            if max_repeats > 0 and repeat_run >= max_repeats:
                reason = f"repeated identical tool call {repeat_run} times"
            elif no_progress_steps > 0 and unchanged >= no_progress_steps:
                reason = f"no file change for {unchanged} steps"
            if reason is not None:
                stop_error.append(reason)
                kill()
                return

    def drain_stderr() -> None:
        assert process.stderr is not None
        for line in process.stderr:
            stderr_lines.append(line)

    reader = threading.Thread(target=watch, daemon=True)
    errors = threading.Thread(target=drain_stderr, daemon=True)
    reader.start()
    errors.start()
    timed_out = False
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        kill()
        with contextlib.suppress(subprocess.TimeoutExpired):
            process.wait(timeout=10)
    reader.join(timeout=10)
    errors.join(timeout=10)
    result = subprocess.CompletedProcess(
        command, process.returncode, "".join(stdout_lines), "".join(stderr_lines)
    )
    if stop_error:
        return result, stop_error[0], time.time() - started
    if timed_out:
        return None, f"timeout after {timeout}s", time.time() - started
    return result, None, time.time() - started


def run_one(
    task: dict[str, Any],
    rollout: int,
    *,
    label: str,
    config: Path,
    model: str,
    timeout: int,
    runs: int,
    agent: str | None = None,
    clean: bool = False,
    max_repeats: int = 3,
    no_progress_steps: int = 5,
) -> dict[str, Any]:
    """One task, one rollout, one checker verdict."""
    workspace = WORKSPACES / label / task["id"] / f"r{rollout:02d}"
    data_home = DATA / label / task["id"] / f"r{rollout:02d}"
    record_dir = RECORDS / label / task["id"]
    record_dir.mkdir(parents=True, exist_ok=True)
    events_path = record_dir / f"r{rollout:02d}.events.jsonl"
    stderr_path = record_dir / f"r{rollout:02d}.stderr.txt"
    checker_path = record_dir / f"r{rollout:02d}.checker.txt"

    if workspace.exists():
        shutil.rmtree(workspace)
    workspace.mkdir(parents=True)
    if data_home.exists():
        shutil.rmtree(data_home)
    data_home.mkdir(parents=True)
    _write_files(workspace, task["files"])

    storage = (data_home, XDG_CONFIG, XDG_CACHE, XDG_STATE)
    for path in storage:
        path.mkdir(parents=True, exist_ok=True)
    sandbox = Sandbox(
        workspace,
        writable=storage,
        readable=(config.parent,),
    )
    result, error, seconds = _run_agent(
        task["prompt"],
        workspace,
        config,
        model,
        data_home,
        timeout,
        agent,
        max_repeats,
        no_progress_steps,
        sandbox,
    )
    events_text = result.stdout if result is not None else ""
    stderr_text = result.stderr if result is not None else ""
    events_path.write_text(events_text)
    stderr_path.write_text(stderr_text)
    events = _load_events(events_path)
    scored = score_events(events)

    checker = subprocess.run(
        ["bash", "-c", task["checker"]],
        cwd=workspace,
        capture_output=True,
        text=True,
        timeout=120,
    )
    checker_path.write_text(
        f"exit: {checker.returncode}\n--- stdout ---\n{checker.stdout}"
        f"\n--- stderr ---\n{checker.stderr}\n"
    )
    resolved = checker.returncode == 0
    if clean:
        shutil.rmtree(workspace, ignore_errors=True)
        shutil.rmtree(data_home, ignore_errors=True)
    record = {
        "task": task["id"],
        "family": task["family"],
        "split": task["split"],
        "label": label,
        "model": model,
        "rollout": rollout,
        "runs": runs,
        "sandboxed": sandbox.sandboxed,
        "resolved": resolved,
        "checker_exit": checker.returncode,
        "agent_exit": None if result is None else result.returncode,
        "error": error,
        "seconds": round(seconds, 2),
        "steps": scored["steps"],
        "tool_calls": len(scored["tool_calls"]),
        "valid_tool_calls": scored["valid_tool_calls"],
        "valid_tool_call": scored["valid_tool_calls"] > 0,
        "repeated_calls": scored["repeated_calls"],
        "max_identical_run": scored["max_identical_run"],
        "stopped": scored["stopped"],
        "finish_reasons": scored["reasons"],
        "tokens_in": scored["tokens_in"],
        "tokens_out": scored["tokens_out"],
        "workspace": str(workspace),
        "events": str(events_path),
        "stderr": str(stderr_path),
        "checker_log": str(checker_path),
    }
    return record


@dataclass
class Job:
    """One rollout request; kept as a value so a thread pool only sees data."""

    task: dict[str, Any]
    rollout: int
    options: dict[str, Any] = field(default_factory=dict)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--label", default="bonsai")
    parser.add_argument("--model", default="local/bonsai")
    parser.add_argument("--agent", default=None)
    parser.add_argument("--clean", action="store_true")
    parser.add_argument("--tasks", type=Path, default=TASKS)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--max-repeats", type=int, default=3)
    parser.add_argument("--no-progress-steps", type=int, default=5)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--task-ids", default="")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    tasks = [json.loads(line) for line in args.tasks.read_text().splitlines() if line.strip()]
    if args.task_ids:
        wanted = {item.strip() for item in args.task_ids.split(",") if item.strip()}
        tasks = [task for task in tasks if task["id"] in wanted]
    tasks = tasks[args.offset :]
    if args.limit:
        tasks = tasks[: args.limit]

    out = args.out or (RECORDS / f"{args.label}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    existing: set[tuple[str, int]] = set()
    if args.resume and out.exists():
        for line in out.read_text().splitlines():
            try:
                record = json.loads(line)
            except ValueError:
                continue
            existing.add((record.get("task"), record.get("rollout")))

    jobs = [
        Job(task, rollout, {})
        for rollout in range(args.runs)
        for task in tasks
        if (task["id"], rollout) not in existing
    ]
    print(f"{len(jobs)} rollouts, {len(tasks)} tasks, {args.workers} workers", flush=True)

    def submit(job: Job) -> dict[str, Any]:
        return run_one(
            job.task,
            job.rollout,
            label=args.label,
            config=args.config,
            model=args.model,
            timeout=args.timeout,
            runs=args.runs,
            agent=args.agent,
            clean=args.clean,
            max_repeats=args.max_repeats,
            no_progress_steps=args.no_progress_steps,
        )

    done = 0
    with out.open("a") as sink, ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(submit, job): job for job in jobs}
        for future in as_completed(futures):
            job = futures[future]
            try:
                record = future.result()
            except Exception as exc:
                record = {
                    "task": job.task["id"],
                    "family": job.task["family"],
                    "split": job.task["split"],
                    "label": args.label,
                    "model": args.model,
                    "rollout": job.rollout,
                    "resolved": False,
                    "error": f"runner: {type(exc).__name__}: {exc}",
                }
            sink.write(json.dumps(record) + "\n")
            sink.flush()
            done += 1
            if done % 10 == 0 or done == len(jobs):
                print(
                    f"{done}/{len(jobs)} {record.get('task')} resolved={record.get('resolved')}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
