"""Build hand-written rename demonstrations from the train tasks.

The local teacher resolved 0/128 rename rollouts, so those trajectories cannot be
distilled. These are written by hand: find the old name, replace it in every file
including `check.py`, then prove the checker passes and the old name is gone. Each
command is actually executed and its real output and exit code are recorded, so a
demo is only written when the task's own checker exits 0.

    python tools/agentic/rename_demos.py --count 40
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
TASKS = ROOT / "data-agentic" / "tasks" / "tasks.jsonl"
RECORDS = ROOT / "data-agentic" / "trajectories"
WORK = Path("/tmp/opencode/agentic/demos")
LABEL = "rename-synth"


def _run(workspace: Path, command: str) -> tuple[int, str]:
    done = subprocess.run(
        ["bash", "-c", command], cwd=workspace, capture_output=True, text=True, timeout=60
    )
    return done.returncode, done.stdout + done.stderr


def _events(workspace: Path, task: dict[str, Any]) -> list[dict[str, Any]] | None:
    old = re.search(r"uses the symbol (\w+)\.", task["prompt"])
    new = re.search(r"Rename it to (\w+) ", task["prompt"])
    if old is None or new is None:
        return None
    old_name, new_name = old.group(1), new.group(1)
    commands = [
        (
            f'grep -rn "{old_name}" pkg check.py',
            "I will find every occurrence of the old symbol first.",
        ),
        (
            f"sed -i 's/{old_name}/{new_name}/g' pkg/__init__.py pkg/core.py "
            f"pkg/util.py check.py",
            "Now replace it in every file, including check.py.",
        ),
        (
            f'python3 check.py && ! grep -rn "{old_name}" pkg check.py',
            "Run the checker and prove the old name is gone.",
        ),
    ]
    events: list[dict[str, Any]] = []
    for command, lead in commands:
        code, output = _run(workspace, command)
        if code != 0:
            return None
        events.append({"type": "text", "part": {"text": lead}})
        events.append(
            {
                "type": "tool_use",
                "part": {
                    "tool": "shell",
                    "state": {
                        "status": "completed",
                        "input": {"command": command},
                        "output": output[:4000],
                        "metadata": {"metadata": {"exit": code}},
                    },
                },
            }
        )
    checked = subprocess.run(
        ["bash", "-c", task["checker"]], cwd=workspace, capture_output=True, text=True, timeout=60
    )
    if checked.returncode != 0:
        return None
    return events


def build(count: int) -> int:
    tasks = [
        json.loads(line) for line in TASKS.read_text().splitlines() if line.strip()
    ]
    rename = [task for task in tasks if task["family"] == "rename" and task["split"] == "train"]
    out_dir = RECORDS / LABEL
    out_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    for task in rename:
        if len(records) >= count:
            break
        workspace = WORK / task["id"]
        if workspace.exists():
            shutil.rmtree(workspace)
        workspace.mkdir(parents=True)
        for name, text in task["files"].items():
            path = workspace / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        events = _events(workspace, task)
        if events is None:
            shutil.rmtree(workspace, ignore_errors=True)
            continue
        event_path = out_dir / f"{task['id']}.events.jsonl"
        event_path.write_text("".join(json.dumps(event) + "\n" for event in events))
        records.append(
            {
                "task": task["id"],
                "family": "rename",
                "split": "train",
                "label": LABEL,
                "rollout": 0,
                "resolved": True,
                "valid_tool_call": True,
                "stopped": True,
                "events": str(event_path),
            }
        )
        shutil.rmtree(workspace, ignore_errors=True)
    index = RECORDS / f"{LABEL}.jsonl"
    index.write_text("".join(json.dumps(record) + "\n" for record in records))
    print(f"{len(records)} rename demonstrations written to {index}")
    return 0 if records else 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=40)
    build(parser.parse_args().count)


if __name__ == "__main__":
    sys.exit(main())
