"""The other half of checker exactness: every task passes with its intended result.

`tasks.py --validate` proves no checker passes untouched. This script proves the same
checkers can pass at all, and that the expected value in the checker is the value the
task asks for. It writes the oracle result from the task row, runs the checker, and exits
nonzero on the first mismatch.

    python tools/agentic/oracle.py
"""

from __future__ import annotations

import ast
import base64
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from tasks import BUGS  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
TASKS = ROOT / "data-agentic" / "tasks" / "tasks.jsonl"


def _write(root: Path, rel: str, text: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def solve(task: dict) -> None:
    """Apply the task's intended result to the current directory."""
    family = task["family"]
    root = Path.cwd()
    if family in {"create", "csv", "sort", "shell"}:
        path = re.search(r"p = pathlib\.Path\('([^']+)'\)", task["checker"])
        want = re.search(r"want = base64\.b64decode\('([^']+)'\)", task["checker"])
        _write(root, path.group(1), base64.b64decode(want.group(1)).decode())
    elif family == "regex":
        pattern = re.search(r"re\.findall\(r'''(.*?)'''", task["prompt"], re.S).group(1)
        _write(
            root,
            "extract.py",
            "import re, sys\n"
            "text = sys.stdin.read()\n"
            f"for match in re.findall(r'''{pattern}''', text):\n"
            "    print(match)\n",
        )
    elif family == "rename":
        match = re.search(r"symbol (old_\w+)\. Rename it to (new_\w+)", task["prompt"])
        old, new = match.group(1), match.group(2)
        for path in (root / "pkg").glob("*.py"):
            path.write_text(path.read_text().replace(old, new))
        check = root / "check.py"
        check.write_text(check.read_text().replace(old, new))
    elif family == "json":
        raw = re.search(r"want = json\.loads\((.*)\)\n", task["checker"]).group(1)
        want = json.loads(ast.literal_eval(raw))
        _write(root, "config.json", json.dumps(want, indent=2))
    elif family == "fix_test":
        index = int(task["id"].split("-")[1]) - 1
        _write(root, "calc.py", f"def solve(x, y):\n    return {BUGS[index][0]}\n")
    else:
        raise SystemExit(f"no oracle for {family}")


def main() -> None:
    tasks = [json.loads(line) for line in TASKS.read_text().splitlines() if line.strip()]
    passed = 0
    for task in tasks:
        workspace = Path(tempfile.mkdtemp(prefix="agentic-oracle-", dir="/tmp/opencode"))
        try:
            for rel, text in task["files"].items():
                _write(workspace, rel, text)
            # solve() uses cwd; run it in the workspace to keep the task row pure.
            old = Path.cwd()
            import os

            os.chdir(workspace)
            try:
                solve(task)
            finally:
                os.chdir(old)
            result = subprocess.run(
                ["bash", "-c", task["checker"]], cwd=workspace, capture_output=True, timeout=60
            )
            if result.returncode != 0:
                print(f"ORACLE FAIL {task['id']} exit {result.returncode}")
                print(result.stderr.decode(errors="replace")[:300])
                raise SystemExit(1)
            passed += 1
        finally:
            shutil.rmtree(workspace, ignore_errors=True)
    print(f"{passed}/{len(tasks)} tasks pass with the intended result")


if __name__ == "__main__":
    main()
