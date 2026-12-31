"""Render checker-verified oracle trajectories for the 100 cycle-2 curriculum tasks.

Each oracle trajectory is executed in a fresh workspace with the task's seeded files,
the exact checker must exit 0, and the trajectory is written in evaluate.py transcript
shape so build_selfplay_bin.py can append it to the cycle-2 SFT stream.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAIN = HERE.parents[2] / "train"
sys.path.insert(0, str(TRAIN / "tools" / "agentic"))
from protocol import SYSTEM, render_tool_result, serialize_tool_call  # noqa: E402


def run_tool(name: str, arguments: dict, workspace: Path) -> tuple[int, str]:
    if name == "shell":
        done = subprocess.run(
            ["bash", "-c", arguments["command"]], cwd=workspace, capture_output=True, text=True, timeout=120
        )
        return done.returncode, (done.stdout + done.stderr)[:4000]
    if name == "write":
        raw = arguments["filePath"]
        content = arguments["content"]
        path = (workspace / raw).resolve()
        if workspace.resolve() not in path.parents:
            return 1, "path escapes workspace"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
        return 0, f"Wrote {raw} ({len(content)} bytes)"
    raise ValueError(name)


def main() -> None:
    tasks = {
        row["id"]: row
        for row in (json.loads(l) for l in (HERE / "cycle2_curriculum/tasks.jsonl").read_text().splitlines() if l.strip())
    }
    sols = json.loads((HERE / "cycle2_curriculum/oracle_solutions.json").read_text())
    out_root = HERE / "cycle2_oracle/transcripts/cycle2_oracle"
    if out_root.exists():
        shutil.rmtree(out_root)
    passed = 0
    for tid, task in tasks.items():
        sol = sols[tid]
        workspace = Path(tempfile.mkdtemp(prefix="c2-oracle-", dir="/tmp/opencode"))
        try:
            for name, text in task["files"].items():
                path = workspace / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text)
            messages = [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": task["prompt"]},
            ]
            calls = []
            if task["family"] == "shell":
                first = sorted(task["files"])[0]
                inspect_args = {"command": f"cat {first}"}
                icode, iout = run_tool("shell", inspect_args, workspace)
                calls.append({"tool": "shell", "arguments": inspect_args, "exit": icode})
                messages.append(
                    {
                        "role": "assistant",
                        "content": "Running the command.\n" + serialize_tool_call("shell", inspect_args),
                    }
                )
                messages.append({"role": "user", "content": render_tool_result(icode, iout)})
                arguments = dict(sol["arguments"])
                code, output = run_tool("shell", arguments, workspace)
                calls.append({"tool": "shell", "arguments": arguments, "exit": code})
                messages.append(
                    {
                        "role": "assistant",
                        "content": "Running the command.\n" + serialize_tool_call("shell", arguments),
                    }
                )
                messages.append({"role": "user", "content": render_tool_result(code, output)})
                if code != 0:
                    raise SystemExit(f"{tid} oracle shell failed rc={code}: {output[:200]}")
            else:
                inspect_args = {"command": "cat verify.py"}
                icode, iout = run_tool("shell", inspect_args, workspace)
                calls.append({"tool": "shell", "arguments": inspect_args, "exit": icode})
                messages.append(
                    {
                        "role": "assistant",
                        "content": "Running the command.\n" + serialize_tool_call("shell", inspect_args),
                    }
                )
                messages.append({"role": "user", "content": render_tool_result(icode, iout)})
                args = {"filePath": sol["arguments"]["filePath"], "content": sol["arguments"]["content"]}
                code, output = run_tool("write", args, workspace)
                calls.append({"tool": "write", "arguments": args, "exit": code})
                messages.append(
                    {
                        "role": "assistant",
                        "content": "Running the command.\n" + serialize_tool_call("write", args),
                    }
                )
                messages.append({"role": "user", "content": render_tool_result(code, output)})
                verify_args = {"command": "python3 verify.py"}
                vcode, vout = run_tool("shell", verify_args, workspace)
                calls.append({"tool": "shell", "arguments": verify_args, "exit": vcode})
                messages.append(
                    {
                        "role": "assistant",
                        "content": "Running the command.\n" + serialize_tool_call("shell", verify_args),
                    }
                )
                messages.append({"role": "user", "content": render_tool_result(vcode, vout)})
                if code != 0 or vcode != 0:
                    raise SystemExit(f"{tid} oracle fix failed write={code} verify={vcode}: {output[:200]}")
            messages.append({"role": "assistant", "content": "DONE"})
            checked = subprocess.run(
                ["bash", "-c", task["checker"]], cwd=workspace, capture_output=True, text=True, timeout=120
            )
            if checked.returncode != 0:
                raise SystemExit(f"{tid} checker failed after oracle: {checked.stdout}{checked.stderr}")
            record = {
                "task": tid,
                "family": task["family"],
                "split": "train",
                "label": "cycle2_oracle",
                "sample": 0,
                "resolved": True,
                "valid_tool_call": True,
                "steps": len(calls),
                "checker_exit": 0,
            }
            dest = out_root / tid / "s000.json"
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(json.dumps({"record": record, "messages": messages, "calls": calls}, indent=1))
            passed += 1
        finally:
            shutil.rmtree(workspace, ignore_errors=True)
    report = {"oracle_tasks": len(tasks), "oracle_transcripts_verified": passed}
    (HERE / "cycle2_oracle/report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
