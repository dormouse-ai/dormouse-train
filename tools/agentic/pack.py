"""Pack each task's rollouts into one JSONL file, events included.

The runner keeps one event file per rollout because that is the cheapest thing to append.
This packer produces the reviewer-facing shape: one file per task, one line per rollout,
with the score fields and the full event array. No data is invented; a rollout whose
events file is missing is still listed with an empty array.

    python tools/agentic/pack.py --label bonsai
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
TRAJ = ROOT / "data-agentic" / "trajectories"


def _events(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    items = []
    for line in path.read_text(errors="replace").splitlines():
        try:
            item = json.loads(line)
        except ValueError:
            continue
        if isinstance(item, dict):
            items.append(item)
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", action="append", required=True)
    args = parser.parse_args()
    for label in args.label:
        index = TRAJ / f"{label}.jsonl"
        records = [json.loads(line) for line in index.read_text().splitlines() if line.strip()]
        by_task: dict[str, list[dict[str, Any]]] = {}
        for record in records:
            by_task.setdefault(record["task"], []).append(record)
        out = TRAJ / "by_task" / label
        out.mkdir(parents=True, exist_ok=True)
        for task, rows in by_task.items():
            rows.sort(key=lambda row: row.get("rollout", 0))
            lines = []
            for row in rows:
                event_path = Path(row.get("events", ""))
                lines.append(
                    json.dumps(
                        {
                            "task": task,
                            "rollout": row.get("rollout"),
                            "resolved": row.get("resolved"),
                            "steps": row.get("steps"),
                            "valid_tool_call": row.get("valid_tool_call"),
                            "stopped": row.get("stopped"),
                            "checker_exit": row.get("checker_exit"),
                            "agent_exit": row.get("agent_exit"),
                            "seconds": row.get("seconds"),
                            "tokens_out": row.get("tokens_out"),
                            "events": _events(event_path),
                        },
                        ensure_ascii=False,
                    )
                )
            (out / f"{task}.jsonl").write_text("\n".join(lines) + "\n")
        print(f"{label}: {len(by_task)} task files, {len(records)} rollouts -> {out}")


if __name__ == "__main__":
    main()
