"""Summarize one or more evaluate.py JSONLs: pass@1, pass@N, per family.

Each record is one episode and already carries the checker verdict, so this only counts.
`pass@N` is the fraction of tasks with at least one resolved episode among the N sampled;
with `--stop-on-success` a task may have fewer than N records and is still counted once.

    python tools/agentic/score_passn.py runs/sft_agent/p64.jsonl
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

__all__ = ["main"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    args = parser.parse_args()
    for path in args.paths:
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        by_task: dict[str, list[dict]] = defaultdict(list)
        for row in rows:
            by_task[row["task"]].append(row)
        tasks = len(by_task)
        episodes = len(rows)
        resolved = sum(int(row["resolved"]) for row in rows)
        any_task = sum(1 for values in by_task.values() if any(row["resolved"] for row in values))
        per_family: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0, 0])
        for _task, values in by_task.items():
            family = values[0]["family"]
            stats = per_family[family]
            stats[0] += 1
            stats[1] += int(any(row["resolved"] for row in values))
            stats[2] += len(values)
            stats[3] += int(sum(int(row["resolved"]) for row in values))
        print(f"\n== {path} ==")
        print(
            f"tasks {tasks}  episodes {episodes}  resolved episodes {resolved} "
            f"({resolved / max(1, episodes):.1%})"
        )
        print(f"tasks with >=1 resolved {any_task}/{tasks} = {any_task / max(1, tasks):.1%}")
        print("family      tasks  pass_any  episodes  resolved_ep")
        for family, (count, any_ok, eps, ok) in sorted(per_family.items()):
            print(f"{family:10s} {count:5d} {any_ok:9d} {eps:9d} {ok:12d}")
        samples = defaultdict(int)
        for task, values in by_task.items():
            samples[task] = len(values)
        print("episodes/task:", dict(sorted(samples.items())))


if __name__ == "__main__":
    main()
