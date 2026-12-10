"""Per-family summary of one generation batch.

`generate_batch.sh` calls this on every exit path (including "no window"), so a batch that
never started still leaves a record of why. Counts come from the label's jsonl, which is
the same file `run.py --resume` reads, so the summary and the resume state cannot drift.

    python tools/agentic/report_batch.py --label batch --status done --target 4000
"""

from __future__ import annotations

import argparse
import contextlib
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _rate(part: int, whole: int) -> float | None:
    """A rate over zero items is unknown, not zero."""
    return round(part / whole, 4) if whole else None


def _pct(value: float | None) -> str:
    """A percentage, or `—` when its denominator was empty."""
    return "—" if value is None else f"{value:.1%}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", default="batch")
    parser.add_argument("--data", type=Path, default=ROOT / "data-agentic")
    parser.add_argument("--status", default="done")
    parser.add_argument("--target", type=int, default=0)
    parser.add_argument("--deadline", type=int, default=0, help="epoch seconds")
    parser.add_argument("--passes", type=int, default=0)
    args = parser.parse_args()

    tasks = {
        row["id"]: row
        for row in (
            json.loads(line)
            for line in (args.data / "tasks" / "tasks.jsonl").read_text().splitlines()
            if line.strip()
        )
    }
    index = args.data / "trajectories" / f"{args.label}.jsonl"
    rows = []
    if index.exists():
        for line in index.read_text(errors="replace").splitlines():
            with contextlib.suppress(ValueError):
                rows.append(json.loads(line))
    rollouts: Counter[str] = Counter()
    resolved: Counter[str] = Counter()
    per_task: dict[str, int] = defaultdict(int)
    errors = Counter()
    for row in rows:
        family = tasks.get(str(row.get("task")), {}).get("family", "?")
        rollouts[family] += 1
        resolved[family] += int(bool(row.get("resolved")))
        per_task[str(row.get("task"))] += 1
        if row.get("error"):
            errors[str(row["error"])[:120]] += 1
    families = Counter(task["family"] for task in tasks.values())
    samples = sorted(per_task.values()) or [0]
    summary = {
        "status": args.status,
        "label": args.label,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "target": args.target,
        "deadline": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(args.deadline))
        if args.deadline
        else None,
        "passes": args.passes,
        "trajectories": len(rows),
        "resolved": sum(resolved.values()),
        "resolved_rate": _rate(sum(resolved.values()), len(rows)),
        "tasks_total": len(tasks),
        "tasks_covered": len(per_task),
        "samples_per_task": {
            "complete_passes": samples[0],
            "max": samples[-1],
            "mean": round(len(rows) / max(1, len(per_task)), 2),
        },
        "families": {
            family: {
                "tasks": count,
                "trajectories": rollouts.get(family, 0),
                "resolved": resolved.get(family, 0),
                "rate": _rate(resolved.get(family, 0), rollouts.get(family, 0)),
                "samples_per_task": round(rollouts.get(family, 0) / max(1, count), 2),
            }
            for family, count in sorted(families.items())
        },
        "errors": dict(errors.most_common(5)),
        "bytes": index.stat().st_size if index.exists() else 0,
        "jsonl": str(index),
    }
    target = args.data / "trajectories" / f"{args.label}.summary.json"
    target.write_text(json.dumps(summary, indent=1))

    lines = [
        f"# Batch {args.label}: {args.status}",
        "",
        f"- trajectories: {len(rows)} of target {args.target}",
        f"- resolved: {sum(resolved.values())} ({_pct(summary['resolved_rate'])})",
        f"- tasks covered: {len(per_task)} of {len(tasks)}",
        f"- samples per task: {samples[0]} complete, {samples[-1]} max",
        f"- deadline: {summary['deadline']}; passes: {args.passes}",
        "",
        "| family | tasks | trajectories | per task | resolved | rate |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for family, stats in summary["families"].items():
        lines.append(
            f"| {family} | {stats['tasks']} | {stats['trajectories']} | "
            f"{stats['samples_per_task']} | {stats['resolved']} | {_pct(stats['rate'])} |"
        )
    if errors:
        lines += ["", "## errors", ""] + [
            f"- {count}x {text}" for text, count in errors.most_common(5)
        ]
    (args.data / "BATCH.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
