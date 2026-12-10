"""Collect `runs/depth_reason/*/metrics.json` into one table and a pass curve."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path("/home/sehaxe/dormouse2/train/runs/depth_reason")
ARMS = (("P1", 1, 0), ("P2", 2, 0), ("P4", 4, 0), ("P8", 8, 0), ("T8", 8, 64))
TASKS = ("copy", "reverse", "add", "sort", "brackets", "palindrome")


def load() -> dict[tuple[str, int, int], dict]:
    rows = {}
    for path in ROOT.glob("*_p*_t*/metrics.json"):
        data = json.loads(path.read_text())
        rows[(data["task"], data["passes"], data["tape_cells"])] = data
    return rows


def main() -> None:
    rows = load()
    lines = ["# Depth vs reasoning", ""]
    lines.append("| task | length | " + " | ".join(name for name, _, _ in ARMS) + " |")
    lines.append("|---|---|" + "---|" * len(ARMS))
    for task in TASKS:
        train_length = None
        lengths = set()
        for (name, _passes, _tape), data in rows.items():
            if name == task:
                lengths.update(int(k) for k in data["exact"])
                if data.get("train_exact"):
                    train_length = int(next(iter(data["train_exact"])))
        if train_length is not None:
            cells = []
            for _name, passes, tape in ARMS:
                data = rows.get((task, passes, tape))
                value = None if data is None else data["train_exact"].get(str(train_length))
                cells.append("" if value is None else f"{value['accuracy']:.1%}")
            lines.append(f"| {task} | {train_length} (train) | " + " | ".join(cells) + " |")
        for length in sorted(lengths):
            cells = []
            for _name, passes, tape in ARMS:
                data = rows.get((task, passes, tape))
                value = None if data is None else data["exact"].get(str(length))
                cells.append("" if value is None else f"{value['accuracy']:.1%}")
            lines.append(f"| {task} | {length} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## BPB on held-out text",
        "",
        "| task | kind | " + " | ".join(n for n, _, _ in ARMS) + " |",
        "|---|---|" + "---|" * len(ARMS),
    ]
    for task in TASKS:
        for key, label in (("task_bpb", "task-short"), ("natural_bpb", "natural")):
            cells = []
            for _name, passes, tape in ARMS:
                data = rows.get((task, passes, tape))
                cells.append("" if data is None else f"{data[key]:.3f}")
            lines.append(f"| {task} | {label} | " + " | ".join(cells) + " |")
    lines += ["", "## Probe curve (shortest test length, 50 examples)", ""]
    for task in TASKS:
        for name, passes, tape in ARMS:
            data = rows.get((task, passes, tape))
            if data is None:
                continue
            curve = " ".join(
                f"{point['step']}:{point['probe_accuracy']:.0%}" for point in data["curve"]
            )
            lines.append(f"- {task} {name}: {curve}")
    text = "\n".join(lines) + "\n"
    (ROOT / "table.md").write_text(text)
    (ROOT / "table.json").write_text(
        json.dumps(
            {
                f"{task}_p{passes}_t{tape}": data["exact"]
                for (task, passes, tape), data in rows.items()
            },
            indent=2,
        )
        + "\n"
    )
    print(text)


if __name__ == "__main__":
    main()
