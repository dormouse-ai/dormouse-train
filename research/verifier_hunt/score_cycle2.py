"""Compare frozen heldout greedy pass@1 before/after cycle 2 and against original baseline."""
from __future__ import annotations

import collections
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASKS = Path("/home/sehaxe/dormouse2/train/data-agentic/tasks/tasks.jsonl")
BASE = Path("/home/sehaxe/dormouse2/train/runs/sft_posttrain_fix3/rlvr_step0/fix3_step0_p1_t0.jsonl")
BEFORE = HERE / "cycle1_eval/cycle1_heldout_t0.jsonl"
AFTER = HERE / "cycle2_eval/cycle2_heldout_t0.jsonl"


def load(path: Path) -> dict[str, dict]:
    return {
        r["task"]: r
        for r in (json.loads(l) for l in path.read_text().splitlines() if l.strip())
    }


def main() -> None:
    tasks = {json.loads(l)["id"]: json.loads(l) for l in TASKS.read_text().splitlines() if l.strip()}
    base = load(BASE)
    before = load(BEFORE)
    after = load(AFTER)
    assert set(base) == set(before) == set(after) == {k for k, t in tasks.items() if t["split"] == "heldout"}
    for name, rows in (("base_fix3", base), ("before_cycle1", before), ("after_cycle2", after)):
        ok = {k for k, r in rows.items() if r["resolved"]}
        print(name, len(ok), "/", len(rows), f"{len(ok)/len(rows):.4f}")
    before_ok = {k for k, r in before.items() if r["resolved"]}
    after_ok = {k for k, r in after.items() if r["resolved"]}
    base_ok = {k for k, r in base.items() if r["resolved"]}
    fam = collections.defaultdict(lambda: {"tasks": 0, "base_fix3": 0, "before": 0, "after": 0})
    for k in before:
        f = tasks[k]["family"]
        s = fam[f]
        s["tasks"] += 1
        s["base_fix3"] += int(k in base_ok)
        s["before"] += int(k in before_ok)
        s["after"] += int(k in after_ok)
    out = {
        "tasks": len(before),
        "before_cycle2": {"resolved": len(before_ok), "pass_at_1": len(before_ok) / len(before)},
        "after_cycle2": {"resolved": len(after_ok), "pass_at_1": len(after_ok) / len(after)},
        "relative_lift_vs_before_cycle2": (len(after_ok) / len(after)) / (len(before_ok) / len(before)),
        "gate_1_5x": (len(after_ok) / len(after)) >= 1.5 * (len(before_ok) / len(before)),
        "base_fix3": {"resolved": len(base_ok), "pass_at_1": len(base_ok) / len(base)},
        "relative_lift_vs_base_fix3": (len(after_ok) / len(after)) / (len(base_ok) / len(base)),
        "newly_solved_vs_before": sorted(after_ok - before_ok),
        "lost_vs_before": sorted(before_ok - after_ok),
        "retained_of_before": len(before_ok & after_ok),
        "newly_solved_vs_base": sorted(after_ok - base_ok),
        "lost_vs_base": sorted(base_ok - after_ok),
        "families": dict(sorted(fam.items())),
    }
    print(json.dumps(out, indent=1))
    (HERE / "cycle2_eval_summary.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
