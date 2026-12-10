"""Best-of-N on the agentic tasks with the task's own checker as the only verdict.

`evaluate.py` scores one sample at a time; this driver adds the thing the demo asks
for: sample a task until the exact checker passes, then stop. A task that is solved on
sample 3 costs three samples, not N, and the record says how many it took.

The base 138M checkpoint cannot end a turn with its own end token: its vocabulary ends
at 32767 and the corpus's `<|end|>` is 32770. Every turn therefore stops on the token
budget, and each record says `stopped_by: "budget"` rather than claiming a stop. That
is the honest caveat, and the aggregate repeats it.

CPU is a first-class device here because the card may be busy:

    python tools/agentic/bestofn.py --config configs/train138m.toml \
        --checkpoint runs/train138m/ckpt.pt --device cpu --split all \
        --limit 30 --samples 256 --time-budget 1800

The time budget is a hard cap on new samples, not a promise to finish: tasks not
started are written as `censored` rows so a partial sweep cannot pass for a full one.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import zlib
from collections.abc import Callable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import evaluate  # noqa: E402

__all__ = ["drive_task", "main", "summarize", "validate_rows"]


def seed_for(task_id: str, sample: int, base: int) -> int:
    """The per-sample seed `evaluate.main` uses, so a sweep is reproducible."""
    return base + sample * 100003 + zlib.crc32(task_id.encode()) % 100000


def drive_task(
    task: dict[str, Any],
    cap: int,
    run_sample: Callable[[int], dict[str, Any]],
    *,
    deadline: float | None = None,
) -> dict[str, Any]:
    """Sample one task until it passes or `cap` is reached.

    `run_sample(sample)` returns one `evaluate.episode` record. A deadline stops before
    the next sample, never in the middle of one, and leaves the row censored with the
    count already spent.
    """
    started = time.time()
    samples_used = 0
    resolved = False
    tokens = 0
    censored = False
    for sample in range(cap):
        if deadline is not None and time.monotonic() >= deadline:
            censored = not resolved
            break
        record = run_sample(sample)
        samples_used += 1
        tokens += int(record.get("tokens_out") or 0)
        if record.get("resolved"):
            resolved = True
            break
    return {
        "task": task["id"],
        "family": task["family"],
        "split": task["split"],
        "samples_used": samples_used,
        "resolved": resolved,
        "censored": censored and not resolved,
        "tokens_generated": tokens,
        "seconds": round(time.time() - started, 2),
    }


def validate_rows(rows: list[dict[str, Any]], cap: int) -> None:
    """Refuse a record set that cannot describe a real sweep.

    A silently double-counted task or a sample count above the cap turns `pass@N`
    into a number that looks measured and is not, so these are errors, not warnings.
    """
    seen: set[str] = set()
    for row in rows:
        task = row.get("task")
        if not isinstance(task, str) or not task:
            raise ValueError(f"row has no task id: {row!r}")
        if task in seen:
            raise ValueError(f"task {task!r} appears twice")
        seen.add(task)
        used = row.get("samples_used")
        if not isinstance(used, int) or isinstance(used, bool):
            raise ValueError(f"{task}: samples_used must be an int, got {used!r}")
        if used < 0 or used > cap:
            raise ValueError(f"{task}: samples_used {used} is outside 0..{cap}")
        resolved = row.get("resolved")
        if not isinstance(resolved, bool):
            raise ValueError(f"{task}: resolved must be a bool, got {resolved!r}")
        if resolved and used == 0:
            raise ValueError(f"{task}: resolved with zero samples")
        if used == 0 and not row.get("censored"):
            raise ValueError(f"{task}: zero samples is only legal for a censored row")
        tokens = row.get("tokens_generated")
        if not isinstance(tokens, int) or isinstance(tokens, bool) or tokens < 0:
            raise ValueError(f"{task}: tokens_generated must be a non-negative int")


def summarize(rows: list[dict[str, Any]], cap: int) -> dict[str, Any]:
    """Aggregate per-task rows; `pass@N` is over tasks that were actually sampled."""
    validate_rows(rows, cap)
    evaluated = [row for row in rows if row["samples_used"] > 0]
    resolved = [row for row in evaluated if row["resolved"]]
    solved_at_one = [row for row in resolved if row["samples_used"] == 1]
    censored = [row for row in rows if row["samples_used"] < cap and not row["resolved"]]
    seconds = sum(float(row.get("seconds") or 0.0) for row in rows)
    tokens = sum(int(row.get("tokens_generated") or 0) for row in rows)
    used = sum(int(row["samples_used"]) for row in rows)
    return {
        "cap": cap,
        "tasks_selected": len(rows),
        "tasks_evaluated": len(evaluated),
        "tasks_resolved": len(resolved),
        "pass_at_n": round(len(resolved) / max(1, len(evaluated)), 4),
        "solved_at_sample_1": len(solved_at_one),
        "fraction_solved_at_sample_1": round(len(solved_at_one) / max(1, len(evaluated)), 4),
        "median_samples_per_solved_task": (
            statistics.median(row["samples_used"] for row in resolved) if resolved else None
        ),
        "samples_used": used,
        "tokens_generated": tokens,
        "wall_seconds": round(seconds, 2),
        "wall_seconds_per_sample": round(seconds / max(1, used), 3),
        "censored_tasks": len(censored),
        "complete": len(censored) == 0 and len(evaluated) == len(rows),
        "notes": (
            "pass_at_n counts tasks with at least one checker pass among the samples "
            "actually run; when complete is false it is a lower bound, not pass@N."
        ),
    }


def _tasks(path: Path, split: str, limit: int, offset: int, ids: str) -> list[dict[str, Any]]:
    tasks = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if split != "all":
        tasks = [task for task in tasks if task["split"] == split]
    if ids:
        wanted = {item.strip() for item in ids.split(",") if item.strip()}
        tasks = [task for task in tasks if task["id"] in wanted]
    return tasks[offset : offset + limit if limit else None]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/train138m.toml")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "runs/train138m/ckpt.pt")
    parser.add_argument("--tasks", type=Path, default=evaluate.TASKS)
    parser.add_argument("--label", default="bestofn")
    parser.add_argument("--split", choices=["train", "heldout", "all"], default="all")
    parser.add_argument("--samples", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--max-new", type=int, default=192)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--task-ids", default="")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--time-budget", type=float, default=0.0, help="seconds, 0 = no cap")
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "bestofn")
    args = parser.parse_args()

    tasks = _tasks(args.tasks, args.split, args.limit, args.offset, args.task_ids)
    if not tasks:
        raise SystemExit("no tasks selected")
    if args.samples < 1:
        raise SystemExit("--samples must be at least 1")

    args.out.mkdir(parents=True, exist_ok=True)
    evaluate.OUT = args.out
    model, tokenizer, config = evaluate.load_model(args.config, args.checkpoint, args.device)
    end_id = tokenizer.token_to_id("<|end|>")
    #: The corpus ends a document with id 32770; the base vocabulary is 32768 wide.
    corpus_end_id = 32770
    can_emit_stop = end_id is not None and end_id < int(config.model.vocab)
    deadline = time.monotonic() + args.time_budget if args.time_budget > 0 else None

    rows_path = args.out / f"{args.label}.tasks.jsonl"
    started = time.time()
    rows: list[dict[str, Any]] = []
    with rows_path.open("w") as sink:
        for index, task in enumerate(tasks, 1):
            if deadline is not None and time.monotonic() >= deadline:
                row = {
                    "task": task["id"],
                    "family": task["family"],
                    "split": task["split"],
                    "samples_used": 0,
                    "resolved": False,
                    "censored": True,
                    "tokens_generated": 0,
                    "seconds": 0.0,
                }
            else:

                def run_sample(sample: int, task: dict[str, Any] = task) -> dict[str, Any]:
                    return evaluate.episode(
                        task,
                        model=model,
                        tokenizer=tokenizer,
                        config=config,
                        label=args.label,
                        sample=sample,
                        temperature=args.temperature,
                        max_steps=args.max_steps,
                        max_new=args.max_new,
                        seed=seed_for(task["id"], sample, args.seed),
                        keep=False,
                        graph=False,
                        cache_prefill=False,
                        device=args.device,
                    )

                row = drive_task(task, args.samples, run_sample, deadline=deadline)
            rows.append(row)
            sink.write(json.dumps(row) + "\n")
            sink.flush()
            print(
                f"{index}/{len(tasks)} {row['task']} samples={row['samples_used']} "
                f"resolved={row['resolved']} {row['seconds']}s",
                flush=True,
            )

    meta = summarize(rows, args.samples)
    meta.update(
        {
            "label": args.label,
            "checkpoint": str(args.checkpoint),
            "config": str(args.config),
            "split": args.split,
            "temperature": args.temperature,
            "max_steps": args.max_steps,
            "max_new": args.max_new,
            "device": args.device,
            "seconds": round(time.time() - started, 1),
            "stop_token": {
                "tokenizer_id": end_id,
                "corpus_end_id": corpus_end_id,
                "vocab": int(config.model.vocab),
                "can_emit_stop": can_emit_stop,
                "caveat": (
                    f"the base tokenizer has no `<|end|>` (corpus id {corpus_end_id}) and "
                    f"the vocabulary ends at {int(config.model.vocab) - 1}; every episode "
                    "ends on the token budget and `stopped_by` says `budget`"
                    if not can_emit_stop
                    else "the checkpoint's vocabulary contains its end token"
                ),
            },
        }
    )
    (args.out / f"{args.label}.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
