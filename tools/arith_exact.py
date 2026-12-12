"""Exact-match arithmetic on the held-out procedural split.

The verified corpus asks for the whole worked trace. This probe decodes greedily from
the prompt and compares the final `answer:` line, with the trace exact match reported
beside it: a model can carry every column and still miss the last digit, and the two
numbers say different things.

    python tools/arith_exact.py --config configs/virtual_vs_real_v.toml \
        --ckpt runs/virtual_vs_real/v/ckpt.pt --tasks 200 --max-width 3
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch
from tokenizers import Tokenizer

from dormouse_train.config_load import load_config
from dormouse_train.model.decode import DecodeSession
from dormouse_train.model.model import DormouseModel
from dormouse_train.train.checkpoint import load
from verified.tasks import Task, make_task
from verified.verify import verify

SPLIT_BIT = 1 << 62
KIND_SHIFT = 58
ANSWER = re.compile(r"answer:\s*(-?\d+)")


def parse_args() -> argparse.Namespace:
    """Checkpoint, config, and how many tasks to decode."""
    parser = argparse.ArgumentParser(prog="arith-exact")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--tasks", type=int, default=200)
    parser.add_argument("--max-width", type=int, default=3)
    parser.add_argument("--max-new", type=int, default=128)
    parser.add_argument(
        "--leading-eos",
        action="store_true",
        help="put the document separator before the prompt, as the packed bin does",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def width(task: Task) -> int:
    """Largest operand width in the prompt, in decimal digits."""
    return max(len(part) for part in task.prompt.split()[1:])


def carried(task: Task) -> bool:
    """True when the worked trace uses at least one carry or borrow."""
    return "carry 1" in task.target or "borrow 1" in task.target


def expected(task: Task) -> int:
    """The integer the target's last line answers."""
    return int(ANSWER.findall(task.target)[-1])


def candidate_tasks(max_width: int) -> list[Task]:
    """Held-out arithmetic tasks, in seed order, with their answers verified."""
    tasks: list[Task] = []
    counter = 0
    while len(tasks) < 5000:
        task = make_task("arithmetic", (1 << 62) | counter)
        counter += 1
        if width(task) > max_width:
            continue
        verify(task)
        tasks.append(task)
    return tasks


def decode(
    model: DormouseModel, tokenizer: Tokenizer, prompt: str, max_new: int, leading_eos: bool = False
) -> str:
    """Greedy continuation of `prompt` through the incremental decoder."""
    device = next(model.parameters()).device
    ids = tokenizer.encode(prompt + "\n").ids
    if leading_eos:
        ids = [0] + ids
    ids = torch.tensor([ids], device=device)
    session = DecodeSession(model)
    session.prefill(ids)
    produced: list[int] = []
    for _ in range(max_new):
        token = int(session.token.item())
        if token == 0:
            break
        produced.append(token)
        session.step()
    return tokenizer.decode(produced)


def main() -> None:
    """Decode the selected tasks and print one summary object."""
    args = parse_args()
    config = load_config(args.config)
    #: Warn-only by design: drift from a stamped checkpoint prints and is accepted.
    checkpoint = load(args.ckpt, allow_code_drift=True)
    model = DormouseModel(config.model).to(args.device)
    model.load_state_dict(checkpoint.model)
    model.eval()
    tokenizer = Tokenizer.from_file(str(config.data.tokenizer))
    tasks = candidate_tasks(args.max_width)
    carried_tasks = [task for task in tasks if task.subtask in ("add", "sub") and carried(task)][
        : args.tasks
    ]
    if len(carried_tasks) < args.tasks:
        carried_tasks = [task for task in tasks if carried(task)][: args.tasks]
    rows: list[dict[str, object]] = []
    for task in carried_tasks:
        text = decode(model, tokenizer, task.prompt, args.max_new, args.leading_eos)
        found = ANSWER.findall(text)
        got = int(found[-1]) if found else None
        rows.append(
            {
                "seed": task.seed,
                "prompt": task.prompt,
                "op": task.subtask,
                "width": width(task),
                "expected": expected(task),
                "got": got,
                "answer_exact": got == expected(task),
                "trace_exact": text.strip() == task.target.strip(),
                "text": text,
            }
        )
    summary = {
        "kind": "arithmetic",
        "checkpoint": str(args.ckpt),
        "tasks": len(rows),
        "answer_exact": sum(bool(row["answer_exact"]) for row in rows),
        "trace_exact": sum(bool(row["trace_exact"]) for row in rows),
        "by_op": {
            op: {
                "tasks": sum(row["op"] == op for row in rows),
                "answer_exact": sum(
                    bool(row["answer_exact"]) for row in rows if row["op"] == op
                ),
            }
            for op in ("add", "sub", "mul")
        },
        "omega": None
        if model.loop_omega is None
        else model.loop_omega.detach().tolist(),
        "samples": rows[:8],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
