"""Measure how often the model ends a turn with its own end token.

The demo header shows this number instead of claiming a stop it did not see. A turn
starts from the same rendered prompt the server would send for one task, and is counted
as a model stop only when `<|end|>` is the token the model chose. A turn the token budget
ended is a `budget` turn; a client stop or the `<|user|>` boundary is `harness`.

    DORMOUSE_KDA_FLA=0 .venv/bin/python tools/stop_rate.py \
        --config configs/sft_agent_clean.toml \
        --checkpoint runs/sft_agent_clean/ckpt.pt --limit 96 --count 30

Writes `<checkpoint dir>/stop_rate.json` and prints the rate.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from serve_openai import Engine

__all__ = ["measure"]

DEFAULT_PROMPTS = Path("data-agentic/tasks/tasks.jsonl")


def _prompts(path: Path, count: int) -> list[dict[str, str]]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    step = max(1, len(rows) // count)
    chosen = rows[::step][:count]
    return [
        {"id": str(row.get("id", index)), "text": str(row["prompt"])}
        for index, row in enumerate(chosen)
    ]


def measure(engine: Engine, prompts: list[dict[str, str]], limit: int) -> dict[str, object]:
    """One first turn per prompt; the turn ends where the model ends it."""
    turns: list[dict[str, object]] = []
    started = time.time()
    with torch.no_grad():
        for prompt in prompts:
            ids = engine.prompt_ids([{"role": "user", "content": prompt["text"]}])
            budget = min(limit, engine.seq_len - len(ids))
            if budget <= 0:
                turns.append({"id": prompt["id"], "stopped_by": "no_room", "completion_tokens": 0})
                continue
            _, reason, produced, stopped_by = engine.generate(ids, budget)
            turns.append(
                {
                    "id": prompt["id"],
                    "stopped_by": stopped_by,
                    "finish_reason": reason,
                    "completion_tokens": produced,
                }
            )
            print(
                f"{prompt['id']:>12} {stopped_by:<7} {produced:>3} tok  "
                f"({len(turns)}/{len(prompts)})",
                file=sys.stderr,
                flush=True,
            )
    #: `no_room` never generated a token (the prompt filled the window), so it is not a
    #: turn that failed to stop: counting it would deflate the rate with non-answers.
    judged = [turn for turn in turns if turn["stopped_by"] != "no_room"]
    stopped = sum(1 for turn in judged if turn["stopped_by"] == "model")
    return {
        "checkpoint": str(engine.checkpoint_path),
        "model": engine.model_id,
        "step": engine.step,
        "stop_text": engine.stop_text,
        "limit": limit,
        "prompts": len(turns),
        "judged": len(judged),
        "no_room": len(turns) - len(judged),
        "stopped": stopped,
        #: A rate over zero judged turns is unknown, not 0 %.
        "rate": round(stopped / len(judged), 4) if judged else None,
        "seconds": round(time.time() - started, 1),
        "measured_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "turns": turns,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/sft_agent_clean.toml"))
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/sft_agent_clean/ckpt.pt"))
    parser.add_argument("--limit", type=int, default=96, help="completion-token budget per turn")
    parser.add_argument("--count", type=int, default=30, help="turns measured")
    parser.add_argument("--prompts", type=Path, default=DEFAULT_PROMPTS)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--device", default="cpu", choices=["cuda", "cpu"])
    args = parser.parse_args()
    engine = Engine(args.config, args.checkpoint, args.limit, device=args.device, dtype="fp32")
    prompts = _prompts(args.prompts, args.count)
    report = measure(engine, prompts, args.limit)
    out = args.out or args.checkpoint.with_name("stop_rate.json")
    out.write_text(json.dumps(report, indent=1) + "\n")
    rate = "n/a" if report["rate"] is None else f"{report['rate'] * 100:.0f}%"
    print(
        f"stop {report['stopped']}/{report['judged']} judged turns ({rate}), "
        f"{report['no_room']} no-room, in {report['seconds']}s -> {out}"
    )


if __name__ == "__main__":
    main()
