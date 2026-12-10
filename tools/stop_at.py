"""Stop a run at a token budget and prove a checkpoint exists afterwards.

A run started with `tokens = 2.3e9` cannot be given a new budget, and the wall clock is
the thing that actually matters before a deadline. This watches the journal and sends
SIGTERM at the target, which the trainer treats as a clean stop (`ckpt.pt` is written),
then refuses to report success until the checkpoint is there and newer than the stop.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
from pathlib import Path

__all__ = ["main"]


def _cmdline(pid: int) -> str:
    try:
        return Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode()
    except OSError:
        return ""


def _is_trainer(pid: int) -> bool:
    """Whether `pid` runs a dormouse trainer entry point, not a pid the kernel reused.

    The command line is the cheap first check; `_start_time` is the identity that is
    re-read before the signal, because argv can be inherited or faked.
    """
    words = _cmdline(pid).split()
    for index, word in enumerate(words):
        if Path(word).name in {"dorm", "dorm-train"}:
            return True
        if (
            word == "-m"
            and index + 1 < len(words)
            and words[index + 1].split(".")[0] == "dormouse_train"
        ):
            return True
        #: `python …/src/dormouse_train/cli.py train`
        if Path(word).name == "cli.py" and "dormouse_train" in Path(word).parts:
            return True
    return False


def _start_time(pid: int) -> str | None:
    """The kernel's start time for `pid` (field 22), which changes when a pid is reused."""
    try:
        after_name = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    except (OSError, IndexError):
        return None
    return after_name[19] if len(after_name) > 19 else None


def tokens_at(step: int, per_step: int) -> int:
    """Tokens seen after `step` steps."""
    return step * per_step


def main(argv: list[str] | None = None) -> int:
    """Poll the journal, stop the run at the budget, verify the checkpoint."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="run directory, e.g. runs/train138m")
    parser.add_argument("--pid", type=int, required=True, help="the training process")
    parser.add_argument("--tokens", type=int, required=True, help="stop at this many")
    parser.add_argument("--per-step", type=int, default=8192)
    parser.add_argument("--poll", type=float, default=60.0)
    args = parser.parse_args(argv)

    journal = Path(args.run) / "run.jsonl"
    if not journal.exists():
        print(f"no journal at {journal}", file=sys.stderr)
        return 2
    if not Path(f"/proc/{args.pid}").exists():
        print(f"the training process {args.pid} is gone", file=sys.stderr)
        return 1
    #: A pid is not an identity: the target may have exited and the kernel handed its
    #: number to an unrelated process, which would then receive SIGTERM. Refusing to
    #: signal anything that does not name a trainer is the only safe default.
    if not _is_trainer(args.pid):
        print(
            f"pid {args.pid} is not a dormouse trainer "
            f"({_cmdline(args.pid).strip()[:120] or 'no command line'}): refusing to signal "
            f"it. The start time recorded at launch is the identity, not the pid",
            file=sys.stderr,
        )
        return 2
    started = _start_time(args.pid)
    if started is None:
        print(f"cannot read the start time of pid {args.pid}", file=sys.stderr)
        return 1
    requested_at = 0.0
    target_step = args.tokens // args.per_step
    print(f"stop at step {target_step} ({args.tokens / 1e9:.2f}B tokens)", flush=True)
    while True:
        if not Path(f"/proc/{args.pid}").exists():
            print("the training process is gone before the budget", file=sys.stderr)
            return 1
        if _start_time(args.pid) != started:
            print(
                f"pid {args.pid} now belongs to a different process (start time changed): "
                "refusing to signal it",
                file=sys.stderr,
            )
            return 1
        if not _is_trainer(args.pid):
            print(
                f"pid {args.pid} no longer runs a trainer: refusing to signal it",
                file=sys.stderr,
            )
            return 1
        step = 0
        try:
            with journal.open() as handle:
                for line in handle:
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if record.get("kind") == "step":
                        step = int(record.get("step", step))
        except OSError:
            pass
        if step >= target_step:
            print(f"reached step {step}; sending SIGTERM", flush=True)
            requested_at = time.time()
            os.kill(args.pid, signal.SIGTERM)
            break
        print(f"  step {step}/{target_step}", flush=True)
        time.sleep(args.poll)

    #: SIGTERM is the trainer's clean stop; wait for it to write and exit.
    deadline = time.time() + 900
    while Path(f"/proc/{args.pid}").exists() and time.time() < deadline:
        time.sleep(5)
    if Path(f"/proc/{args.pid}").exists():
        print("the process did not exit after SIGTERM", file=sys.stderr)
        return 1
    checkpoint = Path(args.run) / "ckpt.pt"
    if not checkpoint.exists():
        print(f"no checkpoint at {checkpoint}: the stop lost the run", file=sys.stderr)
        return 1
    stamp = Path(args.run) / "ckpt.step"
    saved = stamp.read_text().strip() if stamp.exists() else "?"
    #: A checkpoint that predates the signal is the last periodic save, not this stop.
    #: Saying "stopped clean" over it was a claim the tool could not support.
    if checkpoint.stat().st_mtime < requested_at - 1.0:
        print(
            f"the checkpoint predates the stop: saved at step {saved}, "
            f"signal sent at step {step}. The run fell back to its periodic save.",
            file=sys.stderr,
        )
        return 1
    print(
        f"stopped at step {step}; checkpoint holds step {saved}, "
        f"{checkpoint.stat().st_size / 1e9:.2f} GB, written after the signal"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
