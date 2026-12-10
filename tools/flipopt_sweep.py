"""Run the FlipOpt arms from one base config, one after another.

The base is `configs/archive/flipopt_base.toml`; every arm replaces only the optimizer and
its three knobs, so the model, data, seed and step budget cannot drift between arms.
The journal is the result: `runs/flipopt/<arm>/run.jsonl` carries BPB, tokens/s,
per-step flips and reversals, and the scale vector at every eval.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import shutil
import time
from pathlib import Path

import torch

from dormouse_train.config import Config
from dormouse_train.config_load import load_config
from dormouse_train.config_validate import validate
from dormouse_train.train.trainer import Trainer

ARMS: dict[str, dict[str, object]] = {
    "adamw": {},
    "tau05": {"optimizer": "flip", "flip_tau": 0.5},
    "tau10": {"optimizer": "flip", "flip_tau": 1.0},
    "tau20": {"optimizer": "flip", "flip_tau": 2.0},
    "budget": {"optimizer": "flip", "flip_tau": 1.0, "flip_budget": 16},
    "cautious": {"optimizer": "flip", "flip_tau": 1.0, "flip_cautious": True},
}


def arm_config(base: Config, arm: str, *, steps: int, tag: str) -> Config:
    """Return the base with this arm's optimizer knobs and its own output directory."""
    if arm not in ARMS:
        raise SystemExit(f"unknown arm {arm!r}; choose from {', '.join(ARMS)}")
    name = f"{tag}_{arm}" if tag else arm
    train = dataclasses.replace(
        base.train,
        **ARMS[arm],
        out=Path("/home/sehaxe/dormouse2/train/runs/flipopt") / name,
        ckpt_every=min(500, steps),
        eval_every=min(100, steps),
    )
    config = dataclasses.replace(base, train=train)
    validate(config)
    return config


def finished(config: Config, steps: int) -> bool:
    """Whether this arm's journal already records the full run."""
    path = config.train.out / "run.jsonl"
    if not path.exists():
        return False
    last = None
    for line in path.read_text(encoding="utf-8").splitlines():
        last = json.loads(line)
    return last is not None and last.get("kind") == "end" and last.get("step") == steps


def run_with_retry(config: Config, steps: int, device: str | None, arm: str) -> None:
    """Run one arm, resuming from its last checkpoint or waiting out an OOM."""
    for attempt in range(1, 13):
        checkpoint = config.train.out / "ckpt.pt"
        resume = checkpoint.exists()
        if config.train.out.exists() and not resume:
            failed = Path("/tmp/opencode/flipopt-failed") / f"{config.train.out.name}-{attempt}"
            failed.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(config.train.out), str(failed))
        began = time.perf_counter()
        print(
            f"start {arm} attempt {attempt} resume={resume} -> {config.train.out}",
            flush=True,
        )
        try:
            Trainer(config, steps=steps, device=device, resume=resume).run()
        except torch.OutOfMemoryError:
            print(f"OOM {arm} attempt {attempt}; waiting 120s", flush=True)
            torch.cuda.empty_cache()
            time.sleep(120)
            continue
        print(f"done {arm} in {time.perf_counter() - began:.1f}s", flush=True)
        return
    raise SystemExit(f"{arm} ran out of memory twelve times")


def main() -> int:
    """Run the requested arms and print one line per arm."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=Path("configs/archive/flipopt_base.toml"))
    parser.add_argument("--arms", default="adamw,tau05,tau10,tau20,budget")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--tag", default="")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    base = load_config(args.base)
    for arm in [name.strip() for name in args.arms.split(",") if name.strip()]:
        config = arm_config(base, arm, steps=args.steps, tag=args.tag)
        if finished(config, args.steps):
            print(f"skip {arm}: {config.train.out} already has {args.steps} steps")
            continue
        run_with_retry(config, args.steps, args.device, arm)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
