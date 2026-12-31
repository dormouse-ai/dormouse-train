"""Queue-ready Phase-1 bench: 200 production steps, tok/s from the journal.

Run it only in a verified free GPU window: the script refuses (exit 2) when
other processes hold more than 2 GiB on the pinned card, so a queued run can
never lie about its numbers. It drives the real Trainer (graph path per the
config), so the figure includes batch build, journal buffering and the
boundary reads Phase 1 moved -- the same whole-loop wall the SPEED-100K
journals report through `train.rate()`. A before/after pair is two runs of
this script on the same card in the same quiet window, one per tree.

    uv run python tools/phase1_bench.py --steps 200 --device cuda:1

Writes one checkpoint at the final step under --out (default /tmp/opencode),
like any Trainer run; point --out at a disk with room for it.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from dormouse_train.config_load import load_config
from dormouse_train.train.rate import rate
from dormouse_train.train.trainer import Trainer

FOREIGN_LIMIT_MIB = 2048


def foreign_mib(device_index: int) -> int:
    """MiB other processes hold on the pinned GPU (`nvidia-smi` compute apps)."""
    uuid = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    target = None
    for line in uuid.splitlines():
        index, _, gpu_uuid = line.partition(",")
        if int(index.strip()) == device_index:
            target = gpu_uuid.strip()
    if target is None:
        raise SystemExit(f"no GPU at index {device_index}")
    apps = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,used_memory", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    total = 0
    for line in apps.splitlines():
        gpu_uuid, _, mib = line.partition(",")
        if gpu_uuid.strip() == target:
            total += int(mib.strip().removesuffix(" MiB"))
    return total


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="phase1_bench")
    parser.add_argument("--config", type=Path, default=Path("configs/train138m.toml"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--out", type=Path, default=Path("/tmp/opencode/phase1-bench-run"))
    args = parser.parse_args(argv)

    index = int(args.device.split(":")[-1]) if ":" in args.device else torch_index(args.device)
    foreign = foreign_mib(index)
    if foreign > FOREIGN_LIMIT_MIB:
        print(
            f"NOT MEASURED: {foreign} MiB held by others on {args.device} (> {FOREIGN_LIMIT_MIB})"
        )
        return 2

    config = load_config(args.config)
    import dataclasses

    config = dataclasses.replace(config, train=dataclasses.replace(config.train, out=args.out))
    Trainer(config, steps=args.steps, device=args.device).run()
    rows = [json.loads(line) for line in (args.out / "run.jsonl").read_text().splitlines()]
    summary = rate(rows)
    print(
        f"steps={summary['steps']:.0f} run_tok_s={summary['run']:.0f} "
        f"median_tok_s={summary['median']:.0f} last_tok_s={summary['last']:.0f} "
        f"device={args.device}"
    )
    return 0


def torch_index(device: str) -> int:
    return (
        int(device.removeprefix("cuda"))
        if device.startswith("cuda") and device[4:].isdigit()
        else 0
    )


if __name__ == "__main__":
    sys.exit(main())
