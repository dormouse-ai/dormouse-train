"""Wait for the GPU, claim the card, sample the cycle-2 pool with the cycle-1 checkpoint."""
from __future__ import annotations

import runpy
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAIN = HERE.parents[2] / "train"
sys.path.insert(0, str(TRAIN / "src"))

from dormouse_train.train.gpulock import claim  # noqa: E402


def used_mib() -> int:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True,
    ).splitlines()[0].strip()
    return int(out)


while True:
    if used_mib() < 2500:
        try:
            claim(HERE / "cycle2_generation")
        except RuntimeError:
            time.sleep(5)
            continue
        if used_mib() < 2500:
            print(f"CLAIMED {time.strftime('%Y-%m-%dT%H:%M:%S%z')} used={used_mib()} MiB", flush=True)
            break
    time.sleep(2)

ids = (HERE / "cycle2_pool_ids.txt").read_text().strip()
args = [
    "tools/agentic/evaluate.py",
    "--config", str(HERE / "cycle1.toml"),
    "--checkpoint", str(HERE / "cycle1_run/ckpt.pt"),
    "--tasks", str(HERE / "cycle2_pool_tasks.jsonl"),
    "--label", "cycle2_pool",
    "--split", "train",
    "--task-ids", ids,
    "--samples", "1",
    "--temperature", "0",
    "--max-steps", "8",
    "--seed", "1234",
    "--device", "cuda",
    "--cache-prefill",
    "--out", str(HERE / "cycle2_generation"),
]
sys.argv = args
runpy.run_path(str(TRAIN / "tools/agentic/evaluate.py"), run_name="__main__")
