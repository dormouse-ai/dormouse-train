"""Wait for the card, claim it once, and run the noise protocol experiments."""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

from dormouse_train.train import gpulock

REPO = Path("/home/sehaxe/dormouse2/wt-v3")
PY = str(REPO / ".venv/bin/python")
RUNNER = str(REPO / "research/noise_run.py")
CONFIG = str(REPO / "research/latentmoe/dense_e64_l192.toml")
OUT = REPO / "research/noise"


def mem_used() -> int:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True
    )
    return int(out.strip())


def wait_and_claim() -> None:
    while True:
        try:
            if mem_used() <= 2500:
                gpulock.claim(str(OUT / "lock"))
                return
        except RuntimeError:
            pass
        time.sleep(1)


def run(tag: str, extra: list[str], steps: int = 1000) -> None:
    started = time.time()
    log = OUT / f"{tag}.log"
    cmd = [
        PY,
        RUNNER,
        "--config",
        CONFIG,
        "--out",
        str(OUT / "runs" / tag),
        "--json",
        str(OUT / f"{tag}.json"),
        "--steps",
        str(steps),
        *extra,
    ]
    env = os.environ.copy()
    env["DORMOUSE_ALLOW_SHARED"] = "1"
    env["DORMOUSE_SG_CTRL"] = "sign"
    env["DORMOUSE_SIGN_ETA"] = "0.05"
    env["DORMOUSE_ROUTER_MEAN_BETA"] = "0.2"
    with log.open("w") as fh:
        code = subprocess.call(cmd, cwd=REPO, env=env, stdout=fh, stderr=subprocess.STDOUT)
    print(f"{tag} exit={code} t={time.time()-started:.1f}s", flush=True)
    if code != 0:
        raise SystemExit(code)


def hashes(a: str, b: str) -> tuple[str, str]:
    return (
        json.loads((OUT / f"{a}.json").read_text())["hash"]["all"],
        json.loads((OUT / f"{b}.json").read_text())["hash"]["all"],
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    wait_and_claim()
    print("claimed", flush=True)
    try:
        run("base_s0_a", ["--seed", "0", "--eval-windows", "112"])
        run("base_s0_b", ["--seed", "0", "--eval-windows", "0"])
        for seed in (1, 2, 3, 4):
            run(f"base_s{seed}", ["--seed", str(seed), "--eval-windows", "0"])
        run("d523_s0", ["--seed", "0", "--d-ffn", "523", "--eval-windows", "0"])
        run("p501_s0", ["--seed", "0", "--paired-init", "--eval-windows", "0"])
        run("p523_s0", ["--seed", "0", "--d-ffn", "523", "--paired-init", "--eval-windows", "0"])
        run(
            "w512_s0",
            ["--seed", "0", "--d-ffn", "512", "--paired-init", "--eval-windows", "16", "--eval-ffn-dense"],
        )
    finally:
        gpulock.release()
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
