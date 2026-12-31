"""Serial speed100k arms: run trainer per arm config, summarise journal, drop ckpt.

Usage: .venv/bin/python research/speed100k_data/run_arms.py --steps 200 \
    --arms control8192 fp4both8192 [--force-shared]
Refuses to start on a busy GPU (other compute apps present) unless --force-shared,
in which case every summary row is flagged shared=True. One card, serial arms.
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

def gpu_busy() -> list[str]:
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                          "--format=csv,noheader"], capture_output=True, text=True).stdout
    return [line.strip() for line in out.splitlines() if line.strip()]

def summarise(arm: str, steps: int, wall_s: float, shared: bool, rc: int) -> dict:
    run = ROOT / "runs" / "speed100k" / arm / "run.jsonl"
    s: dict = {"arm": arm, "steps_req": steps, "wall_s": round(wall_s, 1),
               "shared_gpu": shared, "exit": rc, "ok": False}
    if not run.exists():
        s["error"] = "no journal"
        return s
    rows = [json.loads(x) for x in run.open() if x.strip()]
    st = [r for r in rows if r.get("kind") == "step" and "step_s" in r]
    if not st:
        s["error"] = "no step rows"
        s["last_rows"] = rows[-2:]
        return s
    tail = st[10:] if len(st) > 20 else st
    ss = [r["step_s"] for r in tail]
    toks = [r["tok_s"] for r in tail if "tok_s" in r]
    last20 = st[-20:]
    s.update({
        "ok": True, "n_steps": len(st), "tokens_per_step": st[0].get("tokens"),
        "step_s_median": round(statistics.median(ss), 4),
        "step_s_mean": round(statistics.mean(ss), 4),
        "step_s_p90": round(sorted(ss)[int(0.9 * len(ss))], 4),
        "tok_s_median": round(statistics.median(toks), 1) if toks else None,
        "loss_mean_last20": round(statistics.mean(r["loss"] for r in last20), 4),
        "loss_last": st[-1]["loss"],
        "loss_first20_mean": round(statistics.mean(r["loss"] for r in st[:20]), 4),
    })
    ev = [r for r in rows if r.get("kind") == "eval"]
    if ev:
        e = ev[-1]
        c = e.get("counters", {})
        s["eval"] = {"step": e.get("step"), "loss": e.get("loss"), "bpb": e.get("bpb"),
                     "peak_gib": e.get("peak_gib")}
        s["counters"] = {k: c[k] for k in sorted(c)
                         if any(t in k for t in ("bwd_dx", "bwd_dw", "bwd_pad",
                                                  "quantise", "lowbit", "weight_avg",
                                                  "ckpt", "clip", "optim"))}
    end = [r for r in rows if r.get("kind") == "end"]
    if end:
        s["end"] = {k: end[-1].get(k) for k in ("peak_gib", "lowbit_calls",
                                                 "lowbit_quantise", "lowbit_gemm_share")}
    lb = [r for r in rows if r.get("kind") == "lowbit"]
    if lb:
        s["lowbit_end"] = lb[-1]
    return s

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--steps-map", default=None,
                    help="arm:steps,arm:steps overrides --steps")
    ap.add_argument("--force-shared", action="store_true")
    ap.add_argument("--keep-ckpt", action="store_true")
    ap.add_argument("--out", type=Path, default=ROOT / "research/speed100k_data/summary.jsonl")
    a = ap.parse_args()
    smap = {}
    if a.steps_map:
        smap = {k: int(v) for k, v in (p.split(":") for p in a.steps_map.split(","))}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    for arm in a.arms:
        busy = gpu_busy()
        # our own children are gone between arms; any compute app here is someone else's
        shared = bool(busy)
        if shared and not a.force_shared:
            print(f"REFUSE {arm}: GPU busy {busy}; use --force-shared to run shared", flush=True)
            return 2
        steps = smap.get(arm, a.steps)
        cfg = f"configs/speed100k/{arm}.toml"
        # A crashed prior attempt left a journal with no checkpoint: the trainer
        # refuses it as an unresumable run. Our arm dirs hold no other state.
        arm_dir = ROOT / "runs" / "speed100k" / arm
        if arm_dir.exists() and not (arm_dir / "ckpt.pt").exists():
            for stale in arm_dir.iterdir():
                if stale.is_file():
                    stale.unlink()
        print(f"=== {arm} steps={steps} shared={shared} busy={busy}", flush=True)
        t0 = time.time()
        rc = subprocess.run([str(ROOT / ".venv/bin/python"), "-m", "dormouse_train.cli",
                             "train", "--config", cfg, "--steps", str(steps)],
                            cwd=ROOT).returncode
        wall = time.time() - t0
        s = summarise(arm, steps, wall, shared, rc)
        print(json.dumps(s, default=str)[:2000], flush=True)
        with a.out.open("a") as f:
            f.write(json.dumps({**s, "t_unix": round(time.time())}, default=str) + "\n")
        if not a.keep_ckpt:
            for name in ("ckpt.pt", "ckpt.step"):
                p = ROOT / "runs/speed100k" / arm / name
                if p.exists():
                    p.unlink()
    return 0

if __name__ == "__main__":
    sys.exit(main())
