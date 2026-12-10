"""Prefill bench for the scan: 2k, 32k and 256k at a constant 1,024-token slice.

The model is built from `configs/archive/long256k_eval_3l.toml` and the checkpoint is the 3L/768
pilot (runs/masterpiece/ckpt.pt by default). Only `loop_passes` changes with the input
length, so every measurement runs the same weights, slice width and halo; the number of
sequential carry steps is the only variable.

The head is applied to the last 1,024 tokens only. A 262,144 x 32,768 logit tensor is
34 GB, and a prefill only needs the final position to answer a question.
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/home/sehaxe/dormouse2/train/src")
sys.path.insert(0, "/home/sehaxe/dormouse2/core/src")
sys.path.insert(0, "/home/sehaxe/dormouse2/dormouse-kernels/src")

from dormouse_train.config_load import load_config
from dormouse_train.data.bin import TokenBin
from dormouse_train.model import scan as scan_mod
from dormouse_train.model.model import DormouseModel

ROOT = Path("/home/sehaxe/dormouse2/train")
DATA = Path("/mnt/e43497ab-0ff2-45b4-b45f-28de3339a53e/data-token-hard15/heldout.bin")


def peak_mb() -> float:
    """Peak resident set size of this process, in MiB."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs/archive/long256k_eval_3l.toml"))
    ap.add_argument("--ckpt", default=str(ROOT / "runs/masterpiece/ckpt.pt"))
    ap.add_argument("--lengths", default="2048,32768,262144")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--data", default=str(DATA))
    args = ap.parse_args()
    config = load_config(Path(args.config))
    raw = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    buf = TokenBin(args.data, config.data.dtype)
    out = []
    for length in [int(v) for v in args.lengths.split(",")]:
        passes = length // 1024
        mcfg = replace(config.model, loop_passes=passes)
        model = DormouseModel(mcfg).to(args.device).eval()
        missing, unexpected = model.load_state_dict(raw["model"], strict=False)
        #: The scan never reads the loop gates or the pass mixers; a different slice
        #: count changes their shape by construction. Every block weight must load.
        ignored = ("loop_gates.", "pass_mix", "pass_scale", "pass_shift", "mor_router")
        real_missing = [name for name in missing if not name.startswith(ignored)]
        if real_missing:
            raise SystemExit(f"missing weights: {real_missing[:4]}")
        start = 0
        x = torch.from_numpy(np.asarray(buf.tokens[start : start + length], dtype=np.int64))[None]
        x = x.to(args.device)
        if args.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        with torch.no_grad():
            h = model.embed(x)
            h = scan_mod.scan(model, h, None)
            tail = h[:, -(1024):]
            tail = model._finish(tail, x[:, -(1024):], None, False)
            _ = model.head(tail)
        dt = time.perf_counter() - t0
        peak = torch.cuda.max_memory_allocated() / 2**20 if args.device == "cuda" else peak_mb()
        row = {
            "length": length,
            "slices": passes,
            "slice": length // passes,
            "device": args.device,
            "s": round(dt, 2),
            "tok_s": round(length / dt, 1),
            "peak_mb": round(peak, 1),
            "unexpected": len(unexpected),
        }
        print(json.dumps(row))
        out.append(row)
    print(json.dumps({"peak_mb_total": round(peak_mb(), 1), "rows": out}))


if __name__ == "__main__":
    main()
