"""Re-run the final eval for a trained depth-reason checkpoint (no training)."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, "/home/sehaxe/dormouse2/train/tools")
import depth_reason as d  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True)
    parser.add_argument("--passes", type=int, required=True)
    parser.add_argument("--tape-cells", type=int, default=0)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out
    saved = torch.load(out / "ckpt.pt", map_location="cpu", weights_only=False)
    model, _ = d.build_model(args.passes, args.tape_cells, args.seed, True)
    model.load_state_dict(saved["model"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()
    metrics = {
        "task": args.task,
        "passes": args.passes,
        "tape_cells": args.tape_cells,
        "steps": int(saved["step"]),
        "batch": 8,
        "seed": args.seed,
        "parameters": sum(p.numel() for p in model.parameters()),
        "curve": saved.get("curve", []),
        "exact": {},
        "train_exact": {},
    }
    probe = d.TRAIN_PROBE[args.task]
    metrics["train_exact"][str(probe)] = d.exact_match(
        model, args.task, probe, n=200, batch=args.batch, seed=args.seed + probe
    )
    print("train", metrics["train_exact"], flush=True)
    for length in d.TEST_LENGTHS[args.task]:
        metrics["exact"][str(length)] = d.exact_match(
            model, args.task, length, n=200, batch=args.batch, seed=args.seed + length
        )
        print(length, metrics["exact"][str(length)], flush=True)
    metrics["task_bpb"] = d.short_bpb(model, args.task, args.seed)
    metrics["natural_bpb"] = d.natural_bpb(model, batch=1)
    print("bpb", metrics["task_bpb"], metrics["natural_bpb"], flush=True)
    text = json.dumps(metrics, indent=2) + "\n"
    (out / "metrics.json").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
