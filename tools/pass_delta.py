"""Paired BPB difference between two pass budgets on the same held-out windows.

Gate 3 is a paired comparison: 8 passes must beat 2 by more than 0.02 BPB on the same
windows. The aggregate curve cannot say whether a 0.005 gap is above the window-to-window
noise, so this scores every window at both budgets and reports the mean difference with
its standard error.

    python tools/pass_delta.py --config configs/archive/passsig_p1.toml \
        --ckpt runs/passsig/p1/ckpt.pt --low 2 --high 8 --windows 32
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from dormouse_train.config_load import load_config
from dormouse_train.data.bin import TokenBin
from dormouse_train.eval.bpb import bpb, heldout_bytes_per_token
from dormouse_train.model.model import DormouseModel
from dormouse_train.train.checkpoint import load


def main() -> None:
    """Score both budgets on every window; print the paired mean, SEM and per-window deltas."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--low", type=int, default=2)
    parser.add_argument("--high", type=int, default=8)
    parser.add_argument("--windows", type=int, default=32)
    parser.add_argument("--weights", choices=("live", "average"), default="average")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    config = load_config(Path(args.config))
    checkpoint = load(Path(args.ckpt))
    state = checkpoint.model
    if args.weights == "average" and checkpoint.model_avg is not None:
        state = checkpoint.model_avg["model"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DormouseModel(config.model).to(device)
    model.load_state_dict({name: value.to(device) for name, value in state.items()})
    model.eval()
    tokens = TokenBin(config.data.heldout, config.data.dtype)
    bytes_per_token = heldout_bytes_per_token(config.data.heldout, config.train.bytes_per_token)
    pair: list[tuple[float, float]] = []
    with torch.no_grad():
        for window in range(args.windows):
            x, y = tokens.eval_batch(window, 1, config.model.seq_len)
            x, y = x.to(device), y.to(device)
            values = []
            for count in (args.low, args.high):
                model.loop_passes = count
                values.append(bpb(float(model.loss(x, y)), bytes_per_token))
            pair.append((values[0], values[1]))
    deltas = [low - high for low, high in pair]
    mean = sum(deltas) / len(deltas)
    if len(deltas) > 1:
        variance = sum((value - mean) ** 2 for value in deltas) / (len(deltas) - 1)
        sem = math.sqrt(variance / len(deltas))
    else:
        sem = float("nan")
    payload = {
        "config": args.config,
        "ckpt": args.ckpt,
        "weights": args.weights if checkpoint.model_avg is not None else "live",
        "low": args.low,
        "high": args.high,
        "windows": args.windows,
        "mean_delta_bpb": round(mean, 6),
        "sem_bpb": round(sem, 6),
        "min_delta_bpb": round(min(deltas), 6),
        "max_delta_bpb": round(max(deltas), 6),
        "positive_windows": sum(value > 0 for value in deltas),
    }
    text = json.dumps(payload, indent=1)
    print(text)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")


if __name__ == "__main__":
    main()
