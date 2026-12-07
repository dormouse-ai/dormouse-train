"""Held-out BPB at 1, 2, 4, 6 sequential passes for one arm of the dual-stream A/B.

For a dual-stream checkpoint the tool takes the sequential depth and asks the model
for `depth * loop_streams` total passes, because each stream runs
`loop_passes // loop_streams`. The exchange sits at the half of the run, so a depth
below the training depth also moves where the streams read each other.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from dormouse_train.config_load import load_config
from dormouse_train.eval.bpb import bpb, heldout_bytes_per_token
from dormouse_train.tools.pass_sweep import sweep

__all__ = ["main"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--depths", type=int, nargs="+", default=[1, 2, 4, 6])
    parser.add_argument("--windows", type=int, default=8)
    args = parser.parse_args()
    config = load_config(args.config)
    streams = config.model.loop_streams
    counts = [depth * streams for depth in args.depths]
    losses = sweep(args.config, Path(args.ckpt), counts, args.windows)
    bytes_per_token = heldout_bytes_per_token(
        Path(config.data.heldout), config.train.bytes_per_token
    )
    for depth, count in zip(args.depths, counts, strict=True):
        value = bpb(losses[count], bytes_per_token)
        print(f"depth {depth:2d} (loop_passes {count:2d}): BPB {value:.4f}")


if __name__ == "__main__":
    main()
