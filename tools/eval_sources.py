"""Per-source held-out loss of a checkpoint on the mixed corpus.

The builder concatenates each source's held-out slice in a fixed order and records the
per-source token counts in `heldout.bin.json`, so the stream can be cut back into sources
without re-downloading anything. A source whose loss sits far above the others is the hard
part of the mixture; a source far below is padding the average.

    python tools/eval_sources.py --ckpt runs/flagship_100m_v2mix/ckpt.pt \
        --config configs/archive/train_100m_v2mix.toml
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from dormouse_train.config_load import load_config
from dormouse_train.model.model import DormouseModel

#: The builder writes held-out slices in the order of SOURCES; keep this list in step.
ORDER = ("web", "dclm", "code", "math", "cosmopedia", "wiki", "synth")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--windows", type=int, default=8)
    parser.add_argument("--seq", type=int, default=2048)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    config = load_config(args.config)
    manifest = json.loads(Path(f"{config.data.heldout}.json").read_text())
    counts = {name: manifest["sources"][name]["heldout"]["tokens"] for name in ORDER}
    stream = np.memmap(config.data.heldout, dtype=np.uint16, mode="r")

    checkpoint = torch.load(args.ckpt, map_location=args.device, weights_only=False)
    model = DormouseModel(config.model).to(args.device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    offset = 0
    print(f"{'source':<12}{'tokens':>10}{'loss':>9}{'BPB':>8}{'perplexity':>12}")
    for name in ORDER:
        size = counts[name]
        usable = args.windows * args.seq
        start = offset + max(0, min(size - usable - 1, 0))
        rows = []
        for index in range(args.windows):
            begin = start + index * args.seq
            chunk = np.asarray(stream[begin : begin + args.seq + 1], dtype=np.int64)
            if chunk.size < args.seq + 1:
                break
            x = torch.tensor(chunk[:-1], device=args.device)[None]
            y = torch.tensor(chunk[1:], device=args.device)[None]
            with torch.no_grad():
                loss = model.loss(x, y)
            rows.append(float(loss))
        if rows:
            loss = sum(rows) / len(rows)
            bpb = loss / math.log(2) / manifest["bytes_per_token"]
            print(f"{name:<12}{size:>10}{loss:>9.4f}{bpb:>8.4f}{math.exp(loss):>12.1f}")
        offset += size


if __name__ == "__main__":
    main()
