"""Quality as a function of loop passes: the only measurement that decides the loop.

A looped model is worth its cost only if more passes mean a better answer. That is a
question about the trained map, not about the number of layers, so it is answered by
running the same checkpoint at 1, 2, 4, 8, 16 passes on the same held-out windows.

    python -m dormouse_train.tools.pass_sweep --config configs/train_loop_pure.toml \
        --ckpt runs/loop_pure_scratch/ckpt.pt --passes 1 2 4 8 16
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from ..config_load import load_config
from ..data.bin import TokenBin
from ..model.model import DormouseModel
from ..train.checkpoint import load

__all__ = ["sweep"]

WINDOWS = 8


def sweep(
    config_path: str | Path, ckpt_path: str | Path, passes: list[int], windows: int
) -> dict[int, float]:
    """Mean cross-entropy at every pass count, on the same held-out windows."""
    config = load_config(config_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DormouseModel(config.model).to(device)
    #: Warn-only by design: a sweep reads stamped checkpoints from other trees and
    #: accepts the drift (printed), never refuses it. Explicit allow (MEDIUM-3).
    model.load_state_dict(load(ckpt_path, allow_code_drift=True).model)
    model.eval()
    path = Path(config.data.heldout)
    if not path.exists():
        raise SystemExit(f"no held-out bin at {path}")
    tokens = TokenBin(path)
    results: dict[int, float] = {}
    with torch.no_grad():
        for count in passes:
            model.loop_passes = count
            total = 0.0
            for window in range(windows):
                x, y = tokens.batch(window, 1, config.model.seq_len, seed=11)
                total += float(model.loss(x.to(device), y.to(device)))
            results[count] = total / windows
    return results


def main() -> None:
    """Print the pass table; a flat or rising curve refutes the loop."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--passes", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--windows", type=int, default=WINDOWS)
    args = parser.parse_args()
    results = sweep(args.config, args.ckpt, args.passes, args.windows)
    first = results[min(results)]
    for count in sorted(results):
        delta = results[count] - first
        print(f"passes {count:2d}: CE {results[count]:.4f}  delta {delta:+.4f}")


if __name__ == "__main__":
    main()
