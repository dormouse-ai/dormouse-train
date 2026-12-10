"""One-step update-RMS calibration of Muon against AdamW on the real model shapes.

ColRow makes every row of `ColRow(polar(m))` unit norm, so the matrix update has
RMS `1/sqrt(n)` for an `[m, n]` weight before any shape scale. AdamW's first step
is `sign(g)` with RMS 1. A shape-general `sqrt(n)` scale therefore makes one `lr`
mean the same per-element step in both arms.

The reference `muon_update` multiplies the raw polar factor by
`max(1, m/n)**0.5`; that term corrects the raw factor's RMS `1/sqrt(max(m, n))`
to `1/sqrt(n)`. ColRow already lands at `1/sqrt(n)`, so applying the term after
ColRow corrects tall matrices a second time. This probe measures the ratio, and
exits 1 when any shape is outside ±10%.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import nn

from dormouse_train.config import Config
from dormouse_train.config_load import load_config
from dormouse_train.model.model import DormouseModel
from dormouse_train.optim.muon import Muon, route

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "configs" / "archive" / "train_100m_muon.toml"

#: The acceptance band from the task: Muon's step RMS within 10% of AdamW's.
TOLERANCE = 0.10


def muon_shapes(config: Config) -> list[tuple[int, int]]:
    """Unique 2-D Muon-routed shapes in the model the config builds."""
    model = DormouseModel(config.model)
    shapes: list[tuple[int, int]] = []
    for name, param in model.named_parameters():
        shape = tuple(param.shape)
        if route(name, param) == "muon" and shape not in shapes:
            shapes.append(shape)
    return shapes


def step_rms(shape: tuple[int, int], *, lr: float, use_muon: bool, seed: int) -> float:
    """RMS of the parameter delta after one step under one arm."""
    generator = torch.Generator().manual_seed(seed)
    param = nn.Parameter(torch.zeros(shape))
    param.grad = torch.randn(shape, generator=generator)
    optimizer = Muon(
        [{"params": [param], "use_muon": use_muon, "lr": lr, "peak_lr": lr}],
        weight_decay=0.0,
    )
    before = param.detach().clone()
    optimizer.step()
    return float((param.detach() - before).square().mean().sqrt())


def main(argv: list[str] | None = None) -> int:
    """Measure every real shape, print the table, and gate on the ±10% band."""
    parser = argparse.ArgumentParser(prog="muon-calibrate")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="rate for both arms (default: train.lr_muon from the config)",
    )
    args = parser.parse_args(argv)
    config = load_config(args.config)
    lr = config.train.lr_muon if args.lr is None else args.lr
    print(f"lr={lr:.3e} device=cpu")
    print(f"{'shape':>14} {'muon_rms':>11} {'adamw_rms':>11} {'ratio':>8} {'sqrt(n)':>9}")
    worst = 0.0
    for shape in muon_shapes(config):
        muon = step_rms(shape, lr=lr, use_muon=True, seed=sum(shape))
        adamw = step_rms(shape, lr=lr, use_muon=False, seed=sum(shape))
        ratio = muon / adamw
        worst = max(worst, abs(ratio - 1.0))
        print(f"{shape!s:>14} {muon:>11.3e} {adamw:>11.3e} {ratio:>8.3f} {shape[1] ** 0.5:>9.1f}")
    print(f"worst |ratio-1|={worst:.3f} band={TOLERANCE:.2f}")
    return 0 if worst <= TOLERANCE else 1


if __name__ == "__main__":
    raise SystemExit(main())
