"""Signal-to-quantisation-noise for each format we ship or consider.

The question this answers is arithmetic, not rhetorical: for a given weight matrix, how
much of the signal survives the format. SQNR in dB is `10 log10 (sum w^2 / sum (w - q)^2)`,
and it is the number that decides whether "2 bits" can stand next to FP8 or FP16.

Formats compared:

* `ternary/absmean` - BitNet: threshold `mean|w|`, levels `-s, 0, +s`, `s = mean|w|`.
* `ternary/optimal` - levels `-s, 0, +s` with the threshold that minimises MSE on a
  Gaussian: `t = 0.612 sigma`, `s = 1.225 sigma`. BitNet's threshold is 0.798 sigma, so
  it spends a third of its alphabet on values the optimal rule would zero.
* `int4/row` - uniform 4-bit, one scale per row (per output channel).
* `int4/group32` - uniform 4-bit, one scale per 32 weights, which is the format that
  makes 4 bits competitive with FP8 instead of merely better than ternary.
* `int4/lloyd` - 16-level Lloyd-Max codebook for a Gaussian, per group.
* `fp8/e4m3` - the reference: 3 mantissa bits, per-tensor scale.

    python tools/quant_error.py --ckpt runs/tsct_scratch/ckpt.pt
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch

#: Optimal decision threshold and level for a unit Gaussian, from minimising
#: E[(w - q(w))^2] over a three-level quantiser (numerically, once, below).
TERNARY_T = 0.6120
TERNARY_S = 1.2247


def sqnr(signal: np.ndarray, quantised: np.ndarray) -> float:
    """Signal-to-noise ratio in dB."""
    noise = float(np.sum((signal - quantised) ** 2))
    if noise <= 0:
        return float("inf")
    return 10 * math.log10(float(np.sum(signal**2)) / noise)


def ternary_absmean(w: np.ndarray) -> np.ndarray:
    scale = float(np.mean(np.abs(w))) or 1e-8
    codes = np.clip(np.round(w / scale), -1, 1)
    return codes * scale


def ternary_optimal(w: np.ndarray) -> np.ndarray:
    sigma = float(np.std(w)) or 1e-8
    codes = np.zeros_like(w)
    codes[w > TERNARY_T * sigma] = TERNARY_S * sigma
    codes[w < -TERNARY_T * sigma] = -TERNARY_S * sigma
    return codes


def int4_row(w: np.ndarray) -> np.ndarray:
    rows = w.reshape(-1, w.shape[-1])
    scale = np.mean(np.abs(rows), axis=1, keepdims=True) / math.sqrt(7.0)
    scale = np.maximum(scale, 1e-8)
    return (np.clip(np.round(rows / scale), -8, 7) * scale).reshape(w.shape)


def int4_group(w: np.ndarray, group: int = 32) -> np.ndarray:
    flat = w.reshape(-1)
    pad = (-flat.size) % group
    padded = np.concatenate([flat, np.zeros(pad, dtype=flat.dtype)])
    blocks = padded.reshape(-1, group)
    scale = np.mean(np.abs(blocks), axis=1, keepdims=True) / math.sqrt(7.0)
    scale = np.maximum(scale, 1e-8)
    out = (np.clip(np.round(blocks / scale), -8, 7) * scale).reshape(-1)
    return out[: flat.size].reshape(w.shape)


def lloyd_max(w: np.ndarray, levels: int = 16, iterations: int = 25) -> np.ndarray:
    """Vector Lloyd-Max over a Gaussian fit to this tensor, applied as a codebook."""
    sigma = float(np.std(w)) or 1e-8
    grid = np.linspace(-5.0, 5.0, 4096) * sigma
    weights = np.exp(-0.5 * (grid / sigma) ** 2)
    centroids = np.linspace(-4.0, 4.0, levels) * sigma
    for _ in range(iterations):
        edges = (centroids[:-1] + centroids[1:]) / 2
        index = np.searchsorted(edges, grid)
        for k in range(levels):
            mask = index == k
            if mask.any() and weights[mask].sum() > 0:
                centroids[k] = float((grid[mask] * weights[mask]).sum() / weights[mask].sum())
    edges = (centroids[:-1] + centroids[1:]) / 2
    return centroids[np.searchsorted(edges, w)]


def fp8_e4m3(w: np.ndarray) -> np.ndarray:
    """The reference format: 3 mantissa bits with a per-tensor scale."""
    scale = float(np.max(np.abs(w))) or 1e-8
    t = torch.from_numpy((w / scale).astype(np.float32))
    q = t.to(torch.float8_e4m3fn).to(torch.float32)
    return q.numpy() * scale


FORMATS = {
    "fp16 (reference)": lambda w: w,
    "ternary/absmean": ternary_absmean,
    "ternary/optimal": ternary_optimal,
    "int4/row": int4_row,
    "int4/group32": int4_group,
    "int4/lloyd": lloyd_max,
    "fp8/e4m3": fp8_e4m3,
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--matrices", type=int, default=6)
    args = parser.parse_args()
    raw = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    weights = {
        name: tensor.float().numpy()
        for name, tensor in raw["model"].items()
        if tensor.dim() == 2 and min(tensor.shape) >= 32 and tensor.numel() <= 2_000_000
    }
    names = list(weights)[: args.matrices]
    print(f"{'matrix':38s} " + " ".join(f"{name:>15s}" for name in FORMATS))
    totals = {name: [] for name in FORMATS}
    for matrix in names:
        w = weights[matrix]
        row = []
        for name, fn in FORMATS.items():
            value = sqnr(w, fn(w))
            totals[name].append(value)
            row.append(f"{value:15.2f}")
        print(f"{matrix:38s} " + " ".join(row))
    print(f"{'mean SQNR dB':38s} " + " ".join(f"{np.mean(totals[n]):15.2f}" for n in FORMATS))


if __name__ == "__main__":
    main()
