"""Where does the 2-bit penalty live? A per-layer sensitivity map, inference only.

The hypothesis: information is concentrated. If most layers can be read at two bits with
almost no loss, then the uniform bit width everyone ships is the wrong allocation, and an
addressable one buys quality at the same file size.

This measures the held-out cross-entropy of a full-precision checkpoint, then re-reads one
layer group at a time as ternary (the BitNet rule: `round(w / mean|w|)`) and reports the
damage. Nothing is trained and no weights are changed on disk.

    python tools/sensitivity.py --ckpt runs/flagship_100m_v2mix/ckpt.pt \
        --config configs/archive/train_100m_v2mix.toml --tokens 1024
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dormouse_train.config_load import load_config
from dormouse_train.model.model import DormouseModel
from dormouse_train.train.checkpoint import load


def ternarise_(module: nn.Linear) -> float:
    """Replace the module's weight with its ternary read; return the scale for restore."""
    with torch.no_grad():
        scale = float(module.weight.abs().mean()) or 1e-8
        module.weight.copy_(torch.clamp(torch.round(module.weight / scale), -1, 1) * scale)
    return scale


def heldout_ce(
    model: DormouseModel, ids: torch.Tensor, windows: int, seq: int, device: torch.device
) -> float:
    """Mean cross-entropy over non-overlapping windows of the held-out stream."""
    losses = []
    with torch.no_grad():
        for index in range(windows):
            start = index * seq
            piece = ids[start : start + seq + 1]
            if piece.numel() < seq + 1:
                break
            x = piece[:-1][None].to(device)
            y = piece[1:][None].to(device)
            losses.append(float(model.loss(x, y, chunk=seq)))
    return float(np.mean(losses))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--tokens", type=int, default=1024)
    parser.add_argument("--seq", type=int, default=128)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    config = load_config(args.config)
    checkpoint = load(args.ckpt)
    model = DormouseModel(config.model)
    model.load_state_dict(checkpoint.model)
    model.eval()
    device = torch.device(args.device)
    model.to(device)

    ids = torch.from_numpy(np.fromfile(config.data.heldout, dtype=np.uint16).astype(np.int64))
    windows = max(1, args.tokens // args.seq)
    base = heldout_ce(model, ids, windows, args.seq, device)
    print(f"baseline CE {base:.4f} over {windows} windows of {args.seq} tokens")

    rows: list[tuple[int, str, float]] = []
    for index, block in enumerate(model.blocks):
        for name in ("attn", "mlp"):
            part = getattr(block, name, None)
            if part is None:
                continue
            saved = {
                id(module): module.weight.detach().clone()
                for module in part.modules()
                if isinstance(module, nn.Linear)
            }
            for module in part.modules():
                if isinstance(module, nn.Linear):
                    ternarise_(module)
            damage = heldout_ce(model, ids, windows, args.seq, device) - base
            for module in part.modules():
                if isinstance(module, nn.Linear) and id(module) in saved:
                    module.weight.data.copy_(saved[id(module)])
            rows.append((index, name, damage))

    rows.sort(key=lambda row: -row[2])
    print(f"{'block':>5} {'part':>5} {'dCE':>8}")
    for index, name, damage in rows:
        print(f"{index:5d} {name:>5} {damage:8.4f}")
    total = sum(row[2] for row in rows)
    top = sum(row[2] for row in rows[: max(1, len(rows) // 5)])
    print(f"sum of single-part damage {total:.3f}; top fifth carries {100 * top / total:.0f}%")


if __name__ == "__main__":
    main()
