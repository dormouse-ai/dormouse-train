"""Calibrate the read map in closed form from the token embedding table.

The three pretraining arms show the language loss does not produce a copy map: it
produces a contextual correction. This script computes the map instead. With
`E` the `[vocab, d_model]` embedding table and `q` a ternary code written by
`SlotMemory.write`, `W = (EᵀE + λI)⁻¹ · scale` makes `head(W q)` peak at the token
whose embedding `q` encodes. No fact is used: the input is the codebook.

    python tools/read_calibration.py --arm b --arm c

The scale brings the slot logits to the same order as the stream's; without it the
whitened vector is 0.005 in norm against a hidden norm of 15, and the base logits
win even when the read is correct.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from written_weights import build_facts, evaluate

from dormouse_train.config_load import load_config
from dormouse_train.model.model import DormouseModel
from dormouse_train.train.checkpoint import load

__all__ = ["calibrate"]

#: Regulariser for the covariance inverse. The table has 32768 rows and 256
#: columns, so the covariance is full rank; the ridge only keeps the inverse stable.
RIDGE = 1e-2
#: The read must be strong enough to beat the stream's own logits. Measured on the
#: arm B/C checkpoints: 1000 gives ~9%, 3000 gives 99%, 10000 gives 100% on 100 facts.
SCALE = 10_000.0


@torch.no_grad()
def calibrate(model: DormouseModel, *, ridge: float = RIDGE, scale: float = SCALE) -> float:
    """Install the whitened read map; return its copy accuracy over the vocabulary."""
    assert model.slots is not None
    device = model.slots.out.weight.device
    ids = torch.arange(model.config.vocab, device=device)
    table = model.embed(ids).float()
    covariance = table.T @ table
    weight = torch.linalg.inv(covariance + ridge * torch.eye(table.shape[1], device=device))
    model.slots.out.weight.data.copy_((weight * scale).to(model.slots.out.weight.dtype))
    read = model.head(model.slots.out(table)).argmax(dim=-1)
    return float((read == ids).float().mean())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="read-calibration")
    parser.add_argument("--arm", action="append", required=True, help="b or c")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path("runs/written_weights"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    device = torch.device(args.device)
    facts = build_facts(args.data)
    report = {}
    for arm in args.arm:
        config = load_config(f"configs/ww_arm_{arm}.toml")
        model = DormouseModel(config.model).to(device)
        model.load_state_dict(load(args.root / f"arm_{arm}" / "ckpt.pt").model)
        model.eval()
        copy_accuracy = calibrate(model)
        result = evaluate(model, facts, device)
        result["copy_accuracy"] = copy_accuracy
        result["ridge"] = RIDGE
        result["read_scale"] = SCALE
        report[arm] = result
        print(
            f"arm {arm}: facts={result['facts']} acc={result['accuracy']:.4f} "
            f"hit={result['slot_hit']:.4f} copy={copy_accuracy:.4f}"
        )
        del model
        torch.cuda.empty_cache()
    out = args.root / "read_calibration.json"
    out.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
