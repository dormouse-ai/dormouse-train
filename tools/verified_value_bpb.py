"""BPB of one checkpoint on one held-out token stream.

The trainer journals only the web held-out BPB (`config.data.heldout`). The verified
trade needs the same checkpoint scored on the verified held-out stream, with that
stream's own `bytes_per_token` from its manifest, so the two numbers are comparable.

    python tools/verified_value_bpb.py --config runs/verified_value/configs/v2.toml \
        --ckpt runs/verified_value/v2/ckpt.pt \
        --heldout /mnt/.../verified/heldout.bin --batches 16
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from dormouse_train.config_load import load_config
from dormouse_train.data.bin import TokenBin
from dormouse_train.eval.bpb import bpb, heldout_bytes_per_token
from dormouse_train.model.model import DormouseModel
from dormouse_train.train.checkpoint import load


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--heldout", type=Path, default=None)
    parser.add_argument("--batches", type=int, default=16)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--seq", type=int, default=2048)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    config = load_config(args.config)
    heldout = args.heldout or config.data.heldout
    device = torch.device(args.device)
    checkpoint = load(args.ckpt)
    model = DormouseModel(config.model).to(device)
    model.load_state_dict(checkpoint.model)
    model.eval()

    tokens = TokenBin(heldout, config.data.dtype)
    model.eval()
    losses: list[float] = []
    with torch.no_grad():
        for index in range(args.batches):
            x, y = tokens.eval_batch(index, args.batch, args.seq)
            x, y = x.to(device), y.to(device)
            losses.append(float(model.loss(x, y)))
    loss = sum(losses) / len(losses)
    bytes_per_token = heldout_bytes_per_token(heldout, config.train.bytes_per_token)
    print(
        json.dumps(
            {
                "checkpoint": str(args.ckpt),
                "heldout": str(heldout),
                "step": int(checkpoint.step),
                "loss": round(loss, 6),
                "bpb": round(bpb(loss, bytes_per_token), 6),
                "bytes_per_token": bytes_per_token,
                "scored_tokens": args.batches * args.batch * args.seq,
                "per_batch_losses": [round(value, 6) for value in losses],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
