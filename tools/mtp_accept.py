"""Top-1 acceptance of the shifted predictions of an MTP checkpoint.

For each horizon `k` the model's own hidden state at `t` is asked for the token at
`t+1+k`, which is the `k`-shifted argmax against `y[t+k]`. Shift 1 is the t+2
prediction a speculative decoder would spend on one draft token; its acceptance is
what decides whether drafting pays for itself.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from dormouse_train.config_load import load_config
from dormouse_train.data.bin import TokenBin
from dormouse_train.model.model import DormouseModel
from dormouse_train.train.checkpoint import load


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--batches", type=int, default=8)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    if config.model.mtp_tokens < 1:
        raise SystemExit("this config has no MTP horizons to accept")
    device = torch.device(args.device)
    model = DormouseModel(config.model).to(device)
    model.load_state_dict(load(args.checkpoint).model)
    model.eval()
    data = TokenBin(config.data.heldout, config.data.dtype)
    hits = [0] * (config.model.mtp_tokens + 1)
    seen = [0] * (config.model.mtp_tokens + 1)
    with torch.no_grad():
        for index in range(args.batches):
            x, y = data.eval_batch(
                index, config.train.batch, config.model.seq_len
            )
            x, y = x.to(device), y.to(device)
            logits = model.head(model._hidden(x))
            for shift in range(config.model.mtp_tokens + 1):
                if shift:
                    predicted = logits[:, : -shift].argmax(dim=-1)
                    truth = y[:, shift:]
                else:
                    predicted = logits.argmax(dim=-1)
                    truth = y
                hits[shift] += int((predicted == truth).sum())
                seen[shift] += int(truth.numel())
    for shift in range(config.model.mtp_tokens + 1):
        label = "t+1" if shift == 0 else f"t+{shift + 1}"
        print(f"shift {shift} ({label}): {hits[shift] / seen[shift]:.4f} over {seen[shift]} tokens")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
