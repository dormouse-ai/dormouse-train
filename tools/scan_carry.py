"""Does the scan's carry actually move information across slices?

The question a long-document claim stands on: if the first slice is replaced with noise, does
the loss on the later slices change? If it does not, the carry is decorative and the scan is
just a short-window model with extra steps. Cheap and decisive, and it needs no retraining.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from dormouse_train.config_load import load_config
from dormouse_train.data.bin import TokenBin
from dormouse_train.model.model import DormouseModel


def main() -> None:
    """Compare the later-slice loss with and without the real first slice."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--batches", type=int, default=4)
    args = parser.parse_args()

    config = load_config(args.config)
    model = DormouseModel(config.model).eval()
    state = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])
    model = model.to("cuda")

    data = TokenBin(config.data.heldout, "uint16")
    total_real = 0.0
    total_scrubbed = 0.0
    for index in range(args.batches):
        x, y = data.eval_batch(index, 1, config.model.seq_len)
        x, y = x.to("cuda"), y.to("cuda")
        with torch.no_grad():
            total_real += float(model.loss(x, y))
            scrubbed = x.clone()
            width = x.shape[1] // int(config.model.loop_passes)
            scrubbed[:, :width] = torch.randint(
                0, config.model.vocab, (x.shape[0], width), device="cuda"
            )
            total_scrubbed += float(model.loss(scrubbed, y))
    print(f"real first slice    {total_real / args.batches:.4f}")
    print(f"scrubbed first slice {total_scrubbed / args.batches:.4f}")
    print(f"carry effect         {(total_scrubbed - total_real) / args.batches:+.4f}")


if __name__ == "__main__":
    main()
