"""Can a zero-initialised head teach a stop token on the real base, base untouched?

The synthetic gate used a random base and random prompts, where the only cue for the stop
token is its position and a rank-16 correction could not beat the base's own logits. The
question that decides the design is whether the real base, whose hidden state already
encodes "this is the end of an assistant turn", can be steered by the same head.

    python tools/format_head_probe.py --steps 200 --rank 64
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

import torch

from dormouse_train.config_load import load_config
from dormouse_train.data.sft import SFTBin
from dormouse_train.data.tokenizer import Tokenizer
from dormouse_train.model.model import DormouseModel
from dormouse_train.train.checkpoint import load

ROOT = Path(__file__).parent.parent
END = "<|end|>"


def ranks(model: DormouseModel, bin_: SFTBin, token: int, batches: int, batch: int,
          seq: int, device: torch.device) -> tuple[float, int]:
    """Mean rank of `token` where the mask says an assistant turn ends."""
    total, count = 0.0, 0
    with torch.no_grad():
        for index in range(batches):
            x, y, mask = bin_.batch_masked(index, batch, seq, 1234)
            x = x.to(device)
            mask = mask.to(device)
            logits = model(x)
            stop = y.to(device) == token
            where = stop & mask
            if not where.any():
                continue
            #: One boolean pick, then compare inside that block: indexing the logits with
            #: the row indices alone asks for (positions, seq, vocab) and a hundred and
            #: twenty eight gigabytes.
            picked = logits[..., :stop + 1][where]
            target = picked[:, token]
            total += float((picked > target.unsqueeze(-1)).sum(-1).float().mean())
            count += 1
    return (total / count if count else float("nan")), count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--rank", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--every", type=int, default=25)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    config = load_config(ROOT / "configs/train138m.toml")
    model_config = dataclasses.replace(
        config.model, format_rank=args.rank, format_vocab=32773
    )
    model = DormouseModel(model_config, grad_checkpoint=False).to(device)
    #: Warn-only by design: drift from a stamped checkpoint prints and is accepted.
    state = load(ROOT / "runs/train138m/ckpt.pt", allow_code_drift=True).model
    missing, unexpected = model.load_state_dict(state, strict=False)
    print("frozen load: missing", len(missing), "unexpected", len(unexpected))
    for name, param in model.named_parameters():
        param.requires_grad_(name.startswith("head.down") or name.startswith("head.up") or name == "head.gate")
    head = [p for n, p in model.named_parameters() if n.startswith("head.") or n.startswith("format")]
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"trainable tensors {len(trainable)}, {sum(p.numel() for p in trainable) / 1e6:.2f}M")

    #: The corpus now carries the special ids, so the end marker is one decision.
    stop = 32770
    train = SFTBin.from_tokenizer(
        ROOT / "data-merged/train.bin", ROOT / "tokenizer32k_special.json"
    )
    held = SFTBin.from_tokenizer(
        ROOT / "data-merged/heldout.bin", ROOT / "tokenizer32k_special.json"
    )
    seq = 256

    print("measuring before")
    before, n = ranks(model, held, stop, 3, 1, seq, device)
    print(f"before: stop rank mean {before:.1f} over {n} batches (token {stop})")

    opt = torch.optim.AdamW(trainable, lr=args.lr)
    for step in range(1, args.steps + 1):
        x, y, mask = train.batch_masked(step, 2, seq, 7)
        x, y, mask = x.to(device), y.to(device), mask.to(device)
        loss = model.loss(x, y, mask=mask)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % args.every == 0:
            r, _ = ranks(model, held, stop, 4, 1, seq, device)
            gate = float(torch.sigmoid(model.head.gate)) if hasattr(model.head, "gate") else 1.0
            print(f"step {step:4d} loss {float(loss):.3f} gate {gate:.3f} rank {r:.1f}")
            if r < 1.5:
                print("rank 1 reached")
                break

    after, _ = ranks(model, held, stop, 8, 1, seq, device)
    print(f"after: stop rank mean {after:.1f}")
    torch.save(
        {"format": {k: v for k, v in model.state_dict().items() if "down" in k or "up" in k or "gate" in k}},
        ROOT / "runs/format_probe.pt",
    )


if __name__ == "__main__":
    main()
