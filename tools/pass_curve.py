"""Held-out BPB at 1/2/4/8 passes, for a trained checkpoint.

The loop's fixed point is a statement about the pass curve: if pass 4 is pass 2, the
extra passes are decoration. The scan is the candidate that changes the input of every
pass, so the same curve is the test of whether it restored depth. One pass is the
no-carry arm; every value after it adds one seam.

The scan reads `model.loop_passes`, so the same flag moves both paths: the loop runs that
many traversals and the scan cuts the window into that many slices.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from dormouse_train.config_load import load_config
from dormouse_train.data.bin import TokenBin
from dormouse_train.eval.bpb import bpb, heldout_bytes_per_token, heldout_pass_curve
from dormouse_train.model.model import DormouseModel
from dormouse_train.train.checkpoint import load


def extend(model: DormouseModel, passes: int) -> None:
    """Repeat the last trained gate, signal and damping logit past the budget."""
    gates = model.loop_gates
    if gates is not None and passes > len(gates.gates) + 1:
        #: A pass past the trained budget has no gate of its own. The residual form reads
        #: the gate, so this used to refuse the required 16-pass point; the last trained
        #: gate is repeated instead, the same rule omega and the anchor already follow.
        #: Inference only: no optimizer state is attached after the run has saved.
        last = gates.gates[-1]
        while len(gates.gates) < passes - 1:
            clone = type(last)(last.in_features, last.out_features, bias=last.bias is not None)
            clone = clone.to(last.weight.device)
            with torch.no_grad():
                clone.weight.copy_(last.weight)
                if clone.bias is not None and last.bias is not None:
                    clone.bias.copy_(last.bias)
            gates.gates.append(clone)
    if model.pass_signals is not None:
        model.pass_signals.extend(passes)
    anchor = model.loop_anchor
    if anchor is not None and anchor.numel() < passes - 1:
        last = anchor[-1:].detach()
        extra = last.repeat(passes - 1 - anchor.numel())
        model.loop_anchor = torch.nn.Parameter(torch.cat([anchor.detach(), extra]))
    omega = model.loop_omega
    if omega is not None and omega.numel() < passes - 1:
        #: A pass past the trained budget has no learned omega of its own; repeat the
        #: last one, the same rule the gates and the damping logit follow.
        last = omega[-1:].detach()
        extra = last.repeat(passes - 1 - omega.numel())
        model.loop_omega = torch.nn.Parameter(torch.cat([omega.detach(), extra]))


def main() -> None:
    """Score the held-out split at each requested pass count."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--passes", type=str, default="1,2,4,8")
    parser.add_argument("--batches", type=int, default=8)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=0)
    parser.add_argument("--weights", choices=("live", "average"), default="average")
    parser.add_argument(
        "--pass-losses",
        action="store_true",
        help="also report the loss of every pass on a single held-out window",
    )
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    config = load_config(args.config)
    seq_len = args.seq_len or config.model.seq_len
    checkpoint = load(args.ckpt)
    state = checkpoint.model
    if args.weights == "average" and checkpoint.model_avg is not None:
        state = checkpoint.model_avg["model"]
    model = DormouseModel(config.model)
    model.load_state_dict(state)
    counts = tuple(int(part) for part in args.passes.split(",") if part)
    extend(model, max(counts))
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else args.device
    )
    model = model.to(device)

    heldout = TokenBin(config.data.heldout, config.data.dtype)
    curve = heldout_pass_curve(
        model,
        heldout,
        passes=counts,
        batches=args.batches,
        batch=args.batch,
        seq_len=seq_len,
        seed=config.train.seed,
        device=device,
    )
    bytes_per_token = heldout_bytes_per_token(config.data.heldout, config.train.bytes_per_token)
    per_pass: dict[str, list[float]] = {}
    if args.pass_losses:
        #: One window, every pass's own loss: the scan's pass p is scored on slice p by
        #: `LossMixin`, the loop's pass p on the whole window. This is the only place the
        #: two curves are read as numbers rather than inferred from the final BPB.
        model.log_pass_loss = True
        x, y = heldout.eval_batch(0, 1, seq_len)
        x, y = x.to(device), y.to(device)
        was = int(model.loop_passes)
        try:
            for count in counts:
                model.loop_passes = count
                with torch.no_grad():
                    model.loss(x, y)
                per_pass[str(count)] = [
                    round(bpb(value, bytes_per_token), 6) for value in model.last_pass_losses
                ]
        finally:
            model.loop_passes = was
        model.log_pass_loss = False
    rows = {
        "scan": bool(config.model.loop_scan),
        "weights": args.weights if checkpoint.model_avg is not None else "live",
        "seq_len": seq_len,
        "batches": args.batches,
        "curve": {
            str(count): {"loss": round(loss, 6), "bpb": round(bpb(loss, bytes_per_token), 6)}
            for count, loss in curve.items()
        },
        "per_pass_bpb": per_pass,
    }
    text = json.dumps(rows, indent=2)
    print(text)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")


if __name__ == "__main__":
    main()
