"""Per-pass state movement and CE on one held-out window, for any loop form.

The mechanical gate is movement: the pure form reaches its fixed point by the second
pass and the third moves the state by 5e-6. This probe runs the model's own forward,
collects every pass state, and reports the relative movement and cosine between
consecutive passes, plus each pass's CE scored the way the training journal scores it
(norm into the tied head). It also prints the learned per-pass signal, so an arm whose
`e_k` never left zero is visible as inert instead of only as a flat curve.

    python tools/pass_state.py --config configs/passsig_p1.toml \
        --ckpt runs/passsig/p1/ckpt.pt --passes 8 --out runs/passsig/p1_move.json
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import torch

from dormouse_train.config_load import load_config
from dormouse_train.data.bin import TokenBin
from dormouse_train.eval.bpb import bpb, heldout_bytes_per_token
from dormouse_train.model.block import Block
from dormouse_train.model.loss import chunked_loss
from dormouse_train.model.model import DormouseModel
from dormouse_train.train.checkpoint import load


def first_pass(model: DormouseModel, x: torch.Tensor, passes: int) -> torch.Tensor:
    """The state after the window's first traversal, without the tail or the head.

    Replicated rather than read from `_hidden`: that returns the tail's output (experts
    and the final norm), while every later pass is captured raw by `on_pass`, and a
    probe that compared a normalised first state to seven raw ones would report a
    movement that is the norm, not the loop.
    """
    if model.loop_start != 0 or model.loop_end != len(model.blocks):
        raise SystemExit("this probe assumes the whole stack is the loop window")
    if model.config.loop_scan or model.mor or model.mod or model.config.loop_streams > 1:
        raise SystemExit("this probe reads the plain loop path")
    if model._full_loop_requested():
        raise SystemExit("this probe reads the per-block path, not the full-loop segment")
    h = model.embed(x)
    if passes > 1 and model.pass_signals is not None:
        h = model.pass_signals.add_index(h, 0)
    for block in model.blocks:
        if model.config.loop_no_skip and isinstance(block, Block):
            h = block.run_pure(h)[0]
        else:
            h = block(h)
    if passes > 1 and model.pass_signals is not None:
        h = model.pass_signals.after(h, 0)
    return h


def main() -> None:
    """Collect the pass states, score them, print and optionally save the table."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--passes", type=int, default=8)
    parser.add_argument("--window", type=int, default=0)
    parser.add_argument("--weights", choices=("live", "average"), default="average")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    config = load_config(Path(args.config))
    checkpoint = load(Path(args.ckpt))
    state = checkpoint.model
    if args.weights == "average" and checkpoint.model_avg is not None:
        state = checkpoint.model_avg["model"]
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else args.device
    )
    model = DormouseModel(config.model).to(device)
    model.load_state_dict({name: value.to(device) for name, value in state.items()})
    model.eval()
    if model.pass_signals is not None:
        model.pass_signals.extend(args.passes)

    tokens = TokenBin(config.data.heldout, config.data.dtype)
    x, y = tokens.eval_batch(args.window, 1, config.model.seq_len)
    x, y = x.to(device), y.to(device)

    with torch.no_grad():
        states: list[torch.Tensor] = [first_pass(model, x, args.passes).detach()]
        was = int(model.loop_passes)
        model.loop_passes = args.passes
        try:
            model._hidden(x, on_pass=lambda _index, h, _extra=None: states.append(h.detach()))
        finally:
            model.loop_passes = was
        if len(states) != args.passes:
            raise SystemExit(f"captured {len(states)} states for {args.passes} passes")
        losses = [
            float(
                chunked_loss(
                    model.head,
                    model.norm(value).reshape(-1, value.shape[-1]),
                    y.reshape(-1),
                    chunk=model.loss_chunk,
                )
            )
            for value in states
        ]
    moves: list[float | None] = [None]
    cosines: list[float | None] = [None]
    for before, after in itertools.pairwise(states):
        moves.append(
            round(float((after - before).norm() / (before.norm() + 1e-9)), 12)
        )
        cosines.append(
            round(
                float(
                    torch.nn.functional.cosine_similarity(
                        before.reshape(-1, before.shape[-1]),
                        after.reshape(-1, after.shape[-1]),
                        dim=-1,
                    ).mean()
                ),
                6,
            )
        )
    rows = [
        {"pass": index + 1, "ce": round(value, 6), "move": moves[index], "cos": cosines[index]}
        for index, value in enumerate(losses)
    ]
    #: The direct "does the model use it" test: zero the learned signal and score the
    #: same window again. The parameter norms show the signal learned something; the
    #: ablation shows whether that something is load-bearing.
    ablation = None
    if model.pass_signals is not None:
        backup = {
            name: parameter.detach().clone()
            for name, parameter in model.pass_signals.named_parameters()
        }
        with torch.no_grad():
            model.loop_passes = args.passes
            try:
                intact = float(model.loss(x, y))
                for parameter in model.pass_signals.parameters():
                    parameter.zero_()
                ablated = float(model.loss(x, y))
            finally:
                for name, parameter in model.pass_signals.named_parameters():
                    parameter.copy_(backup[name])
                model.loop_passes = was
        bytes_per_token = heldout_bytes_per_token(
            Path(config.data.heldout), config.train.bytes_per_token
        )
        ablation = {
            "intact_ce": round(intact, 6),
            "zeroed_ce": round(ablated, 6),
            "delta_bpb": round(bpb(ablated, bytes_per_token) - bpb(intact, bytes_per_token), 6),
        }
    payload = {
        "config": args.config,
        "ckpt": args.ckpt,
        "weights": args.weights if checkpoint.model_avg is not None else "live",
        "passes": args.passes,
        "rows": rows,
        "ablation": ablation,
        "signal": None if model.pass_signals is None else model.pass_signals.report(),
        "first_fixed_pass": next(
            (row["pass"] for row in rows if row["move"] is not None and row["move"] < 1e-7),
            None,
        ),
    }
    text = json.dumps(payload, indent=1)
    print(text)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")


if __name__ == "__main__":
    main()
