"""Score one checkpoint: clean-window BPB, first-token facts, and eager counters.

`--clean-start` skips the periodic eval windows (indices 0..7), so the BPB is measured
on held-out text the run never scored. The factual probe reads the logits at the last
prompt token and compares the argmax with the first token of the expected answer.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from dormouse_core.counters import Counters
from tokenizers import Tokenizer

from dormouse_train.config_load import load_config
from dormouse_train.data.bin import TokenBin
from dormouse_train.eval.bpb import bpb, heldout_bytes_per_token
from dormouse_train.model.generate import window_for
from dormouse_train.model.model import DormouseModel
from dormouse_train.train.checkpoint import load

FACTS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("The capital of France is", ("Paris",)),
    ("The capital of Australia is", ("Canberra",)),
    ("The capital of Japan is", ("Tokyo",)),
    ("The author of Nineteen Eighty-Four is", ("George",)),
    ("The Red Planet is", ("Mars",)),
    ("Water is composed of hydrogen and", ("oxygen",)),
    ("The largest planet in the Solar System is", ("Jupiter",)),
    ("The chemical symbol for gold is", ("Au",)),
    ("The first president of the United States was", ("George",)),
    ("The longest river in Africa is the", ("Nile",)),
    ("The square root of 144 is", ("12",)),
    ("The Great Wall is located in", ("China",)),
)


def clean_bpb(
    model: DormouseModel,
    tokens: TokenBin,
    *,
    start: int,
    batches: int,
    batch: int,
    seq_len: int,
    device: torch.device,
) -> float:
    model.eval()
    total = 0.0
    seen = 0
    with torch.no_grad():
        for index in range(start, start + batches):
            x, y = tokens.eval_batch(index, batch, seq_len)
            total += float(model.loss(x.to(device), y.to(device))) * x.numel()
            seen += x.numel()
    return total / seen


def facts(
    model: DormouseModel, tokenizer: Tokenizer, *, seq_len: int, device: torch.device
) -> dict[str, object]:
    model.eval()
    rows: list[dict[str, object]] = []
    hit1 = hit5 = 0
    for prompt, answers in FACTS:
        x, last = window_for(tokenizer.encode(prompt).ids, seq_len)
        with torch.no_grad():
            logits = model(x.to(device))
        scores = logits[0, last].float()
        top = torch.topk(scores, 5).indices.tolist()
        wanted: set[int] = set()
        for answer in answers:
            wanted.add(tokenizer.encode(" " + answer).ids[0])
            wanted.add(tokenizer.encode(answer).ids[0])
        one = top[0] in wanted
        five = any(token in wanted for token in top)
        hit1 += int(one)
        hit5 += int(five)
        rows.append(
            {
                "prompt": prompt,
                "expected": answers[0],
                "top1": tokenizer.decode([top[0]]),
                "top5": [tokenizer.decode([token]) for token in top],
                "correct_at_1": one,
                "correct_at_5": five,
            }
        )
    return {
        "hits_at_1": hit1,
        "hits_at_5": hit5,
        "of": len(FACTS),
        "rows": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--clean-start", type=int, default=64)
    parser.add_argument("--clean-batches", type=int, default=16)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--seq", type=int, default=None, help="window for the counter probe")
    parser.add_argument(
        "--weights", choices=("model", "average"), default="model", help="which weights to score"
    )
    parser.add_argument("--counters", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    config = load_config(args.config)
    device = torch.device(args.device)
    model = DormouseModel(config.model).to(device)
    #: Warn-only by design: drift from a stamped checkpoint prints and is accepted.
    checkpoint = load(args.checkpoint, allow_code_drift=True)
    model.load_state_dict(checkpoint.model_avg if args.weights == "average" else checkpoint.model)
    tokens = TokenBin(config.data.heldout, config.data.dtype)
    tokenizer = Tokenizer.from_file(str(config.data.tokenizer))

    loss = clean_bpb(
        model,
        tokens,
        start=args.clean_start,
        batches=args.clean_batches,
        batch=args.batch,
        seq_len=config.model.seq_len,
        device=device,
    )
    bytes_per_token = heldout_bytes_per_token(config.data.heldout, config.train.bytes_per_token)
    result: dict[str, object] = {
        "checkpoint": str(args.checkpoint),
        "step": checkpoint.step,
        "clean_start": args.clean_start,
        "clean_batches": args.clean_batches,
        "clean_loss": loss,
        "clean_bpb": bpb(loss, bytes_per_token),
        "facts": facts(model, tokenizer, seq_len=config.model.seq_len, device=device),
    }

    if args.counters:
        counters = Counters()
        train = TokenBin(config.data.train, config.data.dtype)
        probe_seq = args.seq or config.model.seq_len
        x, y = train.batch(0, 1, probe_seq, config.train.seed)
        model.train()
        model.zero_grad(set_to_none=True)
        model.loss(x.to(device), y.to(device), counters=counters).backward()
        result["counters"] = dict(counters.counts)
        result["alpha_clamped"] = bool(
            sum(
                int(flag.reshape(()).item())
                for module in model.modules()
                if isinstance(flag := getattr(module, "_alpha_floor_seen", None), torch.Tensor)
            )
        )

    text = json.dumps(result, indent=1)
    print(text)
    if args.out is not None:
        args.out.write_text(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
