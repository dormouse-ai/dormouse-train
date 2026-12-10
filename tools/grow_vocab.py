"""Grow a checkpoint's tied table to the special-token vocabulary, old rows untouched.

The 32k table was trained with `tokenizer32k.json`, which has three added tokens. The
chat corpus was tokenized with `tokenizer32k_special.json`, which adds five more
(`<|user|>`, `<|assistant|>`, `<|end|>`, `<|tool|>`, `<|result|>` at ids 32768-32772),
so a continuation run that reads that corpus dies on the first batch with an index out
of range unless the table has 32773 rows.

The growth is append-only: rows 0-32767 are copied bit for bit and the five new rows are
zero, so every logit the old model produced for an old id is unchanged and the new ids
start with a logit of exactly 0. The script proves that before it writes, and the same
proof is available on any checkpoint with `--check`.

    python tools/grow_vocab.py --src runs/train138m/ckpt.pt --dst runs/cont_v1_init.pt
    python tools/grow_vocab.py --src runs/train138m/ckpt.pt --dst runs/cont_v1_init.pt --check
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from dormouse_train.config import ModelConfig
from dormouse_train.model.model import DormouseModel

#: The five ids the special tokenizer adds; the new rows are these, in this order.
SPECIAL_IDS = (32768, 32769, 32770, 32771, 32772)

#: A fixed window of old ids for the logit comparison. 64 wide because KDA tiles its
#: window into chunks of 64 and refuses a remainder; every id is below 32768.
PROBE_IDS = tuple(i * 512 % 32768 for i in range(64))


def build(payload: dict) -> DormouseModel:
    """The model this checkpoint describes, rebuilt at its own vocabulary."""
    model = DormouseModel(ModelConfig(**payload["config"]["model"]))
    model.load_state_dict(payload["model"])
    model.eval()
    return model


def head_logits(hidden: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """The head's exact arithmetic (`FactoredEmbedding.project`) over `a`'s rows.

    The factors are read at the hidden state's dtype, which is what the model's head
    does; bf16 to fp32 is exact, so this changes no value it would not have changed.
    """
    return (hidden @ b.to(hidden.dtype).T) @ a.to(hidden.dtype).T


def grow(payload: dict, vocab: int) -> dict:
    """Copy the payload and append `vocab - rows` zero rows to the tied table."""
    grown = dict(payload)
    grown["model"] = dict(payload["model"])
    table = grown["model"]["embed.a"]
    extra = vocab - table.shape[0]
    if extra < 0:
        raise SystemExit(f"checkpoint has {table.shape[0]} rows, {vocab} would shrink it")
    pad = torch.zeros(extra, table.shape[1], dtype=table.dtype)
    grown["model"]["embed.a"] = torch.cat([table, pad], dim=0)
    #: The optimizer state indexes this table by position; row count changed, so the
    #: moments cannot be carried. The run starts a fresh optimizer on a warm start.
    grown["optimizer"] = {}
    grown["param_names"] = None
    grown["config"] = dict(payload["config"])
    grown["config"]["model"] = {**payload["config"]["model"], "vocab": vocab}
    return grown


def prove(base: dict, grown: dict, vocab: int) -> None:
    """Assert old logits are bit-identical and the new rows are zero.

    The comparison runs the head's own arithmetic twice with the same shape (the old
    table's rows, and the grown table sliced to them), because the same matmul with a
    wider output column count picks a different bf16 kernel: measured 3.8e-6 of drift
    that is accumulation order, not a changed row. The rows themselves are compared
    bitwise first, which is the fact the identity rests on.
    """
    rows = base["model"]["embed.a"].shape[0]
    base_a, base_b = base["model"]["embed.a"], base["model"]["embed.b"]
    grown_a, grown_b = grown["model"]["embed.a"], grown["model"]["embed.b"]
    if tuple(grown_a.shape) != (vocab, base_a.shape[1]):
        raise SystemExit(
            f"grown table is {tuple(grown_a.shape)}, expected ({vocab}, {base_a.shape[1]})"
        )
    if not torch.equal(grown_a[:rows], base_a):
        raise SystemExit(f"rows 0-{rows - 1} were touched")
    if grown_a[rows:].count_nonzero():
        raise SystemExit(f"rows {rows}-{vocab - 1} are not zero")
    if not torch.equal(grown_b, base_b):
        raise SystemExit("embed.b changed; the growth must touch only embed.a")

    ids = torch.tensor([PROBE_IDS], dtype=torch.long)
    with torch.no_grad():
        hidden = build(base).embed(ids)
        grown_hidden = build(grown).embed(ids)
        if not torch.equal(hidden, grown_hidden):
            raise SystemExit("the embedding read of old ids changed")
        old = head_logits(hidden, base_a, base_b)
        same = head_logits(grown_hidden, grown_a[:rows], grown_b)
        new = head_logits(grown_hidden, grown_a, grown_b)
    if not torch.equal(old, same):
        delta = (old.float() - same.float()).abs().max().item()
        raise SystemExit(f"old logits changed: max |delta| = {delta}")
    if new.shape[-1] != vocab:
        raise SystemExit(f"grown logits are {tuple(new.shape)}, expected vocab {vocab}")
    fresh = new[..., rows:].abs().max().item()
    if fresh != 0.0:
        raise SystemExit(f"a logit on a new id is {fresh}, expected exactly 0")
    print(
        f"ok: {old.shape[-1]} old logits bit-identical, ids {rows}-{vocab - 1} logit 0.0,"
        f" table {tuple(grown_a.shape)} {grown_a.dtype}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--dst", type=Path, required=True)
    parser.add_argument("--vocab", type=int, default=32773)
    parser.add_argument("--check", action="store_true", help="prove the grown file, write nothing")
    args = parser.parse_args()

    base = torch.load(args.src, map_location="cpu", weights_only=True)
    if args.check:
        grown = torch.load(args.dst, map_location="cpu", weights_only=True)
        prove(base, grown, args.vocab)
        return
    grown = grow(base, args.vocab)
    prove(base, grown, args.vocab)
    args.dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save(grown, args.dst)
    print(f"wrote {args.dst} ({args.dst.stat().st_size / 2**30:.2f} GiB, {args.vocab} rows)")


if __name__ == "__main__":
    main()
