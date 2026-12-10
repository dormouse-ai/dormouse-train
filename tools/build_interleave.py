"""Interleave a small chat corpus into a large pretraining stream, at a fixed token share.

The continuation run reads one flat `uint16` file, so the mixture has to exist as a file
before the trainer starts. The plan is seeded and its recipe is written beside the output:
block `i` is drawn from the chat corpus with probability `share`, everything else comes
from the base stream in order. Chat is copied in order and wraps, so the whole corpus is
seen several times: at 5% of 0.7B over a 0.62M-token corpus that is 56 passes, which is
the deliberate over-fitting corner of this mixture.

1024-token blocks are the compromise: a 2049-token training window that lands in a chat
block reads most of one rendered conversation (~780 tokens on average), while ~15% of
windows contain some chat, so the format is met throughout the run rather than in one
concentrated stretch.

    python tools/build_interleave.py \\
        --base $DATA/data-token-hard15/train.bin --mix data-merged/train.bin \\
        --tokens 700000000 --share 0.05 --out $DATA/cont_v1/train.bin
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

#: Long enough to hold a rendered conversation, short enough that windows see chat often.
BLOCK = 1024


def digest(path: Path) -> dict[str, object]:
    """Size and a head/tail sha of the output, the same cheap identity a checkpoint keeps."""
    size = path.stat().st_size
    h = hashlib.sha256()
    with path.open("rb") as handle:
        h.update(handle.read(1 << 20))
        if size > 2 << 20:
            handle.seek(-(1 << 20), 2)
            h.update(handle.read(1 << 20))
    return {"size": size, "digest": h.hexdigest()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--mix", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tokens", type=int, default=700_000_000)
    parser.add_argument("--share", type=float, default=0.05)
    parser.add_argument("--block", type=int, default=BLOCK)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    base = np.memmap(args.base, dtype=np.uint16, mode="r")
    mix = np.memmap(args.mix, dtype=np.uint16, mode="r")
    if len(base) < args.tokens:
        raise SystemExit(f"base holds {len(base)} tokens, the run wants {args.tokens}")
    args.out.parent.mkdir(parents=True, exist_ok=True)

    blocks = args.tokens // args.block
    rng = np.random.default_rng([args.seed, args.block])
    pick = rng.random(blocks) < args.share
    #: Runs of one source, so the copy is a few tens of thousands of wide slices, not
    #: 683k: the same plan, executed in spans.
    edges = np.flatnonzero(np.diff(pick.astype(np.int8)))
    starts = np.concatenate(([0], edges + 1))
    ends = np.concatenate((edges + 1, [blocks]))

    out = np.memmap(args.out, dtype=np.uint16, mode="w+", shape=(args.tokens,))
    base_at = 0
    mix_at = 0
    written = 0
    mix_tokens = 0
    for start, end in zip(starts.tolist(), ends.tolist(), strict=True):
        count = (end - start) * args.block
        if pick[start]:  # chat, in order, wrapping at the end of the corpus
            span = np.arange(mix_at, mix_at + count) % len(mix)
            out[written : written + count] = mix[span]
            mix_at = (mix_at + count) % len(mix)
            mix_tokens += count
        else:
            if base_at + count > len(base):
                raise SystemExit(f"base runs out at {base_at} + {count}")
            out[written : written + count] = base[base_at : base_at + count]
            base_at += count
        written += count
    if written < args.tokens:  # the last partial block, base-side
        tail = args.tokens - written
        out[written:] = base[base_at : base_at + tail]
    out.flush()

    recipe = {
        "kind": "interleaved-pretrain-with-chat",
        "dtype": "uint16",
        "tokens": args.tokens,
        "block": args.block,
        "seed": args.seed,
        "share": args.share,
        "achieved_share": mix_tokens / written if written else 0.0,
        "chat_tokens": mix_tokens,
        "chat_corpus_tokens": len(mix),
        "chat_passes": mix_tokens / len(mix) if len(mix) else 0.0,
        "base": str(args.base),
        "mix": str(args.mix),
    }
    manifest = Path(f"{args.out}.json")
    manifest.write_text(json.dumps({**recipe, **digest(args.out)}, indent=1, sort_keys=True))
    print(
        f"{args.out}: {args.tokens} tokens, chat {mix_tokens} "
        f"({mix_tokens / written:.4%}), {mix_tokens / len(mix):.1f} passes over {len(mix)}"
    )
    print(f"wrote {manifest}")


if __name__ == "__main__":
    main()
