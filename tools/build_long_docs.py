"""Long documents for the scan: contiguous runs of tokens far longer than one window.

The scan's claim is memory of a document at constant cost. Testing it needs documents longer
than `seq_len`, so this packs contiguous token runs of `--length` tokens and records where each
document starts, which is what a recall probe needs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    """Slice a token file into fixed-length documents and write an index beside them."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--length", type=int, default=16384)
    parser.add_argument("--documents", type=int, default=2000)
    args = parser.parse_args()

    tokens = np.memmap(args.train, dtype=np.uint16, mode="r")
    need = args.length * args.documents
    if len(tokens) < need:
        raise SystemExit(f"{args.train} holds {len(tokens)} tokens, need {need}")
    args.out.mkdir(parents=True, exist_ok=True)
    stream = tokens[:need].reshape(args.documents, args.length)
    stream.tofile(args.out / "train.bin")
    (args.out / "train.bin.json").write_text(
        json.dumps(
            {
                "kind": "long",
                "dtype": "uint16",
                "documents": args.documents,
                "length": args.length,
                "tokens": need,
            },
            indent=1,
        )
    )
    #: The heldout is a later, disjoint slice of the same file.
    held = tokens[need : need + args.length * 64].reshape(64, args.length)
    held.tofile(args.out / "heldout.bin")
    (args.out / "heldout.bin.json").write_text(
        json.dumps({"kind": "long", "dtype": "uint16", "tokens": 64 * args.length}, indent=1)
    )
    print(f"wrote {args.documents} documents of {args.length} tokens")


if __name__ == "__main__":
    main()
