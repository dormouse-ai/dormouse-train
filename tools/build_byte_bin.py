"""Turn a token bin back into bytes, so a byte model can train on the same corpus.

The corpus was tokenized with SentencePiece, whose vocabulary stores each token as a string
with `▁` for a space and `<0xNN>` for a raw byte. Decoding is an exact lookup, so the byte
stream is the original text and no source re-streaming is needed.

    python tools/build_byte_bin.py --data /mnt/.../dormouse-data-100m-v2 --out /mnt/.../data-bytes
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

#: SentencePiece marks a word boundary with this character.
SPACE = "\u2581"


def decode_table(tokenizer: Path) -> np.ndarray:
    """A `uint8` table of token id to bytes, padded to a fixed width with a length array."""
    vocab = json.loads(tokenizer.read_text())["model"]["vocab"]
    pieces: list[bytes] = [b""] * len(vocab)
    for piece, index in vocab.items():
        if piece.startswith("<0x") and piece.endswith(">"):
            pieces[index] = bytes([int(piece[3:5], 16)])
        elif piece in {"<pad>", "<s>", "</s>", "<unk>"}:
            pieces[index] = b""
        else:
            pieces[index] = piece.replace(SPACE, " ").encode("utf-8")
    width = max(len(piece) for piece in pieces)
    table = np.zeros((len(pieces), width), dtype=np.uint8)
    length = np.zeros(len(pieces), dtype=np.uint16)
    for index, piece in enumerate(pieces):
        table[index, : len(piece)] = np.frombuffer(piece, dtype=np.uint8)
        length[index] = len(piece)
    return np.concatenate([table, length[:, None].astype(np.uint8)], axis=1)


def convert(source: Path, out: Path, table: np.ndarray, chunk: int = 20_000_000) -> int:
    """Stream token ids through the table and write bytes."""
    ids = np.fromfile(source, dtype=np.uint16)
    total = 0
    with out.open("wb") as handle:
        for start in range(0, len(ids), chunk):
            block = ids[start : start + chunk]
            pieces = table[block]
            done = np.array([], dtype=np.uint8)
            for piece in pieces:
                done = np.concatenate([done, piece[: piece[-1]]])
            handle.write(done.tobytes())
            total += len(done)
    return total


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, default=Path("../app/tokenizer32k.json"))
    args = parser.parse_args()

    table = decode_table(args.tokenizer)
    args.out.mkdir(parents=True, exist_ok=True)
    for split in ("train", "heldout"):
        source = args.data / f"{split}.bin"
        if not source.exists():
            print(f"skip {split}: no {source}")
            continue
        total = convert(source, args.out / f"{split}.bytes", table)
        print(f"{split}: {total / 1e9:.2f}B bytes")


if __name__ == "__main__":
    main()
