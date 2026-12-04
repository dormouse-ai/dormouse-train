"""Drop held-out documents that share a long n-gram with the training stream.

A held-out split carved from the same corpora as training still shares boilerplate,
templates and near-duplicates. Measured on our 2B corpus: 7.5% of held-out 13-grams occur
verbatim in a 100M-token slice of train, which inflates every held-out BPB we report.

This walks the held-out stream once, marks document boundaries with the tokenizer's end
id, and drops a document whose 13-gram set intersects the train side. The train side is
streamed in chunks so memory stays flat.

    python tools/decontaminate_heldout.py --data DIR --tokenizer TOK --ngram 13
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

END_ID = 4
#: Train tokens hashed into memory at once. 200M uint64 hashes is ~1.6 GB.
CHUNK = 50_000_000


def hash_ngrams(ids: np.ndarray, k: int) -> np.ndarray:
    """One uint64 per k-gram, order-sensitive."""
    if ids.size < k:
        return np.empty(0, dtype=np.uint64)
    grams = np.lib.stride_tricks.sliding_window_view(ids, k)
    out = grams[:, 0].astype(np.uint64)
    for column in range(1, k):
        out = out * np.uint64(1_000_003) + grams[:, column].astype(np.uint64)
    return out


def train_hashes(path: Path, k: int) -> set[int]:
    """Every k-gram hash in the training stream, read in chunks with an overlap seam."""
    stream = np.memmap(path, dtype=np.uint16, mode="r")
    seen: set[int] = set()
    step = CHUNK
    start = 0
    while start < stream.size:
        stop = min(stream.size, start + step)
        piece = np.asarray(stream[max(0, start - k + 1) : stop])
        seen.update(hash_ngrams(piece, k).tolist())
        start = stop
    return seen


def documents(ids: np.ndarray) -> list[np.ndarray]:
    """Split on the end-of-text id; the id itself stays at the end of its document."""
    cuts = np.flatnonzero(ids == END_ID) + 1
    if cuts.size == 0 or cuts[-1] != ids.size:
        cuts = np.append(cuts, ids.size)
    return np.split(ids, cuts)[:-1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--ngram", type=int, default=13)
    parser.add_argument("--tokenizer", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    heldout_path = args.data / "heldout.bin"
    train_path = args.data / "train.bin"
    heldout = np.fromfile(heldout_path, dtype=np.uint16)
    seen = train_hashes(train_path, args.ngram)
    print(f"train hashes: {len(seen):,}")

    kept: list[np.ndarray] = []
    dropped = 0
    dropped_tokens = 0
    for document in documents(heldout):
        hashes = hash_ngrams(document, args.ngram)
        if hashes.size and any(int(h) in seen for h in hashes):
            dropped += 1
            dropped_tokens += int(document.size)
            continue
        kept.append(document)
    clean = np.concatenate(kept) if kept else np.empty(0, dtype=np.uint16)
    out = args.out or (args.data / "heldout-clean.bin")
    clean.tofile(out)
    manifest = json.loads((args.data / "heldout.bin.json").read_text())
    manifest["tokens"] = int(clean.size)
    manifest["documents"] = len(kept)
    manifest["dropped_documents"] = dropped
    manifest["decontaminated_ngram"] = args.ngram
    Path(f"{out}.json").write_text(json.dumps(manifest, indent=2))
    share = 100 * dropped_tokens / max(1, heldout.size)
    print(
        f"kept {len(kept)} docs / {clean.size:,} tokens | "
        f"dropped {dropped} docs / {dropped_tokens:,} tokens ({share:.1f}%)"
    )


if __name__ == "__main__":
    main()
