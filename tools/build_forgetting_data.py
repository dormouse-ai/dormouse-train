"""Build disjoint code and math token streams for the forgetting experiment.

Reads a raw `.bytes` text stream (NUL-separated documents), tokenizes a prefix with the
32k BPE, and writes a train/held-out pair for one domain. Held-out documents come after
every training document, so the two splits share no source document.

    python tools/build_forgetting_data.py \
        --source /mnt/.../bigcode-the-stack-dedup.bytes \
        --out runs/forgetting/data/code --name the-stack-dedup \
        --train-tokens 10000000 --heldout-tokens 2000000
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

#: The tokenizer's end-of-sequence id, from its added-token table.
EOS = 2
#: Long documents teach one file, not a distribution; cut them at this many bytes.
MAX_DOC_BYTES = 32_768
#: Documents shorter than this are boilerplate, not a sample.
MIN_DOC_BYTES = 128
#: Read the source in blocks so a 2 GB stream never lands in memory whole.
READ_BLOCK = 8 << 20


def documents(source: Path):
    """Yield decoded documents from a NUL-separated byte stream, capped in length."""
    pending = b""
    with source.open("rb") as handle:
        while True:
            block = handle.read(READ_BLOCK)
            if not block:
                break
            pending += block
            parts = pending.split(b"\x00")
            pending = parts.pop()
            for part in parts:
                if len(part) >= MIN_DOC_BYTES:
                    yield part[:MAX_DOC_BYTES]
        if len(pending) >= MIN_DOC_BYTES:
            yield pending[:MAX_DOC_BYTES]


def tokenize_docs(tokenizer: Tokenizer, docs: list[bytes]) -> tuple[list[int], int]:
    """Tokenize a document list, appending EOS; return ids and source bytes."""
    ids: list[int] = []
    n_bytes = 0
    for raw in docs:
        text = raw.decode("utf-8", errors="replace")
        n_bytes += len(text.encode("utf-8"))
        ids.extend(tokenizer.encode(text, add_special_tokens=False).ids)
        ids.append(EOS)
    return ids, n_bytes


def write_split(
    path: Path,
    ids: list[int],
    n_bytes: int,
    *,
    source: str,
    name: str,
    tokenizer_sha: str,
    documents: int,
) -> dict[str, object]:
    """Write one uint16 stream and the manifest `check_manifest` expects."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(np.asarray(ids, dtype=np.uint16).tobytes())
    meta: dict[str, object] = {
        "dtype": "uint16",
        "tokens": len(ids),
        "tokenizer_sha": tokenizer_sha,
        "bytes_per_token": round(n_bytes / len(ids), 6),
        "source": source,
        "documents": documents,
        "sources": [{"name": name, "share": 1.0}],
    }
    Path(str(path) + ".json").write_text(json.dumps(meta, indent=1, sort_keys=True) + "\n")
    return meta


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--tokenizer", type=Path, default=Path("../app/data-prep-2h/tokenizer32k.json")
    )
    parser.add_argument("--name", required=True)
    parser.add_argument("--train-tokens", type=int, default=10_000_000)
    parser.add_argument("--heldout-tokens", type=int, default=2_000_000)
    args = parser.parse_args()

    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    tokenizer_sha = hashlib.sha256(args.tokenizer.read_bytes()).hexdigest()
    train_docs: list[bytes] = []
    heldout_docs: list[bytes] = []
    train_ids: list[int] = []
    heldout_ids: list[int] = []
    train_bytes = heldout_bytes = 0
    for raw in documents(args.source):
        ids, n_bytes = tokenize_docs(tokenizer, [raw])
        if len(train_ids) < args.train_tokens:
            train_docs.append(raw)
            train_ids.extend(ids)
            train_bytes += n_bytes
        else:
            heldout_docs.append(raw)
            heldout_ids.extend(ids)
            heldout_bytes += n_bytes
            if len(heldout_ids) >= args.heldout_tokens:
                break
        if len(train_ids) >= args.train_tokens and len(heldout_docs) == 0:
            #: One extra document makes the held-out stream start after the split.
            continue

    if len(train_ids) < args.train_tokens:
        raise SystemExit(f"source holds only {len(train_ids)} training tokens")
    if len(heldout_ids) < args.heldout_tokens:
        raise SystemExit(f"source holds only {len(heldout_ids)} held-out tokens")

    train_meta = write_split(
        args.out / "train.bin",
        train_ids,
        train_bytes,
        source=str(args.source),
        name=args.name,
        tokenizer_sha=tokenizer_sha,
        documents=len(train_docs),
    )
    heldout_meta = write_split(
        args.out / "heldout.bin",
        heldout_ids,
        heldout_bytes,
        source=str(args.source),
        name=args.name,
        tokenizer_sha=tokenizer_sha,
        documents=len(heldout_docs),
    )
    print(json.dumps({"train": train_meta, "heldout": heldout_meta}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
