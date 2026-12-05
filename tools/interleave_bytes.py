"""Interleave the per-source byte files into one stream, in proportion to their shares.

Writing each source to its own file and then concatenating them in order is the wrong thing:
the model would read a billion bytes of web, then a billion of mathematics, and spend every
step learning one distribution. Sampling a document at a time from every source, in proportion
to its share, keeps each step's neighbourhood mixed and teaches the switch itself.

    python tools/interleave_bytes.py --data /mnt/.../data-bytes-final --out train.bin
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

EOS = 0


def documents(path: Path, start_frac: float = 0.0):
    """Yield one NUL-terminated document at a time, optionally from a later offset."""
    buffer = bytearray()
    with path.open("rb") as handle:
        if start_frac > 0.0:
            #: A held-out split reads from the tail of every source, so it cannot share a
            #: document with the training stream by accident.
            handle.seek(int(path.stat().st_size * start_frac))
            handle.readline()
        while True:
            chunk = handle.read(1 << 20)
            if not chunk:
                break
            start = 0
            while True:
                cut = chunk.find(EOS, start)
                if cut < 0:
                    buffer.extend(chunk[start:])
                    break
                buffer.extend(chunk[start:cut])
                if buffer:
                    yield bytes(buffer)
                buffer.clear()
                start = cut + 1
    if buffer:
        yield bytes(buffer)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gb", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--start-frac", type=float, default=0.0)
    parser.add_argument(
        "--dtype",
        default="uint16",
        choices=["uint8", "uint16"],
        help="uint16 lets the existing token loader read the stream unchanged",
    )
    args = parser.parse_args()

    manifest = json.loads((args.data / "manifest.json").read_text())
    sources = [
        (s["name"], s["share"], args.data / f"{s['name'].replace('/', '-')}.bytes")
        for s in manifest["sources"]
    ]
    sources = [(name, share, path) for name, share, path in sources if path.exists()]
    if not sources:
        raise SystemExit("no source files found")

    generators = [(name, share, documents(path, args.start_frac)) for name, share, path in sources]
    weights = [share for _, share, _ in generators]
    rng = random.Random(args.seed)
    target = int(args.gb * 1e9)
    written = 0
    counts = {name: 0 for name, _, _ in generators}

    import numpy as np

    code = np.uint16 if args.dtype == "uint16" else np.uint8
    with args.out.open("wb") as handle:
        while written < target:
            name, _, gen = rng.choices(generators, weights=weights, k=1)[0]
            try:
                payload = next(gen)
            except StopIteration:
                #: An exhausted source is dropped and the weights renormalise on the rest.
                generators = [g for g in generators if g[0] != name]
                weights = [share for _, share, _ in generators]
                if not generators:
                    break
                continue
            handle.write(np.frombuffer(payload, dtype=np.uint8).astype(code).tobytes())
            handle.write(np.array([EOS], dtype=code).tobytes())
            written += len(payload) + 1
            counts[name] += 1

    print(f"wrote {written / 1e9:.2f}B bytes to {args.out}")
    for name, count in counts.items():
        print(
            f"  {name}: {count} documents ({count / sum(counts.values()) * 100:.1f}% of documents)"
        )


if __name__ == "__main__":
    main()
