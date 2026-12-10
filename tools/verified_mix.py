"""Mix the verified procedural corpus into the hard15 web token stream.

Both inputs are `uint16` token files. The verified stream terminates every document
with a zero, so a verified unit is a whole prompt\\ntarget trace; the hard15 stream has
no separator, so a web unit is a fixed-width slice of the stream. Units are served by
deficit against the target share, exactly like `build_token_mix.py`, and the last unit
is cut so the file holds exactly `--tokens` tokens.

    python tools/verified_mix.py --out runs/verified_value/data/v2 --verified-share 0.02

`train.bin.json` records the realized share, which is the number the report must quote:
a 2% target that lands at 2.004% is still 2.004% of the corpus, not 2%.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

WEB = Path("/mnt/e43497ab-0ff2-45b4-b45f-28de3339a53e/data-token-hard15/train.bin")
VERIFIED = Path("/mnt/e43497ab-0ff2-45b4-b45f-28de3339a53e/verified/train.bin")
WEB_BYTES_PER_TOKEN = 3.63578
VERIFIED_BYTES_PER_TOKEN = 1.4316592455753339
WEB_UNIT = 2048
CHUNK = 8 << 20


class Verified:
    """Whole verified documents, addressed by their terminating zero."""

    def __init__(self, path: Path) -> None:
        self.data = np.fromfile(path, dtype=np.uint16)
        ends = np.flatnonzero(self.data == 0) + 1
        #: A trailing fragment without its EOS cannot be served as a document.
        self.starts = np.concatenate(([0], ends[:-1])).astype(np.int64)
        self.ends = ends.astype(np.int64)
        self.index = 0

    def next(self) -> np.ndarray | None:
        if self.index >= len(self.ends):
            return None
        start, end = int(self.starts[self.index]), int(self.ends[self.index])
        self.index += 1
        return self.data[start:end]


class Web:
    """Fixed-width slices of the separator-free hard15 stream."""

    def __init__(self, path: Path) -> None:
        self.data = np.memmap(path, dtype=np.uint16, mode="r")
        self.cursor = 0

    def next(self) -> np.ndarray | None:
        if self.cursor >= len(self.data):
            return None
        end = min(self.cursor + WEB_UNIT, len(self.data))
        piece = np.asarray(self.data[self.cursor : end])
        self.cursor = end
        return piece


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--web", type=Path, default=WEB)
    parser.add_argument("--verified", type=Path, default=VERIFIED)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tokens", type=int, default=100_000_000)
    parser.add_argument("--verified-share", type=float, required=True)
    args = parser.parse_args()
    if not 0.0 <= args.verified_share <= 1.0:
        raise SystemExit(f"share {args.verified_share} is outside [0, 1]")

    args.out.mkdir(parents=True, exist_ok=True)
    web = Web(args.web)
    verified = Verified(args.verified)
    shares = {"web": 1.0 - args.verified_share, "verified": args.verified_share}
    active = [name for name, share in shares.items() if share > 0.0]
    served = {"web": 0, "verified": 0}
    docs = {"web": 0, "verified": 0}
    written = 0
    buffer = bytearray()
    with (args.out / "train.bin").open("wb") as handle:

        def flush(force: bool = False) -> None:
            if force or len(buffer) >= CHUNK:
                handle.write(buffer)
                buffer.clear()

        while written < args.tokens:
            total = written
            #: Force the tail to web so a truncated final unit cannot change the
            #: realized verified share by more than one document.
            force_web = args.tokens - written < 4 * WEB_UNIT and args.verified_share < 1.0
            name = (
                "web"
                if force_web
                else max(active, key=lambda key: shares[key] * total - served[key])
            )
            piece = web.next() if name == "web" else verified.next()
            if piece is None:
                raise SystemExit(f"{name} ran out at {written:,} of {args.tokens:,}")
            need = args.tokens - written
            if piece.size > need:
                piece = piece[:need]
            buffer += piece.tobytes()
            written += int(piece.size)
            served[name] += int(piece.size)
            docs[name] += 1
            flush()
        flush(force=True)

    actual = (args.out / "train.bin").stat().st_size // np.dtype(np.uint16).itemsize
    if actual != written or actual != args.tokens:
        raise SystemExit(f"train.bin holds {actual:,}, counted {written:,}, asked {args.tokens:,}")
    realized = served["verified"] / written
    if abs(realized - args.verified_share) > 0.0005:
        raise SystemExit(
            f"realized verified share {realized:.5f} is not the {args.verified_share:.5f} target"
        )

    manifest = {
        "kind": "pretrain",
        "dtype": "uint16",
        "name": f"verified-mix-v{args.verified_share:g}",
        "tokens": written,
        "bytes_per_token": (
            served["web"] * WEB_BYTES_PER_TOKEN
            + served["verified"] * VERIFIED_BYTES_PER_TOKEN
        )
        / written,
        "sources": {
            name: {"share": shares[name], "tokens": served[name], "docs": docs[name]}
            for name in ("web", "verified")
        },
        "verified_realized_share": realized,
        "web_path": str(args.web),
        "verified_path": str(args.verified),
    }
    (args.out / "train.bin.json").write_text(json.dumps(manifest, indent=1))
    print(
        f"{args.out}: {written:,} tokens, verified {served['verified']:,} "
        f"({realized:.5f} realized), docs {docs}"
    )


if __name__ == "__main__":
    main()
