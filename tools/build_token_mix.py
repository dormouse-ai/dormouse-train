"""Turn the weighted byte corpus into a weighted token corpus.

The byte mix is the one with the shares we agreed: 15% English web, 6% Russian web, 16% code,
33% mathematics, 12% Wikipedia, 10% Cosmopedia, 8% SYNTH. The token corpus that the model was
training on was the older 50%-web mix, so this rebuilds it from the same documents with the
same 32k tokenizer the SFT corpus already uses.

Shares are deficits, not read sizes: at every document the source furthest behind its target
share of the tokens already written is served next. A source that runs dry leaves the active
set and the others split its share in proportion to their own. Documents are read from the
NUL-separated byte files, so the held-out cut can fall on a document boundary instead of
mid-sentence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import deque
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

CHUNK = 8 << 20

#: `build_byte_mix.py` terminates every document with a NUL, so it is a boundary here too.
EOS = b"\x00"


def shares_of(manifest: Path) -> list[tuple[str, float, Path]]:
    """`[(name, share, path)]` from the byte mix manifest, largest first."""
    data = json.loads(manifest.read_text())
    root = manifest.parent
    rows = []
    for source in data["sources"]:
        name = source["name"]
        path = root / f"{name.replace('/', '-')}.bytes"
        if not path.exists():
            raise SystemExit(f"missing {path}: the manifest and the files disagree")
        rows.append((name, float(source["share"]), path))
    return rows


def sha_file(path: Path) -> str:
    """The 16-hex identity of the tokenizer file, as every data manifest records it."""
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


class Source:
    """One NUL-separated byte stream that hands out whole tokenized documents."""

    def __init__(self, share: float, path: Path, tokenizer: Tokenizer, chunk: int) -> None:
        self.share = share
        self.path = path
        self.tokenizer = tokenizer
        self.chunk = chunk
        self.handle = path.open("rb")
        self.buffer = b""
        self.eof = False
        self.docs: deque[tuple[np.ndarray, int]] = deque()

    def close(self) -> None:
        """Release the byte file."""
        self.handle.close()

    def _fill(self) -> bool:
        """Queue the documents in the next read window; False once the stream is spent."""
        while not self.docs:
            if self.eof and not self.buffer:
                return False
            while not self.eof and EOS not in self.buffer:
                raw = self.handle.read(self.chunk)
                if raw:
                    self.buffer += raw
                else:
                    self.eof = True
            if EOS in self.buffer:
                parts = self.buffer.split(EOS)
                self.buffer = parts.pop()
                documents = [part for part in parts if part]
            else:
                documents = [self.buffer] if self.buffer else []
                self.buffer = b""
            texts = [doc.decode("utf-8", errors="ignore") for doc in documents]
            encodings = (
                self.tokenizer.encode_batch(texts, add_special_tokens=False) if texts else []
            )
            for raw, encoding in zip(documents, encodings, strict=True):
                ids = np.asarray(encoding.ids, dtype=np.uint16)
                if ids.size:
                    self.docs.append((ids, len(raw)))
        return True

    def next(self) -> tuple[np.ndarray, int] | None:
        """The next whole document as `(ids, source_bytes)`, or None at EOF."""
        if not self.docs and not self._fill():
            return None
        return self.docs.popleft()


def pick(sources: dict[str, Source], active: set[str], served: dict[str, int], written: int) -> str:
    """The active source with the largest deficit against its share of `written` tokens.

    `written` counts only tokens from the sources still active. Counting a dead source's
    tokens here would leave every survivor equally behind its renormalized target, which
    is not the same as splitting the dead share in proportion to the survivors.
    """
    total = sum(sources[name].share for name in active)
    return max(active, key=lambda name: sources[name].share / total * written - served[name])


def main() -> None:
    """Write `train.bin`, `heldout.bin` and manifests that record the realized shares."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tokens", type=int, default=2_000_000_000)
    parser.add_argument("--heldout-tokens", type=int, default=1_000_000)
    parser.add_argument("--chunk-bytes", type=int, default=CHUNK)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    rows = shares_of(args.manifest)
    total_share = sum(share for _, share, _ in rows)
    if abs(total_share - 1.0) > 1e-6:
        raise SystemExit(f"shares sum to {total_share}, not 1.0")

    sources = {name: Source(share, path, tokenizer, args.chunk_bytes) for name, share, path in rows}
    active = set(sources)
    served = dict.fromkeys(sources, 0)
    train_served = dict.fromkeys(sources, 0)
    heldout_served = dict.fromkeys(sources, 0)
    written = 0
    held = 0
    dry_served = 0
    train_bytes = 0

    train = (args.out / "train.bin").open("wb")
    heldout = (args.out / "heldout.bin").open("wb")
    try:
        while written < args.tokens:
            if not active:
                raise SystemExit(f"sources ran out at {written:,} of {args.tokens:,} train tokens")
            name = pick(sources, active, served, written - dry_served)
            item = sources[name].next()
            if item is None:
                active.remove(name)
                dry_served += served[name]
                continue
            ids, raw_bytes = item
            need = args.tokens - written
            if ids.size <= need:
                train.write(ids.tobytes())
                written += int(ids.size)
                served[name] += int(ids.size)
                train_served[name] += int(ids.size)
                train_bytes += raw_bytes
            else:
                #: The last train document is cut to hit the token budget exactly; its
                #: remainder is dropped, so the held-out stream still starts at a boundary.
                train.write(ids[:need].tobytes())
                served[name] += need
                train_served[name] += need
                written = args.tokens
                train_bytes += len(tokenizer.decode(ids[:need].tolist()).encode("utf-8"))

        while held < args.heldout_tokens:
            if not active:
                raise SystemExit(
                    f"sources ran out at {held:,} of {args.heldout_tokens:,} heldout tokens"
                )
            name = pick(sources, active, served, written + held - dry_served)
            item = sources[name].next()
            if item is None:
                active.remove(name)
                dry_served += served[name]
                continue
            ids, _ = item
            heldout.write(ids.tobytes())
            held += int(ids.size)
            served[name] += int(ids.size)
            heldout_served[name] += int(ids.size)
    finally:
        for source in sources.values():
            source.close()
        train.close()
        heldout.close()

    train_tokens = (args.out / "train.bin").stat().st_size // np.dtype(np.uint16).itemsize
    if train_tokens != written:
        raise SystemExit(f"train.bin holds {train_tokens:,} tokens, manifest counted {written:,}")

    #: The held-out bytes per token is measured by decoding the file, not inferred from
    #: the source mix: a held-out slice of code does not carry web prose's ratio.
    heldout_ids = np.fromfile(args.out / "heldout.bin", dtype=np.uint16)
    decoded_bytes = sum(
        len(tokenizer.decode(block, skip_special_tokens=False).encode("utf-8"))
        for block in (
            heldout_ids[start : start + 1_000_000].tolist()
            for start in range(0, len(heldout_ids), 1_000_000)
        )
    )

    tokenizer_sha = sha_file(args.tokenizer)
    manifest = {
        "kind": "pretrain",
        "dtype": "uint16",
        "name": "mix-hard-15web",
        "tokens": written,
        "heldout_tokens": held,
        "bytes_per_token": train_bytes / written,
        "tokenizer_sha": tokenizer_sha,
        "sources": {
            name: {"share": share, "tokens": train_served[name], "path": str(path)}
            for name, share, path in rows
        },
        "tokenizer": str(args.tokenizer),
    }
    (args.out / "train.bin.json").write_text(json.dumps(manifest, indent=1))
    heldout_manifest = {
        "kind": "pretrain",
        "dtype": "uint16",
        "name": "mix-hard-15web-heldout",
        "tokens": held,
        "bytes_per_token": decoded_bytes / max(1, held),
        "tokenizer_sha": tokenizer_sha,
        "sources": {
            name: {"share": share, "tokens": heldout_served[name], "path": str(path)}
            for name, share, path in rows
        },
        "tokenizer": str(args.tokenizer),
        "derived_from": str(args.out / "train.bin.json"),
    }
    (args.out / "heldout.bin.json").write_text(json.dumps(heldout_manifest, indent=1))
    print(f"wrote {written / 1e9:.2f}B tokens, heldout {held / 1e6:.1f}M")
    for name, share, _ in rows:
        realized = train_served[name] / written
        print(f"{name:36s} target {share:.3f}  realized {realized:.4f}")


if __name__ == "__main__":
    main()
