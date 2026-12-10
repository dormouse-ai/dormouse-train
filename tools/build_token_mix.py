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
from verify_corpus import decoded_bytes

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
    parser.add_argument(
        "--eos-token",
        type=int,
        default=None,
        help="added-token id appended to every document; requires --no-cut",
    )
    parser.add_argument(
        "--no-cut",
        action="store_true",
        help="write the last document whole instead of truncating it at the budget",
    )
    parser.add_argument(
        "--allow-short",
        action="store_true",
        help="stop when the sources run dry instead of refusing the shortfall",
    )
    parser.add_argument("--decode-jobs", type=int, default=1, help="processes for bytes/token")
    parser.add_argument("--name", default="mix-hard-15web")
    args = parser.parse_args()
    if args.eos_token is not None and not args.no_cut:
        raise SystemExit("--eos-token needs --no-cut: a cut document loses its marker")

    args.out.mkdir(parents=True, exist_ok=True)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    if args.eos_token is not None:
        if not 0 <= args.eos_token < 2**16:
            raise SystemExit(f"--eos-token {args.eos_token} does not fit uint16")
        if args.eos_token not in tokenizer.get_added_tokens_decoder():
            raise SystemExit(
                f"--eos-token {args.eos_token} is not an added token in {args.tokenizer}: "
                "this is the wrong tokenizer for a boundary corpus"
            )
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
    train_docs = 0
    held_docs = 0

    def with_marker(ids: np.ndarray) -> np.ndarray:
        """Append the boundary marker, refusing a document that already contains it."""
        if args.eos_token is None:
            return ids
        if np.any(ids == args.eos_token):
            raise SystemExit(
                f"a source document already contains id {args.eos_token}: "
                "it cannot also be a boundary"
            )
        return np.append(ids, np.uint16(args.eos_token))

    train = (args.out / "train.bin").open("wb")
    heldout = (args.out / "heldout.bin").open("wb")
    try:
        while written < args.tokens:
            if not active:
                if args.allow_short:
                    print(f"sources ran dry at {written:,} of {args.tokens:,} train tokens")
                    break
                raise SystemExit(f"sources ran out at {written:,} of {args.tokens:,} train tokens")
            name = pick(sources, active, served, written - dry_served)
            item = sources[name].next()
            if item is None:
                active.remove(name)
                dry_served += served[name]
                continue
            ids = with_marker(item[0])
            need = args.tokens - written
            if ids.size <= need or args.no_cut:
                train.write(ids.tobytes())
                written += int(ids.size)
                served[name] += int(ids.size)
                train_served[name] += int(ids.size)
                train_docs += 1
            else:
                #: The last train document is cut to hit the token budget exactly; its
                #: remainder is dropped, so the held-out stream still starts at a boundary.
                train.write(ids[:need].tobytes())
                served[name] += need
                train_served[name] += need
                written = args.tokens
                train_docs += 1

        while held < args.heldout_tokens:
            if not active:
                if args.allow_short:
                    print(f"sources ran dry at {held:,} of {args.heldout_tokens:,} heldout tokens")
                    break
                raise SystemExit(
                    f"sources ran out at {held:,} of {args.heldout_tokens:,} heldout tokens"
                )
            name = pick(sources, active, served, written + held - dry_served)
            item = sources[name].next()
            if item is None:
                active.remove(name)
                dry_served += served[name]
                continue
            ids = with_marker(item[0])
            heldout.write(ids.tobytes())
            held += int(ids.size)
            served[name] += int(ids.size)
            heldout_served[name] += int(ids.size)
            held_docs += 1
    finally:
        for source in sources.values():
            source.close()
        train.close()
        heldout.close()

    train_tokens = (args.out / "train.bin").stat().st_size // np.dtype(np.uint16).itemsize
    if train_tokens != written:
        raise SystemExit(f"train.bin holds {train_tokens:,} tokens, manifest counted {written:,}")

    #: The bytes per token is measured by decoding the file, not inferred from the
    #: source mix: a held-out slice of code does not carry web prose's ratio. The
    #: boundary markers are skipped so they add tokens but no source bytes.
    train_decoded = decoded_bytes(
        args.out / "train.bin", args.tokenizer, written, jobs=max(1, args.decode_jobs)
    )
    heldout_decoded = decoded_bytes(
        args.out / "heldout.bin", args.tokenizer, held, jobs=max(1, args.decode_jobs)
    )

    tokenizer_sha = sha_file(args.tokenizer)
    manifest = {
        "kind": "pretrain",
        "dtype": "uint16",
        "name": args.name,
        "tokens": written,
        "requested_tokens": args.tokens,
        "documents": train_docs,
        "eos_token": args.eos_token,
        "eos_count": train_docs if args.eos_token is not None else 0,
        "heldout_tokens": held,
        "heldout_documents": held_docs,
        "bytes_per_token": train_decoded / max(1, written),
        "tokenizer_sha": tokenizer_sha,
        "sources": {
            name: {"share": share, "tokens": train_served[name], "path": str(path)}
            for name, share, path in rows
        },
        "tokenizer": str(Path(args.tokenizer).resolve()),
    }
    (args.out / "train.bin.json").write_text(json.dumps(manifest, indent=1))
    heldout_manifest = {
        "kind": "pretrain",
        "dtype": "uint16",
        "name": f"{args.name}-heldout",
        "tokens": held,
        "documents": held_docs,
        "eos_token": args.eos_token,
        "eos_count": held_docs if args.eos_token is not None else 0,
        "bytes_per_token": heldout_decoded / max(1, held),
        "tokenizer_sha": tokenizer_sha,
        "sources": {
            name: {"share": share, "tokens": heldout_served[name], "path": str(path)}
            for name, share, path in rows
        },
        "tokenizer": str(Path(args.tokenizer).resolve()),
        "derived_from": str(args.out / "train.bin.json"),
    }
    (args.out / "heldout.bin.json").write_text(json.dumps(heldout_manifest, indent=1))
    shortfall = args.tokens - written
    print(f"wrote {written / 1e9:.2f}B tokens, heldout {held / 1e6:.1f}M")
    if shortfall > 0:
        print(f"short of the requested {args.tokens / 1e9:.2f}B by {shortfall / 1e9:.3f}B")
    for name, share, _ in rows:
        realized = train_served[name] / written
        print(f"{name:36s} target {share:.3f}  realized {realized:.4f}")


if __name__ == "__main__":
    main()
