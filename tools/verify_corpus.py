"""Check a token bin against its manifest, including the document boundaries.

Four rules, each visible from the files alone:

1. the manifest's `tokens` equals the file size divided by the token width;
2. every document ends in the declared `eos_token` (and no document is empty);
3. `bytes_per_token` is the ratio the stream actually decodes to, within 0.5%;
4. `tokenizer_sha` is the digest of the tokenizer the manifest names (or the one a
   `--config` loads).

Split into a pretrain stream whose documents are delimited by the marker, and an SFT
stream whose manifest lists `document_lengths`. Both are checked at their boundaries.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tomllib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

#: Tokens per decode task; 2M `uint16` is 4 MB and a 2M-int list is bounded.
DECODE_CHUNK = 2_000_000

#: The whole-file scan window; counts stop tokens without loading the stream.
SCAN_CHUNK = 16_000_000

#: The allowed relative distance between the declared and measured bytes per token.
BPT_TOLERANCE = 0.005


def decoded_bytes(
    path: Path,
    tokenizer_path: Path,
    tokens: int,
    *,
    dtype: str = "uint16",
    jobs: int = 1,
    chunk: int = DECODE_CHUNK,
) -> int:
    """Decode the whole stream and return its UTF-8 byte length.

    Special tokens are kept (`skip_special_tokens=False`), matching the existing
    manifests: the ratio is every byte the stream decodes to per token.
    """
    ranges = [
        (str(path), str(tokenizer_path), dtype, start, min(start + chunk, tokens))
        for start in range(0, tokens, chunk)
    ]
    if jobs <= 1 or len(ranges) <= 1:
        return sum(_decode_range(task) for task in ranges)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        return sum(pool.map(_decode_range, ranges))


def _decode_range(task: tuple[str, str, str, int, int]) -> int:
    """One decode task; a search window of whole token ids, never split mid-token."""
    path, tokenizer_path, dtype, start, end = task
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(tokenizer_path)
    ids = np.memmap(path, dtype=np.dtype(dtype), mode="r")[start:end]
    return len(tokenizer.decode(ids.tolist(), skip_special_tokens=False).encode())


def _resolve(path: str, manifest: Path) -> Path:
    """A tokenizer path as written, then relative to the manifest, then to the cwd."""
    candidate = Path(path)
    for option in (candidate, manifest.parent / candidate, Path.cwd() / candidate):
        if option.is_file():
            return option
    return candidate


def _sha_ok(digest: str, declared: object) -> bool:
    """The manifest may store the full digest or the builder's 16-hex prefix."""
    if not isinstance(declared, str) or len(declared) < 16:
        return False
    return digest == declared or digest.startswith(declared)


def _marker_scan(path: Path, dtype: str, eos: int, violations: list[str]) -> tuple[int, int, int]:
    """Return `(tokens, markers, adjacent)` for a marker-delimited stream."""
    stream = np.memmap(path, dtype=np.dtype(dtype), mode="r")
    tokens = int(stream.size)
    markers = 0
    adjacent = 0
    previous = -1
    first = -1
    for start in range(0, tokens, SCAN_CHUNK):
        window = np.asarray(stream[start : start + SCAN_CHUNK])
        markers += int(np.count_nonzero(window == eos))
        if window.size > 1:
            adjacent += int(np.count_nonzero((window[:-1] == eos) & (window[1:] == eos)))
        if previous == eos and int(window[0]) == eos:
            adjacent += 1
        if first < 0:
            first = int(window[0])
        previous = int(window[-1])
    if tokens:
        if previous != eos:
            violations.append(f"stream ends in token {previous}, not the marker {eos}")
        if first == eos:
            violations.append(f"stream starts with marker {eos}: an empty document")
        if adjacent:
            violations.append(f"{adjacent} pairs of adjacent markers: empty documents")
    return tokens, markers, adjacent


def _lengths_check(
    path: Path, dtype: str, eos: int, lengths: list[int], declared: int, violations: list[str]
) -> int:
    """Check every declared document boundary ends in `eos`; returns the marker count."""
    total = sum(lengths)
    stream = np.memmap(path, dtype=np.dtype(dtype), mode="r")
    if len(lengths) != declared:
        violations.append(
            f"document_lengths has {len(lengths)} entries, manifest documents {declared}"
        )
    if total != int(stream.size):
        violations.append(f"document_lengths sum to {total}, file holds {int(stream.size)}")
    ends = np.cumsum(lengths, dtype=np.int64)
    ends = ends[ends <= int(stream.size)]
    bad = [
        (index, int(stream[end - 1]))
        for index, end in enumerate(ends)
        if int(stream[end - 1]) != eos
    ]
    if bad:
        index, token = bad[0]
        violations.append(
            f"{len(bad)} of {len(ends)} documents do not end in {eos}; "
            f"document {index} ends in {token}"
        )
    return sum(
        int(np.count_nonzero(np.asarray(stream[start : start + SCAN_CHUNK]) == eos))
        for start in range(0, int(stream.size), SCAN_CHUNK)
    )


def main() -> int:
    """Print one verdict per rule; exit 1 if any rule failed."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bin", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--tokenizer", type=Path, default=None)
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="TOML whose [data] names the tokenizer",
    )
    parser.add_argument(
        "--eos", type=int, default=None, help="marker id when the manifest omits it"
    )
    parser.add_argument("--jobs", type=int, default=1, help="decode processes")
    args = parser.parse_args()

    path: Path = args.bin
    manifest_path = args.manifest or path.with_suffix(path.suffix + ".json")
    violations: list[str] = []
    notes: list[str] = []

    if not path.is_file():
        print(f"FAIL {path}: no such token file")
        return 1
    if not manifest_path.is_file():
        print(f"FAIL {path}: no manifest at {manifest_path}")
        return 1
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    dtype = str(manifest.get("dtype") or "uint16")
    itemsize = int(np.dtype(dtype).itemsize)

    size = path.stat().st_size
    actual = size // itemsize
    if size % itemsize:
        violations.append(f"file size {size} is not a multiple of {itemsize}")

    declared_tokens = manifest.get("tokens")
    if declared_tokens != actual:
        violations.append(f"manifest tokens {declared_tokens} != {actual} in {path}")
    notes.append(f"tokens: {actual:,}")

    eos = args.eos if args.eos is not None else manifest.get("eos_token")
    lengths = manifest.get("document_lengths")
    if isinstance(lengths, list) and lengths:
        if eos is None:
            violations.append("document_lengths present but no eos_token and no --eos")
        else:
            markers = _lengths_check(
                path,
                dtype,
                int(eos),
                [int(x) for x in lengths],
                int(manifest.get("documents") or 0),
                violations,
            )
            notes.append(f"documents: {len(lengths):,}, markers: {markers:,}")
            if markers < len(lengths):
                violations.append(f"{markers} markers for {len(lengths)} documents")
    elif eos is not None:
        _, markers, _ = _marker_scan(path, dtype, int(eos), violations)
        notes.append(f"documents: {markers:,}")
        if manifest.get("documents") is not None and int(manifest["documents"]) != markers:
            violations.append(f"manifest documents {manifest['documents']} != {markers} markers")
        if manifest.get("eos_count") is not None and int(manifest["eos_count"]) != markers:
            violations.append(f"manifest eos_count {manifest['eos_count']} != {markers} markers")
    else:
        violations.append("manifest declares no eos_token; pass --eos to check boundaries")

    tokenizer_path: Path | None = None
    if args.config is not None:
        config = tomllib.loads(args.config.read_text(encoding="utf-8"))
        tokenizer_name = str(config["data"]["tokenizer"])
        tokenizer_path = _resolve(tokenizer_name, args.config)
    elif args.tokenizer is not None:
        tokenizer_path = _resolve(str(args.tokenizer), manifest_path)
    elif isinstance(manifest.get("tokenizer"), str):
        tokenizer_path = _resolve(manifest["tokenizer"], manifest_path)

    declared_sha = manifest.get("tokenizer_sha")
    if tokenizer_path is None:
        violations.append("manifest has no tokenizer and none was given")
    elif not tokenizer_path.is_file():
        violations.append(f"no tokenizer file at {tokenizer_path}")
    else:
        digest = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
        if not _sha_ok(digest, declared_sha):
            violations.append(
                f"tokenizer_sha {str(declared_sha)[:12]} is not {tokenizer_path}'s {digest[:12]}"
            )
        notes.append(f"tokenizer: {tokenizer_path.name} sha {digest[:16]}")

        declared_bpt = manifest.get("bytes_per_token")
        if not isinstance(declared_bpt, (int, float)) or isinstance(declared_bpt, bool):
            violations.append(f"bytes_per_token {declared_bpt!r} is not a number")
        elif actual:
            measured = (
                decoded_bytes(path, tokenizer_path, actual, dtype=dtype, jobs=max(1, args.jobs))
                / actual
            )
            notes.append(f"bytes_per_token: {measured:.6f}")
            if abs(measured - declared_bpt) > BPT_TOLERANCE * measured:
                violations.append(
                    f"bytes_per_token {declared_bpt} is not the decoded {measured:.6f} "
                    f"({(declared_bpt / measured - 1.0):+.2%})"
                )

    status = "PASS" if not violations else "FAIL"
    print(f"{status} {path}")
    for note in notes:
        print(f"  {note}")
    for violation in violations:
        print(f"  FAIL {violation}")
    return 0 if not violations else 1


if __name__ == "__main__":
    sys.exit(main())
