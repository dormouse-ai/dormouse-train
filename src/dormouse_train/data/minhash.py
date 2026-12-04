"""MinHash document dedup: catch near-duplicates that exact hashing misses.

Exact hashing removes a document only when it is byte-identical to one already seen. Web
crawls repeat pages with a changed banner, a different timestamp or a rewritten header, and
those pass an exact check. This module fingerprints each document with `num_perm` MinHash
values over character shingles and keeps a banded index, so a document that shares most of
its shingles with a seen document is dropped.

Band/row choice follows the standard LSH curve: with `b` bands of `r` rows the probability
of sharing at least one band at Jaccard `J` is `1 - (1 - J^r)^b`. The defaults (b=16, r=8)
put the inflection near 0.8.

    deduper = MinHashDeduper()
    if not deduper.add(text):
        ...  # near-duplicate, skip
"""

from __future__ import annotations

import hashlib
import re

import numpy as np

__all__ = ["SHINGLE", "MinHashDeduper", "signature"]

#: Characters per shingle. Nine characters is long enough that boilerplate differs.
SHINGLE = 9

#: Hash width per document; more permutations means a sharper estimate.
NUM_PERM = 64

#: (bands, rows) with bands*rows <= NUM_PERM.
BANDS = 8
ROWS = 8

#: How much of a document is fingerprinted. Beyond this the signature stops changing in
#: practice and the cost keeps growing.
MAX_CHARS = 20_000

_WHITESPACE = re.compile(r"\s+")


#: Permutation salts, drawn once from a fixed seed so signatures are comparable across
#: processes: `perm_i(x) = x xor salt_i` is a valid permutation family for MinHash.
_SALTS = np.random.default_rng(2026).integers(0, 2**63, size=NUM_PERM, dtype=np.uint64)


def _shingles(text: str) -> np.ndarray:
    """Hash the text's character shingles to 64-bit integers, one blake2b call each."""
    flat = _WHITESPACE.sub(" ", text.lower()).strip()
    encoded = flat.encode()
    if len(encoded) <= SHINGLE:
        digests = [hashlib.blake2b(encoded, digest_size=8).digest()]
    else:
        digests = [
            hashlib.blake2b(encoded[i : i + SHINGLE], digest_size=8).digest()
            for i in range(0, len(encoded) - SHINGLE + 1)
        ]
    return np.frombuffer(b"".join(digests), dtype=np.uint64)


def signature(text: str, num_perm: int = NUM_PERM) -> tuple[int, ...]:
    """MinHash signature of one document, or the empty tuple for an empty document."""
    if not text.strip():
        return ()
    shingles = _shingles(text[:MAX_CHARS])
    if shingles.size == 0:
        return ()
    #: One XOR per permutation, then the minimum: no extra hashing per shingle.
    marks = np.bitwise_xor(shingles[None, :], _SALTS[:num_perm, None]).min(axis=1)
    return tuple(int(value) for value in marks)


class MinHashDeduper:
    """Banded MinHash index; `add` answers False when the document is a near-duplicate."""

    def __init__(self, bands: int = BANDS, rows: int = ROWS, num_perm: int = NUM_PERM) -> None:
        if bands * rows > num_perm:
            raise ValueError(f"{bands} bands of {rows} rows need {bands * rows} permutations")
        self.bands = bands
        self.rows = rows
        self.num_perm = num_perm
        self.index: dict[tuple[int, bytes], int] = {}
        self.kept = 0
        self.dropped = 0

    def add(self, text: str) -> bool:
        """Fingerprint `text`, return True when it is new, False when it repeats a band."""
        sig = signature(text, self.num_perm)
        if not sig:
            self.kept += 1
            return True
        keys = [
            (
                band,
                hashlib.blake2b(
                    b"".join(
                        v.to_bytes(8, "big") for v in sig[band * self.rows : (band + 1) * self.rows]
                    ),
                    digest_size=8,
                ).digest(),
            )
            for band in range(self.bands)
        ]
        if any(key in self.index for key in keys):
            self.dropped += 1
            return False
        for key in keys:
            self.index[key] = 1
        self.kept += 1
        return True

    @property
    def rate(self) -> float:
        """Share of submitted documents that were dropped."""
        total = self.kept + self.dropped
        return self.dropped / total if total else 0.0
