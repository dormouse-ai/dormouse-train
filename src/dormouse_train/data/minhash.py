"""MinHash document dedup: catch near-duplicates that exact hashing misses.

With `b` bands of `r` rows, the chance of sharing a band at Jaccard `J` is
`1 - (1 - J^r)^b`.
"""

import hashlib
import re

import numpy as np

__all__ = ["SHINGLE", "MinHashDeduper", "signature"]

#: Characters per shingle; nine is long enough that boilerplate differs.
SHINGLE = 9

#: Hash width per document; more permutations means a sharper estimate.
NUM_PERM = 64

#: (bands, rows) with bands*rows <= NUM_PERM; defaults put the LSH inflection near 0.8.
BANDS, ROWS = 8, 8

#: How much of a document is fingerprinted; beyond this the signature stops changing.
MAX_CHARS = 20_000

_WHITESPACE = re.compile(r"\s+")

#: Fixed-seed salts so signatures are comparable across processes:
#: `perm_i(x) = x xor salt_i` is a valid permutation family for MinHash.
_SALTS = np.random.default_rng(2026).integers(0, 2**63, size=NUM_PERM, dtype=np.uint64)


def _pack(values: tuple[int, ...]) -> bytes:
    return b"".join(value.to_bytes(8, "big") for value in values)


def _shingles(text: str) -> np.ndarray:
    encoded = _WHITESPACE.sub(" ", text.lower()).strip().encode()
    if len(encoded) <= SHINGLE:
        digests = [hashlib.blake2b(encoded, digest_size=8).digest()]
    else:
        digests = [
            hashlib.blake2b(encoded[i : i + SHINGLE], digest_size=8).digest()
            for i in range(len(encoded) - SHINGLE + 1)
        ]
    return np.frombuffer(b"".join(digests), dtype=np.uint64)


def signature(text: str, num_perm: int = NUM_PERM) -> tuple[int, ...]:
    """MinHash signature of one document, or the empty tuple for an empty document."""
    if not text.strip():
        return ()
    shingles = _shingles(text[:MAX_CHARS])
    if shingles.size == 0:
        return ()
    marks = np.bitwise_xor(shingles[None, :], _SALTS[:num_perm, None]).min(axis=1)
    return tuple(int(value) for value in marks)


class MinHashDeduper:
    """Banded MinHash index; `add` answers False when the document is a near-duplicate."""

    def __init__(self, bands: int = BANDS, rows: int = ROWS, num_perm: int = NUM_PERM) -> None:
        if bands * rows > num_perm:
            raise ValueError(f"{bands} bands of {rows} rows need {bands * rows} permutations")
        self.bands, self.rows, self.num_perm = bands, rows, num_perm
        self.index: dict[tuple[int, bytes], int] = {}
        self.kept = self.dropped = 0

    def add(self, text: str) -> bool:
        """Fingerprint `text`; True when it is new, False when it repeats a band."""
        sig = signature(text, self.num_perm)
        if not sig:
            self.kept += 1
            return True
        keys = []
        for band in range(self.bands):
            chunk = _pack(sig[band * self.rows : (band + 1) * self.rows])
            keys.append((band, hashlib.blake2b(chunk, digest_size=8).digest()))
        if any(key in self.index for key in keys):
            self.dropped += 1
            return False
        self.index.update(dict.fromkeys(keys, 1))
        self.kept += 1
        return True

    @property
    def rate(self) -> float:
        total = self.kept + self.dropped
        return self.dropped / total if total else 0.0
